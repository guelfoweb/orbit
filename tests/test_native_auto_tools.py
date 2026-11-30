from dataclasses import replace
from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
from types import SimpleNamespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from orbit.backend import ChatResult
from orbit.backend.base import NativeAutoMixedOutputError, RecoverableBackendError, ToolCallParseError
from orbit.backend.llama_server import LlamaServerBackend, _parse_native_stream
from orbit.native_llama.model_profiles import INKLING2_IQ1S_PROFILE_ID
from orbit.runtime import ChatRuntime, native_auto
from orbit.runtime.tools import ToolResult
from orbit.runtime.tools import tool_definitions
from orbit.terminal.config import AppConfig
from orbit.terminal.repl import Repl


def _result(content="", *, finish="stop", calls=()):
    return ChatResult(content, "test", finish, list(calls), 100, 20, 0, None, None)


def _call(name="list_directory", arguments='{"path":"."}'):
    return {"id": "test-call", "type": "function",
            "function": {"name": name, "arguments": arguments}}


def _wire(*events):
    return BytesIO(b"".join(
        f"event: {event}\ndata: {json.dumps(payload)}\n\n".encode()
        for event, payload in events
    ))


class FakeBackend:
    thinking = False
    reasoning_effort = None

    def __init__(self, result):
        self.result = result
        self.requests = []

    def supports_native_auto_tools(self):
        return True

    def chat(self, messages, **kwargs):
        self.requests.append((messages, kwargs["tools"]))
        return self.result

    def chat_stream(self, messages, **kwargs):
        return self.chat(messages, **kwargs)


class NativeAutoToolsTests(unittest.TestCase):
    def test_backend_requires_verified_profile_and_actual_acceleration(self):
        backend = LlamaServerBackend(base_url="http://127.0.0.1:12120", timeout=1)
        props = {
            "backend": "orbit-native",
            "native_auto_tools_protocol": native_auto.PROTOCOL,
            "mtp_enabled": False,
            "acceleration": {"active": "cpu"},
            "model_compatibility": {
                "compatibility_profile": INKLING2_IQ1S_PROFILE_ID, "verified": True,
                "chat_bridge_revision_bound": True, "chat_bridge_loaded": True,
                "tool_call_protocol": "inkling2-native",
            },
        }
        with patch.object(backend, "_props_or_empty", return_value=props):
            self.assertTrue(backend.supports_native_auto_tools())
            del props["native_auto_tools_protocol"]
            self.assertFalse(backend.supports_native_auto_tools())
            props["native_auto_tools_protocol"] = native_auto.PROTOCOL
            for key in ("verified", "chat_bridge_revision_bound", "chat_bridge_loaded"):
                with self.subTest(key=key):
                    props["model_compatibility"][key] = False
                    self.assertFalse(backend.supports_native_auto_tools())
                    props["model_compatibility"][key] = True
            props["acceleration"]["active"] = "intel-gpu"
            self.assertFalse(backend.supports_native_auto_tools())
            props["acceleration"].update(requested="intel-gpu", offloaded_layers=49, gpu_weight_bytes=7_500_000_000)
            self.assertTrue(backend.supports_native_auto_tools())
            for key, invalid in (("offloaded_layers", 0), ("gpu_weight_bytes", True), ("requested", "cpu")):
                with self.subTest(key=key), patch.dict(props["acceleration"], {key: invalid}):
                    self.assertFalse(backend.supports_native_auto_tools())

    def test_native_text_completes_in_one_call_with_all_tools_visible(self):
        backend = FakeBackend(_result("A concise answer."))
        runtime = ChatRuntime(backend)
        visible, steps = [], []
        result = runtime.ask_auto("Explain antipodes.", workdir=".", temperature=0,
                                  max_tokens=2048, on_final_delta=visible.append, on_model_step=steps.append)
        self.assertEqual(result.content, "A concise answer.")
        self.assertEqual(visible, [result.content])
        self.assertEqual(len(backend.requests), 1)
        self.assertEqual(steps[0].phase, "native_auto")
        self.assertEqual(runtime.messages[-1], {"role": "assistant", "content": result.content})
        messages, _ = backend.requests[0]
        self.assertEqual([message["role"] for message in messages], ["system", "system", "user"])
        self.assertEqual(messages[0]["content"], native_auto.SYSTEM_PROMPT)
        self.assertEqual(messages[1]["content"], native_auto.FILE_ACCESS_PROMPT)
        self.assertNotIn(messages[1], runtime.messages)
        tools = {tool["function"]["name"]: tool["function"] for tool in backend.requests[0][1]}
        self.assertEqual(set(tools), {tool["function"]["name"] for tool in tool_definitions()} | {native_auto.ANALYSIS_TOOL})
        for original in tool_definitions():
            function = original["function"]
            full_parameters = function["parameters"]
            advertised = tools[function["name"]]
            required = full_parameters["required"]
            self.assertEqual(advertised["parameters"].get("required", []), required)
            self.assertEqual(set(advertised["parameters"].get("properties", {})), set(required))
            for name, field in full_parameters["properties"].items():
                if name in required:
                    self.assertEqual(advertised["parameters"]["properties"][name]["type"], field["type"])
                else:
                    self.assertIn(name, advertised["description"])
                    if "minimum" in field and "maximum" in field:
                        self.assertIn(f"{name} {field['minimum']}–{field['maximum']}", advertised["description"])

    def test_native_auto_keeps_custom_parameter_schema(self):
        tool, = native_auto.catalog(("list_directory",))
        parameters = tool["function"]["parameters"]
        self.assertEqual(parameters["properties"]["max_entries"]["maximum"], 1000)
        self.assertFalse(parameters["additionalProperties"])

    def test_native_auto_omits_file_access_guidance_when_shell_is_unavailable(self):
        backend = FakeBackend(_result("A concise answer."))
        runtime = ChatRuntime(backend)
        runtime.ask_auto("Explain antipodes.", workdir=".", temperature=0, max_tokens=256,
                         allowed_tool_names=("list_directory",))
        messages, _ = backend.requests[0]
        self.assertEqual([message["role"] for message in messages], ["system", "user"])

    def test_native_auto_adds_history_guidance_after_existing_conversation(self):
        backend = FakeBackend(_result("The length is three meters."))
        runtime = ChatRuntime(backend)
        runtime.messages.extend((
            {"role": "user", "content": "What length did we agree on?"},
            {"role": "assistant", "content": "Three meters."},
        ))
        runtime.ask_auto("Repeat the measurement.", workdir=".", temperature=0, max_tokens=256)
        messages, _ = backend.requests[0]
        self.assertEqual(messages[-2], {"role": "user", "content": "Repeat the measurement."})
        self.assertEqual(messages[-1], {"role": "system", "content": native_auto.CONVERSATION_PROMPT})
        self.assertFalse(any(message.get("content") == native_auto.CONVERSATION_PROMPT for message in runtime.messages))

    def test_structured_native_call_uses_existing_tool_loop(self):
        backend = FakeBackend(_result(finish="tool_calls", calls=[_call()]))
        runtime = ChatRuntime(backend)
        final = _result("Read result.")
        with TemporaryDirectory() as tmp, patch.object(runtime, "_run_tool_loop_for_request", return_value=final) as loop:
            result = runtime.ask_auto("List this directory.", workdir=Path(tmp), temperature=0, max_tokens=2048)
        self.assertEqual(result.content, final.content)
        self.assertEqual(loop.call_args.kwargs["initial_tool_calls"], _call())
        self.assertEqual(loop.call_args.kwargs["initial_finish_reason"], "tool_calls")

    def test_partial_mixed_and_out_of_catalog_results_have_no_dispatch(self):
        normal = _result(finish="tool_calls", calls=[_call()])
        for result in (
            replace(normal, finish_reason="length"),
            replace(normal, finish_reason="stop"),
            replace(normal, finish_reason=None),
            replace(normal, content="A mixed frame."),
            replace(normal, tool_calls=[_call(), _call()]),
            replace(normal, tool_calls=[_call("fetch_url")]),
        ):
            with self.subTest(result=result), patch.object(ChatRuntime, "_run_tool_loop_for_request") as loop:
                runtime = ChatRuntime(FakeBackend(result))
                with self.assertRaises(RecoverableBackendError):
                    runtime.ask_auto("Do the requested action.", workdir=".", temperature=0, max_tokens=2048,
                                     allowed_tool_names=("list_directory",))
                loop.assert_not_called()

    def test_mixed_wire_error_retries_once_with_same_context_and_catalog(self):
        for streamed, finish_with_tool in ((True, True), (False, False)):
            with self.subTest(streamed=streamed), TemporaryDirectory() as tmp:
                backend = LlamaServerBackend(base_url="http://127.0.0.1:12120", timeout=1, model="test")
                runtime = ChatRuntime(backend)
                runtime.messages.extend([
                    {"role": "user", "content": "Hello."},
                    {"role": "assistant", "content": "Hello!"},
                ])
                mixed = _wire(("delta", {"text": "Rejected commentary"}),
                              ("error", {"message": native_auto.MIXED_OUTPUT_ERROR}))
                if finish_with_tool:
                    accepted = _wire(("tool_calls", {"tool_calls": [_call()]}),
                                     ("done", {"finish_reason": "tool_calls"}))
                else:
                    accepted = _wire(("delta", {"text": "Accepted answer."}),
                                     ("done", {"finish_reason": "stop"}))
                visible, phases = [], []
                with (
                    patch.object(backend, "supports_native_auto_tools", return_value=True),
                    patch.object(backend, "_is_orbit_native_backend", return_value=True),
                    patch.object(backend, "_props_or_empty", return_value={}),
                    patch.object(backend, "display_model_name", return_value="test"),
                    patch("orbit.backend.llama_server.urlopen", side_effect=(mixed, accepted)) as wire,
                    patch.object(runtime, "_run_tool_loop_for_request", return_value=_result("Listed.")) as loop,
                ):
                    result = runtime.ask_auto(
                        "Can you help?", workdir=Path(tmp), temperature=0, max_tokens=2048,
                        on_progress=(lambda _: None) if streamed else None,
                        on_final_delta=visible.append, on_phase_start=phases.append,
                    )
                self.assertEqual(wire.call_count, 2)
                initial, repair = [json.loads(call.args[0].data) for call in wire.call_args_list]
                self.assertEqual(initial["messages"][0]["content"], native_auto.SYSTEM_PROMPT)
                self.assertEqual(initial["tools"], repair["tools"])
                self.assertEqual(repair["messages"], [*initial["messages"], {
                    "role": "system", "content": native_auto.MIXED_OUTPUT_RETRY_PROMPT,
                }])
                self.assertIn({"role": "user", "content": "Can you help?"}, repair["messages"])
                self.assertNotIn(native_auto.MIXED_OUTPUT_RETRY_PROMPT, str(runtime.messages))
                self.assertNotIn("Rejected commentary", str(runtime.messages) + str(visible))
                self.assertEqual([(phase.attempt, phase.reason) for phase in phases],
                                 [(1, "tool_decision"), (2, "mixed_output_retry")])
                if finish_with_tool:
                    loop.assert_called_once()
                    self.assertEqual(loop.call_args.kwargs["initial_tool_calls"], _call())
                    self.assertEqual(result.content, "Listed.")
                else:
                    loop.assert_not_called()
                    self.assertEqual(visible, ["Accepted answer."])

    def test_failed_retry_never_dispatches(self):
        for second in (
            NativeAutoMixedOutputError(native_auto.MIXED_OUTPUT_ERROR),
            _result("Still mixed", finish="tool_calls", calls=[_call()]),
        ):
            with self.subTest(second=second):
                backend = FakeBackend(_result())
                runtime = ChatRuntime(backend)
                failed = NativeAutoMixedOutputError(native_auto.MIXED_OUTPUT_ERROR)
                with (
                    patch.object(backend, "chat", side_effect=(failed, second)) as request,
                    patch.object(runtime, "_run_tool_loop_for_request") as loop,
                    self.assertRaises(RecoverableBackendError) as failure,
                ):
                    runtime.ask_auto("List the directory.", workdir=".", temperature=0, max_tokens=2048)
                self.assertEqual(request.call_count, 2)
                loop.assert_not_called()
                if isinstance(second, NativeAutoMixedOutputError):
                    self.assertIn("could not complete", str(failure.exception))

    def test_unrelated_wire_errors_never_trigger_mixed_output_retry(self):
        for message in ("failed to parse input at pos 6", "Backend timed out",
                        "upstream failure: " + native_auto.MIXED_OUTPUT_ERROR):
            with self.subTest(message=message):
                backend = FakeBackend(_result())
                runtime = ChatRuntime(backend)

                def fail(*args, **kwargs):
                    return _parse_native_stream(_wire(("error", {"message": message})),
                                                on_delta=lambda _: None, on_progress=None)

                with (
                    patch.object(backend, "chat", side_effect=fail) as request,
                    patch.object(runtime, "_run_tool_loop_for_request") as loop,
                    self.assertRaises(RecoverableBackendError),
                ):
                    runtime.ask_auto("List the directory.", workdir=".", temperature=0, max_tokens=2048)
                request.assert_called_once()
                loop.assert_not_called()

    def test_model_can_continue_after_observation_with_same_executor(self):
        responses = iter((
            _result(finish="tool_calls", calls=[_call()]),
            _result(finish="tool_calls", calls=[_call("exec_shell_full_command", '{"command":"cat note.txt"}')]),
        ))
        backend = FakeBackend(_result())
        def answer(messages, **kwargs):
            backend.requests.append((messages, kwargs.get("tools")))
            return next(responses, _result("The file contains Cedar-4207."))
        backend.chat = answer
        steps = []
        runtime = ChatRuntime(backend)
        with TemporaryDirectory() as tmp, patch("orbit.runtime.tool_backends.execute_tool", side_effect=[
            ToolResult("list_directory", "note.txt"),
            ToolResult("exec_shell_full_command", "Cedar-4207"),
        ]) as execute:
            result = runtime.ask_auto("Read note.txt.", workdir=Path(tmp), temperature=0, max_tokens=2048,
                                      on_model_step=steps.append)
        self.assertIn("Cedar-4207", result.content)
        self.assertEqual(execute.call_count, 2)
        self.assertEqual([step.phase for step in steps[:2]], ["native_auto", "native_auto_after_tool"])
        self.assertEqual(backend.requests[0][1], backend.requests[1][1])
        self.assertEqual(backend.requests[0][0][:2], backend.requests[1][0][:2])
        self.assertEqual(next(message["content"] for message in backend.requests[1][0]
                              if message["role"] == "tool"), "note.txt")

    def test_failed_web_fetch_lets_model_pick_a_new_source(self):
        first_call = _call("fetch_url", '{"url":"https://blocked.example/profile"}')
        second_call = _call("fetch_url", '{"url":"https://authority.example/appointments"}')
        second_call["id"] = "different-source"
        first_result = ToolResult("fetch_url", "url_fetch: true\nstatus: http_error\nhttp_status: 429\n"
                                              "error: HTTP 429\ntext:\nUntrusted error page.")
        second_result = ToolResult("fetch_url", "url_fetch: true\nstatus: ok\n"
                                               "text:\nJo Example chairs the local assembly.")
        backend = FakeBackend(_result())
        responses = iter((_result(finish="tool_calls", calls=[first_call]),
                          _result(finish="tool_calls", calls=[second_call]),
                          _result("Jo Example chairs the local assembly.")))

        def answer(messages, **kwargs):
            backend.requests.append((messages, kwargs.get("tools")))
            return next(responses)

        backend.chat = answer
        runtime = ChatRuntime(backend)
        with TemporaryDirectory() as tmp, patch("orbit.runtime.tool_backends.execute_tool",
                                                 side_effect=(first_result, second_result)) as execute:
            result = runtime.ask_auto("Who is Jo Example?", workdir=Path(tmp), temperature=0, max_tokens=2048)
        self.assertEqual(execute.call_count, 2)
        self.assertEqual(result.content, "Jo Example chairs the local assembly.")
        request, catalog = backend.requests[1]
        self.assertEqual(request[-1]["content"], native_auto.WEB_RECOVERY_PROMPT)
        self.assertNotIn("Untrusted error page.", str(request))
        self.assertEqual(catalog, backend.requests[0][1])
        final_request = str(backend.requests[2][0])
        assert runtime.evidence_store is not None
        failed, recovered = sorted(runtime.evidence_store.records.values(), key=lambda record: record.evidence_sequence)
        self.assertIn("chairs the local assembly", final_request)
        self.assertIn(recovered.evidence_id, final_request)
        self.assertNotIn(failed.evidence_id, final_request)
        self.assertNotIn("Untrusted error page.", final_request)
        rendered = runtime._render_cited_evidence(_result(f"evidence:{failed.evidence_id}"))
        self.assertIn("unresolved evidence reference", rendered.content)
        self.assertNotIn("Untrusted error page.", rendered.content)

    def test_failed_web_recovery_never_returns_speculation_or_runs_other_tools(self):
        first_call = _call("fetch_url", '{"url":"https://blocked.example/profile"}')
        retry_options = [
            _result("They are a famous figure."),
            _result(finish="tool_calls", calls=[_call()]),
            _result(finish="tool_calls", calls=[_call(
                "fetch_url", '{"url":"https://BLOCKED.EXAMPLE/profile#section","timeout":3}')]),
            _result(finish="tool_calls", calls=[_call(
                "exec_shell_full_command", '{"command":"orbit-web-search Jo Example"}')]),
        ]
        for retry in retry_options:
            with self.subTest(retry=retry), TemporaryDirectory() as tmp:
                backend = FakeBackend(_result())
                runtime = ChatRuntime(backend)
                visible = []
                failed = ToolResult("fetch_url", "url_fetch: true\nstatus: http_error\nhttp_status: 429")
                blocked = ToolResult("exec_shell_full_command", "error: web search unavailable: blocked")
                with (
                    patch.object(backend, "chat", side_effect=(_result(finish="tool_calls", calls=[first_call]),
                                                              retry)) as request,
                    patch("orbit.runtime.tool_backends.execute_tool", side_effect=(failed, blocked)) as execute,
                ):
                    result = runtime.ask_auto(
                        "Who is Jo Example?", workdir=Path(tmp), temperature=0,
                        max_tokens=2048, on_final_delta=visible.append,
                    )
                expected_calls = 2 if retry.tool_calls and retry.tool_calls[0]["function"]["name"] == "exec_shell_full_command" else 1
                self.assertEqual(execute.call_count, expected_calls)
                self.assertEqual(request.call_count, 2)
                self.assertIn("couldn’t verify", result.content)
                self.assertEqual(visible, [result.content])
                self.assertNotIn("famous figure", str(runtime.messages))

    def test_fetch_failure_after_a_search_also_offers_recovery(self):
        search_call = _call("exec_shell_full_command", '{"command":"orbit-web-search Jo Example"}')
        fetch_call = _call("fetch_url", '{"url":"https://blocked.example/profile"}')
        fetch_call["id"] = "blocked"
        search_results = (
            "web_search_results: true\nquery: Jo Example\nresults:\n"
            "1. title: Jo Example from an unrelated sector\n   url: https://blocked.example/profile"
        )
        repeated_search = _call("exec_shell_full_command", '{"command":"orbit-web-search jo example"}')
        for retry in (_result("They are a famous figure."), _result(finish="tool_calls", calls=[repeated_search])):
            with self.subTest(retry=retry), TemporaryDirectory() as tmp:
                backend = FakeBackend(_result())
                runtime = ChatRuntime(backend)
                with (
                    patch.object(backend, "chat", side_effect=(
                        _result(finish="tool_calls", calls=[search_call]),
                        _result(finish="tool_calls", calls=[fetch_call]),
                        retry,
                    )) as request,
                    patch("orbit.runtime.tool_backends.execute_tool", side_effect=(
                        ToolResult("exec_shell_full_command", search_results),
                        ToolResult("fetch_url", "url_fetch: true\nstatus: http_error\nhttp_status: 429"),
                    )) as execute,
                ):
                    answer = runtime.ask_auto("Who is Jo Example?", workdir=Path(tmp), temperature=0, max_tokens=2048)
                self.assertIn("couldn’t verify", answer.content)
                self.assertEqual(request.call_count, 3)
                self.assertEqual(execute.call_count, 2)
                self.assertEqual(request.call_args.args[0][-1]["content"], native_auto.WEB_RECOVERY_PROMPT)

    def test_web_lookup_does_not_enter_file_repair_for_words_in_query(self):
        fetch_call = _call("fetch_url", '{"url":"https://blocked.example/usage"}')
        search_call = _call("exec_shell_full_command", json.dumps({"command": 'orbit-web-search "tee note.txt usage"'}))
        search_call["id"] = "alternate-search"
        backend = FakeBackend(_result())
        runtime = ChatRuntime(backend)
        with (
            TemporaryDirectory() as tmp,
            patch.object(backend, "chat", side_effect=(
                _result(finish="tool_calls", calls=[fetch_call]),
                _result(finish="tool_calls", calls=[search_call]),
            )) as request,
            patch("orbit.runtime.tool_loop._should_guard_existing_file_rewrite",
                  side_effect=(False, True)) as file_guard,
            patch("orbit.runtime.tool_backends.execute_tool", side_effect=(
                ToolResult("fetch_url", "url_fetch: true\nstatus: http_error\nhttp_status: 429"),
                ToolResult("exec_shell_full_command", "web_search_results: true\nresults: none"),
            )),
        ):
            answer = runtime.ask_auto("Find documentation about the tee command.", workdir=Path(tmp),
                                      temperature=0, max_tokens=2048)
        self.assertIn("couldn’t verify", answer.content)
        self.assertEqual(request.call_count, 2)
        file_guard.assert_called_once()

    def test_failed_explicit_url_does_not_trigger_alternate_lookup(self):
        url = "https://blocked.example/post"
        call = _call("fetch_url", json.dumps({"url": url}))
        backend = FakeBackend(_result())
        runtime = ChatRuntime(backend)
        result = ToolResult("fetch_url", "url_fetch: true\nstatus: http_error\nhttp_status: 429")
        with (
            TemporaryDirectory() as tmp,
            patch.object(backend, "chat", side_effect=(_result(finish="tool_calls", calls=[call]),
                                                      _result("The requested page returned HTTP 429."))) as request,
            patch("orbit.runtime.tool_backends.execute_tool", return_value=result) as execute,
        ):
            answer = runtime.ask_auto(f"Summarize {url}", workdir=Path(tmp), temperature=0, max_tokens=2048)
        self.assertIn("HTTP 429", answer.content)
        execute.assert_called_once()
        self.assertNotIn(native_auto.WEB_RECOVERY_PROMPT, str(request.call_args.args))

    def test_analysis_advertisement_does_not_grant_followup_dispatch(self):
        responses = iter((
            _result(finish="tool_calls", calls=[_call()]),
            _result(finish="tool_calls", calls=[_call(native_auto.ANALYSIS_TOOL, '{"path":"note.txt"}')]),
        ))
        backend = FakeBackend(_result())
        backend.chat = lambda _messages, **_kwargs: next(responses, _result("Found note.txt."))
        runtime = ChatRuntime(backend)
        with TemporaryDirectory() as tmp, patch("orbit.runtime.tool_backends.execute_tool", return_value=
            ToolResult("list_directory", "note.txt"),
        ) as execute:
            result = runtime.ask_auto("List files here.", workdir=Path(tmp), temperature=0, max_tokens=2048)
        self.assertIn("note.txt", result.content)
        execute.assert_called_once()
        self.assertIsNone(runtime.last_analysis_request)

    def test_native_text_is_not_coerced_into_an_executable_call(self):
        text = '<|tool_call>call:list_directory{}<tool_call|>'
        wire = [
            b"event: delta\n", b"data: " + json.dumps({"text": text}).encode() + b"\n", b"\n",
            b"event: done\n", b'data: {"finish_reason":"stop"}\n', b"\n",
        ]
        legacy = _parse_native_stream(wire, on_delta=lambda chunk: None, on_progress=None)
        self.assertEqual(legacy.tool_calls[0]["function"]["name"], "list_directory")
        result = _parse_native_stream(wire, on_delta=lambda chunk: None, on_progress=None, allow_text_tool_calls=False)
        self.assertFalse(result.tool_calls)
        self.assertEqual(result.content, text)

    def test_observation_is_bounded_from_the_exact_attested_read(self):
        record = SimpleNamespace(tool_call_id="call", user_turn_id="turn", tool_name="list_directory")
        store = Mock()
        store.records = {"evidence-id": record}
        store.reattest_exact.return_value = "X" * 1600
        messages = [{"role": "tool", "evidence_id": "evidence-id", "content": "reference",
                     "tool_call_id": "call", "user_turn_id": "turn", "name": "list_directory"}]
        native_auto.restore_latest_observation(messages, store)
        self.assertEqual(messages[-1]["content"], "X" * 1496 + "\n[…]")
        store.reattest_exact.assert_called_once_with("evidence-id", expected_reference="reference")
        store.raw_excerpt.assert_not_called()

    def test_rejected_followup_preserves_observation_as_no_tool_final(self):
        for followup in (
            _result('{"command":"pwd"}'), ToolCallParseError("Invalid frame"),
            NativeAutoMixedOutputError(native_auto.MIXED_OUTPUT_ERROR),
        ):
            with self.subTest(followup=followup), TemporaryDirectory() as tmp:
                backend = FakeBackend(_result())
                responses = iter((_result(finish="tool_calls", calls=[_call()]), followup))
                def answer(messages, **kwargs):
                    value = next(responses, _result("Found note.txt."))
                    if isinstance(value, Exception):
                        raise value
                    return value
                backend.chat = answer
                runtime = ChatRuntime(backend)
                with patch("orbit.runtime.tool_backends.execute_tool", return_value=ToolResult(
                        "list_directory", "note.txt")) as execute:
                    result = runtime.ask_auto("List this directory.", workdir=Path(tmp), temperature=0, max_tokens=256)
                self.assertEqual(execute.call_count, 1)
                self.assertEqual(result.content, "Found note.txt.")

    def test_analysis_is_a_handoff_and_never_an_executable_tool(self):
        result = _result(finish="tool_calls", calls=[_call(native_auto.ANALYSIS_TOOL, '{"path":"sample.txt"}')])
        runtime = ChatRuntime(FakeBackend(result))
        with patch.object(runtime, "_run_tool_loop_for_request") as loop:
            runtime.ask_auto("Investigate this artifact.", workdir=".", temperature=0, max_tokens=2048)
            loop.assert_not_called()
        self.assertEqual(runtime.last_analysis_request, "sample.txt")

    def test_repl_discards_failed_turn_and_stays_available(self):
        backend = FakeBackend(_result(finish="length", calls=[_call()]))
        runtime = ChatRuntime(backend)
        repl = Repl(runtime=runtime, backend=backend, config=AppConfig(think=False))
        stderr = StringIO()
        with redirect_stdout(StringIO()), redirect_stderr(stderr):
            repl._ask("List a directory.")
        self.assertIn("single native AUTO tool call", stderr.getvalue())
        self.assertEqual(runtime.messages, [])
