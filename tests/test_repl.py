from __future__ import annotations

import contextlib
import io
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from orbit.backend.base import ChatResult, Message, StreamProgress
from orbit.runtime import ChatRuntime
from orbit.runtime.sessions import SessionStore
from orbit.terminal.config import AppConfig
from orbit.terminal.history import PromptHistory, _load_readline
from orbit.terminal.prompt_preview import compact_prompt_preview
from orbit.terminal.repl_input import (
    clear_input_echo,
    colorize_paste_preview,
    colorize_user_prompt,
    input_prompt,
    read_available_paste_tail,
    read_prompt_input,
    replace_input_echo,
    should_replace_input_echo,
    strip_bracketed_paste_markers,
    visual_row_count,
)
from orbit.terminal.repl import Repl
from orbit.terminal.repl import _phase_progress_label, _phase_starts_final_output, _prefill_profile_for_turn
from orbit.terminal.session_preview import format_recent_session_messages
from orbit.terminal.streaming import StreamRenderer
from orbit.terminal.tool_events import format_tool_activity_label, format_tool_call_event, format_tool_result_event
from orbit.terminal.prefill_estimator import CHAT_PREFILL_PROFILE, FINAL_FROM_TOOL_PREFILL_PROFILE, TOOL_PREFILL_PROFILE
from orbit.runtime.turn_trace import ModelPhaseStart, ModelStepMetrics


class InterruptingBackend:
    def __init__(self) -> None:
        self.calls = 0

    def chat(self, messages: list[Message], *, temperature: float, max_tokens: int, tools=None) -> ChatResult:
        self.calls += 1
        return ChatResult(
            content='{"command":"ls -F"}',
            model="fake",
            finish_reason="stop",
            tool_calls=[],
            prompt_tokens=1,
            completion_tokens=1,
            cached_tokens=0,
            prompt_tokens_per_second=None,
            generation_tokens_per_second=None,
        )

    def chat_stream(self, messages: list[Message], *, temperature: float, max_tokens: int, tools=None, on_delta=None, on_progress=None) -> ChatResult:
        assert on_delta is not None
        on_delta("partial")
        raise KeyboardInterrupt

    def server_tools(self):
        return []


class CountingRuntime(ChatRuntime):
    def __init__(self) -> None:
        super().__init__(backend=InterruptingBackend(), system_prompt=None)
        self.ask_calls = 0
        self.ask_auto_calls = 0
        self.ask_chat_calls = 0
        self.last_allowed_tool_names = None
        self.last_continue_on_progress = None

    def ask_auto(self, *args, **kwargs) -> ChatResult:
        self.ask_calls += 1
        self.ask_auto_calls += 1
        self.last_allowed_tool_names = kwargs.get("allowed_tool_names")
        return ChatResult(
            content="ok",
            model="fake",
            finish_reason="stop",
            tool_calls=[],
            prompt_tokens=1,
            completion_tokens=1,
            cached_tokens=0,
            prompt_tokens_per_second=None,
            generation_tokens_per_second=None,
        )

    def ask_chat(self, *args, **kwargs) -> ChatResult:
        self.ask_calls += 1
        self.ask_chat_calls += 1
        return ChatResult(
            content="ok",
            model="fake",
            finish_reason="stop",
            tool_calls=[],
            prompt_tokens=1,
            completion_tokens=1,
            cached_tokens=0,
            prompt_tokens_per_second=None,
            generation_tokens_per_second=None,
        )

    def continue_last_response(self, *args, **kwargs) -> ChatResult:
        self.ask_calls += 1
        on_final_delta = kwargs.get("on_final_delta")
        self.last_continue_on_progress = kwargs.get("on_progress")
        if on_final_delta:
            on_final_delta("continued")
        return ChatResult(
            content="continued",
            model="fake",
            finish_reason="stop",
            tool_calls=[],
            prompt_tokens=1,
            completion_tokens=1,
            cached_tokens=0,
            prompt_tokens_per_second=None,
            generation_tokens_per_second=None,
        )


class ObservedBackend(InterruptingBackend):
    def set_result_observer(self, observer) -> None:
        self.result_observer = observer

    def set_failure_observer(self, observer) -> None:
        self.failure_observer = observer


class ReplTests(unittest.TestCase):
    def test_backend_observer_prevents_model_step_double_counting(self) -> None:
        backend = ObservedBackend()
        runtime = ChatRuntime(backend=backend, system_prompt=None)
        repl = Repl(runtime=runtime, backend=backend, config=AppConfig(workdir=Path(".")))
        result = ChatResult("ok", "fake", "stop", [], 100, 5, 20, 10.0, 2.0)

        repl._record_model_step(ModelStepMetrics.from_result(loop=1, result=result, phase="route"))
        backend.result_observer(result)

        usage = repl.session_token_usage.snapshot()
        self.assertEqual(usage.model_calls, 1)
        self.assertEqual(usage.prompt_tokens, 100)
        self.assertEqual(usage.evaluated_tokens, 80)
        self.assertEqual(usage.cached_tokens, 20)
        self.assertEqual(usage.completion_tokens, 5)

    def test_status_reports_accumulated_session_token_usage(self) -> None:
        runtime = CountingRuntime()
        repl = Repl(runtime=runtime, backend=runtime.backend, config=AppConfig(workdir=Path(".")))
        repl._record_model_step(ModelStepMetrics(1, "route", "stop", 100, 5, 20, 10.0, 2.0, 0))
        stdout = io.StringIO()

        with contextlib.redirect_stdout(stdout):
            handled = repl._handle_command("/status")

        self.assertTrue(handled)
        self.assertIn(
            "session tks: 105 total (100 in + 5 out) | work: 85 (80 prefill + 5 decode) | cache: 20 (20%) | calls: 1",
            stdout.getvalue(),
        )

    def test_exit_reports_accumulated_session_token_usage(self) -> None:
        runtime = CountingRuntime()
        repl = Repl(runtime=runtime, backend=runtime.backend, config=AppConfig(workdir=Path(".")))
        repl._record_model_step(ModelStepMetrics(1, "route", "stop", 100, 5, 20, 10.0, 2.0, 0))
        stdout = io.StringIO()

        with (
            mock.patch("builtins.input", return_value="/exit"),
            contextlib.redirect_stdout(stdout),
        ):
            code = repl.run()

        self.assertEqual(code, 0)
        self.assertIn(
            "session tks: 105 total (100 in + 5 out) | work: 85 (80 prefill + 5 decode) | cache: 20 (20%) | calls: 1",
            stdout.getvalue(),
        )

    def test_keyboard_interrupt_exit_reports_session_token_usage(self) -> None:
        runtime = CountingRuntime()
        repl = Repl(runtime=runtime, backend=runtime.backend, config=AppConfig(workdir=Path(".")))
        stdout = io.StringIO()

        with (
            mock.patch("builtins.input", side_effect=KeyboardInterrupt),
            contextlib.redirect_stdout(stdout),
        ):
            code = repl.run()

        self.assertEqual(code, 130)
        self.assertIn("session tks: 0 total (0 in + 0 out) | work: 0 (0 prefill + 0 decode) | calls: 0", stdout.getvalue())

    def test_new_turn_discards_previous_turn_token_metrics(self) -> None:
        runtime = CountingRuntime()
        repl = Repl(runtime=runtime, backend=runtime.backend, config=AppConfig(workdir=Path(".")))
        repl._record_model_step(ModelStepMetrics(1, "route", "stop", 100, 5, 20, 10.0, 2.0, 0))

        with contextlib.redirect_stdout(io.StringIO()):
            repl._ask("hello")

        self.assertEqual(repl.turn_model_steps, [])

    def test_reset_clears_turn_and_session_token_usage(self) -> None:
        runtime = CountingRuntime()
        repl = Repl(runtime=runtime, backend=runtime.backend, config=AppConfig(workdir=Path(".")))
        repl._record_model_step(ModelStepMetrics(1, "route", "stop", 100, 5, 20, 10.0, 2.0, 0))
        result = ChatResult("ok", "fake", "stop", [], 100, 5, 20, 10.0, 2.0)
        repl.turn_backend_token_usage.add_result(result)
        repl.session_token_usage.add_result(result)

        with contextlib.redirect_stdout(io.StringIO()):
            handled = repl._handle_command("/reset")

        self.assertTrue(handled)
        self.assertEqual(repl.session_token_usage.snapshot().model_calls, 0)
        self.assertEqual(repl.turn_backend_token_usage.snapshot().model_calls, 0)
        self.assertEqual(repl.turn_model_steps, [])

    def test_readline_enables_bracketed_paste_when_available(self) -> None:
        fake_readline = mock.Mock()
        with mock.patch.dict(sys.modules, {"readline": fake_readline}):
            loaded = _load_readline()

        self.assertIs(loaded, fake_readline)
        fake_readline.parse_and_bind.assert_called_with("set enable-bracketed-paste on")

    def test_run_banner_is_compact_and_existing_session_preview_is_shown(self) -> None:
        runtime = CountingRuntime()
        runtime.messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": "first answer"},
        ]
        repl = Repl(runtime=runtime, backend=runtime.backend, config=AppConfig(workdir=Path(".")))
        stdout = io.StringIO()

        with (
            mock.patch("builtins.input", side_effect=EOFError),
            contextlib.redirect_stdout(stdout),
        ):
            code = repl.run()

        self.assertEqual(code, 0)
        output = stdout.getvalue()
        self.assertIn("Orbit v0.0.1", output)
        self.assertIn("· unknown · unknown", output)
        self.assertIn("workdir ", output)
        self.assertIn("tools on · think off · autonomous off · ctx 8192", output)
        self.assertIn("/help for commands · /status for details", output)
        self.assertNotIn("Machine", output)
        self.assertNotIn("warning: tools on", output)
        self.assertIn("recent session context:", output)
        self.assertIn("user: first question", output)
        self.assertIn("assistant: first answer", output)

    def test_recent_session_preview_uses_last_four_non_system_messages(self) -> None:
        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "one"},
            {"role": "assistant", "content": "two"},
            {"role": "user", "content": "three"},
            {"role": "assistant", "content": "four"},
            {"role": "user", "content": "five"},
        ]

        preview = format_recent_session_messages(messages)

        self.assertEqual(len(preview), 4)
        self.assertNotIn("one", "\n".join(preview))
        self.assertIn("assistant: two", preview[0])
        self.assertIn("user: five", preview[-1])

    def test_stream_interrupt_restores_messages_and_returns_to_prompt(self) -> None:
        backend = InterruptingBackend()
        runtime = ChatRuntime(backend=backend, system_prompt="system")
        repl = Repl(
            runtime=runtime,
            backend=backend,
            config=AppConfig(workdir=Path("."), tools="off"),
        )
        before = list(runtime.messages)
        stdout = io.StringIO()

        with contextlib.redirect_stdout(stdout):
            repl._ask("hello")

        self.assertEqual(runtime.messages, before)
        self.assertIn("partial", stdout.getvalue())
        self.assertIn("cancelled", stdout.getvalue())

    def test_timeout_uses_consistent_prefix_and_clears_renderer(self) -> None:
        runtime = CountingRuntime()
        runtime.ask_chat = mock.Mock(side_effect=TimeoutError("request timed out"))
        repl = Repl(runtime=runtime, backend=runtime.backend, config=AppConfig(workdir=Path("."), tools="off"))
        stderr = io.StringIO()

        with (
            mock.patch("orbit.terminal.repl.StreamRenderer") as renderer_class,
            contextlib.redirect_stderr(stderr),
        ):
            repl._ask("hello")

        renderer_class.return_value.finish.assert_called_once_with()
        self.assertEqual(stderr.getvalue(), "timeout: request timed out\n")

    def test_unexpected_exception_clears_renderer_before_propagating(self) -> None:
        runtime = CountingRuntime()
        runtime.ask_chat = mock.Mock(side_effect=RuntimeError("boom"))
        repl = Repl(runtime=runtime, backend=runtime.backend, config=AppConfig(workdir=Path("."), tools="off"))

        with mock.patch("orbit.terminal.repl.StreamRenderer") as renderer_class:
            with self.assertRaisesRegex(RuntimeError, "boom"):
                repl._ask("hello")

        renderer_class.return_value.finish.assert_called_once_with()

    def test_tool_result_event_marks_large_context(self) -> None:
        self.assertEqual(format_tool_result_event("read_file", 9999), "└ 9999 chars")
        self.assertEqual(format_tool_result_event("read_file", 10000), "└ 10000 chars · large context")
        self.assertEqual(format_tool_result_event("read_file", 5, "orbit"), "└ 5 chars")
        self.assertEqual(format_tool_call_event("exec_shell_full_command", '{"command":"ls"}'), "› Read  ls")
        self.assertEqual(format_tool_activity_label("exec_shell_full_command", '{"command":"pytest -q"}'), "pytest -q")
        self.assertEqual(format_tool_result_event("exec_shell_full_command", 45), "└ 45 chars")
        chunk_content = "\n".join(
            [
                "shell_output_read_file: true",
                "path: build_native.py",
                "chunk_index: 0",
                "total_chunks: 3",
                "content:",
                "#!/usr/bin/env python3",
            ]
        )
        self.assertEqual(
            format_tool_result_event("exec_shell_full_command", 200, content=chunk_content),
            "└ chunk 1/3 build_native.py: #!/usr/bin/env python3",
        )

    def test_routine_tool_result_shows_preview_without_internal_transport_suffix(self) -> None:
        rendered = format_tool_result_event(
            "exec_shell_full_command",
            8,
            content="10:15:01",
        )

        self.assertEqual(rendered, "└ 10:15:01")

    def test_tool_result_event_marks_contract_rejection(self) -> None:
        content = (
            "error: shell-full analysis requests require content/source/string evidence, "
            "not only metadata/listing. Use a bounded command such as sed/head/grep/strings on the target file."
        )

        self.assertEqual(
            format_tool_result_event("exec_shell_full_command", len(content), content=content),
            "└ rejected metadata-only output · rejected",
        )

    def test_tool_call_event_classifies_shell_commands(self) -> None:
        self.assertEqual(
            format_tool_call_event("exec_shell_full_command", json.dumps({"command": 'rg -n "build_native" src tests'})),
            '› Read  rg -n "build_native" src tests',
        )
        self.assertEqual(
            format_tool_call_event("exec_shell_full_command", json.dumps({"command": "cat README.md"})),
            "› Read  cat README.md",
        )
        self.assertEqual(
            format_tool_call_event("exec_shell_full_command", json.dumps({"command": "sed -i 's/12120/12121/' README.md"})),
            "› Exec  sed -i 's/12120/12121/' README.md",
        )
        self.assertEqual(
            format_tool_call_event("exec_shell_full_command", json.dumps({"command": "tee notes.txt >/dev/null"})),
            "› Exec  tee notes.txt >/dev/null",
        )
        self.assertEqual(
            format_tool_call_event("exec_shell_full_command", json.dumps({"command": "curl -L https://example.com"})),
            "› Web  curl -L https://example.com",
        )
        self.assertEqual(
            format_tool_call_event("fetch_url", json.dumps({"url": "https://example.com"})),
            "› Web  https://example.com",
        )
        self.assertEqual(
            format_tool_call_event("verify_artifact", json.dumps({"check": "text_integrity"})),
            "› Artifact  verify published artifact · text_integrity",
        )
        self.assertEqual(
            format_tool_call_event("write_artifact", json.dumps({"path": "output/result.json"})),
            "› Artifact  output/result.json",
        )

    def test_tool_call_does_not_truncate_essential_arguments(self) -> None:
        command = "printf '%s' " + ("x" * 140) + " END-MARKER"

        rendered = format_tool_call_event("exec_shell_full_command", json.dumps({"command": command}))

        self.assertTrue(rendered.startswith("› Exec  printf"))
        self.assertTrue(rendered.endswith("END-MARKER"))

    def test_tool_failure_keeps_error_prefix_and_bounded_preview(self) -> None:
        content = "error: exit 1\nFAILED test_example.py::test_value\nmore details"

        rendered = format_tool_result_event("exec_shell_full_command", len(content), content=content)

        self.assertTrue(rendered.startswith("└ error: exit 1"))
        self.assertNotIn("chars -> model", rendered)

    def test_tool_result_keeps_truncation_visible_without_internal_transport_suffix(self) -> None:
        cases = (
            ("first line\n[truncated]", "└ first line · truncated"),
            ("[truncated]", "└ 11 chars · truncated"),
            (
                "directory_listing: path=. total_seen=500 truncated=true\na\nb",
                "└ a | b · truncated",
            ),
        )
        for content, expected in cases:
            with self.subTest(content=content):
                rendered = format_tool_result_event(
                    "exec_shell_full_command",
                    len(content),
                    content=content,
                )
                self.assertEqual(rendered, expected)

    def test_tool_result_event_previews_pdf_and_list_output(self) -> None:
        pdf_content = "\n".join(
            [
                "shell_output_pdf_text: true",
                "path: pdf/grande.pdf",
                "extractor: pdftotext",
                "content:",
                "This document discusses eIDAS 2.0 and the EUDI Wallet.",
            ]
        )
        self.assertEqual(
            format_tool_result_event("exec_shell_full_command", len(pdf_content), content=pdf_content),
            "└ pdf/grande.pdf: This document discusses eIDAS 2.0 and the EUDI…",
        )

        list_content = ".\n./pdf\n./text\n./samples\n"
        self.assertEqual(
            format_tool_result_event("exec_shell_full_command", len(list_content), content=list_content),
            "└ . | ./pdf | ./text",
        )

    def test_phase_progress_label_maps_buffered_and_streamed_phases(self) -> None:
        self.assertEqual(_phase_progress_label(ModelPhaseStart("chat_final", streamed=True, attempt=1)), "final answer")
        self.assertEqual(_phase_progress_label(ModelPhaseStart("chat_final", streamed=True, attempt=2)), "final answer #2")
        self.assertEqual(
            _phase_progress_label(ModelPhaseStart("chat_final_completion_repair", streamed=True, attempt=2, reason="reasoning_like")),
            "forced final",
        )
        self.assertEqual(
            _phase_progress_label(ModelPhaseStart("final_from_tool", streamed=False, attempt=1)),
            "tool final",
        )
        self.assertEqual(
            _phase_progress_label(ModelPhaseStart("final_from_tool_compact_retry", streamed=False, attempt=4, reason="length")),
            "compact retry",
        )

    def test_phase_starts_final_output_for_final_phases_only(self) -> None:
        self.assertTrue(_phase_starts_final_output(ModelPhaseStart("chat_final", streamed=True, attempt=1)))
        self.assertTrue(_phase_starts_final_output(ModelPhaseStart("final_from_tool_retry", streamed=False, attempt=2)))
        self.assertFalse(_phase_starts_final_output(ModelPhaseStart("tool_plan", streamed=True, attempt=1)))
        self.assertFalse(_phase_starts_final_output(ModelPhaseStart("tool_call", streamed=False, attempt=1)))

    def test_record_phase_start_updates_phase_label_without_printing_phase_event(self) -> None:
        runtime = CountingRuntime()
        repl = Repl(runtime=runtime, backend=runtime.backend, config=AppConfig(workdir=Path(".")))

        class Renderer:
            def __init__(self) -> None:
                self.events: list[str] = []
                self.phase_label: str | None = None
                self.final_output_mode: list[bool] = []

            def event(self, text: str, restart_timer: bool = True) -> None:
                self.events.append(text)

            def set_phase_label(self, label: str | None) -> None:
                self.phase_label = label

            def set_final_output_mode(self, enabled: bool) -> None:
                self.final_output_mode.append(enabled)

        renderer = Renderer()

        repl._record_phase_start(renderer, ModelPhaseStart("chat_final", streamed=True, attempt=1))
        repl._record_phase_start(renderer, ModelPhaseStart("chat_final", streamed=True, attempt=1))
        repl._record_phase_start(renderer, ModelPhaseStart("chat_final_completion_repair", streamed=True, attempt=2, reason="reasoning_like"))

        self.assertEqual(renderer.events, [])
        self.assertEqual(renderer.phase_label, "forced final")
        self.assertEqual(renderer.final_output_mode, [True, True, True])

    def test_working_phase_detail_combines_phase_label_and_progress(self) -> None:
        renderer = StreamRenderer()

        renderer.set_phase_label("tool decision")
        renderer.progress(StreamProgress(phase="generation", current=3, total=128, percent=2))

        self.assertEqual(renderer._working_phase_detail(), "tool decision generation")

    def test_prefill_profile_for_turn_uses_chat_when_tools_off(self) -> None:
        self.assertEqual(_prefill_profile_for_turn([], tools_enabled=False), CHAT_PREFILL_PROFILE)

    def test_prefill_profile_for_turn_uses_tool_when_tools_on(self) -> None:
        self.assertEqual(_prefill_profile_for_turn([], tools_enabled=True), TOOL_PREFILL_PROFILE)

    def test_prefill_profile_for_turn_uses_final_from_tool_after_tool_result(self) -> None:
        messages = [{"role": "tool", "content": "result"}]

        self.assertEqual(_prefill_profile_for_turn(messages, tools_enabled=True), FINAL_FROM_TOOL_PREFILL_PROFILE)

    def test_unresolved_history_preview_is_not_sent_to_model(self) -> None:
        long_prompt = "Copied history " + ("x" * 900)
        preview = compact_prompt_preview(long_prompt)
        with tempfile.TemporaryDirectory() as tmp:
            readline_path = Path(tmp) / "history"
            readline_path.write_text(preview + "\n", encoding="utf-8")
            history = PromptHistory(path=readline_path, readline_module=None)
            runtime = CountingRuntime()
            repl = Repl(
                runtime=runtime,
                backend=runtime.backend,
                config=AppConfig(workdir=Path(".")),
                history=history,
            )

            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                resolution = history.resolve_prompt(preview)
                if resolution.missing_full_text:
                    print("error: full pasted text is unavailable for this history entry", file=sys.stderr)

        self.assertTrue(resolution.missing_full_text)
        self.assertEqual(runtime.ask_calls, 0)
        self.assertIn("full pasted text is unavailable", stderr.getvalue())

    def test_multiline_paste_tail_is_aggregated_into_one_prompt(self) -> None:
        read_fd, write_fd = os.pipe()
        original_stdin = sys.stdin
        try:
            os.write(write_fd, b"second line\nthird line\n")
            os.close(write_fd)
            with os.fdopen(read_fd, "r", encoding="utf-8") as fake_stdin:
                sys.stdin = fake_stdin
                prompt = read_available_paste_tail("first line", timeout=0.0, require_tty=False)
        finally:
            sys.stdin = original_stdin

        self.assertEqual(prompt, "first line\nsecond line\nthird line")

    def test_multiline_paste_preserves_blank_and_middle_lines(self) -> None:
        read_fd, write_fd = os.pipe()
        original_stdin = sys.stdin
        tail = (
            "\n"
            "\u201cSolo 3 parole: non sei solo\u201d\n"
            "\n"
            "is not:\n"
            "\n"
            "\u201cJust 3 words: you are not alone\u201d\n"
            "\n"
            "but:\n"
            "\n"
            "\u201cJust 4 words: you are not alone.\u201d\n"
        )
        try:
            os.write(write_fd, tail.encode("utf-8"))
            os.close(write_fd)
            with os.fdopen(read_fd, "r", encoding="utf-8") as fake_stdin:
                sys.stdin = fake_stdin
                prompt = read_available_paste_tail(
                    "the correct translation of:",
                    timeout=0.0,
                    idle_polls=1,
                    require_tty=False,
                )
        finally:
            sys.stdin = original_stdin

        self.assertIn("\u201cSolo 3 parole: non sei solo\u201d", prompt)
        self.assertIn("\u201cJust 3 words: you are not alone\u201d", prompt)
        self.assertTrue(prompt.endswith("\u201cJust 4 words: you are not alone.\u201d"))

    def test_prompt_without_available_tail_stays_unchanged(self) -> None:
        read_fd, write_fd = os.pipe()
        original_stdin = sys.stdin
        try:
            os.close(write_fd)
            with os.fdopen(read_fd, "r", encoding="utf-8") as fake_stdin:
                sys.stdin = fake_stdin
                prompt = read_available_paste_tail("single line", timeout=0.0, require_tty=False)
        finally:
            sys.stdin = original_stdin

        self.assertEqual(prompt, "single line")

    def test_bracketed_paste_markers_are_stripped(self) -> None:
        prompt = strip_bracketed_paste_markers("\x1b[200~first\nsecond\x1b[201~")

        self.assertEqual(prompt, "first\nsecond")

    def test_visual_row_count_handles_multiline_input(self) -> None:
        self.assertEqual(visual_row_count("> one\ntwo", columns=80), 2)
        self.assertEqual(visual_row_count("> " + ("x" * 81), columns=80), 2)

    def test_input_echo_redraw_triggers_for_multiline_or_long_text(self) -> None:
        self.assertFalse(should_replace_input_echo("single short line"))
        self.assertTrue(should_replace_input_echo("first line\nsecond line"))
        self.assertTrue(should_replace_input_echo("x" * 801))

    def test_short_prompt_echo_is_not_redrawn(self) -> None:
        stdout = io.StringIO()

        with contextlib.redirect_stdout(stdout):
            replace_input_echo("single short line")

        self.assertEqual(stdout.getvalue(), "")

    def test_slash_command_echo_can_be_cleared(self) -> None:
        stdout = io.StringIO()

        with contextlib.redirect_stdout(stdout):
            with mock.patch.object(stdout, "isatty", return_value=True):
                clear_input_echo("/tools shell-full")

        self.assertIn("\x1b[", stdout.getvalue())
        self.assertTrue(stdout.getvalue().endswith("\x1b[J"))

    def test_colorize_paste_preview_highlights_only_badge(self) -> None:
        preview = "Lorem ipsum...\n[text 5108 chars #a1b2c3d4]"

        with mock.patch("orbit.terminal.theme.supports_ansi", return_value=True):
            colored = colorize_paste_preview(preview)

        self.assertIn("Lorem ipsum...\n", colored)
        self.assertIn("\033[2m\033[33m[text 5108 chars #a1b2c3d4]\033[0m", colored)
        self.assertNotIn("\033[2m\033[33mLorem", colored)

    def test_colorize_user_prompt_accents_prompt_text(self) -> None:
        with mock.patch("orbit.terminal.theme.supports_ansi", return_value=True):
            colored = colorize_user_prompt("> hello")

        self.assertEqual(colored, "\033[36m> hello\033[0m")

    def test_colorize_user_prompt_keeps_paste_badge_yellow(self) -> None:
        with mock.patch("orbit.terminal.theme.supports_ansi", return_value=True):
            colored = colorize_user_prompt("> Lorem...\n[text 5108 chars #a1b2c3d4]")

        self.assertIn("\033[36m> Lorem...\n\033[0m", colored)
        self.assertIn("\033[2m\033[33m[text 5108 chars #a1b2c3d4]\033[0m", colored)

    def test_input_prompt_is_plain_without_tty(self) -> None:
        with mock.patch("sys.stdout.isatty", return_value=False):
            self.assertEqual(input_prompt(), " [auto:off]> ")

    def test_input_prompt_uses_readline_safe_color_on_tty(self) -> None:
        with mock.patch("sys.stdout.isatty", return_value=True):
            prompt = input_prompt()

        self.assertIn("\001", prompt)
        self.assertIn("\002", prompt)
        self.assertIn("\033[36m", prompt)
        self.assertIn("> ", prompt)

    def test_prompt_redisplay_hook_is_tty_only_and_one_shot(self) -> None:
        readline = mock.Mock()
        active_hook = None

        def set_hook(hook) -> None:
            nonlocal active_hook
            active_hook = hook

        def fake_input(prompt: str) -> str:
            self.assertIn("> ", prompt)
            self.assertIsNotNone(active_hook)
            active_hook()
            return "hello"

        readline.set_pre_input_hook.side_effect = set_hook
        with (
            mock.patch.dict(sys.modules, {"readline": readline}),
            mock.patch("sys.stdin.isatty", return_value=True),
            mock.patch("sys.stdout.isatty", return_value=True),
            mock.patch("builtins.input", side_effect=fake_input),
            mock.patch("orbit.terminal.repl_input.read_available_paste_tail", side_effect=lambda value: value),
        ):
            self.assertEqual(read_prompt_input(redisplay=True), "hello")

        readline.redisplay.assert_called_once_with()
        self.assertIsNone(active_hook)

    def test_prompt_redisplay_is_disabled_outside_tty(self) -> None:
        readline = mock.Mock()
        with (
            mock.patch.dict(sys.modules, {"readline": readline}),
            mock.patch("sys.stdin.isatty", return_value=False),
            mock.patch("sys.stdout.isatty", return_value=False),
            mock.patch("builtins.input", return_value="hello") as input_mock,
            mock.patch("orbit.terminal.repl_input.read_available_paste_tail", side_effect=lambda value: value),
        ):
            self.assertEqual(read_prompt_input(redisplay=True), "hello")

        input_mock.assert_called_once_with(" [auto:off]> ")
        readline.set_pre_input_hook.assert_not_called()
        readline.redisplay.assert_not_called()

    def test_prompt_redisplay_hook_is_cleared_on_input_exit(self) -> None:
        for error in (EOFError, KeyboardInterrupt):
            with self.subTest(error=error):
                readline = mock.Mock()
                with (
                    mock.patch.dict(sys.modules, {"readline": readline}),
                    mock.patch("sys.stdin.isatty", return_value=True),
                    mock.patch("sys.stdout.isatty", return_value=True),
                    mock.patch("builtins.input", side_effect=error),
                ):
                    with self.assertRaises(error):
                        read_prompt_input(redisplay=True)

                self.assertIsNone(readline.set_pre_input_hook.call_args_list[-1].args[0])

    def test_length_footer_suggests_continue_and_max_tokens(self) -> None:
        runtime = CountingRuntime()
        repl = Repl(runtime=runtime, backend=runtime.backend, config=AppConfig(workdir=Path(".")))
        result = ChatResult(
            content="partial",
            model="fake",
            finish_reason="length",
            tool_calls=[],
            prompt_tokens=10,
            completion_tokens=32,
            cached_tokens=0,
            prompt_tokens_per_second=None,
            generation_tokens_per_second=None,
        )
        stdout = io.StringIO()

        with contextlib.redirect_stdout(stdout):
            repl._print_turn_footer(result, elapsed_seconds=1)

        self.assertTrue(repl.can_continue)
        self.assertIn("output stopped because max_tokens was reached", stdout.getvalue())
        self.assertIn("/continue", stdout.getvalue())
        self.assertIn("/max-tokens N", stdout.getvalue())

    def test_length_footer_mentions_thinking_when_enabled(self) -> None:
        runtime = CountingRuntime()
        repl = Repl(runtime=runtime, backend=runtime.backend, config=AppConfig(workdir=Path("."), think=True))
        result = ChatResult(
            content="partial",
            model="fake",
            finish_reason="length",
            tool_calls=[],
            prompt_tokens=10,
            completion_tokens=32,
            cached_tokens=0,
            prompt_tokens_per_second=None,
            generation_tokens_per_second=None,
        )
        stdout = io.StringIO()

        with contextlib.redirect_stdout(stdout):
            repl._print_turn_footer(result, elapsed_seconds=1)

        self.assertIn("thinking or final output stopped because max_tokens was reached", stdout.getvalue())

    def test_continue_command_requires_truncated_answer(self) -> None:
        runtime = CountingRuntime()
        repl = Repl(runtime=runtime, backend=runtime.backend, config=AppConfig(workdir=Path(".")))
        stderr = io.StringIO()

        with contextlib.redirect_stderr(stderr):
            handled = repl._handle_command("/continue")

        self.assertTrue(handled)
        self.assertEqual(runtime.ask_calls, 0)
        self.assertIn("no truncated answer", stderr.getvalue())

    def test_continue_command_calls_local_continuation_when_available(self) -> None:
        runtime = CountingRuntime()
        repl = Repl(runtime=runtime, backend=runtime.backend, config=AppConfig(workdir=Path(".")))
        repl.can_continue = True
        stdout = io.StringIO()

        with contextlib.redirect_stdout(stdout):
            handled = repl._handle_command("/continue")

        self.assertTrue(handled)
        self.assertEqual(runtime.ask_calls, 1)
        self.assertIn("continued", stdout.getvalue())
        self.assertFalse(repl.can_continue)
        self.assertIsNotNone(runtime.last_continue_on_progress)

    def test_footer_offers_continue_for_reasoning_only_stop(self) -> None:
        runtime = CountingRuntime()
        repl = Repl(runtime=runtime, backend=runtime.backend, config=AppConfig(workdir=Path("."), think=True))
        result = ChatResult(
            content="### Reasoning\nstill thinking",
            model="fake",
            finish_reason="stop",
            tool_calls=[],
            prompt_tokens=10,
            completion_tokens=16,
            cached_tokens=0,
            prompt_tokens_per_second=None,
            generation_tokens_per_second=None,
        )
        stdout = io.StringIO()

        with contextlib.redirect_stdout(stdout):
            repl._print_turn_footer(result, elapsed_seconds=1)

        self.assertTrue(repl.can_continue)
        self.assertIn("/continue", stdout.getvalue())

    def test_tools_are_on_by_default_and_auto_path_is_used(self) -> None:
        runtime = CountingRuntime()
        repl = Repl(runtime=runtime, backend=runtime.backend, config=AppConfig(workdir=Path(".")))

        with contextlib.redirect_stdout(io.StringIO()):
            repl._ask("hello")

        self.assertEqual(repl.tools_mode, "on")
        self.assertEqual(runtime.ask_auto_calls, 1)
        self.assertEqual(runtime.ask_chat_calls, 0)

    def test_explicit_tools_off_uses_chat_path(self) -> None:
        runtime = CountingRuntime()
        repl = Repl(runtime=runtime, backend=runtime.backend, config=AppConfig(workdir=Path("."), tools="off"))

        with contextlib.redirect_stdout(io.StringIO()):
            repl._ask("hello")

        self.assertEqual(repl.tools_mode, "off")
        self.assertEqual(runtime.ask_chat_calls, 1)
        self.assertEqual(runtime.ask_auto_calls, 0)

    def test_tools_on_uses_auto_tool_path(self) -> None:
        runtime = CountingRuntime()
        repl = Repl(runtime=runtime, backend=runtime.backend, config=AppConfig(workdir=Path(".")))
        repl.tools_mode = "on"

        with contextlib.redirect_stdout(io.StringIO()):
            repl._ask("list files")

        self.assertEqual(runtime.ask_auto_calls, 1)
        self.assertEqual(runtime.ask_chat_calls, 0)
        self.assertIsNotNone(runtime.last_allowed_tool_names)
        self.assertEqual(
            runtime.last_allowed_tool_names,
            (
                "exec_shell_full_command",
                "fetch_url",
                "list_directory",
                "system_info",
                "write_artifact",
            ),
        )

    def test_prompt_gap_is_exactly_one_blank_line_and_does_not_accumulate(self) -> None:
        for interactive in (False, True):
            with self.subTest(interactive=interactive):
                runtime = CountingRuntime()
                repl = Repl(runtime=runtime, backend=runtime.backend, config=AppConfig(workdir=Path(".")))
                responses = iter(("", "next"))
                stdout = io.StringIO()

                def fake_read(*, label: str = "", autonomous: bool = False) -> str:
                    print("> ")
                    return next(responses)

                with (
                    mock.patch.object(stdout, "isatty", return_value=interactive),
                    mock.patch("orbit.terminal.repl.read_prompt_input", side_effect=fake_read),
                    contextlib.redirect_stdout(stdout),
                ):
                    print("context: 970/189440 (<1%)")
                    repl.prompt_gap_pending = True
                    self.assertEqual(repl._read_next_prompt(), "")
                    self.assertEqual(repl._read_next_prompt(), "next")

                self.assertEqual(
                    stdout.getvalue(),
                    "context: 970/189440 (<1%)\n\n> \n> \n",
                )

    def test_direct_slash_flushes_output_boundary_before_next_prompt(self) -> None:
        class TrackingStream(io.StringIO):
            def __init__(self) -> None:
                super().__init__()
                self.flushes = 0

            def flush(self) -> None:
                self.flushes += 1
                super().flush()

        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            (workdir / "note.txt").write_text("alpha\n", encoding="utf-8")
            runtime = CountingRuntime()
            repl = Repl(runtime=runtime, backend=runtime.backend, config=AppConfig(workdir=workdir))
            stream = TrackingStream()
            reads = 0

            redisplays: list[bool] = []

            def fake_read(*, redisplay: bool = False, label: str = "", autonomous: bool = False) -> str:
                nonlocal reads
                reads += 1
                redisplays.append(redisplay)
                if reads == 1:
                    stream.flushes = 0
                    return "/read note.txt"
                self.assertGreater(stream.flushes, 0)
                raise EOFError

            with (
                mock.patch("orbit.terminal.repl.read_prompt_input", side_effect=fake_read),
                contextlib.redirect_stdout(stream),
            ):
                code = repl.run()

        self.assertEqual(code, 0)
        self.assertIn("content:\nalpha", stream.getvalue())
        self.assertEqual(runtime.ask_calls, 0)
        self.assertEqual(redisplays, [False, True])

    def test_optional_slash_answers_redisplay_prompt_without_changing_chat(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            (workdir / "note.txt").write_text("alpha\n", encoding="utf-8")
            runtime = CountingRuntime()
            repl = Repl(runtime=runtime, backend=runtime.backend, config=AppConfig(workdir=workdir))
            prompts = iter(
                (
                    "/read note.txt summarize",
                    '/search "alpha" note.txt summarize',
                    "hello",
                )
            )
            redisplays: list[bool] = []

            def fake_read(*, redisplay: bool = False, label: str = "", autonomous: bool = False) -> str:
                redisplays.append(redisplay)
                try:
                    return next(prompts)
                except StopIteration:
                    raise EOFError from None

            def answer(prompt: str, **kwargs) -> ChatResult:
                runtime.ask_calls += 1
                on_final_delta = kwargs.get("on_final_delta")
                if on_final_delta:
                    on_final_delta(f"answer for `{prompt}`")
                return ChatResult("answer", "fake", "stop", [], 10, 2, 4, 5.0, 2.0)

            with (
                mock.patch.object(runtime, "answer_full_document_command", side_effect=answer),
                mock.patch.object(runtime, "answer_from_acquired_evidence", side_effect=answer),
                mock.patch("orbit.terminal.repl.read_prompt_input", side_effect=fake_read),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                code = repl.run()

        self.assertEqual(code, 0)
        self.assertEqual(runtime.ask_calls, 3)
        self.assertEqual(redisplays, [False, True, True, False])

    def test_optional_slash_error_still_redisplays_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            (workdir / "note.txt").write_text("alpha\n", encoding="utf-8")
            runtime = CountingRuntime()
            repl = Repl(runtime=runtime, backend=runtime.backend, config=AppConfig(workdir=workdir))
            prompts = iter(("/read note.txt summarize",))
            redisplays: list[bool] = []

            def fake_read(*, redisplay: bool = False, label: str = "", autonomous: bool = False) -> str:
                redisplays.append(redisplay)
                try:
                    return next(prompts)
                except StopIteration:
                    raise EOFError from None

            with (
                mock.patch.object(runtime, "answer_full_document_command", side_effect=TimeoutError("timed out")),
                mock.patch("orbit.terminal.repl.read_prompt_input", side_effect=fake_read),
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                code = repl.run()

        self.assertEqual(code, 0)
        self.assertEqual(redisplays, [False, True])

    def test_tools_command_toggles_interactive_mode(self) -> None:
        runtime = CountingRuntime()
        repl = Repl(runtime=runtime, backend=runtime.backend, config=AppConfig(workdir=Path(".")))

        self.assertIn("tools: on", repl._handle_tools_command("/tools"))
        tools_on = repl._handle_tools_command("/tools on")
        self.assertEqual(tools_on, "tools: on")
        self.assertEqual(repl.tools_mode, "on")
        self.assertIn("tools: on", repl._handle_tools_command("/tools"))
        self.assertEqual(repl._handle_tools_command("/tools off"), "tools: off")
        self.assertEqual(repl.tools_mode, "off")
        self.assertEqual(
            repl._handle_tools_command("/tools bad"),
            "error: usage: /tools [off|on|tool[,tool...]|status|refresh]",
        )
        self.assertEqual(repl._handle_tools_command("/tools read_file"), "tools: read_file")
        self.assertEqual(repl.tools_mode, "read_file")
        self.assertEqual(
            repl._handle_tools_command("/tools time"),
            "error: usage: /tools [off|on|tool[,tool...]|status|refresh]",
        )

    def test_tools_status_and_refresh_show_local_capabilities(self) -> None:
        runtime = CountingRuntime()
        repl = Repl(runtime=runtime, backend=runtime.backend, config=AppConfig(workdir=Path(".")))

        status = repl._handle_tools_command("/tools status")

        self.assertIn("Local capabilities", status)
        self.assertIn("pdftotext", status)
        self.assertEqual(runtime.ask_calls, 0)

        refreshed = repl._handle_tools_command("/tools refresh")

        self.assertIn("tools capabilities refreshed", refreshed)
        self.assertIn("Local capabilities", refreshed)
        self.assertEqual(runtime.ask_calls, 0)

    def test_tools_slash_command_is_handled_locally_in_repl_loop(self) -> None:
        runtime = CountingRuntime()
        repl = Repl(runtime=runtime, backend=runtime.backend, config=AppConfig(workdir=Path(".")))
        stdout = io.StringIO()

        with (
            mock.patch("builtins.input", side_effect=["/tools on", EOFError]),
            contextlib.redirect_stdout(stdout),
        ):
            code = repl.run()

        self.assertEqual(code, 0)
        self.assertEqual(runtime.ask_calls, 0)
        self.assertEqual(repl.tools_mode, "on")
        self.assertIn("tools: on", stdout.getvalue())

    def test_reset_does_not_turn_tools_off(self) -> None:
        runtime = CountingRuntime()
        repl = Repl(runtime=runtime, backend=runtime.backend, config=AppConfig(workdir=Path(".")))

        repl._handle_tools_command("/tools on")
        handled = repl._handle_command("/reset")

        self.assertTrue(handled)
        self.assertEqual(repl.tools_mode, "on")

    def test_sessions_clear_can_be_cancelled(self) -> None:
        runtime = CountingRuntime()
        repl = Repl(runtime=runtime, backend=runtime.backend, config=AppConfig(workdir=Path(".")))
        fake_stdin = mock.Mock()
        fake_stdin.isatty.return_value = True

        with mock.patch("sys.stdin", fake_stdin), mock.patch("builtins.input", return_value="n"):
            message = repl._clear_workdir_sessions()

        self.assertEqual(message, "sessions clear cancelled")

    def test_sessions_clear_resets_runtime_and_uses_new_session(self) -> None:
        runtime = CountingRuntime()
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp) / "work"
            workdir.mkdir()
            session = SessionStore.for_workdir(workdir, root=Path(tmp) / "sessions")
            session.save(messages=[{"role": "user", "content": "hello"}], workdir=workdir, model="m", base_url="u")
            repl = Repl(runtime=runtime, backend=runtime.backend, config=AppConfig(workdir=workdir), session=session)
            fake_stdin = mock.Mock()
            fake_stdin.isatty.return_value = False

            with mock.patch("sys.stdin", fake_stdin), mock.patch.object(SessionStore, "clear_for_workdir", return_value=1):
                message = repl._clear_workdir_sessions()

        self.assertEqual(message, "sessions cleared: 1")
        self.assertEqual(runtime.messages, [])
        self.assertIsNotNone(repl.session)
        self.assertNotEqual(repl.session.path, session.path)


# The cursor-up + erase-to-end block `replace_input_echo` emits to rewrite the
# terminal's own echo of a typed line. Matched as a pair: moving the cursor up
# without erasing is destructive too, since later output overwrites those rows.
ECHO_REPLACEMENT = re.compile(r"\x1b\[\d+F\x1b\[J")


class _EchoTty(io.StringIO):
    def isatty(self) -> bool:
        return True


class TypedPromptInputTest(unittest.TestCase):
    """What survives after the unused prompt queue was removed.

    Every prompt now comes from the terminal, so these pin the real typed-input
    behaviour rather than the deleted feature.
    """

    LONG = "L" * 900          # over the 800-char long-text threshold
    MULTILINE = "first\nsecond"

    def drive(self, typed, *, history=None, workflow_mode=None):
        """Run the real REPL loop over a scripted terminal."""
        out = _EchoTty()
        runtime = CountingRuntime()
        asked: list[str] = []
        for name in ("ask_auto", "ask_chat"):
            original = getattr(runtime, name)

            def record(prompt, *args, _original=original, **kwargs):
                asked.append(prompt)
                return _original(prompt, *args, **kwargs)

            setattr(runtime, name, record)
        kwargs = {}
        if workflow_mode is not None:
            kwargs["workflow_mode"] = workflow_mode
        repl = Repl(
            runtime=runtime,
            backend=runtime.backend,
            config=AppConfig(workdir=Path(".")),
            history=history,
            **kwargs,
        )
        pending = list(typed)

        def fake_input(*args, **kwargs):
            if pending:
                return pending.pop(0)
            raise EOFError

        with contextlib.redirect_stdout(out), \
             mock.patch("orbit.terminal.repl.read_prompt_input", side_effect=fake_input), \
             mock.patch("sys.stdin", _EchoTty()):
            repl.run()
        return out.getvalue(), asked, repl, runtime

    def history_for(self, root: Path) -> PromptHistory:
        """A history on an isolated root, the way cli.py always supplies one."""
        return PromptHistory.for_workdir(root, root=root)

    # Under the long-text threshold, so the echo is left exactly as typed.
    def test_short_typed_prompt_is_not_rewritten(self) -> None:
        output, asked, _, _ = self.drive(["short one"])

        self.assertNotRegex(output, ECHO_REPLACEMENT)
        self.assertEqual(asked, ["short one"])

    # Over the threshold: the terminal's own echo is replaced with a preview.
    def test_long_typed_prompt_echo_is_replaced(self) -> None:
        output, asked, _, _ = self.drive([self.LONG])

        self.assertRegex(output, ECHO_REPLACEMENT)
        self.assertEqual(asked, [self.LONG])

    # Multiline is the other trigger for replacement.
    def test_multiline_typed_prompt_echo_is_replaced(self) -> None:
        output, asked, _, _ = self.drive([self.MULTILINE])

        self.assertRegex(output, ECHO_REPLACEMENT)
        self.assertEqual(asked, [self.MULTILINE])

    # The configuration cli.py actually ships: a history is always present, and
    # the loop takes a different echo branch when it is.
    def test_long_typed_prompt_with_history_echo_is_replaced(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output, asked, _, _ = self.drive(
                [self.LONG], history=self.history_for(Path(tmp))
            )

        self.assertRegex(output, ECHO_REPLACEMENT)
        self.assertEqual(asked, [self.LONG])

    # A slash command clears the echo of its own line and runs no model turn.
    def test_slash_command_clears_its_echo_and_asks_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output, asked, _, runtime = self.drive(
                ["/help"], history=self.history_for(Path(tmp))
            )

        self.assertEqual(asked, [])
        self.assertEqual(runtime.ask_calls, 0)
        self.assertIn("/report", output, "the command still produced its output")
        self.assertIn(
            "\x1b[J",
            output,
            "a typed command clears the echo of the line that invoked it",
        )

    # One typed line is exactly one turn.
    def test_chat_prompt_is_processed_exactly_once(self) -> None:
        _, asked, _, runtime = self.drive(["what is a packer?"])

        self.assertEqual(asked, ["what is a packer?"])
        self.assertEqual(runtime.ask_calls, 1)

    # Identical prompts are two turns, never deduplicated.
    def test_two_identical_typed_prompts_execute_twice(self) -> None:
        _, asked, _, runtime = self.drive(["same", "same"])

        self.assertEqual(asked, ["same", "same"])
        self.assertEqual(runtime.ask_calls, 2)

    # What reaches the history file is the prompt, verbatim and once.
    def test_typed_prompt_is_written_to_history(self) -> None:
        # PromptHistory wraps the process-global readline module, so entries
        # from earlier tests in this process would otherwise lead the file.
        # Production never sees that: one process, one workdir, one history.
        readline = _load_readline()
        if readline is not None:
            readline.clear_history()
            self.addCleanup(readline.clear_history)

        with tempfile.TemporaryDirectory() as tmp:
            history = self.history_for(Path(tmp))
            _, asked, _, _ = self.drive(["remember me"], history=history)

            self.assertEqual(asked, ["remember me"])
            self.assertTrue(history.path.exists(), "the prompt must be persisted")
            self.assertEqual(
                history.path.read_text(encoding="utf-8").splitlines(),
                ["remember me"],
                "written once, verbatim",
            )

    # The removed feature leaves nothing behind on the class.
    def test_repl_has_no_prompt_queue(self) -> None:
        runtime = CountingRuntime()
        repl = Repl(
            runtime=runtime,
            backend=runtime.backend,
            config=AppConfig(workdir=Path(".")),
        )

        self.assertFalse(hasattr(repl, "queued_prompts"))
        with self.assertRaises(TypeError):
            Repl(
                runtime=runtime,
                backend=runtime.backend,
                config=AppConfig(workdir=Path(".")),
                queued_prompts=["x"],
            )


if __name__ == "__main__":
    unittest.main()
