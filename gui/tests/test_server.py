"""Local GUI boundary checks; no model weights, native loads or user sessions."""
from __future__ import annotations

import io
import json
import os
from types import SimpleNamespace
from pathlib import Path
import queue
import socket
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import gui.server as gui
from orbit.backend.base import NativeAutoMixedOutputError
from orbit.native_llama.model_registry import get_manifest, local_model_path
from orbit.runtime.native_auto import MIXED_OUTPUT_ERROR


class GuiCompatibilityTests(unittest.TestCase):
    def state(self, root):
        return gui.GuiState(base_url="http://127.0.0.1:12120", workdir=Path(root),
                            session_root=Path(root)/"sessions",
                            manager=gui.ServerManager(base_url="http://127.0.0.1:12120", manages=True))

    def handler(self, state):
        h = object.__new__(gui.GuiRequestHandler)
        h.server = gui.GuiServer(("127.0.0.1", 0), state)
        self.addCleanup(h.server.server_close)
        h._send_json = Mock()
        return h

    def test_split_reasoning_markers_at_every_character(self):
        splitter = gui._ReasoningDeltaSplitter()
        visible, thought = [], []
        for char in "start" + gui._THOUGHT_START + "reasoning here" + gui._THOUGHT_END + "answer":
            splitter.write(char, emit_visible=visible.append, emit_reasoning=thought.append)
        self.assertEqual("".join(visible), "startanswer")
        self.assertEqual("".join(thought), "reasoning here")

    def test_reasoning_streams_before_end_marker(self):
        splitter = gui._ReasoningDeltaSplitter()
        thought = []
        splitter.write(gui._THOUGHT_START+"live reasoning", emit_visible=Mock(), emit_reasoning=thought.append)
        self.assertEqual("".join(thought), "live reasoning")

    def test_reset_refused_while_worker_owns_conversation(self):
        with tempfile.TemporaryDirectory() as root:
            state = self.state(root)
            state.runtime.messages.append({"role":"user", "content":"preserve"})
            state.busy.acquire()
            h = self.handler(state)
            h._send_reset(state)
            self.assertEqual(h._send_json.call_args.kwargs["status"],409)
            self.assertEqual(len(state.runtime.messages),1)
            self.assertTrue(state.busy.locked())
            state.busy.release()

    def test_model_switch_refused_without_releasing_other_worker_lock(self):
        with tempfile.TemporaryDirectory() as root:
            state = self.state(root)
            state.busy.acquire()
            h = self.handler(state)
            h._handle_model_switch(state,"inkling2-mini-ud-q4-k-m",None)
            self.assertEqual(h._send_json.call_args.kwargs["status"],409)
            self.assertTrue(state.busy.locked())
            state.busy.release()

    def test_adopted_server_refusal_preserves_history(self):
        with tempfile.TemporaryDirectory() as root:
            state = self.state(root)
            state.manager.adopted = True
            state.runtime.messages.append({"role":"user","content":"keep"})
            h = self.handler(state)
            h._handle_model_switch(state,"inkling2-mini-ud-q4-k-m",None)
            self.assertEqual(h._send_json.call_args.kwargs["status"],409)
            self.assertEqual(len(state.runtime.messages),1)

    def test_failed_restart_preserves_session_and_history(self):
        with tempfile.TemporaryDirectory() as root:
            state = self.state(root)
            state.runtime.messages.append({"role":"user","content":"keep"})
            state.session_name="old.json"
            state.manager.restart=Mock(return_value=False)
            h=self.handler(state)
            with (patch.object(gui, "cgroup_memory_budget", return_value=None),
                  patch.object(gui,"discover_model_rows",return_value=[{"available":True,"verified":True,"backend_ready":True,"selectable":True,"model_id":"candidate","path":"/model.gguf"}])):
                h._handle_model_switch(state,"candidate",None)
            state.manager.restart.assert_called_once()
            self.assertEqual(h._send_json.call_args.kwargs["status"],500)
            self.assertEqual(len(state.runtime.messages),1)
            self.assertEqual(state.session_name,"old.json")
            self.assertFalse(state.busy.locked())

    def test_registered_iq1_shows_vulkan_but_cpu_trial_does_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "lib").mkdir()
            for name in ("libllama.so", "libggml-vulkan.so", "liborbit-chat-bridge.so.identity.json"):
                (root / "lib" / name).touch()
            row = SimpleNamespace(local="AVAILABLE", support="VERIFIED", model="Inkling IQ1_S",
                                  model_id=gui.IQ1S_TRIAL_ID, path_or_action="/model.gguf")
            with (patch("orbit.native_llama.model_discovery.discover_models", return_value=SimpleNamespace(rows=[row])),
                  patch("orbit.native_llama.native_families.native_family", return_value=SimpleNamespace(root=root))):
                for trial in (False, True):
                    with patch.object(gui, "IQ1S_TRIAL_ENABLED", trial):
                        self.assertIs(gui.discover_model_rows()[0]["intel_gpu_ready"], not trial)

    def test_canonical_model_exceeding_gui_budget_preserves_the_loaded_session(self):
        with tempfile.TemporaryDirectory() as root:
            state = self.state(root)
            handler = self.handler(state)
            state.runtime.messages.append({"role": "user", "content": "Previous chat."})
            model_id = "ornith15-35b-a3b-q4-k-m"
            state.manager.server_args = ["--models-dir", root]
            target = local_model_path(get_manifest(model_id).target, models_dir=Path(root))
            target.parent.mkdir(parents=True)
            target.write_bytes(b"x" * 80)
            duplicate = Path(root) / "duplicate.gguf"
            duplicate.write_bytes(b"x" * 20)
            row = {"available": True, "verified": True, "backend_ready": True,
                   "model_id": model_id, "path": str(duplicate)}
            with (patch.object(gui, "discover_model_rows", return_value=[row]),
                  patch.object(gui, "cgroup_memory_budget", return_value=40),
                  patch.object(state.manager, "restart") as restart):
                handler._handle_model_switch(state, model_id, None)
            self.assertEqual(handler._send_json.call_args.kwargs["status"], 409)
            self.assertIn("memory budget", handler._send_json.call_args.args[0]["error"])
            restart.assert_not_called()
            self.assertEqual(state.runtime.messages[-1]["content"], "Previous chat.")
            self.assertFalse(state.busy.locked())

    @unittest.skipUnless(hasattr(os, "posix_fadvise"), "requires posix_fadvise")
    def test_model_switch_waits_and_releases_old_weights_before_spawn(self):
        manager = gui.ServerManager(base_url="http://127.0.0.1:12120", manages=True)
        previous = Mock()
        previous.poll.return_value = None
        previous.wait.side_effect = lambda **kwargs: setattr(previous.poll, "return_value", 0)
        manager._process = previous
        old_path = Path("/weights/old.gguf")
        manager._expected_selection = ["--model", str(old_path)]
        manager._owned_model_path = old_path
        selection = ["--model-id", "new"]
        released = []

        def release(path):
            self.assertEqual(previous.poll(), 0)
            self.assertIsNone(manager._process)
            released.append(path)

        def spawn(args):
            self.assertEqual(args, selection)
            self.assertEqual(previous.poll(), 0)
            self.assertIsNone(manager._process)
            self.assertEqual(released, [old_path])

        with (patch.object(gui, "release_model_pages", side_effect=release),
              patch.object(gui, "_wait_for_port_free"),
              patch.object(manager, "_spawn", side_effect=spawn) as start,
              patch.object(manager, "wait_ready", return_value=True)):
            self.assertTrue(manager.restart(selection))
        previous.terminate.assert_called_once()
        previous.wait.assert_called_once_with(timeout=15)
        start.assert_called_once()

    def test_same_model_reload_can_keep_its_cached_weights(self):
        manager = gui.ServerManager(base_url="http://127.0.0.1:12120", manages=True)
        manager._process = Mock()
        manager._expected_selection = ["--model-id", "inkling", "--accelerator", "cpu"]
        with (patch.object(manager, "stop_locked") as stop,
              patch.object(manager, "_spawn"),
              patch.object(manager, "wait_ready", return_value=True)):
            self.assertTrue(manager.restart(["--model-id", "inkling", "--accelerator", "intel-gpu"]))
        stop.assert_called_once_with(release_weights=False)

    @unittest.skipUnless(hasattr(os, "posix_fadvise"), "requires posix_fadvise")
    def test_model_cache_uses_the_launched_file_without_querying_the_listener(self):
        manager = gui.ServerManager(base_url="http://127.0.0.1:12120", manages=True)
        previous = Mock()
        previous.poll.return_value = None
        manager._process = previous
        manager._owned_model_path = Path("/weights/real.gguf")
        with (patch.object(manager, "_read_props", return_value={"model_path": "/foreign.gguf"}) as props,
              patch.object(gui, "_wait_for_port_free"),
              patch.object(gui, "release_model_pages") as release):
            manager.stop_locked(release_weights=True)
        props.assert_not_called()
        release.assert_called_once_with(Path("/weights/real.gguf"))
        previous.wait.assert_called_once()

    def test_model_switch_does_not_spawn_when_previous_process_cannot_stop(self):
        with tempfile.TemporaryDirectory() as root:
            state = self.state(root)
            previous = Mock()
            previous.poll.return_value = None
            previous.wait.side_effect = subprocess.TimeoutExpired("orbit", 10)
            state.manager._process = previous
            state.session_name = "keep.json"
            handler = self.handler(state)
            row = {"available": True, "verified": True, "backend_ready": True,
                   "model_id": "new", "path": "/new.gguf"}
            with (patch.object(gui, "discover_model_rows", return_value=[row]),
                  patch.object(gui, "cgroup_memory_budget", return_value=None),
                  patch.object(state.manager, "matches_loaded", return_value=False),
                  patch.object(state.manager, "_spawn") as start):
                handler._handle_model_switch(state, "new", None)
            start.assert_not_called()
            previous.terminate.assert_called_once()
            previous.kill.assert_called_once()
            self.assertEqual(previous.wait.call_count, 2)
            self.assertIs(state.manager._process, previous)
            self.assertEqual(handler._send_json.call_args.kwargs["status"], 503)
            self.assertEqual(state.session_name, "keep.json")
            self.assertFalse(state.busy.locked())

    def test_unlisted_model_cannot_start_a_backend(self):
        with tempfile.TemporaryDirectory() as root:
            state=self.state(root);state.manager.restart=Mock()
            h=self.handler(state)
            with patch.object(gui,"discover_model_rows",return_value=[]):
                h._handle_model_switch(state,None,"/arbitrary/path.gguf")
            self.assertEqual(h._send_json.call_args.kwargs["status"],400)
            state.manager.restart.assert_not_called()

    def test_spawn_preserves_port_and_cpu_profile(self):
        with tempfile.TemporaryDirectory() as root:
            manager=gui.ServerManager(base_url="http://127.0.0.1:15321",manages=True,
                                      server_args=["--ctx","8192","--repack","off"])
            manager._log_path=Path(root)/"server.log"
            with patch.object(gui.subprocess,"Popen") as popen:
                manager._spawn(["--model-id","inkling2-mini-ud-q4-k-m"])
            argv=popen.call_args.args[0]
            self.assertEqual(argv[argv.index("--port")+1],"15321")
            self.assertIn("--ctx",argv);self.assertIn("--repack",argv)
            self.assertNotIn("--mtp",argv)

    @unittest.skipUnless(hasattr(os, "posix_fadvise"), "requires posix_fadvise")
    def test_spawn_captures_the_canonical_weights_for_its_owned_child(self):
        with tempfile.TemporaryDirectory() as root:
            model_id = "ornith15-35b-a3b-q4-k-m"
            target = local_model_path(get_manifest(model_id).target, models_dir=Path(root))
            target.parent.mkdir(parents=True)
            target.touch()
            manager = gui.ServerManager(base_url="http://127.0.0.1:0", manages=True,
                                        server_args=["--models-dir", root])
            manager._log_path = Path(root) / "server.log"
            with (patch.object(gui, "cgroup_memory_budget", return_value=100),
                  patch.object(gui.socket, "socket"),
                  patch.object(gui.subprocess, "Popen") as popen):
                manager._spawn(["--model-id", model_id])
            self.assertIs(manager._process, popen.return_value)
            self.assertEqual(manager._owned_model_path, target)

    def test_readiness_rejects_foreign_responder_while_child_is_alive(self):
        manager=gui.ServerManager(base_url="http://127.0.0.1:12121",manages=True)
        manager._process=Mock();manager._process.poll.return_value=None
        manager._expected_selection=["--model-id","candidate"]
        manager._server_reachable=Mock(return_value=True)
        manager._read_props=Mock(return_value={"model_id":"candidate","model_path":"/candidate.gguf","ctx_size":8192})
        manager._owns_listener=Mock(return_value=False)
        self.assertFalse(manager.wait_ready(timeout=.001))

    def test_readiness_requires_selected_model_identity(self):
        manager=gui.ServerManager(base_url="http://127.0.0.1:12121",manages=True)
        manager._process=Mock();manager._process.poll.return_value=None
        manager._expected_selection=["--model-id","candidate"]
        manager._owns_listener=Mock(return_value=True)
        manager._read_props=Mock(return_value={"model_id":"other","model_path":"/other.gguf","ctx_size":8192})
        self.assertFalse(manager.wait_ready(timeout=.001))

    def test_listener_ownership_matches_actual_child_fd(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1",0));listener.listen(1)
            manager=gui.ServerManager(base_url=f"http://127.0.0.1:{listener.getsockname()[1]}",manages=True)
            manager._process=Mock(pid=os.getpid());manager._process.poll.return_value=None
            self.assertTrue(manager._owns_listener())
            manager._process.pid=99999999
            self.assertFalse(manager._owns_listener())

    def test_spawn_refuses_occupied_port_before_launching_child(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1",0));listener.listen(1)
            manager=gui.ServerManager(base_url=f"http://127.0.0.1:{listener.getsockname()[1]}",manages=True)
            with patch.object(gui.subprocess,"Popen") as popen,self.assertRaises(OSError):
                manager._spawn([])
            popen.assert_not_called()

    def test_compaction_invalidates_context_count_even_without_length_change(self):
        with tempfile.TemporaryDirectory() as root:
            state=self.state(root);state._context_cache=((2,"on",False),100)
            state.runtime.compact_old_tool_results=Mock(return_value=SimpleNamespace(items=[],saved_tokens=12,cancelled=False))
            state.compact_tools()
            self.assertIsNone(state._context_cache[0])
            state._context_cache=((2,"on",False),100)
            state.runtime.compact_memory_now=Mock(return_value=SimpleNamespace(changed=True,reason="done",estimated_tokens_before=100,estimated_tokens_after=60))
            state.compact_memory()
            self.assertIsNone(state._context_cache[0])

    def test_only_local_http_backend_urls(self):
        for url in ("https://localhost:12120","http://example.com:12120","http://user@127.0.0.1:12120","http://127.0.0.1/path"):
            with self.subTest(url=url),self.assertRaises(ValueError):
                gui.ServerManager(base_url=url,manages=True)

    def test_status_never_counts_tokens_during_generation(self):
        with tempfile.TemporaryDirectory() as root:
            state=self.state(root);state.busy.acquire()
            state.context_used_tokens=Mock(side_effect=AssertionError("must not count"))
            props={"model_path":"/models/Inkling.gguf","model_id":"inkling2-mini-ud-q4-k-m","ctx_size":8192,
                   "model_compatibility":{"reasoning_behavior":"always","verified":True}}
            with patch.object(gui.urllib.request,"urlopen",return_value=io.BytesIO(json.dumps(props).encode())):
                status=state.status_payload()
            self.assertTrue(status["busy"]);self.assertTrue(status["reasoning_required"])
            state.context_used_tokens.assert_not_called();state.busy.release()

    def test_disconnect_keeps_lock_until_worker_has_stopped(self):
        with tempfile.TemporaryDirectory() as root:
            state=self.state(root);h=self.handler(state)
            h.send_response=Mock();h.send_header=Mock();h.end_headers=Mock()
            h.wfile=Mock();h.wfile.write.side_effect=BrokenPipeError
            release=threading.Event();finished=threading.Event()
            def blocked_turn(state,prompt,events,**kwargs):
                try:
                    events.put({"type":"delta","text":"partial"})
                    release.wait(8)
                finally:
                    events.put(None);finished.set()
            with patch.object(gui,"run_turn",blocked_turn):
                h._handle_chat(state,"hello")
                try:
                    self.assertTrue(state.abort_event.is_set())
                    self.assertTrue(state.busy.locked())
                finally:
                    release.set();finished.wait(3)
            self.assertTrue(state.busy.acquire(timeout=2));state.busy.release()

    def test_completed_stream_disconnect_cannot_cancel_new_turn(self):
        with tempfile.TemporaryDirectory() as root:
            state=self.state(root);h=self.handler(state)
            h.send_response=Mock();h.send_header=Mock();h.end_headers=Mock()
            h.wfile=Mock()
            finished=threading.Event()
            def completed_turn(state,prompt,events,**kwargs):
                events.put({"type":"delta","text":"answer"})
                events.put(None)
            def disconnected_write(data):
                # Wait until the completed worker has unlocked the conversation.
                self.assertTrue(state.busy.acquire(timeout=3))
                state.abort_event=threading.Event()  # the subsequent turn's token
                finished.set()
                raise BrokenPipeError
            h.wfile.write.side_effect=disconnected_write
            with patch.object(gui,"run_turn",completed_turn):
                h._handle_chat(state,"first")
            self.assertTrue(finished.is_set())
            self.assertFalse(state.abort_event.is_set())
            self.assertTrue(state.busy.locked())
            state.busy.release()

    def test_rejected_post_body_cannot_smuggle_authorized_abort(self):
        with tempfile.TemporaryDirectory() as root:
            state=self.state(root)
            server=gui.GuiServer(("127.0.0.1",0),state)
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            port=server.server_address[1]
            inner=(f"POST /api/abort HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                   "X-Orbit-Gui: 1\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}").encode()
            try:
                for path,host in (("/api/chat",f"127.0.0.1:{port}"),("/unknown",f"127.0.0.1:{port}"),("/api/chat","evil.example")):
                    with self.subTest(path=path,host=host),socket.create_connection(("127.0.0.1",port),timeout=3) as sock:
                        outer=(f"POST {path} HTTP/1.1\r\nHost: {host}\r\nContent-Type: text/plain\r\nContent-Length: {len(inner)}\r\n\r\n").encode()+inner
                        sock.sendall(outer);received=b""
                        while True:
                            chunk=sock.recv(4096)
                            if not chunk:break
                            received+=chunk
                        self.assertEqual(received.count(b"HTTP/1.1"),1,received)
                        self.assertNotIn(b"200 OK",received)
                        self.assertFalse(state.abort_event.is_set())
            finally:
                server.shutdown();server.server_close();thread.join(3)

    def test_settings_reject_invalid_types_and_unbounded_values(self):
        for payload in ({"max_tokens":True},{"max_tokens":100000},{"temperature":float('nan')},{"think":"yes"},{"tools":"shell"}):
            with self.subTest(payload=payload),self.assertRaises(ValueError):gui._parse_settings(payload)
        self.assertEqual(gui._parse_settings({}).max_tokens,2048)

    def test_custom_tools_are_validated_and_normalized(self):
        for selected in (None, [], ["unknown"], ["verify_artifact"], ["system_info", "system_info"], [{}]):
            with self.subTest(selected=selected), self.assertRaises(ValueError):
                gui._parse_settings({"tools": "custom", "selected_tools": selected})
        settings = gui._parse_settings({"tools": "custom", "selected_tools": ["system_info", "fetch_url"]})
        self.assertEqual(settings.as_payload()["selected_tools"], ["fetch_url", "system_info"])
        self.assertEqual(settings.restrict_tools(("system_info", "write_artifact")), ("system_info",))
        self.assertFalse(settings.can_attach_files)
        self.assertFalse(gui._parse_settings({
            "tools": "custom", "selected_tools": ["exec_shell_full_command"],
        }).can_attach_files)
        scoped = gui._parse_settings({"tools": "custom", "selected_tools": ["read_file", "web_search"]})
        self.assertTrue(scoped.can_attach_files)
        self.assertEqual(scoped.restrict_tools(("exec_shell_full_command",)), ("web_search", "read_file"))

    def test_custom_selection_limits_the_native_catalog_and_dispatch(self):
        from orbit.backend import ChatResult
        with tempfile.TemporaryDirectory() as root:
            state = self.state(root)
            state.apply_settings(gui._parse_settings({"tools": "custom", "selected_tools": ["system_info"]}))
            state.backend.backend_props = Mock(return_value={})
            state.backend.supports_native_auto_tools = Mock(return_value=True)
            state.backend.supports_exact_context_admission = Mock(return_value=False)
            denied = {"id": "outside-selection", "type": "function",
                      "function": {"name": "list_directory", "arguments": '{"path":"."}'}}
            response = ChatResult("", "test", "tool_calls", [denied], 10, 8, 0, None, None)
            with (
                patch.object(state.backend, "chat_stream", return_value=response) as chat,
                patch("orbit.runtime.tool_backends.execute_tool") as execute,
                patch("orbit.runtime.file_input_resolver.load_referenced_media") as load_media,
            ):
                events = queue.Queue()
                gui.run_turn(state, "List the directory and describe fixture.png.", events)
            load_media.assert_not_called()
            chat.assert_called_once()
            self.assertEqual([tool["function"]["name"] for tool in chat.call_args.kwargs["tools"]], ["system_info"])
            execute.assert_not_called()
            self.assertTrue(any(event and event.get("type") == "error" for event in events.queue))
            self.assertEqual(state.runtime.messages, [])

    def test_custom_mode_is_refused_for_a_legacy_runtime_without_media_scoping(self):
        with patch.object(gui, "_CUSTOM_TOOLS_SUPPORTED", False):
            with self.assertRaisesRegex(ValueError, "runtime.*file scoping"):
                gui._parse_settings({"tools": "custom", "selected_tools": ["system_info"]})
            self.assertEqual(gui._parse_settings({"tools": "on"}).tools, "on")

    def test_context_count_uses_selected_tools_and_invalidates_on_change(self):
        with tempfile.TemporaryDirectory() as root:
            state = self.state(root)
            state.runtime.messages.append({"role": "user", "content": "hello"})
            state.backend.count_chat_tokens = Mock(return_value=SimpleNamespace(tokens=10))
            state.apply_settings(gui._parse_settings({"tools": "custom", "selected_tools": ["fetch_url"]}))
            key = state._context_cache_key()
            self.assertEqual(state.context_used_tokens(), 10)
            tools = state.backend.count_chat_tokens.call_args.kwargs["tools"]
            self.assertEqual([tool["function"]["name"] for tool in tools], ["fetch_url"])
            state.apply_settings(gui._parse_settings({"tools": "custom", "selected_tools": ["system_info"]}))
            self.assertNotEqual(key, state._context_cache_key())

    def test_named_effort_settings_reach_backend_and_survive_new_conversation(self):
        from orbit.reasoning import REASONING_EFFORT_LEVELS
        with tempfile.TemporaryDirectory() as root:
            state=self.state(root)
            for effort in REASONING_EFFORT_LEVELS:
                settings=gui._parse_settings({"reasoning_effort":effort,"think":True})
                self.assertFalse(settings.think)
                state.apply_settings(settings)
                self.assertEqual(state.backend.reasoning_effort,effort)
                self.assertEqual(state.runtime.backend.reasoning_effort,effort)
                self.assertEqual(settings.as_payload()["reasoning_effort"],effort)
                state.session_new()
                self.assertEqual(state.backend.reasoning_effort,effort)
            for value in ("unknown",0,False):
                with self.assertRaises(ValueError):gui._parse_settings({"reasoning_effort":value})
            self.assertTrue(gui._parse_settings({"think":True}).think)

    def test_answer_metrics_survive_fresh_state_session_reload(self):
        with tempfile.TemporaryDirectory() as root:
            state=self.state(root)
            messages=[{"role":"user","content":"hello"},{"role":"assistant","content":"world"}]
            state.runtime.messages.extend(messages)
            state.backend.display_model_name=Mock(return_value="test-model")
            metrics={"usage":{"prompt_tokens":20,"completion_tokens":5,"cached_tokens":0},"elapsed":1.25,"finish_reason":"stop"}
            state.record_answer_metrics("world",metrics)
            self.assertEqual(state.runtime.persistent_messages(),messages)
            self.assertTrue(state.session_save()["ok"])
            fresh=self.state(root)
            loaded=fresh.session_load(state.session_name)
            self.assertEqual(loaded["messages"][-1]["metrics"],metrics)
            self.assertEqual(fresh.history_payload()["messages"][-1]["metrics"],metrics)
            fresh.runtime.messages[0]["content"]="different question"
            self.assertNotIn("metrics",fresh.history_payload()["messages"][-1])
            fresh.session_new()
            self.assertFalse(fresh.answer_metrics)

    def test_clear_sessions_removes_only_own_metrics_sidecars(self):
        with tempfile.TemporaryDirectory() as root:
            state=self.state(root)
            state.runtime.messages.extend([{"role":"user","content":"hello"},{"role":"assistant","content":"world"}])
            state.backend.display_model_name=Mock(return_value="test-model")
            state.record_answer_metrics("world",{"elapsed":1})
            state.session_save();path=state._metrics_path()
            other=path.parent/"other-workspace.json";other.write_text("{}")
            self.assertTrue(path.exists())
            state.session_clear_all()
            self.assertFalse(path.exists());self.assertTrue(other.exists())

    def test_successful_turn_saves_same_metrics_before_done(self):
        with tempfile.TemporaryDirectory() as root:
            state=self.state(root);state.settings.tools="off"
            state.backend.display_model_name=Mock(return_value="test-model")
            def answer(prompt,**kwargs):
                state.runtime.messages.extend([{"role":"user","content":prompt},{"role":"assistant","content":"world"}])
                kwargs["on_model_step"](SimpleNamespace(prompt_tokens=20,completion_tokens=5,cached_tokens=0,phase="chat",loop=1,finish_reason="stop",generation_tokens_per_second=5,tool_calls=0,retry_reason=None))
                return SimpleNamespace(content="world",reasoning_content="",model="test",finish_reason="stop",prompt_tokens=20,completion_tokens=5,cached_tokens=0,prompt_tokens_per_second=10,generation_tokens_per_second=5)
            state.runtime.ask_chat=Mock(side_effect=answer)
            events=queue.Queue();gui.run_turn(state,"hello",events)
            rows=[]
            while not events.empty():rows.append(events.get())
            done=next(e for e in rows if e and e["type"]=="done")
            fresh=self.state(root);restored=fresh.session_load(state.session_name)["messages"][-1]["metrics"]
            self.assertEqual(restored["elapsed"],done["elapsed"])
            self.assertEqual(restored["usage"]["completion_tokens"],5)

    def test_stop_between_native_auto_attempts_skips_retry(self):
        with tempfile.TemporaryDirectory() as root:
            state = self.state(root)
            state.backend.backend_props = Mock(return_value={})
            state.backend.supports_native_auto_tools = Mock(return_value=True)

            def fail(*args, **kwargs):
                state.abort_event.set()
                raise NativeAutoMixedOutputError(MIXED_OUTPUT_ERROR)

            state.backend.chat_stream = Mock(side_effect=fail)
            events = queue.Queue()
            gui.run_turn(state, "hello", events)
            emitted = list(events.queue)
            state.backend.chat_stream.assert_called_once()
            self.assertFalse(state.runtime.messages)
            self.assertTrue(any(event and event["type"] == "aborted" for event in emitted))

    def test_session_roundtrip_and_path_escape_refused(self):
        with tempfile.TemporaryDirectory() as root:
            state=self.state(root)
            state.runtime.messages.extend([{"role":"user","content":"hello"},{"role":"assistant","content":"world"}])
            state.backend.display_model_name=Mock(return_value="test-model")
            self.assertTrue(state.session_save()["ok"])
            loaded=state.session_load(state.session_name)
            self.assertTrue(loaded["ok"])
            self.assertEqual(loaded["messages"][-1]["content"],"world")
            self.assertFalse(state.session_load("../outside.json")["ok"])

    def test_new_conversations_do_not_reuse_evidence_turn_ownership(self):
        with tempfile.TemporaryDirectory() as root:
            state=self.state(root)
            first=state.runtime._begin_user_turn()
            state.session_new()
            second=state.runtime._begin_user_turn()
            state.connect_backend(state.backend.base_url)
            third=state.runtime._begin_user_turn()
            self.assertEqual(len({first,second,third}),3)
            self.assertTrue(all(value.startswith("turn_gui_") for value in (first,second,third)))

    def test_actual_discovery_does_not_load_native_library(self):
        from orbit.native_llama import bindings
        with patch.object(bindings,"LlamaLibrary",side_effect=AssertionError("no native during discovery")):
            rows=gui.discover_model_rows()
        self.assertTrue(rows)
        inkling=next(row for row in rows if row["model_id"]=="inkling2-mini-ud-q4-k-m")
        self.assertTrue(inkling["verified"])

if __name__ == "__main__":unittest.main()
