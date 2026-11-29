"""Single-conversation deletion: isolated sessions, no model loads."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
import gui.server as gui

class DeleteSessionTests(unittest.TestCase):
    def state(self, root):
        return gui.GuiState(base_url="http://127.0.0.1:12199", workdir=Path(root)/"work",
            session_root=Path(root)/"sessions", manager=gui.ServerManager(base_url="http://127.0.0.1:12199", manages=False))

    def save(self, state, text):
        state.session_new()
        state.runtime.messages.extend([{"role":"user","content":text},{"role":"assistant","content":"answer"}])
        state.backend.display_model_name=Mock(return_value="test")
        state.record_answer_metrics("answer", {"elapsed":1})
        self.assertTrue(state.session_save()["ok"])
        return state.session_store.path, state._metrics_path()

    def test_delete_inactive_preserves_current_and_evidence(self):
        with tempfile.TemporaryDirectory() as root:
            state=self.state(root)
            old, old_metrics=self.save(state,"old")
            active, metrics=self.save(state,"keep")
            before=state.history_payload()
            evidence=active.parent/"retained.evidence";evidence.mkdir();(evidence/"record").write_text("keep")
            result=state.session_delete(old.name)
            self.assertTrue(result["ok"]);self.assertFalse(result["current_cleared"])
            self.assertFalse(old.exists());self.assertFalse(old_metrics.exists())
            self.assertTrue(active.exists());self.assertTrue(metrics.exists())
            self.assertEqual(state.history_payload(),before)
            self.assertEqual((evidence/"record").read_text(),"keep")

    def test_delete_active_clears_only_chat_keeps_model_and_settings(self):
        with tempfile.TemporaryDirectory() as root:
            state=self.state(root);active, metrics=self.save(state,"active")
            manager=state.manager;settings=state.settings
            with patch.object(manager,"stop",side_effect=AssertionError("do not unload")):
                result=state.session_delete(active.name)
            self.assertTrue(result["current_cleared"])
            self.assertEqual(state.history_payload()["messages"],[])
            self.assertIsNone(state.session_store);self.assertIsNone(state.session_name)
            self.assertIsNone(state.session_model);self.assertFalse(state.answer_metrics)
            self.assertIs(state.manager,manager);self.assertIs(state.settings,settings)
            self.assertFalse(state.session_save()["ok"])
            self.assertFalse(active.exists());self.assertFalse(metrics.exists())

    def test_load_cannot_open_or_reassign_another_workspace(self):
        with tempfile.TemporaryDirectory() as root:
            state = self.state(root)
            active, _ = self.save(state, "local")
            foreign = self.state(root)
            foreign.workdir = Path(root) / "other"
            outside, _ = self.save(foreign, "foreign")
            alias = active.with_name(f"{active.stem}-alias.json")
            alias.symlink_to(outside)
            renamed = active.with_name(f"{active.stem}-copied.json")
            contents = outside.read_bytes()
            renamed.write_bytes(contents)
            for name in (outside.name, alias.name, renamed.name):
                with self.subTest(name=name):
                    self.assertFalse(state.session_load(name)["ok"])
                    self.assertEqual(state.session_store.path, active)
            self.assertEqual(outside.read_bytes(), contents)
            self.assertTrue(state.session_load(active.name)["ok"])

    def test_rejects_paths_other_workspace_symlinks_and_missing(self):
        with tempfile.TemporaryDirectory() as root:
            state=self.state(root);active,_=self.save(state,"keep")
            other=self.state(root);other.workdir=Path(root)/"other"
            foreign,_=self.save(other,"foreign")
            link=active.parent/"link.json";link.symlink_to(active)
            for name in (str(active),"../"+active.name,foreign.name,link.name,"missing.json"):
                self.assertFalse(state.session_delete(name)["ok"],name)
            self.assertTrue(active.exists());self.assertTrue(foreign.exists());self.assertTrue(link.is_symlink())

    def test_listed_symlink_is_still_refused(self):
        with tempfile.TemporaryDirectory() as root:
            state=self.state(root);active,_=self.save(state,"keep")
            link=active.parent/"link.json";link.symlink_to(active)
            with patch.object(state,"list_sessions",return_value=[{"file":link.name}]):
                self.assertFalse(state.session_delete(link.name)["ok"])
            self.assertTrue(link.is_symlink());self.assertTrue(active.exists())

    def test_metrics_directory_symlink_never_deletes_external_file(self):
        with tempfile.TemporaryDirectory() as root:
            state=self.state(root);active,metrics=self.save(state,"keep")
            outside=Path(root)/"outside";outside.mkdir()
            retained=outside/active.name;retained.write_text("preserve")
            metrics.unlink();metrics.parent.rmdir();metrics.parent.symlink_to(outside,target_is_directory=True)
            self.assertTrue(state.session_delete(active.name)["ok"])
            self.assertEqual(retained.read_text(),"preserve")

    def test_http_busy_invalid_payload_and_success(self):
        with tempfile.TemporaryDirectory() as root:
            state=self.state(root);active,_=self.save(state,"keep")
            h=object.__new__(gui.GuiRequestHandler);h.server=Mock(state=state)
            h.path="/api/session/delete";h._send_json=Mock();h._host_allowed=Mock(return_value=True);h._api_guard=Mock(return_value=True)
            h.headers={"Content-Type":"application/json"}
            # Exercise the dispatcher after its ordinary transport admission.
            h._guard_request=Mock(return_value=True)
            h._read_json_body=Mock(return_value={"file":active.name})
            state.busy.acquire()
            try:
                h.do_POST()
                self.assertEqual(h._send_json.call_args.kwargs["status"],409)
                self.assertTrue(active.exists());self.assertTrue(state.busy.locked())
            finally:state.busy.release()
            h.do_POST();self.assertTrue(h._send_json.call_args.args[0]["ok"])
            self.assertFalse(state.busy.locked());self.assertFalse(active.exists())
            h._read_json_body.return_value={"file":False}
            h.do_POST();self.assertEqual(h._send_json.call_args.kwargs["status"],400)
