"""GUI model unloading: ownership, active-turn isolation and retained chat."""
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from unittest.mock import Mock, patch

import gui.server as gui


class DisconnectTests(unittest.TestCase):
    def state(self, root):
        return gui.GuiState(base_url='http://127.0.0.1:12120',workdir=Path(root),
            manager=gui.ServerManager(base_url='http://127.0.0.1:12120',manages=True),
            session_root=Path(root)/'sessions')

    def handler(self, state):
        h=object.__new__(gui.GuiRequestHandler);h.server=Mock(state=state);h._send_json=Mock();return h

    def test_busy_disconnect_does_not_cancel_or_release_another_turn(self):
        with tempfile.TemporaryDirectory() as root:
            state=self.state(root);state.manager.disconnect_owned=Mock();state.busy.acquire()
            try:
                h=self.handler(state);h._handle_disconnect(state)
                self.assertEqual(h._send_json.call_args.kwargs['status'],409)
                state.manager.disconnect_owned.assert_not_called();self.assertTrue(state.busy.locked())
            finally:state.busy.release()

    def test_external_or_adopted_servers_cannot_be_stopped(self):
        for manages,adopted in ((False,False),(True,True)):
            manager=gui.ServerManager(base_url='http://127.0.0.1:12120',manages=manages)
            manager.adopted=adopted;manager._process=Mock();manager._process.poll.return_value=None
            with self.subTest(manages=manages,adopted=adopted),self.assertRaises(gui.AdoptedServerError):manager.disconnect_owned()
            manager._process.terminate.assert_not_called();self.assertFalse(manager.can_disconnect)

    def test_foreign_listener_cannot_be_reported_as_unloaded(self):
        manager=gui.ServerManager(base_url='http://127.0.0.1:12120',manages=True)
        manager._process=Mock();manager._process.poll.return_value=None
        with patch.object(manager,'_owns_listener',return_value=False),patch.object(manager,'_server_reachable',return_value=True),self.assertRaises(gui.AdoptedServerError):manager.disconnect_owned()
        manager._process.terminate.assert_not_called();self.assertFalse(manager.unloaded)

    def test_disconnect_is_idempotent_without_a_live_server(self):
        manager=gui.ServerManager(base_url='http://127.0.0.1:12120',manages=True)
        with patch.object(manager,'_server_reachable',return_value=False):
            manager.disconnect_owned();manager.disconnect_owned()
        self.assertTrue(manager.unloaded);self.assertFalse(manager.can_disconnect)

    def test_disconnect_retains_messages_session_metrics_and_settings(self):
        with tempfile.TemporaryDirectory() as root:
            state=self.state(root);state.manager.disconnect_owned=Mock()
            state.runtime.messages.extend([{'role':'user','content':'keep'},{'role':'assistant','content':'answer'}])
            before=list(state.runtime.messages);state.session_name='keep.json';state.answer_metrics={'answer':'keep'}
            state.cumulative_tokens={'prompt':123,'completion':12,'cached':64};state._context_cache=('previous',8192)
            h=self.handler(state);h._handle_disconnect(state)
            self.assertEqual(h._send_json.call_args.args[0]['ok'],True)
            self.assertEqual(state.runtime.messages,before);self.assertEqual(state.session_name,'keep.json')
            self.assertEqual(state.answer_metrics,{'answer':'keep'});self.assertEqual(state.cumulative_tokens['prompt'],123)
            self.assertEqual(state._context_cache,(None,None));self.assertFalse(state.busy.locked())

    def test_failed_stop_is_not_reported_as_memory_released(self):
        with tempfile.TemporaryDirectory() as root:
            state=self.state(root);state.manager.disconnect_owned=Mock(side_effect=subprocess.TimeoutExpired('server',10))
            h=self.handler(state);h._handle_disconnect(state)
            self.assertEqual(h._send_json.call_args.kwargs['status'],500);self.assertFalse(state.busy.locked())
            self.assertNotIn('message',h._send_json.call_args.args[0])

    def test_http_endpoint_requires_gui_header_and_dispatches_owned_stop(self):
        with tempfile.TemporaryDirectory() as root:
            state=self.state(root);state.manager.disconnect_owned=Mock()
            server=gui.GuiServer(('127.0.0.1',0),state)
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            try:
                url=f'http://127.0.0.1:{server.server_address[1]}/api/disconnect'
                def req(headers):return urllib.request.Request(url,data=b'{}',headers=headers,method='POST')
                with self.assertRaises(urllib.error.HTTPError) as caught:urllib.request.urlopen(req({}))
                self.assertEqual(caught.exception.code,403);state.manager.disconnect_owned.assert_not_called()
                with urllib.request.urlopen(req({'X-Orbit-Gui':'1','Content-Type':'application/json'})) as response:
                    self.assertTrue(json.load(response)['ok'])
                state.manager.disconnect_owned.assert_called_once()
            finally:server.shutdown();server.server_close();thread.join(5)

    def test_real_owned_child_exits_and_releases_its_listener(self):
        with socket.socket() as probe:
            probe.bind(('127.0.0.1',0));port=probe.getsockname()[1]
        manager=gui.ServerManager(base_url=f'http://127.0.0.1:{port}',manages=True)
        code='import socket,time; mem=bytearray(64*1024*1024); s=socket.socket(); s.bind(("127.0.0.1",'+str(port)+')); s.listen(); print("ready",flush=True); time.sleep(60)'
        process=subprocess.Popen([sys.executable,'-u','-c',code],stdout=subprocess.PIPE,text=True)
        manager._process=process
        try:
            self.assertEqual(process.stdout.readline().strip(),'ready')
            self.assertTrue(manager.can_disconnect);self.assertTrue(manager._owns_listener())
            manager.disconnect_owned()
            self.assertIsNotNone(process.poll());self.assertIsNone(manager._process)
            self.assertFalse(manager.can_disconnect);self.assertTrue(manager.unloaded)
            with socket.socket() as probe:probe.bind(('127.0.0.1',port))
        finally:
            if process.poll() is None:process.kill();process.wait()
            process.stdout.close()


if __name__=='__main__':unittest.main()
