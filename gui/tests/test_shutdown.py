import socket,threading,time,unittest
from types import SimpleNamespace
from unittest.mock import Mock,patch
import gui.server as gui
class ShutdownTests(unittest.TestCase):
 def server(self):
  manager=gui.ServerManager(base_url='http://127.0.0.1:15321',manages=True)
  state=SimpleNamespace(abort_event=threading.Event(),manager=manager)
  return gui.GuiServer(('127.0.0.1',0),state)
 def test_shutdown_unblocks_idle_http_connection_and_drains_threads(self):
  server=self.server();loop=threading.Thread(target=server.serve_forever);loop.start()
  sock=socket.create_connection(server.server_address);sock.sendall(b'GET / HTTP/1.1\r\n')
  deadline=time.monotonic()+2
  while not server._inbound and time.monotonic()<deadline:time.sleep(.01)
  self.assertTrue(server._inbound)
  server.begin_shutdown();server.shutdown();server.server_close();loop.join(2);sock.close()
  self.assertTrue(server.state.abort_event.is_set());self.assertFalse(server._owned_threads)
  self.assertIsNone(server.start_owned_thread(lambda:self.fail('closing thread started')))
 def test_turn_worker_is_tracked_and_joined(self):
  server=self.server();finished=threading.Event()
  def worker():server.state.abort_event.wait(2);finished.set()
  t=server.start_owned_thread(worker);self.assertTrue(t.is_alive());server.server_close()
  self.assertTrue(finished.is_set());self.assertFalse(t.is_alive())
 def test_permanent_shutdown_refuses_model_start_and_rollback_spawn(self):
  server=self.server();manager=server.state.manager
  manager.request_shutdown()
  with patch.object(manager,'_server_reachable') as reachable,patch.object(gui.subprocess,'Popen') as spawn:
   for fn in (lambda:manager.start([]),lambda:manager.restart([]),lambda:manager._spawn([])):
    with self.assertRaisesRegex(RuntimeError,'closing'):fn()
   self.assertFalse(manager.wait_ready(timeout=.1));reachable.assert_not_called();spawn.assert_not_called()
  server.server_close()
 def test_closing_does_not_stop_foreign_backend(self):
  server=self.server();manager=server.state.manager;manager.adopted=True
  with patch.object(gui.subprocess,'Popen') as spawn:
   server.begin_shutdown();manager.stop();server.server_close();spawn.assert_not_called()
  self.assertIsNone(manager._process)

 def test_blocked_external_worker_reports_unclean_with_bounded_wait(self):
  server=self.server();release=threading.Event();thread=server.start_owned_thread(release.wait)
  try:
   started=time.monotonic();self.assertFalse(server.server_close(deadline=started+.03))
   self.assertLess(time.monotonic()-started,.5);self.assertTrue(thread.is_alive())
  finally:
   release.set();thread.join(2);self.assertTrue(server.server_close())
