import tempfile,unittest
from unittest.mock import Mock,patch
import gui.server as gui
class StartUnloadedTests(unittest.TestCase):
 def run_main(self,extra):
  manager=Mock(manages=True,unloaded=False);server=Mock();server.serve_forever.side_effect=KeyboardInterrupt
  with tempfile.TemporaryDirectory() as tmp,patch.object(gui,'ServerManager',return_value=manager),patch.object(gui,'GuiState',return_value=Mock()),patch.object(gui,'GuiServer',return_value=server),patch.object(gui.signal,'signal'):
   self.assertEqual(gui.main(['--manage-server','--model-id','inkling2-mini-ud-iq2-xxs','--workdir',tmp,*extra]),0)
  return manager,server
 def test_unloaded_start_does_not_load_weights_and_keeps_management(self):
  manager,server=self.run_main(['--start-unloaded']);manager.start.assert_not_called();self.assertTrue(manager.unloaded);self.assertTrue(manager.manages);server.serve_forever.assert_called_once();manager.stop.assert_called_once()
 def test_default_still_starts_selected_model(self):
  manager,server=self.run_main([]);manager.start.assert_called_once();self.assertFalse(manager.unloaded);self.assertIn('--model-id',manager.start.call_args.args[0])
 def test_unloaded_requires_owned_management(self):
  with patch.object(gui,'ServerManager') as manager:
   with self.assertRaises(SystemExit) as error:gui.main(['--start-unloaded'])
   self.assertEqual(error.exception.code,2);manager.assert_not_called()

class FirstModelSelectionTests(unittest.TestCase):
 def test_first_restart_from_unloaded_manager_has_no_previous_selection(self):
  manager=gui.ServerManager(base_url='http://127.0.0.1:15321',manages=True);manager.unloaded=True
  selected=['--model-id','inkling2-mini-ud-iq2-xxs','--accelerator','cpu']
  with patch.object(manager,'_server_reachable',return_value=False),patch.object(manager,'_spawn') as spawn,patch.object(manager,'wait_ready',return_value=True),patch.object(gui,'_RUNTIME_ROOT',None):
   self.assertTrue(manager.restart(selected));spawn.assert_called_once_with(selected);self.assertEqual(manager._expected_selection,[])
 def test_failed_first_load_stops_child_and_preserves_unloaded_state(self):
  manager=gui.ServerManager(base_url='http://127.0.0.1:15321',manages=True);manager.unloaded=True
  def spawn(args):manager.unloaded=False;manager._expected_selection=list(args)
  with patch.object(manager,'_server_reachable',return_value=False),patch.object(manager,'_spawn',side_effect=spawn),patch.object(manager,'wait_ready',return_value=False),patch.object(manager,'stop_locked') as stop,patch.object(gui,'_RUNTIME_ROOT',None):
   self.assertFalse(manager.restart(['--model-id','inkling2-mini-ud-iq2-xxs']));self.assertTrue(manager.unloaded);self.assertEqual(stop.call_count,2)

 def test_two_failed_first_selections_do_not_rollback_to_an_unloaded_request(self):
  manager=gui.ServerManager(base_url='http://127.0.0.1:15321',manages=True);manager.unloaded=True
  def spawn(args):manager.unloaded=False;manager._expected_selection=list(args)
  one=['--model-id','first'];two=['--model-id','second']
  with patch.object(manager,'_server_reachable',return_value=False),patch.object(manager,'_spawn',side_effect=spawn) as calls,patch.object(manager,'wait_ready',return_value=False),patch.object(manager,'stop_locked'),patch.object(gui,'_RUNTIME_ROOT',None):
   self.assertFalse(manager.restart(one));self.assertTrue(manager.unloaded);self.assertEqual(manager._expected_selection,[])
   self.assertFalse(manager.restart(two));self.assertTrue(manager.unloaded);self.assertEqual(manager._expected_selection,[])
   self.assertEqual([call.args[0] for call in calls.call_args_list],[one,two])
