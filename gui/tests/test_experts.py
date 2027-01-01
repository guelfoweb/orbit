"""Small, offline checks for the CPU expert LAB and the shared profile contract."""
import io
import json
import mmap
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError

from orbit.expert_profiles import cli
from gui.experts import decode_ahead as ahead, expert_residency as mem
from gui.experts.expert_map import ExpertMap
import gui.server as gui

IDENTITY = 'a' * 64


def change(pairs, **kwargs):
    return {'version': 1, 'artifact_set_sha256': IDENTITY, 'budget_mib': 1,
            'pairs': pairs, **kwargs}


class MemoryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        home = Path(temp.name)
        self.file = home / 'model.gguf'
        self.file.write_bytes(bytes(mem.PAGE * 96))
        with self.file.open('rb') as fd:
            self.mapping = mmap.mmap(fd.fileno(), 0, access=mmap.ACCESS_READ)
        self.addCleanup(self.mapping.close)
        for mock in (patch.object(Path, 'home', return_value=home),
                     patch.object(mem, 'tensors', return_value=[
                         [(17+i*32*mem.PAGE, 4*mem.PAGE) for i in range(3)]])):
            mock.start()
            self.addCleanup(mock.stop)
        self.bank = self.make()

    def make(self):
        bank = mem.Residency(self.file, None, IDENTITY, 1, 6)
        self.addCleanup(bank.release)
        return bank

    def preset(self):
        seed = change([[0,1]], dynamic_mib=8192, warm_start=True, warm_scores=[[0,2,64]])
        self.enterContext(patch('gui.experts.expert_modes.bundled', return_value=seed))
        self.enterContext(patch.object(mem, 'retention_limit', side_effect=lambda n:n))
        self.enterContext(patch.object(mem, 'startup_limit', side_effect=lambda n:n))
        return self.make()

    def test_preset_is_immutable_and_adaptive_history_is_private(self):
        b = self.preset()
        self.assertEqual(b.snapshot()['profile_mode'], 'optimized')
        self.assertEqual(b.snapshot()['warm_start']['restored_pairs'], 1)
        self.assertEqual(b.recent.scores, {(0,2):4})
        b.routed(0, 1, [1,4], 2)
        b.trim(final=True, completed=True)
        self.assertFalse(b.file.exists())
        self.assertFalse(b.store.adaptive.exists())
        b.select_mode('adaptive')
        self.assertEqual(b.recent.scores, {(0,2):4})
        b.routed(0, 1, [1,4], 2)
        b.trim(final=True, completed=True)
        original = b.store.adaptive.read_bytes()
        self.assertEqual(set(json.loads(original)), {'version','artifact_set_sha256','warm_scores'})
        self.assertEqual(b.store.adaptive.stat().st_mode & 0o777, 0o600)
        self.assertIn((0,4), b.recent.scores)
        b.trim(final=True, completed=False)
        self.assertEqual(b.store.adaptive.read_bytes(), original)
        b.release()
        b = self.make()
        self.assertEqual(b.profile_mode, 'adaptive')
        self.assertIn((0,4), b.recent.scores)
        b.select_mode('optimized')
        self.assertEqual(b.recent.scores, {(0,2):4})
        b.select_mode('adaptive')
        self.assertIn((0,4), b.recent.scores)
        b.select_mode('custom')
        self.assertFalse(b.hot)
        self.assertFalse(b.fd.closed)
        b.apply(change([[0,5]]))
        self.assertEqual(b.snapshot()['pairs'], [[0,5]])

    def test_presets_preserve_legacy_custom_file_and_clear_stays_cleared(self):
        self.bank.apply(change([[0,3]]))
        before = self.bank.file.read_bytes()
        self.bank.release()
        b = self.preset()
        self.assertEqual(b.profile_mode, 'custom')
        b.select_mode('optimized')
        self.assertEqual(b.pairs, [[0,1]])
        with self.assertRaises(ValueError):
            b.release(forget=True)
        self.assertEqual(before, b.file.read_bytes())
        b.select_mode('custom')
        self.assertEqual(b.pairs, [[0,3]])
        b.release(forget=True)
        self.assertFalse(self.make().pairs)

    def test_failed_switch_leaves_active_pins_intact(self):
        b = self.preset()
        b.select_mode('custom')
        b.apply(change([[0,4]]))
        with patch.object(b.store, 'choose', side_effect=OSError("read only")), self.assertRaises(ValueError):
            b.select_mode('adaptive')
        self.assertEqual(b.profile_mode, 'custom')
        self.assertEqual(b.pairs, [[0,4]])
        self.assertEqual(b.store.selected(), 'custom')

    def test_reject_foreign_injected_or_invalid_profile(self):
        monitor = ExpertMap.__new__(ExpertMap)
        monitor.residency, monitor.status = self.bank, 'idle'
        monitor.identity, monitor.lock = IDENTITY, threading.Lock()
        action = dict(action='mode', artifact_set_sha256=IDENTITY, mode='optimized')
        for change_ in (action, dict(action, mode='custom', pairs=[]),
                        dict(action, mode='custom', artifact_set_sha256='0'*64)):
            with self.assertRaises(ValueError):
                monitor.update(change_)
        monitor.residency = b = self.preset()
        monitor.status = 'running'
        with self.assertRaises(ValueError):
            monitor.update(dict(action, mode='adaptive'))
        monitor.status = 'idle'
        b.store.adaptive.parent.mkdir(exist_ok=True, parents=True)
        b.store.adaptive.write_text(json.dumps(change([[0,4]], warm_scores=[[0,1,16]])))
        with self.assertRaises(ValueError):
            monitor.update(dict(action, mode='adaptive'))
        self.assertEqual(b.profile_mode, 'optimized')
        self.assertEqual(b.pairs, [[0,1]])

    def test_stale_custom_editor_cannot_replace_the_manual_profile(self):
        monitor = ExpertMap.__new__(ExpertMap)
        monitor.residency = b = self.preset()
        monitor.status, monitor.identity, monitor.lock = 'idle', IDENTITY, threading.Lock()
        b.select_mode('custom')
        b.apply(change([[0,4]]))
        old = b.file.read_bytes()
        b.select_mode('adaptive')
        with self.assertRaisesRegex(ValueError, 'Custom'):
            monitor.update(dict(change([[0,3]]), action='apply'))
        self.assertEqual(b.file.read_bytes(), old)
        self.assertEqual(b.profile_mode, 'adaptive')
        with patch.object(cli, 'request', return_value=dict(residency=b.snapshot(),artifact_set_sha256=IDENTITY)) as req, \
                patch('sys.stderr', new_callable=io.StringIO):
            self.assertEqual(cli.main(['save','--pair','0:3']), 1)
            self.assertEqual(req.call_count, 1)

    def test_bundled_identity_and_complete_numeric_data(self):
        from orbit.expert_profiles import CYBER, bundled
        self.assertIsNone(bundled('a'*64))
        seed = bundled(CYBER)
        self.assertEqual(set(seed), {'artifact_set_sha256','version','pairs','budget_mib',
                                    'dynamic_mib','warm_start','warm_scores'})
        self.assertEqual((len(seed['pairs']), len(seed['warm_scores'])), (393,6297))
        self.assertEqual((seed['budget_mib'],seed['dynamic_mib'],seed['warm_start']), (512,8192,True))
        self.assertEqual(len(set(map(tuple,seed['pairs']))),393)
        mem.warm_seed(seed['warm_scores'],8192,[None]*40,256,set(map(tuple,seed['pairs'])))
        seed['pairs'].clear()
        self.assertEqual(len(bundled(CYBER)['pairs']),393)
        with patch('orbit.expert_profiles.files') as root:
            root.return_value.joinpath.return_value.read_bytes.return_value=b'{}'
            with self.assertRaisesRegex(ValueError,'checksum'):
                bundled(CYBER)

    def test_cli_sends_only_mode_and_identity(self):
        d = dict(artifact_set_sha256=IDENTITY, residency=dict(profile_modes=['adaptive'],profile_mode='adaptive'))
        with patch.object(cli, 'request', return_value=d) as req, patch.object(cli, 'report'):
            self.assertEqual(cli.main(['mode','adaptive']),0)
            self.assertEqual(req.call_args.args[1],dict(action='mode',mode='adaptive',artifact_set_sha256=IDENTITY))
            with patch('sys.stderr',new_callable=io.StringIO):
                self.assertEqual(cli.main(['mode','optimized']),1)

    def test_map_match_requires_complete_file_coverage(self):
        with self.assertRaises(ValueError):
            mem.mapping_base(self.file.stat(), [(0, 100*mem.PAGE)])

    def test_no_profile_does_not_trim_or_pin(self):
        self.bank.trim(final=True)
        self.assertEqual(self.bank.trim_count, 0)
        self.assertFalse(self.bank.file.exists())

    def test_shared_boundary_is_counted_once_and_never_reclaimed(self):
        spans, pairs, _ = self.bank.plan(change([[0,1],[0,0]]))
        self.assertEqual(pairs, [[0,0],[0,1]])
        self.assertEqual(mem.size(spans), 3*9*mem.PAGE)
        cold = list(mem.minus(self.bank.ranges, spans))
        self.assertTrue(all(b <= c or a >= d for a,b in cold for c,d in spans))

    def test_foreign_invalid_duplicate_and_overbudget(self):
        for body in (change([]), change([[0,1],[0,1]]), change([[0,-1]]), change([[False,0]]),
                     change([[1,0]]), change([[0,6]]), change([[0,0]],version=2),
                     change([[0,0]],artifact_set_sha256='b'*64),change([[0,0]],budget_mib=513),
                     change([[0,0]],budget_mib=True), None):
            with self.subTest(body=body), self.assertRaises(ValueError):
                self.bank.apply(body)
        self.bank.groups = [[(0,2*mem.MIB)]]
        with self.assertRaisesRegex(ValueError,'needs'):
            self.bank.plan(change([[0,0]]))

    def test_actual_lock_persistence_reopen_and_clear(self):
        self.bank.apply(change([[0,2]]))
        self.assertEqual(self.bank.snapshot()['locked_bytes'], 15*mem.PAGE)
        self.assertEqual(self.bank.file.stat().st_mode & 0o777, 0o600)
        self.assertEqual(json.loads(self.bank.file.read_text()), change([[0,2]]))
        self.bank.release()
        restored = self.make()
        self.assertEqual(restored.origin, 'restored')
        self.assertEqual(restored.pairs, [[0,2]])
        restored.trim_layer(0)
        restored.apply(change([[0,3]]))
        restored.release(forget=True)
        self.assertFalse(restored.file.exists())
        self.assertEqual(restored.hot, [])

    def test_failed_save_keeps_existing_selection(self):
        self.bank.apply(change([[0,2]]))
        with patch.object(self.bank,'_save',side_effect=OSError('full')):
            with self.assertRaisesRegex(ValueError,'full'):
                self.bank.apply(change([[0,1],[0,2]]))
        self.assertEqual(self.bank.pairs, [[0,2]])
        self.assertEqual(json.loads(self.bank.file.read_bytes())['pairs'], [[0,2]])

    def test_only_cold_routed_experts_receive_read_ahead_once_per_run(self):
        self.bank.apply(change([[0,1]]))
        with patch.object(mem.os, 'posix_fadvise') as advice:
            self.bank.routed(0, 1, [1,2], 2)
            self.bank.routed(0, 2, [1,2], 2)
            self.assertEqual(advice.call_count, 3)
            for args in advice.call_args_list:
                self.assertEqual(args.args[-1], mem.os.POSIX_FADV_WILLNEED)
                self.assertIn(args.args[1]//mem.PAGE, (8,40,72))
            self.bank.trim(final=True)
            advice.reset_mock()
            self.bank.routed(0, 2, [2], 1)
            self.assertEqual(advice.call_count, 3)

    def test_corrupt_profile_does_not_block_load(self):
        self.bank.file.parent.mkdir(parents=True)
        self.bank.file.write_text('{')
        restored = self.make()
        self.assertIn("ignored", restored.warning)
        self.assertEqual(restored.hot, [])

    def test_dynamic_configuration_roundtrip_starts_cold_and_keeps_fixed_selection(self):
        body = change([[0,1]], dynamic_mib=2048)
        self.bank.apply(body)
        before = self.bank.snapshot()
        with patch.object(mem,'retention_limit',return_value=2048*mem.MIB):
            self.bank.routed(0,1,[1,2],2,hits=[0,5,7])
            self.bank.trim(final=True,completed=True)
        self.assertEqual(self.bank.recent.scores,{(0,2):7})
        self.assertEqual(self.bank.snapshot()['locked_bytes'],before['locked_bytes'])
        self.assertEqual(json.loads(self.bank.file.read_bytes()),body)
        self.bank.release()
        reopened = self.make()
        self.assertEqual(reopened.snapshot()['dynamic'],dict(budget_mib=2048,pairs=0,selected_bytes=0))
        self.assertEqual(reopened.hot,self.bank.plan(body)[0])
        reopened.apply(change([[0,1]],dynamic_mib=4096))
        self.assertEqual(reopened.recent.mib,4096)
        reopened.apply(change([[0,1]],dynamic_mib=0))
        self.assertEqual(json.loads(reopened.file.read_bytes()),change([[0,1]]))

    def test_invalid_cache_limit_cannot_replace_the_active_profile(self):
        self.bank.apply(change([[0,1]],dynamic_mib=2048))
        original = self.bank.file.read_bytes()
        for value in (True,False,-1,1024,4097,8193,2048.0,8192.0,'4096',None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.bank.apply(change([[0,2]],dynamic_mib=value))
        self.assertEqual(self.bank.file.read_bytes(),original)
        self.assertEqual(self.bank.pairs,[[0,1]])
        self.assertEqual(self.bank.recent.mib,2048)

    def test_eight_gib_restore_preserves_pinned_selection_and_pressure_fallback(self):
        bank = self.bank
        bank.apply(change([[0,1]], dynamic_mib=8192, warm_start=True))
        locked = bank.snapshot()['locked_bytes']
        self.assertEqual(bank.snapshot()['dynamic_options_mib'], [0,2048,4096,8192])
        bank.routed(0, 1, [1,2], 2)
        bank.trim(final=True, completed=True)
        bank.release()
        with patch.object(mem,'retention_limit',return_value=0):
            restored = self.make()
            self.assertEqual(restored.pairs, [[0,1]])
            self.assertEqual(restored.snapshot()['locked_bytes'], locked)
            self.assertEqual(restored.recent.mib, 8192)
            self.assertFalse(restored.recent.scores)
            self.assertEqual(restored.startup['skipped'], 'memory')

    def test_large_cache_can_persist_more_than_4096_scores_and_round_trip(self):
        scores = {divmod(i, 256): 3.5 for i in range(256, 256+8250)}
        for mib, limit in [(4096,4096), (8192,8192)]:
            with self.subTest(mib=mib):
                count = self.bank._save([[0,1]],1,mib,True,scores)
                self.assertEqual(count,limit)
                rows = json.loads(self.bank.file.read_bytes())['warm_scores']
                seed = mem.warm_seed(rows,mib,[None]*40,256,{(0,1)})
                self.assertEqual(list(seed.current), list(scores)[:limit])
                with self.assertRaises(ValueError):
                    mem.warm_seed(rows+[[39,55,16]],mib,[None]*40,256,{(0,1)})

    def test_warm_start_uses_only_completed_dynamic_scores_and_preserves_pins(self):
        body = change([[0,1]], dynamic_mib=2048)
        bank = self.bank
        bank.apply(body)
        bank.routed(0, 1, [1,2,4], 3, hits=[0,12,2,0,9])
        bank.trim(final=True, completed=True)
        bank.apply(dict(body, warm_start=True))
        saved = bank.file.read_bytes()
        self.assertEqual(json.loads(saved)['warm_scores'], [[0,4,144],[0,2,32]])
        self.assertEqual(bank.file.stat().st_mode & 0o777, 0o600)
        bank.routed(0, 2, [3], 1)
        bank.trim(final=True, completed=False)
        bank.release()
        self.assertEqual(bank.file.read_bytes(), saved)
        with patch.object(mem,'startup_limit',side_effect=lambda n:n):
            restored = self.make()
        self.assertEqual(restored.pairs,[[0,1]])
        self.assertEqual(restored.recent.scores,{(0,4):9,(0,2):2})
        self.assertEqual(restored.snapshot()['warm_start']['restored_pairs'],2)
        self.assertFalse(list(mem.minus(restored.recent.kept,restored.cold)))
        restored.routed(0, 2, [2,3], 2)
        restored.trim(final=True, completed=True)
        self.assertEqual(restored.snapshot()['warm_start']['first_reused'],1)
        self.assertEqual(restored.recent.scores[(0,2)],2)
        restored.apply(dict(body, warm_start=False))
        self.assertEqual(json.loads(restored.file.read_text()),body)
        self.assertFalse(self.make().recent.scores)

    def test_warm_start_does_not_trust_external_scores_or_invalid_saved_rows(self):
        body = change([[0,1]], dynamic_mib=4096, warm_start=True)
        self.bank.apply(dict(body, warm_scores=[[0,3,200]]))
        self.assertFalse(self.bank.recent.scores)
        for rows in ([[0,1,16]], [[0,4,16],[0,4,1]], [[0,999,1]], [[0,3,False]], [[0,4,-1]], 'bad'):
            with self.subTest(rows=rows), patch.object(mem,'hint') as hint:
                self.bank.file.write_text(json.dumps(dict(body, warm_scores=rows)))
                restored = self.make()
                self.assertEqual(restored.pairs,[[0,1]])
                self.assertIn("Warm start skipped",restored.warning)
                self.assertFalse(restored.recent.scores)
                hint.assert_not_called()
                restored.release()
        for invalid in (dict(body, warm_start=1), dict(body,dynamic_mib=0)):
            with self.assertRaises(ValueError):
                self.bank.apply(invalid)

    def test_warm_start_respects_pressure_and_failed_write_keeps_previous_ranking(self):
        bank = self.bank
        bank.apply(change([[0,1]], dynamic_mib=2048, warm_start=True))
        bank.routed(0, 1, [2,3], 2)
        bank.trim(final=True, completed=True)
        saved = bank.file.read_bytes()
        bank.routed(0, 1, [4], 1)
        with patch.object(bank, '_save', side_effect=OSError("disk full")):
            bank.trim(final=True, completed=True)
        self.assertIn("disk full",bank.warning)
        self.assertEqual(bank.file.read_bytes(),saved)
        bank.release()
        with patch.object(mem, 'retention_limit',return_value=0), patch.object(mem,'hint') as hint:
            restored = self.make()
            self.assertFalse(restored.recent.kept)
            self.assertEqual(restored.snapshot()['warm_start']['skipped'],'memory')
            self.assertEqual(restored.file.read_bytes(),saved)
            hint.assert_not_called()

    def test_partial_warm_start_prioritizes_highest_scores_without_changing_the_saved_budget(self):
        body = change([[0,1]], dynamic_mib=2048, warm_start=True)
        bank = self.bank
        bank.apply(body)
        bank.routed(0, 1, [2,3,4], 3, hits=[0,0,1,7,3])
        bank.trim(final=True, completed=True)
        original = bank.file.read_bytes()
        bank.release()
        with patch.object(mem.Residency, '_flags', side_effect=lambda a,b:bytes((b-a)//mem.PAGE)), \
                patch.object(mem, 'startup_limit', return_value=15*mem.PAGE), \
                patch.object(mem, 'hint') as advice:
            restored = self.make()
            self.assertEqual(restored.recent.scores,{(0,3):7})
            self.assertEqual(restored.recent.mib,2048)
            self.assertEqual(restored.file.read_bytes(), original)
            self.assertEqual(advice.call_count,3)
            for args in advice.call_args_list:
                self.assertIn(args.args[1]//mem.PAGE, (12,44,76))

    def test_warm_start_reuses_cached_pages_and_leaves_space_for_other_residents(self):
        body = change([[0,1]], dynamic_mib=2048, warm_start=True)
        bank = self.bank
        bank.apply(body)
        bank.routed(0, 1, [3,5], 2, hits=[0,0,0,8,0,2])
        bank.trim(final=True, completed=True)
        bank.release()
        # Two candidates fit in 30 pages, but 10 pages outside their ranges
        # remain resident even after eviction. Prefer the more frequent pair.
        counts = iter([37*mem.PAGE,25*mem.PAGE])
        def resident(obj, ranges):
            return next(counts) if ranges == obj.cold else mem.size(ranges)
        with patch.object(mem.Residency, '_resident', resident), \
                patch.object(mem.Residency, '_flags', side_effect=lambda a,b:b'\x01'*((b-a)//mem.PAGE)), \
                patch.object(mem, 'retention_limit',return_value=30*mem.PAGE), \
                patch.object(mem, 'startup_limit',return_value=0), patch.object(mem, 'hint') as hint:
            restored = self.make()
            self.assertEqual(restored.recent.scores,{(0,3):8})
            self.assertEqual(restored.snapshot()['warm_start']['saved_pairs'],2)
            self.assertEqual(restored.snapshot()['warm_start']['restored_pairs'],1)
            hint.assert_not_called()

    def test_only_missing_page_runs_are_requested_including_partial_edges(self):
        P = mem.PAGE
        self.assertEqual(list(mem.gaps(5*P, bytes([2,0,3,0,1,0]))),
                         [(5*P,7*P), (8*P,9*P), (10*P,11*P)])
        self.assertFalse(list(mem.gaps(0, b'\x01\x03\xff')))
        self.assertEqual(list(mem.gaps(0, bytes(5))), [(0,5*P)])

    def test_dynamic_prefill_merges_edges_skips_hits_and_refreshes_next_call(self):
        bank = self.bank
        bank.apply(change([[0,1]],dynamic_mib=2048))
        P = mem.PAGE
        def partial(a,b):
            self.assertEqual(b-a,9*P)
            return bytes([1,0,0,1,1,0,1,1,1])
        with patch.object(bank, '_flags', side_effect=partial), patch.object(mem, 'hint') as h:
            bank.routed(0,1,[1,4,3],3)
            bank.routed(0,1,[3,4],2)
            self.assertEqual([x.args[1:] for x in h.call_args_list],
                             [((off+a)*P,(off+b)*P) for off in (12,44,76) for a,b in ((1,3),(5,6))])
        bank.trim(final=True, completed=True)
        self.assertEqual(bank.last['checked_bytes'],27*P)
        self.assertEqual(bank.last['hint_bytes'],9*P)
        with patch.object(bank,'_flags',side_effect=lambda a,b:b'\x01'*((b-a)//P)), patch.object(mem,'hint') as h:
            bank.routed(0,1,[3,4],2)
            h.assert_not_called()

    def test_restore_splits_partial_experts_without_widening_the_selection(self):
        self.bank.apply(change([[0,1]],dynamic_mib=4096,warm_start=True))
        self.bank.routed(0,1,[3],1)
        self.bank.trim(final=True,completed=True)
        self.bank.release()
        P = mem.PAGE
        def flags(a,b):
            return bytes([1,0,1,0,1]) if b-a == 5*P else bytes((b-a)//P)
        with patch.object(mem.Residency,'_flags',side_effect=flags), \
                patch.object(mem,'startup_limit',side_effect=lambda n:n),patch.object(mem,'hint') as h:
            bank = self.make()
            self.assertEqual([x.args[1:] for x in h.call_args_list],
                             [(i*P,(i+1)*P) for i in (13,15,45,47,77,79)])
            self.assertEqual(bank.startup['hint_bytes'],6*P)
            self.assertEqual(bank.startup['hint_runs'],6)

    def test_scan_advice_is_bound_to_matching_profile_and_excludes_all_hot_edges(self):
        bank=self.bank
        bank.apply(change([[0,1]],dynamic_mib=2048,warm_start=True))
        bank.routed(0,1,[3],1)
        bank.trim(final=True,completed=True)
        admission=SimpleNamespace(architecture='qwen4exp',engram=None,artifact_set_sha256=IDENTITY,
            artifact_size=self.file.stat().st_size,
            metadata={'qwen4exp.block_count':'1','qwen4exp.expert_count':'6'})
        with patch.object(mem,'retention_limit',side_effect=lambda n:n):
            evict=mem.scan_discards(self.file,admission)
        self.assertTrue(evict)
        self.assertFalse(list(mem.minus(evict,bank.cold)))
        self.assertEqual(list(mem.minus(evict,bank.recent.kept)),evict)
        admission.engram=True
        self.assertFalse(mem.scan_discards(self.file,admission))
        admission.engram=None
        admission.artifact_set_sha256='0'*64
        self.assertFalse(mem.scan_discards(self.file,admission))

    def test_changing_the_cache_or_pins_invalidates_the_warm_start_list(self):
        body = change([[0,1]], dynamic_mib=2048, warm_start=True)
        for edit in (dict(dynamic_mib=4096), dict(pairs=[[0,2]])):
            with self.subTest(edit=edit):
                self.bank.apply(body)
                self.bank.routed(0, 1, [2], 1)
                self.bank.trim(final=True, completed=True)
                self.assertEqual(self.bank.snapshot()['warm_start']['saved_pairs'],1)
                self.bank.apply(dict(body, **edit))
                self.assertFalse(self.bank.recent.scores)
                self.assertNotIn('warm_scores', json.loads(self.bank.file.read_bytes()))

    def test_cli_warm_start_roundtrip_request(self):
        r = dict(pairs=[[0,2]],budget_mib=1,dynamic=dict(budget_mib=4096),
                 warm_start=dict(enabled=False))
        d = dict(available=True,artifact_set_sha256=IDENTITY,run_id='abc',residency=r)
        with patch.object(cli, 'request',return_value=d) as req, patch.object(cli,'report'):
            self.assertEqual(cli.main(['cache','--warm-start','on']),0)
            self.assertEqual(req.call_args.args[1],dict(change([[0,2]],dynamic_mib=4096,
                             warm_start=True),action='apply',run_id='abc'))
            r['warm_start']['enabled'] = True
            self.assertEqual(cli.main(['cache','--cache-gib','2']),0)
            self.assertTrue(req.call_args.args[1]['warm_start'])
            self.assertEqual(cli.main(['cache','--cache-gib','0']),0)
            self.assertFalse(req.call_args.args[1]['warm_start'])

    def test_cache_ages_routing_hits_and_never_uses_pinned_or_foreign_pages(self):
        bank=self.bank
        bank.apply(change([[0,1]],dynamic_mib=4096))
        budget=15*mem.PAGE
        with patch.object(mem,'retention_limit',return_value=budget), \
                patch.object(bank,'_resident') as resident:
            resident.side_effect=lambda spans: 0 if spans is bank.cold else mem.size(spans)
            for ids,hits,expected in [([1,2,4],[0,20,8,0,3],2),([2,4],[0,0,1,0,6],4)]:
                bank.routed(0,1,ids,len(ids),hits=hits)
                bank.trim(final=True,completed=True)
                self.assertEqual(list(bank.recent.scores),[(0,expected)])
                self.assertLessEqual(mem.size(bank.recent.kept),budget)
                self.assertFalse(list(mem.minus(bank.recent.kept,bank.cold)))
        self.assertEqual(bank.recent.last['reused'],1)
        bank.routed(0,1,[2],1)
        bank.trim(final=True,completed=False)
        self.assertFalse(bank.recent.kept)
        self.assertFalse(bank.recent.current)
        self.assertEqual(bank.recent.mib,4096)

    def test_second_overrun_can_keep_a_smaller_measured_hot_set(self):
        bank = self.bank
        bank.apply(change([[0,1]], dynamic_mib=8192))
        bank.routed(0,1,[2],1)
        limit = 8192*mem.MIB
        with patch.object(mem, 'retention_limit', return_value=limit), \
                patch.object(bank, '_resident', side_effect=[
                    limit+mem.MIB, limit+mem.MIB, limit-1, mem.PAGE]), \
                patch.object(bank.recent, 'choose', wraps=bank.recent.choose) as choose:
            bank.trim(final=True, completed=True)
        targets = [call.args[-1] for call in choose.call_args_list]
        self.assertGreater(targets[0], targets[1])
        self.assertGreater(targets[1], targets[2])
        self.assertLessEqual(bank.cold_bytes,limit)
        self.assertEqual(list(bank.recent.scores),[(0,2)])
        self.assertEqual(bank.recent.last['resident_bytes'],mem.PAGE)
        self.assertEqual(bank.recent.last['trim_retries'],2)

    def test_cache_pressure_disables_retention_and_overflow_falls_back_to_full_trim(self):
        self.bank.apply(change([[0,1]],dynamic_mib=2048))
        self.bank.routed(0,1,[2],1)
        with patch.object(mem,'retention_limit',return_value=0):
            self.bank.trim(final=True,completed=True)
        self.assertFalse(self.bank.recent.scores)
        self.assertEqual(self.bank.recent.last['release_reason'],'memory')
        self.bank.routed(0,1,[2],1)
        with patch.object(mem,'retention_limit',return_value=2048*mem.MIB), \
                patch.object(self.bank,'_resident',side_effect=[2049*mem.MIB]*3+[0]):
            self.bank.trim(final=True,completed=True)
        self.assertFalse(self.bank.recent.scores)
        self.assertEqual(self.bank.recent.last['release_reason'],'over_budget')
        self.assertEqual(self.bank.recent.last['resident_bytes'],0)
        self.assertEqual(self.bank.cold_bytes,0)

    def test_cli_eight_gib_requires_compatible_observer_and_preserves_pins(self):
        r=dict(pairs=[[0,2]],budget_mib=1,dynamic=dict(budget_mib=4096),
               warm_start=dict(enabled=True))
        data=dict(available=True,artifact_set_sha256=IDENTITY,run_id='abc',residency=r)
        with patch.object(cli,'request',return_value=data) as req, patch.object(cli,'report'), \
                patch('sys.stderr',new_callable=io.StringIO):
            self.assertEqual(cli.main(['cache','--cache-gib','8']),1)
            self.assertEqual(req.call_count,1)
            r['dynamic_options_mib']=list(mem.DYNAMIC_MIB)
            self.assertEqual(cli.main(['cache','--cache-gib','8']),0)
            self.assertEqual(req.call_args.args[1],dict(change([[0,2]],dynamic_mib=8192,
                                                           warm_start=True),action='apply',run_id='abc'))

    def test_cli_changes_cache_without_reselecting_experts(self):
        snapshot=dict(available=True,artifact_set_sha256=IDENTITY,run_id='abc',
                      residency=dict(pairs=[[0,2]],budget_mib=1,dynamic=dict(budget_mib=0)))
        with patch.object(cli,'request',return_value=snapshot) as req, patch.object(cli,'report'):
            self.assertEqual(cli.main(['cache','--cache-gib','2']),0)
        self.assertEqual(req.call_args.args[1],dict(change([[0,2]],dynamic_mib=2048),
                                                   action='apply',run_id='abc'))

    def test_request_end_joins_worker_and_discards_predictions(self):
        self.bank.k = 2
        self.bank.apply(change([[0,1]]))
        self.bank.routed(0, 1, [1,2], 2, [1,2,3], 3)
        self.bank.routed(0, 2, [1,4], 2, [1,4,5], 3)
        worker = self.bank.forecast.worker
        self.assertTrue(worker.thread.is_alive())
        self.bank.trim(final=True)
        self.assertFalse(worker.thread.is_alive())
        self.assertIsNone(self.bank.forecast)
        self.assertFalse(self.bank.hinted)
        self.assertEqual(self.bank.snapshot()['decode_stats']['cold_pairs'], 1)
        self.assertEqual(self.bank.snapshot()['locked_bytes'], 15*mem.PAGE)


class ReadAheadTests(unittest.TestCase):
    def test_indexed_decode_filters_gate_worker_and_speculation(self):
        f=self.make()
        f.index=[[f._spans(l,e) for e in range(5)] for l in range(len(f.groups))]
        f.missing=lambda intervals,counts: [(a+4,b) for a,b in intervals if a!=0]
        f.ranks[ahead.LEAD]=(0,1,2)
        with patch.object(ahead,'hint') as h:
            f.decode(0,(0,1),[0],set(),set())
        h.assert_not_called()
        self.assertEqual(f.worker.queue.call_args_list[0].args[1],((68,72),(132,136)))
        self.assertTrue(f.worker.queue.call_args_list[-1].kwargs['speculative'])
        self.assertEqual(f.worker.queue.call_args_list[-1].args[1],((788,792),(852,856),(916,920)))

    def make(self):
        groups = [[(i*256+offset,8) for offset in (0,64,128)] for i in range(8)]
        forecast = ahead.DecodeAhead(-1, groups, 2, 4)
        forecast.accuracy[0] = [14., 20.]
        forecast.worker = Mock()
        forecast.worker.queue.return_value = True
        forecast.worker.resolve.return_value = 'issued'
        return forecast

    def test_forecast_uses_only_preceding_ranks_and_scores_actual_next_route(self):
        f = self.make()
        target = ahead.LEAD
        f.ranks[target] = (2,1,3,4)
        f.decode(0, (0,1), [], set(), set())
        f.worker.queue.assert_called_once_with((target,3), f._spans(target,3), speculative=True)
        self.assertNotIn('spec_hits',f.counts)
        f.decode(target, (3,1,0,2), [], set(), set())
        self.assertEqual(f.counts['spec_hits'], 1)
        self.assertEqual(f.counts['repeat_hits'], 1)
        self.assertEqual(f.counts['alternate_hits'], 1)
        self.assertEqual(f.ranks[target], (3,1,0,2))
        self.assertFalse(f.pending)

    def test_forecast_skips_pinned_and_already_seen_pairs_and_cuts_losses(self):
        f = self.make()
        f.ranks[ahead.LEAD] = (1,2,3,4)
        f.accuracy = [[15.,20.] for _ in range(ahead.EXTRA)]
        f.decode(0,(1,2),[],{(ahead.LEAD,3)}, {(ahead.LEAD,4)})
        f.worker.queue.assert_not_called()
        f.accuracy = [[1.,20.] for _ in range(ahead.EXTRA)]
        f.decode(0,(1,2),[],set(),set())
        f.worker.queue.assert_not_called()
        f.decode(ahead.LEAD,(1,3),[],set(),set())
        self.assertEqual(f.counts['alternate_predictions'],2)
        self.assertEqual(f.counts['alternate_hits'],1)

    def test_late_speculation_cannot_replace_demand(self):
        f = self.make()
        f.worker.resolve.return_value = 'late'
        f.ranks[ahead.LEAD] = (0,1,2)
        f.decode(0,(1,2),[],set(),set())
        with patch.object(ahead, 'hint') as h:
            f.worker.queue.return_value = False
            f.decode(ahead.LEAD,(1,2),[2],set(),set())
        self.assertEqual(f.counts['spec_late'],1)
        self.assertEqual([x.args[1:] for x in h.call_args_list], f._spans(ahead.LEAD,2))

    def test_successful_forecast_never_reissues_the_same_hints(self):
        f = self.make()
        f.ranks[ahead.LEAD] = (1,2,3)
        f.decode(0,(1,2),[],set(),set())
        with patch.object(ahead, 'hint') as h:
            f.decode(ahead.LEAD,(1,3),[3],set(),{(ahead.LEAD,3)})
        h.assert_not_called()
        self.assertEqual(f.counts['spec_reused'],1)
        self.assertEqual(f.counts['cold_hits'],1)

    def test_cold_accuracy_excludes_warm_hits_and_does_not_read_during_warmup(self):
        f = self.make()
        f.accuracy[0] = [8., 8.]
        f.ranks[ahead.LEAD] = (1,2,3,4,5)
        f.decode(0,(0,1),[],set(),set())
        f.worker.queue.assert_not_called()
        f.decode(ahead.LEAD,(3,4),[],{(ahead.LEAD,3)}, {(ahead.LEAD,4)})
        self.assertEqual(f.counts['alternate_hits'],2)
        self.assertEqual(f.counts['cold_predictions'],1)
        self.assertEqual(f.counts['cold_hits'],0)

    def test_unavailable_thread_uses_sync_once_and_never_omits_a_projection(self):
        f = self.make()
        f.worker = None
        with patch.object(ahead, 'Reader', side_effect=RuntimeError()) as launch, \
                patch.object(ahead, 'hint') as h:
            for layer in (0,1):
                f.decode(layer,(1,2),[2],set(),set())
        launch.assert_called_once()
        self.assertEqual(h.call_count,6)
        self.assertEqual(f.finish()['worker_unavailable'],1)

    def test_bounded_queue_prioritizes_demand_and_cancels_pending(self):
        done = threading.Event()
        order = []
        def read(fd,a,b):
            order.append(a)
            if len(order)==2:
                done.set()
        with patch.object(ahead, 'hint', side_effect=read):
            worker = ahead.Reader(-1)
            try:
                with worker.cv:
                    self.assertTrue(worker.queue(1,[(1,2)],speculative=True))
                    self.assertTrue(worker.queue(2,[(2,3)],speculative=False))
                    for i in range(3,17):
                        self.assertTrue(worker.queue(i,[(i,i+1)],speculative=True))
                    self.assertFalse(worker.queue(17,[(17,18)],speculative=True))
                    for i in range(3,17):
                        self.assertEqual(worker.resolve(i), 'late')
                self.assertTrue(done.wait(2))
            finally:
                worker.close()
        self.assertEqual(order,[2,1])
        self.assertFalse(worker.queue(0,[],speculative=False))

    def test_trim_backpressure_releases_each_completed_layer_once(self):
        f = self.make()
        f.worker.trim.return_value = False
        seen = []
        for n in (0,2,2,5):
            f.release_through(n,seen.append)
        self.assertEqual(seen,list(range(5)))


class TraceTests(unittest.TestCase):
    def setUp(self):
        self.data = dict(status='complete', experts=3, layers=2, k=1,
                         prefill=[[1,4,0,2], [0,1,0,1]], decode=[[3,0,1,2], [0,2,2,1]],
                         residency=dict(available=True, page_size=4096, max_mib=512,
                                        layout=[[[0,mem.MIB//2]]]*2))

    def test_separate_layers_phase_and_tail_ids(self):
        self.assertEqual(cli.ranked(self.data,'prefill'), [(0,1,4,5),(0,0,1,5),(1,1,1,1)])
        self.assertEqual(cli.select(self.data,'decode',1), [[0,0],[1,1]])
        self.assertEqual(cli.select(self.data,'all',1), [[0,0],[0,1]])

    def test_automatic_selection_requires_complete_trace(self):
        for flag in (dict(status='running'),dict(status='cancelled'),dict(rejected=1)):
            with self.assertRaises(ValueError):
                cli.select({**self.data,**flag},'all',1)

    def test_capture_terminal_status_and_cleanup_on_error(self):
        m = ExpertMap.__new__(ExpertMap)
        m.lock, m.enabled, m.handle, m._lib, m.residency = threading.Lock(), True, 1, Mock(), Mock()
        m._copy = Mock(return_value=([], 0))
        m.history = Mock()
        with m.capture() as result:
            self.assertEqual(m.status, 'running')
            result['status']='complete'
        self.assertEqual(m.status, 'complete')
        first = m.run_id
        with self.assertRaisesRegex(RuntimeError,'interrupted'):
            with m.capture():
                raise RuntimeError('interrupted')
        self.assertEqual(m.status, 'error')
        self.assertNotEqual(first,m.run_id)
        self.assertEqual(m.residency.trim.call_count, 2)
        m._lib.orbit_map_phase.assert_called_with(1,0)

    def test_memory_hints_do_not_enable_tracking(self):
        m = ExpertMap.__new__(ExpertMap)
        m.lock, m.enabled, m.handle, m._lib, m.residency = threading.Lock(), False, 1, Mock(), Mock()
        m.status = 'idle'
        m.residency.hot = [(0, 1)]
        with m.capture():
            m.phase(1)
            m._lib.orbit_map_phase.assert_called_with(1,9)
            m.phase(2)
            m._lib.orbit_map_phase.assert_called_with(1,10)
        m._lib.orbit_map_reset.assert_not_called()
        self.assertEqual(m.status, 'idle')
        m.residency.hot = []
        m.phase(1)
        m._lib.orbit_map_phase.assert_called_with(1,0)

    def test_profile_rejection_is_visible_to_gui(self):
        error=HTTPError('http://localhost',400,'invalid',{},io.BytesIO(b'{"error":"Budget exceeded"}'))
        with patch.object(gui.urllib.request, 'urlopen',side_effect=error):
            with self.assertRaisesRegex(ValueError,"Budget exceeded"):
                gui.expert_snapshot('http://localhost',change([[0,2]]))

    def test_web_trace_no_tools_restores_previous_tracking_state(self):
        handler=object.__new__(gui.GuiRequestHandler)
        handler._send_json=Mock()
        handler._acquire_workspace=Mock(return_value=True)
        state=SimpleNamespace(backend=SimpleNamespace(base_url='http://localhost:0'),
                              continuation_id=None,busy=Mock())
        events=[]
        def observe_reply(*args, **kwargs):
            state.busy.release.assert_called_once()
            self.assertEqual(events, [None, True, False])
        handler._send_json.side_effect=observe_reply
        def monitor(url,enabled=None):
            events.append(enabled)
            return dict(available=True,enabled=bool(enabled),status='idle')
        with patch.object(gui,'expert_snapshot',side_effect=monitor), patch.object(gui,'LlamaServerBackend') as backend:
            backend.return_value.chat_stream.return_value = SimpleNamespace(content='OK', finish_reason='stop',
                                                                           completion_tokens=1)
            handler._handle_experts(state,dict(prompt='short test', max_tokens=8),run=True)
        self.assertEqual(events,[None,True,False])
        self.assertIsNone(backend.return_value.chat_stream.call_args.kwargs['tools'])
        state.busy.release.assert_called_once()
        self.assertEqual(handler._send_json.call_args.args[0]['answer'],'OK')

    def test_bad_prompt_or_limit_never_takes_workspace(self):
        handler=object.__new__(gui.GuiRequestHandler)
        handler._send_json=Mock()
        handler._acquire_workspace=Mock()
        for data in (dict(prompt=' '),dict(prompt='hello',max_tokens=True),dict(prompt='x',max_tokens=2049)):
            handler._handle_experts(None,data,run=True)
            self.assertEqual(handler._send_json.call_args.kwargs['status'],400)
        handler._acquire_workspace.assert_not_called()


class PredictionTests(unittest.TestCase):
    def make(self):
        from gui.experts.expert_history import History
        return History(1,3,1)

    def test_tail_ids_do_not_enter_predictions(self):
        h=self.make()
        for _ in range(2):
            h.record([0,5,0,2, 0,0,7,1])
        self.assertEqual(h.recommend('prefill',[1,1,1],1)['pairs'],[[0,1]])
        self.assertEqual(h.recommend('decode',[1,1,1],1)['pairs'],[[0,2]])
        self.assertEqual(h.recommend('all',[1,1,1],1)['checks'],0)

    def test_no_future_leakage_and_prediction_is_not_pinning(self):
        h=self.make()
        for v in ([9,0,0],[1,0,0],[0,20,0]):
            h.record(v+[0,0,0,0,0])
        proposal=h.recommend('all',[1,1,1],1)
        self.assertEqual(proposal['checks'],1)
        self.assertEqual(proposal['coverage'],0)
        self.assertEqual(proposal['used'],0)
        self.assertEqual(proposal['last_only'],0)
        self.assertEqual(len(h.runs),3)

    def test_limits_history_and_uses_page_cost(self):
        h=self.make()
        for _ in range(20):
            h.record([5,4,0,0,0,0,0,0])
        self.assertEqual(len(h.runs),16)
        p=h.recommend('all',[2,1,1],2)
        self.assertEqual(p['pairs'],[[0,1]])
        self.assertAlmostEqual(p['coverage'],4/9)
        self.assertEqual(p['used'],14)
        with self.assertRaises(ValueError):
            h.recommend('decode',[2,1,1],2)

    def test_recent_use_overrides_an_obsolete_workload(self):
        h=self.make()
        for i in range(16):
            h.record(([1000,0,0] if i<8 else [0,1,0])+[0,0,0,0,0])
        self.assertEqual(h.recommend('prefill',[1,1,1],1)['pairs'],[[0,1]])
