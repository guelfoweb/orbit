"""Display provenance without new evidence grants or inference rewrites."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import tempfile
import unittest
from unittest.mock import patch
import gui.server as gui
from gui.source_links import current_source_links, clean_source_links, safe_source_url
from orbit.runtime.evidence import EvidenceStore

SEARCH = ('web_search_results: true\nquery: sample\nprovider: test\nresults:\n'
          '1. title: Example source\n   url: https://example.org/source\n'
          '   snippet: Page body says https://not-a-source.example/ .\n')
FETCH = ('url_fetch: true\nstatus: ok\nurl: https://example.org/old\n'
         'final_url: https://example.org/final\nhttp_status: 200\ntitle: Source title\n'
         'text:\nfinal_url: https://not-a-header.example/\n')

class SourceLinkTests(unittest.TestCase):
    def test_search_results_can_be_shown_independently_of_citations(self):
        from gui.source_links import clean_search_results, search_result_links
        raw = ('web_search_results: true\nquery: topic\nprovider: purili\nresults:\n'
               '1. title: First source\n   url: https://example.test/article\n   snippet: result\n'
               '2. title: Unsafe\n   url: javascript:alert(1)\n   snippet: result')
        self.assertEqual(search_result_links(raw), [dict(url='https://example.test/article', title='First source')])
        self.assertEqual(search_result_links('error: provider did not return results'), [])
        self.assertEqual(clean_search_results([{'url': 'https://example.test\\@elsewhere.test', 'title': 'Unsafe'}]), [])

    def fixture(self, root, raw=SEARCH, tool='web_search', turn='current'):
        store = EvidenceStore(Path(root)/'evidence')
        record = store.add(tool, raw, metadata={'user_turn_id':turn,'tool_call_id':'owned-call','produced_by_phase':'tool_call'})
        runtime = SimpleNamespace(evidence_store=store,current_user_turn_id='current')
        return store, record, runtime

    def test_exact_current_search_and_fetch_headers_only(self):
        with tempfile.TemporaryDirectory() as root:
            store, record, runtime = self.fixture(root)
            links = current_source_links(runtime, '['+record.evidence_id+']')
            self.assertEqual(links[record.evidence_id]['links'],[dict(url='https://example.org/source',title='Example source')])
            record = store.add('fetch_url', FETCH,metadata={'user_turn_id':'current','tool_call_id':'next-call','produced_by_phase':'tool_call'})
            links = current_source_links(runtime, record.evidence_id)
            self.assertEqual(links[record.evidence_id]['links'],[dict(url='https://example.org/final',title='Source title')])

    def test_foreign_unknown_long_and_unnamed_are_not_granted(self):
        with tempfile.TemporaryDirectory() as root:
            store, record, runtime = self.fixture(root, turn='old')
            self.assertEqual(current_source_links(runtime,record.evidence_id),{})
            long = store.add('web_search',SEARCH+'x'*1300,metadata={'user_turn_id':'current','tool_call_id':'long','produced_by_phase':'tool_call'})
            self.assertEqual(current_source_links(runtime,long.evidence_id),{})
            self.assertEqual(current_source_links(runtime,'ev_000000000000_0000000000000000'),{})
            self.assertEqual(current_source_links(runtime,'No citation requested.'),{})

    def test_failed_reattest_and_digest_mismatch_fail_closed(self):
        with tempfile.TemporaryDirectory() as root:
            store, record, runtime = self.fixture(root)
            with patch.object(store,'reattest_exact',return_value=None):
                self.assertEqual(current_source_links(runtime,record.evidence_id),{})
            with patch.object(store,'reattest_exact',return_value='different observed bytes'):
                self.assertEqual(current_source_links(runtime,record.evidence_id),{})

    def test_unsafe_or_failed_fetch_has_no_web_link(self):
        for raw in (FETCH.replace('https://example.org/final','javascript:alert(1)'), FETCH.replace('status: ok','status: error')):
            with self.subTest(raw=raw),tempfile.TemporaryDirectory() as root:
                _, record, runtime = self.fixture(root,raw,'fetch_url')
                sources = current_source_links(runtime, record.evidence_id)
                if 'status: error' in raw:
                    self.assertNotIn(record.evidence_id, sources)
                else:
                    self.assertEqual(sources[record.evidence_id]['links'], [])
        for url in ('javascript:alert(1)','https://user:secret@example.org/','https://example.org:bad/','https://example.org/\npoison','//example.org/'):
            self.assertIsNone(safe_source_url(url))

    def test_saved_maps_validate_again_and_bind_complete_history(self):
        with tempfile.TemporaryDirectory() as root:
            _, record, runtime = self.fixture(root)
            messages=[dict(role='user',content='Question'),dict(role='assistant',content=record.evidence_id)]
            key=list(gui._message_metric_keys(messages))[-1]
            metric=dict(elapsed=1,source_links=current_source_links(runtime,record.evidence_id))
            path=Path(root)/'metrics.json';path.write_text(json.dumps({key:metric}))
            state=SimpleNamespace(answer_metrics={},_metrics_path=lambda:path)
            gui.GuiState._load_answer_metrics(state)
            view=gui._view_messages(messages,state.answer_metrics)
            self.assertEqual(view[-1]['metrics']['source_links'],metric['source_links'])
            changed=[dict(role='user',content='Another question'),messages[-1]]
            self.assertNotIn('metrics',gui._view_messages(changed,state.answer_metrics)[-1])
            metric['source_links'][record.evidence_id]['links'][0]['url']='javascript:alert(1)'
            path.write_text(json.dumps({key:metric}));gui.GuiState._load_answer_metrics(state)
            self.assertEqual(state.answer_metrics[key]['source_links'],{})

    def test_note_is_owned_observation_not_a_new_source_url(self):
        with tempfile.TemporaryDirectory() as root:
            _, record, runtime=self.fixture(root,'literal output\n','exec_shell_full_command')
            self.assertEqual(current_source_links(runtime,record.evidence_id)[record.evidence_id]['links'],[])
        self.assertEqual(current_source_links(SimpleNamespace(),'hello'),{})
        self.assertEqual(clean_source_links({'unknown':{'links':[]}}),{})

if __name__=='__main__':unittest.main()
