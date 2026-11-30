import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from orbit.backend import ChatResult
from orbit.runtime import ChatRuntime
from orbit.runtime.tool_backends import HybridToolExecutor
from orbit.runtime.tools import default_tool_names
from orbit.terminal.tool_mode import allowed_tool_names_for_spec, normalize_tool_spec


SEARCH_RESULTS = (
    "web_search_results: true\nquery: example documentation\nresults:\n"
    "1. title: Example documentation\n   url: https://example.org/docs\n   snippet: A scoped lookup."
)


def _call(name, **arguments):
    return {"id": f"call-{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def _result(text="", *, calls=()):
    return ChatResult(text, "fixture", "tool_calls" if calls else "stop", list(calls), 20, 8, 0, None, None)


class _Backend:
    thinking = False
    reasoning_effort = None

    def __init__(self, *results, native=True):
        self.results = iter(results)
        self.calls = []
        self.native = native

    def supports_native_auto_tools(self):
        return self.native

    def chat(self, messages, **options):
        self.calls.append((messages, options))
        return next(self.results)

    def chat_stream(self, messages, **options):
        return self.chat(messages, **options)


def _write_pdf(path):
    contents = b"BT /F1 12 Tf 20 60 Td (PDF-CODE-9017) Tj ET"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Count 1 /Kids [3 0 R] >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 100] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(contents)).encode() + b" >>\nstream\n" + contents + b"\nendstream",
    ]
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = []
    for index, obj in enumerate(objects, 1):
        offsets.append(len(pdf))
        pdf.extend(f"{index} 0 obj\n".encode() + obj + b"\nendobj\n")
    xref = len(pdf)
    pdf.extend(b"xref\n0 6\n0000000000 65535 f \n")
    for offset in offsets:
        pdf.extend(f"{offset:010d} 00000 n \n".encode())
    pdf.extend(f"trailer\n<< /Root 1 0 R /Size 6 >>\nstartxref\n{xref}\n%%EOF\n".encode())
    path.write_bytes(pdf)


def _write_docx(path):
    with ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml", (
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            '<w:body><w:p><w:r><w:t>DOCX-CODE-1742</w:t></w:r></w:p></w:body></w:document>'
        ))


class IndependentToolTests(unittest.TestCase):
    def test_exact_explicit_selection_preserves_defaults(self):
        self.assertEqual(allowed_tool_names_for_spec("on"), default_tool_names())
        spec = normalize_tool_spec("read_file, web_search")
        self.assertEqual(allowed_tool_names_for_spec(spec), ("web_search", "read_file"))
        for invalid in ("web_search,on", "web_search,web_search", "read_file,", "verify_artifact"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                normalize_tool_spec(invalid)

    def test_search_has_no_shell_or_fetch_permission(self):
        with TemporaryDirectory() as tmp, patch("orbit.runtime.tools.search_web", return_value=SEARCH_RESULTS) as search:
            executor = HybridToolExecutor(backend=None, workdir=Path(tmp), allowed_tool_names=("web_search",))
            self.assertEqual([entry["function"]["name"] for entry in executor.tool_definitions()], ["web_search"])
            for name, arguments in [("exec_shell_full_command", {"command": "pwd"}),
                                    ("fetch_url", {"url": "https://example.org"}),
                                    ("read_file", {"path": "notes.txt"})]:
                denied = executor.execute(name, arguments, chunk_budget=None)
                self.assertEqual(denied.terminal_outcome, "rejected_permission")
            malformed = executor.execute("web_search", {"query": "\ud800"}, chunk_budget=None)
            self.assertEqual(malformed.terminal_outcome, "rejected_guardrail")
            result = executor.execute("web_search", {"query": "example\n documentation"}, chunk_budget=None)
            self.assertEqual(result.result.content, SEARCH_RESULTS)
            search.assert_called_once_with("example documentation")

    def test_read_only_scope_reads_nested_text_and_docx(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            nested = root / "staff docs"
            nested.mkdir()
            (nested / "meeting notes.txt").write_text("TEXT-CODE-1354\nSecond line.\n")
            _write_docx(nested / "meeting notes.docx")
            reader = HybridToolExecutor(backend=None, workdir=root, allowed_tool_names=("read_file",))
            for suffix, code in (("txt", "TEXT-CODE-1354"), ("docx", "DOCX-CODE-1742")):
                result = reader.execute("read_file", {"path": f"staff docs/meeting notes.{suffix}"}, chunk_budget=None)
                self.assertEqual(result.terminal_outcome, "executed")
                self.assertIn(code, result.result.content)
                self.assertIn("coverage: complete", result.result.content)
            self.assertEqual(
                reader.execute("write_artifact", {"path": "blocked.txt"}, chunk_budget=None).terminal_outcome,
                "rejected_permission",
            )
            self.assertFalse((root / "blocked.txt").exists())

    @unittest.skipUnless(shutil.which("pdftotext"), "PDF extraction requires pdftotext")
    def test_pdf_is_read_from_a_confined_snapshot(self):
        with TemporaryDirectory() as tmp, TemporaryDirectory() as outside:
            root = Path(tmp)
            _write_pdf(root / "meeting notes.pdf")
            _write_pdf(Path(outside) / "outside.pdf")
            (root / "escape.pdf").symlink_to(Path(outside) / "outside.pdf")
            reader = HybridToolExecutor(backend=None, workdir=root, allowed_tool_names=("read_file",))
            result = reader.execute("read_file", {"path": "meeting notes.pdf"}, chunk_budget=None)
            self.assertIn("PDF-CODE-9017", result.result.content)
            for path in ("escape.pdf", str(Path(outside) / "outside.pdf")):
                result = reader.execute("read_file", {"path": path}, chunk_budget=None)
                self.assertEqual(result.terminal_outcome, "rejected_guardrail")
                self.assertNotIn("PDF-CODE", result.result.content)

    def test_direct_search_and_fetch_work_with_native_auto(self):
        backend = _Backend(
            _result(calls=[_call("web_search", query="example documentation")]),
            _result(calls=[_call("fetch_url", url="https://example.org/docs")]),
            _result("The requested documentation is available."),
        )
        page = "url_fetch: true\nstatus: ok\ntext:\nThe requested documentation is available."
        with (
            TemporaryDirectory() as tmp,
            patch("orbit.runtime.tools.search_web", return_value=SEARCH_RESULTS) as search,
            patch("orbit.runtime.tools.execute_fetch_url", return_value=page) as fetch,
        ):
            answer = ChatRuntime(backend, evidence_root=Path(tmp) / "evidence").ask_auto(
                "Find the example documentation.", workdir=tmp, temperature=0, max_tokens=512,
                allowed_tool_names=("web_search", "fetch_url"), allow_workspace_media=False,
            )
        self.assertEqual(answer.content, "The requested documentation is available.")
        search.assert_called_once_with("example documentation")
        fetch.assert_called_once_with({"url": "https://example.org/docs"})
        for _, options in backend.calls[:2]:
            self.assertEqual({tool["function"]["name"] for tool in options["tools"]}, {"web_search", "fetch_url"})

    def test_legacy_router_admits_only_the_selected_named_reader(self):
        route = json.dumps({"tool": "read_file", "arguments": {"path": "brief.txt"}})
        backend = _Backend(_result(route), _result("The report says TANGERINE-27."), native=False)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "brief.txt").write_text("TANGERINE-27\n")
            answer = ChatRuntime(backend, evidence_root=root / "evidence").ask_auto(
                "What does brief.txt say?", workdir=root, temperature=0, max_tokens=512,
                allowed_tool_names=("read_file",), allow_workspace_media=False, on_progress=lambda _: None,
            )
        self.assertIn("TANGERINE-27", answer.content)
        self.assertIn("TANGERINE-27", str(backend.calls[-1][0]))
        self.assertGreater(backend.calls[0][1]["max_tokens"], 64)

    def test_legacy_router_cannot_open_analysis_without_terminal_permission(self):
        route = json.dumps({"route": "ANALYSIS", "artifact": "brief.txt"})
        backend = _Backend(_result(route), native=False)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "brief.txt").write_text("TANGERINE-27\n")
            runtime = ChatRuntime(backend, evidence_root=root / "evidence")
            answer = runtime.ask_auto(
                "Analyze brief.txt.", workdir=root, temperature=0, max_tokens=512,
                allowed_tool_names=("read_file",), allow_workspace_media=False,
            )
        self.assertEqual(answer.finish_reason, "unsupported_command")
        self.assertIsNone(runtime.last_analysis_request)
        self.assertEqual(len(backend.calls), 1)

    def test_reader_pages_single_line_files_and_bounds_invalid_paths_and_cursors(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            filename = "minified.json"
            (root / filename).write_text(json.dumps({"text": "é" * 70_000}, ensure_ascii=False))
            reader = HybridToolExecutor(backend=None, workdir=root, allowed_tool_names=("read_file",))
            first = reader.execute("read_file", {"path": filename}, chunk_budget=None)
            self.assertEqual(first.terminal_outcome, "executed")
            self.assertIn("coverage: partial", first.result.content)
            cursor = next(line.removeprefix("next_cursor: ") for line in first.result.content.splitlines()
                          if line.startswith("next_cursor: "))
            second = reader.execute("read_file", {"path": filename, "cursor": cursor}, chunk_budget=None)
            self.assertEqual(second.terminal_outcome, "executed")
            self.assertTrue(second.result.content.split("\ncontent:\n", 1)[1].startswith("é"))
            (root / filename).write_text("{}")
            changed = reader.execute("read_file", {"path": filename, "cursor": cursor}, chunk_budget=None)
            self.assertIn("file changed", changed.result.content)

            for arguments in ({"path": "~unresolved-custom-workspace-user/test.txt"},
                              {"path": filename, "cursor": "r1:" + "a" * 64 + ":" + "9" * 5000}):
                with self.subTest(path=arguments["path"]):
                    invalid = reader.execute("read_file", arguments, chunk_budget=None)
                    self.assertEqual(invalid.terminal_outcome, "rejected_guardrail")
