import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from orbit.runtime.shell_guardrails import execute_exec_shell_full_command
from orbit.terminal.command_actions import build_read_action


class DocumentTextTests(unittest.TestCase):
    def setUp(self):
        self.workdir = Path(self.enterContext(TemporaryDirectory()))

    def run_read(self, command):
        return execute_exec_shell_full_command({"command": command}, workdir=self.workdir)

    def test_word_read_and_tail_use_main_text_without_reading_media(self):
        path = self.workdir / "work notes.docx"
        xml = (
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            '<w:body><w:p><w:r><w:t>Opening paragraph</w:t></w:r></w:p>'
            '<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Table entry</w:t></w:r></w:p></w:tc></w:tr></w:tbl>'
            '<w:p><w:r><w:t>Closing paragraph</w:t></w:r></w:p></w:body></w:document>'
        )
        with ZipFile(path, "w") as archive:
            archive.writestr("word/document.xml", xml)
            archive.writestr("word/media/ignore.jpg", b"x" * (2 * 1024 * 1024))
        result = self.run_read("cat './work notes.docx'")
        self.assertIn("docx_text: true\npath: work notes.docx", result)
        self.assertIn(hashlib.sha256(path.read_bytes()).hexdigest(), result)
        self.assertTrue(result.endswith("Opening paragraph\nTable entry\nClosing paragraph"))
        self.assertTrue(self.run_read("tail -n 1 './work notes.docx'").endswith("content:\nClosing paragraph"))
        command = build_read_action('"work notes.docx" Which paragraph comes first?', workdir=self.workdir)
        self.assertTrue(command.needs_model)
        self.assertEqual(command.prompt, "Which paragraph comes first?")
        self.assertEqual(command.evidence.content, result)
        self.assertEqual(self.run_read(command.evidence.arguments["command"]), result)
        display = build_read_action('"work notes.docx"', workdir=self.workdir)
        self.assertFalse(display.needs_model)
        self.assertEqual(display.output, result)

    def test_word_rejects_dtd_and_corrupt_archive(self):
        path = self.workdir / "unsafe.docx"
        path.write_bytes(b"PK\x03\x04")
        self.assertTrue(self.run_read("cat unsafe.docx").startswith("error:"))
        with ZipFile(path, "w") as archive:
            archive.writestr("word/document.xml", "<!DOCTYPE report><report />")
        self.assertTrue(self.run_read("cat unsafe.docx").startswith("error:"))

    def test_long_word_read_retains_both_boundaries_with_explicit_coverage(self):
        path = self.workdir / "long.docx"
        lines = ["Opening value", *["An intermediate paragraph. " * 10] * 30, "Closing value"]
        body = "".join(f"<w:p><w:r><w:t>{line}</w:t></w:r></w:p>" for line in lines)
        with ZipFile(path, "w") as archive:
            archive.writestr("word/document.xml",
                             '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                             f"<w:body>{body}</w:body></w:document>")
        result = self.run_read("cat long.docx")
        self.assertIn("coverage: main-body boundary excerpts", result)
        self.assertIn("content:\nOpening value", result)
        self.assertIn("middle of document omitted", result)
        self.assertTrue(result.endswith("Closing value"))

    def test_direct_pdf_tail_uses_extracted_lines(self):
        (self.workdir / "source material.pdf").write_bytes(b"%PDF-1.7\n")
        with patch("orbit.runtime.shell_guardrails.extract_pdf_text", return_value=("Opening\nClosing\n", "pdftotext")):
            last = self.run_read("tail -n 1 './source material.pdf'")
            first = self.run_read("head -n 1 './source material.pdf'")
        self.assertTrue(last.endswith("content:\nClosing"))
        self.assertTrue(first.endswith("content:\nOpening"))

    def test_pdf_pipeline_head_accepts_the_legacy_count_form(self):
        (self.workdir / "report.pdf").write_bytes(b"%PDF-1.7\n")
        text = "\n".join(f"Line {index:03d}" for index in range(1, 221))
        with patch("orbit.runtime.shell_guardrails.extract_pdf_text", return_value=(text, "pdftotext")):
            legacy = self.run_read("pdftotext report.pdf - | head -200")
            explicit = self.run_read("pdftotext report.pdf - | head -n 200")
            direct = self.run_read("head -200 ./report.pdf")
        self.assertEqual(legacy, explicit)
        self.assertEqual(direct, explicit)
        self.assertTrue(legacy.endswith("Line 200"))

    def test_direct_head_and_tail_default_to_ten_lines(self):
        paragraphs = [f"Line {index:02d}" for index in range(1, 26)]
        body = "".join(f"<w:p><w:r><w:t>{line}</w:t></w:r></w:p>" for line in paragraphs)
        with ZipFile(self.workdir / "report.docx", "w") as archive:
            archive.writestr("word/document.xml",
                             '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                             f"<w:body>{body}</w:body></w:document>")
        (self.workdir / "report.pdf").write_bytes(b"%PDF-1.7\n")
        with patch("orbit.runtime.shell_guardrails.extract_pdf_text",
                   return_value=("\n".join(paragraphs), "pdftotext")):
            for name in ("report.pdf", "report.docx"):
                for tool, selected in (("head", paragraphs[:10]), ("tail", paragraphs[-10:])):
                    with self.subTest(name=name, tool=tool):
                        output = self.run_read(f"{tool} {name}")
                        self.assertEqual(output.partition("\ncontent:\n")[2].splitlines(), selected)
                self.assertTrue(self.run_read(f"head --lines=1 {name}").endswith("content:\nLine 01"))
                empty = self.run_read(f"tail -n 0 {name}").partition("\ncontent:\n")[2]
                self.assertEqual(empty, "(empty PDF text)" if name.endswith(".pdf") else "")

    def test_pdf_alias_must_resolve_to_a_pdf_and_keeps_the_requested_window(self):
        (self.workdir / "plain.txt").write_text("Plain text")
        (self.workdir / "impostor.pdf").symlink_to("plain.txt")
        (self.workdir / "original.pdf").write_bytes(b"%PDF-1.7\n")
        (self.workdir / "alias.pdf").symlink_to("original.pdf")
        with patch("orbit.runtime.shell_guardrails.extract_pdf_text",
                   return_value=("Opening\nClosing", "pdftotext")) as extractor:
            self.assertIn("unsupported PDF file extension", self.run_read("cat impostor.pdf"))
            extractor.assert_not_called()
            self.assertTrue(self.run_read("tail -n 1 alias.pdf").endswith("content:\nClosing"))
