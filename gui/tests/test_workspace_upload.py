import base64
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from gui.workspace_upload import AttachmentTooLarge, MAX_DOCUMENT_ATTACHMENT_BYTES, import_document, import_document_stream


class WorkspaceUploadTests(unittest.TestCase):
    def test_same_name_uploads_keep_exact_bytes_in_separate_paths(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first = b"meeting at 09:15\r\n"
            second = b"meeting at 10:45\n"
            documents = [import_document(root, "team notes.txt", base64.b64encode(data).decode())
                         for data in (first, second)]
            first_path, second_path = (root / item["path"] for item in documents)
            self.assertNotEqual(first_path, second_path)
            self.assertEqual(first_path.read_bytes(), first)
            self.assertEqual(second_path.read_bytes(), second)

    def test_rejects_traversal_binary_text_and_invalid_base64(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name, encoded in (("../notes.txt", "YQ=="), ("notes.txt", "AA=="),
                                  ("notes.txt", "%%%"), ("notes.pdf", "YQ==")):
                with self.subTest(name=name, encoded=encoded), self.assertRaises(ValueError):
                    import_document(root, name, encoded)
            self.assertFalse((root / "attachments").exists())

    def test_attachment_root_cannot_redirect_writes(self):
        with TemporaryDirectory() as directory, TemporaryDirectory() as destination:
            root = Path(directory)
            (root / "attachments").symlink_to(destination)
            with self.assertRaises(ValueError):
                import_document(root, "notes.txt", "YQ==")
            self.assertEqual(list(Path(destination).iterdir()), [])

    def test_large_binary_upload_is_streamed_and_preserves_bytes(self):
        class BoundedStream(BytesIO):
            def read(self, size=-1):
                if not 0 < size <= 64 * 1024:
                    raise AssertionError("document read must remain bounded")
                return super().read(size)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            original = b"%PDF-1.7\n" + b"x" * 2**20
            uploaded = import_document_stream(root, "Large file.pdf", BoundedStream(original), len(original))
            self.assertEqual((root / uploaded["path"]).read_bytes(), original)

    def test_interrupted_document_removes_partial_output(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            partial = b"PK\x03\x04" + b"x" * 64 * 1024
            with self.assertRaisesRegex(ValueError, "entire file"):
                import_document_stream(root, "report.docx", BytesIO(partial), len(partial) + 1)
            self.assertEqual(list((root / "attachments").iterdir()), [])

    def test_document_limit_is_checked_before_reading(self):
        with self.assertRaises(AttachmentTooLarge):
            import_document_stream(Path("."), "report.docx", BytesIO(), MAX_DOCUMENT_ATTACHMENT_BYTES + 1)
