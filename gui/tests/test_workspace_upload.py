import base64
import unittest
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from gui.server import GuiRequestHandler, GuiServer, GuiState, ServerManager
from gui.workspace_upload import (
    AttachmentTooLarge,
    MAX_DIRECTION_BYTES,
    MAX_DOCUMENT_ATTACHMENT_BYTES,
    import_direction_stream,
    import_document,
    import_document_stream,
)
from orbit.native_llama.directional_steering import build_bank


class WorkspaceUploadTests(unittest.TestCase):
    def test_attachment_endpoint_respects_tool_selection(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manager = ServerManager(base_url="http://127.0.0.1:15321", manages=False)
            state = GuiState(base_url=manager.base_url, workdir=root, manager=manager)
            server = GuiServer(("127.0.0.1", 0), state)
            responses = []

            class ObserveUpload(GuiRequestHandler):
                def _send_json(self, payload, status=200):
                    if self.path == "/api/attachments":
                        responses.append((status, state.busy.locked()))
                    super()._send_json(payload, status)

            server.RequestHandlerClass = ObserveUpload
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            url = f"http://127.0.0.1:{server.server_address[1]}"
            headers = {"X-Orbit-Gui": "1", "Content-Type": "application/json"}

            def post(path, payload):
                return urlopen(Request(url + path, json.dumps(payload).encode(), headers), timeout=3)

            payload = {"name": "notes.txt", "content": base64.b64encode(b"demo").decode()}
            try:
                for settings in ({"tools": "off"}, {"tools": "custom", "selected_tools": ["web_search"]},
                                 {"tools": "custom", "selected_tools": ["exec_shell_full_command"]}):
                    with post("/api/settings", settings) as response:
                        current = json.load(response)["settings"]
                    self.assertEqual(current["tools"], settings["tools"])
                    self.assertEqual(current["selected_tools"], settings.get("selected_tools", []))
                    with self.assertRaises(HTTPError) as error:
                        post("/api/attachments", payload)
                    self.assertEqual(error.exception.code, 403)
                    self.assertFalse((root / "attachments").exists())
                with post("/api/settings", {"tools": "custom", "selected_tools": ["read_file"]}):
                    pass
                with post("/api/attachments", payload) as response:
                    document = json.load(response)["attachment"]
                    self.assertEqual(response.status, 201)
                self.assertEqual((root / document["path"]).read_bytes(), b"demo")
                self.assertEqual(responses, [(403, False)] * 3 + [(201, False)])
            finally:
                server.shutdown()
                server.server_close()
                worker.join(3)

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


class DirectionUploadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.valid = build_bank("ffn_out", 48, 2304, [1.0] * (48 * 2304))

    def test_keeps_a_valid_direction_and_accepts_it_as_a_startup_path(self):
        from gui.model_launch import ModelLaunch

        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = import_direction_stream(root, "My custom vector.bin", BytesIO(self.valid), len(self.valid))
            self.assertEqual(item["name"], "My custom vector.bin")
            self.assertEqual((root / item["path"]).read_bytes(), self.valid)
            options = ModelLaunch.parse({"direction_file": item["path"]}, workdir=root,
                                        model_id="inkling2-mini-ud-iq1-s", accelerator="cpu")
            self.assertEqual(options.direction_bytes, self.valid)
            self.assertEqual(options.direction_scale, -0.5)

    def test_invalid_direction_and_graph_shape_are_not_published(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            wrong_graph = build_bank("ffn_out", 1, 2, [1, 2])
            for data in (b"arbitrary payload", wrong_graph):
                with self.subTest(size=len(data)), self.assertRaises(ValueError):
                    import_direction_stream(root, "bad.direction", BytesIO(data), len(data))
            self.assertEqual(list((root / "attachments").iterdir()), [])

    def test_oversized_direction_is_rejected_before_storing(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(AttachmentTooLarge):
                import_direction_stream(root, "big.direction", BytesIO(), MAX_DIRECTION_BYTES + 1)
            self.assertFalse((root / "attachments").exists())

    def test_direction_endpoint_requires_the_gui_header_and_routes_a_real_upload(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manager = ServerManager(base_url="http://127.0.0.1:15321", manages=True)
            manager._server_reachable = lambda: False
            state = GuiState(base_url=manager.base_url, workdir=root, manager=manager)
            server = GuiServer(("127.0.0.1", 0), state)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            url = f"http://127.0.0.1:{server.server_address[1]}/api/model-directions"
            headers = {"Content-Type": "application/octet-stream", "X-Orbit-Filename": "style.direction"}
            try:
                with self.assertRaises(HTTPError) as rejected:
                    urlopen(Request(url, data=self.valid, headers=headers), timeout=5)
                self.assertEqual(rejected.exception.code, 403)
                self.assertFalse((root / "attachments").exists())
                with urlopen(Request(url, data=self.valid, headers={**headers, "X-Orbit-Gui": "1"}), timeout=5) as response:
                    self.assertEqual(response.status, 201)
                    self.assertEqual((root / json.load(response)["attachment"]["path"]).read_bytes(), self.valid)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(5)
