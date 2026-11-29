from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from tests.test_download_reliability import Response

from orbit.native_llama.model_download import (
    download_all_for_repo,
    DownloadRequest,
    download_model,
    huggingface_resolve_url,
    parse_huggingface_spec,
)
from orbit.native_llama.model_registry import (
    default_models_dir,
    find_project_root,
)


class NativeModelDownloadTests(unittest.TestCase):
    def test_project_root_models_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src/orbit").mkdir(parents=True)
            (root / "pyproject.toml").write_text("[project]\nname='orbit'\n", encoding="utf-8")

            self.assertEqual(find_project_root(root / "src"), root)
            self.assertEqual(default_models_dir(root / "src"), root / "models")

    def test_user_cache_models_dir_when_no_project_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(default_models_dir(Path(tmp)).name, "models")
            self.assertIn(".cache/orbit", str(default_models_dir(Path(tmp))))

    def test_parse_repo_uses_manifest_default_file(self) -> None:
        request = parse_huggingface_spec("ggml-org/gemma-4-26B-A4B-it-GGUF")

        self.assertEqual(request.repo, "ggml-org/gemma-4-26B-A4B-it-GGUF")
        self.assertEqual(request.file, "gemma-4-26B-A4B-it-Q4_0.gguf")

    def test_parse_qwen_repos_use_verified_manifest_files(self) -> None:
        qwen36 = parse_huggingface_spec("ggml-org/Qwen3.6-35B-A3B-GGUF")
        coder = parse_huggingface_spec("unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF")

        self.assertEqual(qwen36.file, "Qwen3.6-35B-A3B-Q4_K_M.gguf")
        self.assertEqual(coder.file, "Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf")

    def test_inkling_variants_use_explicit_pinned_downloads(self) -> None:
        repo = "unsloth/Inkling-2-Mini-GGUF"
        revision = "8078d149286eec7193795413b9e0643da6d11fa1"
        self.assertEqual(parse_huggingface_spec(repo).file, "Inkling-2-Mini-UD-Q4_K_M.gguf")
        for quantization in ("IQ1_S", "IQ2_XXS"):
            with self.subTest(quantization=quantization):
                name = f"Inkling-2-Mini-UD-{quantization}.gguf"
                request = parse_huggingface_spec(f"{repo}/{name}")
                self.assertEqual(request.file, name)
                self.assertEqual(
                    huggingface_resolve_url(request),
                    f"https://huggingface.co/{repo}/resolve/{revision}/Mainline_Support/{name}_file",
                )

    def test_parse_repo_with_mmproj_preference_uses_manifest_projector(self) -> None:
        request = parse_huggingface_spec("ggml-org/gemma-4-26B-A4B-it-GGUF", prefer="mmproj")

        self.assertEqual(request.repo, "ggml-org/gemma-4-26B-A4B-it-GGUF")
        self.assertEqual(request.file, "mmproj-gemma-4-26B-A4B-it-Q8_0.gguf")

    def test_parse_explicit_gguf_file(self) -> None:
        request = parse_huggingface_spec("ggml-org/gemma-4-26B-A4B-it-GGUF/mtp-gemma-4-26B-A4B-it-Q4_0.gguf")

        self.assertEqual(request.repo, "ggml-org/gemma-4-26B-A4B-it-GGUF")
        self.assertEqual(request.file, "mtp-gemma-4-26B-A4B-it-Q4_0.gguf")

    def test_huggingface_url(self) -> None:
        url = huggingface_resolve_url(DownloadRequest(repo="owner/repo", file="dir/model.gguf"))

        self.assertEqual(url, "https://huggingface.co/owner/repo/resolve/main/dir/model.gguf")

    def test_existing_file_is_not_downloaded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp) / "models"
            path = models_dir / "owner--repo" / "model.gguf"
            path.parent.mkdir(parents=True)
            path.write_text("already here", encoding="utf-8")
            calls: list[str] = []

            result = download_model(
                "owner/repo/model.gguf",
                models_dir=models_dir,
                opener=lambda request, timeout: calls.append(request.full_url),
            )

        self.assertEqual(result.path, path)
        self.assertFalse(result.downloaded)
        self.assertEqual(calls, [])

    def test_download_writes_to_models_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp) / "models"

            def opener(request, timeout):
                return Response(f"downloaded from {request.full_url}".encode())

            result = download_model("owner/repo/path/model.gguf", models_dir=models_dir, opener=opener)

            self.assertTrue(result.downloaded)
            self.assertEqual(result.path, models_dir / "owner--repo" / "path/model.gguf")
            self.assertIn("downloaded from https://huggingface.co/owner/repo/resolve/main/path/model.gguf", result.path.read_text(encoding="utf-8"))

    def test_interrupted_download_preserves_partial_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp) / "models"

            def progress(written, total):
                if written:
                    raise KeyboardInterrupt

            with self.assertRaises(KeyboardInterrupt):
                download_model("owner/repo/model.gguf", models_dir=models_dir,
                               opener=lambda *a, **k: Response(b"partial"), progress=progress)
            destination = models_dir / "owner--repo" / "model.gguf"
            self.assertFalse(destination.exists())
            self.assertEqual(destination.with_name("model.gguf.part").read_bytes(), b"partial")

    def test_download_reports_actual_total_byte_progress(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            progress = []
            download_model("owner/repo/model.gguf", models_dir=Path(tmp),
                opener=lambda *a, **k: Response(b"x" * 100),
                progress=lambda downloaded, total: progress.append((downloaded, total)))
        self.assertEqual(progress, [(0, 100), (100, 100)])

    def test_download_mmproj_from_repo_uses_projector_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp) / "models"

            def opener(request, timeout):
                return Response(f"downloaded from {request.full_url}".encode())

            result = download_model(
                "ggml-org/gemma-4-26B-A4B-it-GGUF",
                models_dir=models_dir,
                prefer="mmproj",
                opener=opener,
            )

            self.assertTrue(result.downloaded)
            self.assertEqual(
                result.path,
                models_dir / "ggml-org--gemma-4-26B-A4B-it-GGUF" / "mmproj-gemma-4-26B-A4B-it-Q8_0.gguf",
            )

    def test_download_all_for_repo_downloads_target_mmproj_and_mtp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp) / "models"
            seen: list[str] = []

            def opener(request, timeout):
                seen.append(request.full_url)
                return Response(b"ok")

            batch = download_all_for_repo(
                "ggml-org/gemma-4-26B-A4B-it-GGUF",
                models_dir=models_dir,
                opener=opener,
            )

        self.assertEqual(len(batch.results), 3)
        self.assertIn("https://huggingface.co/ggml-org/gemma-4-26B-A4B-it-GGUF/resolve/main/gemma-4-26B-A4B-it-Q4_0.gguf", seen)
        self.assertIn("https://huggingface.co/ggml-org/gemma-4-26B-A4B-it-GGUF/resolve/main/mmproj-gemma-4-26B-A4B-it-Q8_0.gguf", seen)
        self.assertIn("https://huggingface.co/ggml-org/gemma-4-26B-A4B-it-GGUF/resolve/main/mtp-gemma-4-26B-A4B-it-Q4_0.gguf", seen)

    def test_parse_repo_without_spec_still_requires_explicit_call_path(self) -> None:
        with self.assertRaises(ValueError):
            parse_huggingface_spec("")


if __name__ == "__main__":
    unittest.main()
