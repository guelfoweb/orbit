"""Read and verify an existing operator-owned local runtime snapshot."""
from pathlib import Path
import hashlib
import json
import os

MODEL_ID = "inkling2-mini-ud-iq2-xxs"
DEFAULT_ROOT = Path(__file__).resolve().parent / ".runtime" / "inkling-iq2-files-web-v35"
ACTIVE_ROOT = DEFAULT_ROOT.with_name("shared-current")


def runtime_environment(root, manifest):
    root = Path(root).resolve()
    env = {"ORBIT_LOCAL_RUNTIME_ROOT": str(root)}
    for variable, key in (
        ("ORBIT_NATIVE_WEB_SEARCH_TOOL", "native_web_search_tool"),
        ("ORBIT_WEB_INDEXED_PREVIEW", "native_web_indexed_preview"),
        ("ORBIT_COMPACT_FILE_ANSWER", "compact_file_answer"),
    ):
        env[variable] = "1" if manifest.get(key) is True else "0"
    if manifest.get("iq1s_short_chat_checkpoint") == 128:
        env["ORBIT_IQ1_SHORT_CHAT_PREFIX"] = os.environ.get("ORBIT_IQ1_SHORT_CHAT_PREFIX") or "1"
    if manifest.get("private_model_registry") == "model_registry.private.json":
        env["ORBIT_PRIVATE_MODEL_REGISTRY"] = str(root / "model_registry.private.json")
    return env


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root):
    root = Path(root).expanduser().resolve()
    try:
        manifest = json.loads((root / "RUNTIME.json").read_text())
    except (OSError, ValueError) as exc:
        raise RuntimeError("Unreadable or invalid GUI runtime manifest") from exc
    if not isinstance(manifest, dict) or type(manifest.get("version")) is not int or manifest.get("version") != 2 or manifest.get("model_id") != MODEL_ID or manifest.get("artifact_verification_mode") != "owned-v1":
        raise RuntimeError("Unsupported GUI runtime manifest")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise RuntimeError("Empty GUI runtime manifest")
    if any(not isinstance(name, str) or not isinstance(value, str) for name,value in files.items()):
        raise RuntimeError("Invalid GUI runtime file inventory")
    actual = {str(p.relative_to(root)) for p in root.rglob("*")
              if p.is_file() and not p.is_symlink() and "__pycache__" not in p.parts
              and p.name != "RUNTIME.json"}
    if actual != set(files):
        raise RuntimeError("GUI runtime file inventory changed")
    links = {str(p.relative_to(root)): str(p.readlink()) for p in root.rglob("*") if p.is_symlink()}
    if links != manifest.get("links", {}):
        raise RuntimeError("GUI runtime link inventory changed")
    for name, expected in files.items():
        path = root / name
        if not path.resolve().is_relative_to(root) or sha(path) != expected:
            raise RuntimeError(f"GUI runtime identity mismatch: {name}")
    return manifest
