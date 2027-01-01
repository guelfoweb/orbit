#!/usr/bin/env python3
"""Orbit GUI — local web bridge.

A standard-library-only local web UI for Orbit's terminal client. It serves
the static front-end from ``gui/static`` and bridges chat turns to a running
``orbit server`` through the same ``LlamaServerBackend`` / ``ChatRuntime``
the terminal client uses: identical route, tool loop, evidence and streaming
semantics, no reimplementation.

Local-only by design:

- binds 127.0.0.1 (non-loopback hosts are refused);
- validates the ``Host`` header on every request (DNS-rebinding guard);
- requires the custom ``X-Orbit-Gui`` header on every ``/api`` call, so a web
  page opened in the same browser cannot silently drive the model and its
  shell tools: cross-origin fetches cannot carry the custom header without a
  CORS preflight, and this server never answers one.

Model switching restarts the orbit server, because a server binds one model
at load time. With ``--manage-server`` the bridge owns the server subprocess
(starts it, waits for readiness, restarts it on switch, stops it on exit);
without it, the GUI lists models but switching only reports what to do.

Run inside the repository venv:

    . .venv/bin/activate
    python3 gui/server.py --manage-server

The GUI runs from the checkout and shares Orbit's runtime with the terminal.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import os
import tempfile
import json
import queue
import re
import signal
import uuid
import socket
import urllib.parse
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from typing import Any

def _log(message: str) -> None:
    # Request/turn threads must never acquire a buffered stderr lock during
    # interpreter shutdown. Logging is best effort and has no runtime role.
    try:
        os.write(2, (message + "\n").encode("utf-8", errors="replace"))
    except OSError:
        pass


class AdoptedServerError(RuntimeError):
    """The orbit server at the base URL was started outside this GUI.

    The GUI cannot stop a process it did not spawn, and spawning its own
    server would die on the occupied port while the readiness poll would be
    fooled by the foreign server answering — a silent non-switch. Restarting
    is refused honestly instead.
    """


_REPO_ROOT = Path(__file__).resolve().parent.parent
if __package__:
    from .model_launch import ModelLaunch, available_threads, cgroup_memory_budget, cpu_model_memory_error, release_model_pages, steering_supported
    from .runtime_bundle import ACTIVE_ROOT, verify as _verify_runtime, runtime_environment
    from .source_links import current_source_links, clean_source_links, clean_search_results, search_result_links
    from .workspace_upload import AttachmentTooLarge, import_direction_stream, import_document, import_document_stream
else:
    from model_launch import ModelLaunch, available_threads, cgroup_memory_budget, cpu_model_memory_error, release_model_pages, steering_supported
    from runtime_bundle import ACTIVE_ROOT, verify as _verify_runtime, runtime_environment
    from source_links import current_source_links, clean_source_links, clean_search_results, search_result_links
    from workspace_upload import AttachmentTooLarge, import_direction_stream, import_document, import_document_stream
_RUNTIME_ROOT = (os.environ.get("ORBIT_LOCAL_RUNTIME_ROOT") or os.environ.get("ORBIT_GUI_RUNTIME_ROOT")
                 or (str(ACTIVE_ROOT) if ACTIVE_ROOT.is_symlink() else None))
_RUNTIME_MANIFEST = _verify_runtime(Path(_RUNTIME_ROOT)) if _RUNTIME_ROOT else {}
if _RUNTIME_ROOT:
    os.environ.update(runtime_environment(_RUNTIME_ROOT, _RUNTIME_MANIFEST))
else:
    os.environ.pop("ORBIT_PRIVATE_MODEL_REGISTRY", None)
_SRC = (Path(_RUNTIME_ROOT).expanduser().resolve() / "src" if _RUNTIME_ROOT else _REPO_ROOT / "src")
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

if __package__:
    from .model_lab import LAB_DIRECTIONS, MAX_LAB_SCALES, LabDirection, LabDirectionDraft, LabTrace, direction_inspection, goal_review_prompt, goal_verdicts, parse_lab_scales
else:
    from model_lab import LAB_DIRECTIONS, MAX_LAB_SCALES, LabDirection, LabDirectionDraft, LabTrace, direction_inspection, goal_review_prompt, goal_verdicts, parse_lab_scales

from orbit.reasoning import parse_reasoning_effort  # noqa: E402
from orbit.native_llama.lab_activations import DIGEST_ENV, request_digest  # noqa: E402
from orbit.runtime.messages import with_chat_system_prompt  # noqa: E402
from orbit.backend.base import RecoverableBackendError, StreamConsumerAbort  # noqa: E402
from orbit.backend.llama_server import LlamaServerBackend  # noqa: E402
from orbit.runtime import ChatRuntime  # noqa: E402
from orbit.terminal.tool_mode import allowed_tool_names_for_spec  # noqa: E402
from orbit.runtime.context_manager import ContextAdmissionError  # noqa: E402
from orbit.runtime.evidence import EvidenceStore  # noqa: E402
from orbit.runtime.sessions import SessionStore  # noqa: E402
from orbit.terminal.tool_events import (  # noqa: E402
    format_tool_call_event,
    format_tool_result_event,
)
from orbit.runtime.tools import tool_definitions  # noqa: E402
if _RUNTIME_ROOT:
    # Existing operator-owned deployments can still select their sealed profile.
    from orbit.runtime import local_profile
    from orbit.runtime import script_approval
else:
    local_profile = script_approval = None

_SCRIPT_ERRORS = (script_approval.ScriptDeclined, script_approval.ScriptFailed) if script_approval else ()


def workspace_supported(props):
    return bool(script_approval and script_approval.workspace_supported(props))


GUI_HEADER = "X-Orbit-Gui"
GUI_HEADER_VALUE = "1"
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "[::1]"}
_MAX_BODY_BYTES = 1 << 20
_STATIC_DIR = Path(__file__).resolve().parent / "static"
_CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".png": "image/png",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
}

DEFAULT_PORT = 8770
DEFAULT_BASE_URL = "http://127.0.0.1:12120"
_SERVER_READY_TIMEOUT = 600.0  # loading a large GGUF can take minutes


def _wait_for_port_free(base_url: str, *, timeout: float = 30.0) -> None:
    """Block until *base_url* is no longer bound by any process.

    After killing the orbit server the OS keeps the TCP port in
    ``TIME_WAIT`` / ``SOCK_CLOSE_WAIT`` for a few seconds.  A fresh
    bind() would fail with "Address already in use" until the port is
    truly free again.  This helper probes the port and waits for the
    socket to stop accepting connections.
    """
    deadline = time.monotonic() + timeout
    try:
        parsed = urllib.parse.urlparse(base_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 80
    except Exception:
        return
    while time.monotonic() < deadline:
        try:
            import socket as _sock
            s = _sock.socket(_sock.AF_INET, _sock.SOCK_STREAM)
            s.settimeout(0.5)
            result = s.connect_ex((host, port))
            s.close()
            # result != 0 → port not accepting (ECONNREFUSED or similar)
            if result != 0:
                # Give the kernel one extra tick to settle.
                time.sleep(0.2)
                return
        except Exception:
            pass
        time.sleep(0.5)

_THOUGHT_START = "<|channel>thought\n"
_THOUGHT_END = "<channel|>"
IQ1S_TRIAL_ID = "inkling2-mini-ud-iq1-s"
IQ1S_TRIAL_ENABLED = bool(_RUNTIME_ROOT and _RUNTIME_MANIFEST.get("iq1s_cpu_trial") is True)

def expert_snapshot(base_url: str, enabled: bool | dict | None = None) -> dict:
    """Read the observer without joining the server's inference lock."""
    change = isinstance(enabled, dict)
    data = None if enabled is None else json.dumps(enabled if change else {"enabled": enabled}).encode()
    request = urllib.request.Request(base_url.rstrip("/") + "/diagnostics/expert-map", data=data,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=60 if change else 2) as response:
            result = json.loads(response.read(2 * 1024**2))
        if isinstance(result, dict) and result.get("available") is True:
            return result
    except urllib.error.HTTPError as exc:
        if change:
            raise ValueError(json.loads(exc.read(4096)).get('error', 'Profile was not applied')) from exc
    except (OSError, ValueError):
        pass
    if change:
        raise ValueError("Check the loaded model and profile status before retrying.")
    return {"available": False}


class GuiStreamAbort(StreamConsumerAbort):
    """Raised by stream callbacks when the analyst pressed stop.

    Subclasses the runtime's own abort marker so the backend treats the stop
    as a deliberate consumer abort, not a failed call — same semantics as the
    terminal's Ctrl-C on a streaming answer.
    """


# Legacy GUI entry points delegate to the same local deployment policy as the CLI.
ROUTE_PROMPT_OVERRIDES = local_profile.route_overrides(_RUNTIME_MANIFEST) if local_profile else {}


def shell_output_format_for_props(props, route, effort, *, thinking=False):
    if local_profile is None:
        return None
    return local_profile.shell_output_format_for_props(
        props, route, effort, thinking=thinking, manifest=_RUNTIME_MANIFEST)


def effective_reasoning_effort(props, effort, *, thinking=False):
    if local_profile is None:
        return effort
    return local_profile.effective_reasoning_effort(
        props, effort, thinking=thinking, manifest=(_RUNTIME_MANIFEST or {"active": True}) if _RUNTIME_ROOT else {})


def route_prompt_version_for_props(props, effort, *, thinking=False):
    if local_profile is None:
        return "full-v1"
    return local_profile.route_prompt_version_for_props(
        props, effort, thinking=thinking, manifest=_RUNTIME_MANIFEST, overrides=ROUTE_PROMPT_OVERRIDES)


def available_tool_names(spec, props):
    if local_profile is None:
        return allowed_tool_names_for_spec(spec)
    return local_profile.available_tool_names(spec, props, manifest=_RUNTIME_MANIFEST)


def terminal_scope_supported(props):
    if _RUNTIME_MANIFEST.get("native_terminal_scope") is not True:
        return False
    from orbit.runtime.terminal_catalog import supported

    return supported(props, _RUNTIME_MANIFEST)


_CUSTOM_TOOLS_SUPPORTED = "allow_workspace_media" in inspect.signature(ChatRuntime.ask_auto).parameters
_TOOL_LABELS = {
    "exec_shell_full_command": "Terminal commands",
    "fetch_url": "Read web pages from a URL",
    "list_directory": "List folders",
    "system_info": "Read system information",
    "write_artifact": "Create text files",
    "web_search": "Web search",
    "read_file": "Read workspace files",
}
TOOL_CHOICES = {
    definition["function"]["name"]: _TOOL_LABELS[definition["function"]["name"]]
    for definition in tool_definitions(tuple(_TOOL_LABELS))
}


@dataclass
class GuiSettings:
    tools: str = "on"
    think: bool = False
    max_tokens: int = 2048
    temperature: float = 0.0
    reasoning_effort: str | None = None
    selected_tools: tuple[str, ...] = ()

    @property
    def runtime_tool_mode(self) -> str:
        return "on" if self.tools == "custom" else self.tools

    @property
    def can_attach_files(self) -> bool:
        return self.tools in {"on", "terminal"} or (
            self.tools == "custom" and "read_file" in self.selected_tools
        )

    def restrict_tools(self, available: tuple[str, ...] | None) -> tuple[str, ...] | None:
        if self.tools != "custom":
            return available
        return tuple(
            tool for tool in self.selected_tools
            if available is None or tool in available or tool in {"web_search", "read_file"}
        )

    def as_payload(self) -> dict[str, Any]:
        return {
            "tools": self.tools,
            "selected_tools": list(self.selected_tools),
            "think": self.think,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "reasoning_effort": self.reasoning_effort,
        }


def _safe_visible_length(buffer: str, marker: str) -> int:
    """How many leading chars of `buffer` can never begin `marker`.

    The longest suffix of `buffer` that is a prefix of `marker` must stay
    buffered (the marker may complete in a later delta); everything before
    it can be shown now.
    """
    limit = min(len(buffer), len(marker) - 1)
    for overlap in range(limit, 0, -1):
        if buffer.endswith(marker[:overlap]):
            return len(buffer) - overlap
    return len(buffer)


class _ReasoningDeltaSplitter:
    """Splits one delta stream into reasoning and visible answer chunks.

    The runtime emits separated reasoning and the pre-tool thinking plan as
    visible deltas wrapped in the thought-channel markers
    (``<|channel>thought ... <channel|>``) — the same bytes the terminal's
    display filter splits for its dimmed thought lines. This bridge splits
    them into distinct ``reasoning`` SSE events so the GUI can show the chain
    of thought in its own panel.
    """

    def __init__(self) -> None:
        self._buffer = ""
        self._in_thought = False

    def write(self, text: str, *, emit_visible, emit_reasoning) -> None:
        self._buffer += text
        while self._buffer:
            if self._in_thought:
                end = self._buffer.find(_THOUGHT_END)
                if end < 0:
                    safe = _safe_visible_length(self._buffer, _THOUGHT_END)
                    if safe:
                        emit_reasoning(self._buffer[:safe])
                        self._buffer = self._buffer[safe:]
                    break
                if end:
                    emit_reasoning(self._buffer[:end])
                self._buffer = self._buffer[end + len(_THOUGHT_END):]
                self._in_thought = False
                continue
            start = self._buffer.find(_THOUGHT_START)
            if start < 0:
                # The start marker may be split across deltas: emit only up
                # to the longest suffix of the buffer that could be a marker
                # prefix, and keep that suffix for the next write.
                safe = _safe_visible_length(self._buffer, _THOUGHT_START)
                if safe > 0:
                    emit_visible(self._buffer[:safe])
                    self._buffer = self._buffer[safe:]
                break
            if start:
                emit_visible(self._buffer[:start])
            self._buffer = self._buffer[start + len(_THOUGHT_START):]
            self._in_thought = True


class ServerManager:
    """Owns the orbit server subprocess when run with ``--manage-server``."""

    def __init__(self, *, base_url: str, manages: bool, server_args: list[str] | None = None) -> None:
        parsed = urllib.parse.urlsplit(base_url)
        if (parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost")
                or parsed.username or parsed.password or parsed.path not in ("", "/")
                or parsed.query or parsed.fragment):
            raise ValueError("base-url must be a local HTTP URL, e.g. http://127.0.0.1:12120")
        self.base_url = base_url.rstrip("/")
        self.host = parsed.hostname
        self.port = parsed.port or 80
        self.manages = manages
        # Extra fixed args (threads, ctx, ...) beyond the model selection.
        self.server_args = list(server_args or [])
        self._process: subprocess.Popen | None = None
        self._owned_model_path: Path | None = None
        # True once start() adopted an already-running orbit server this GUI
        # did not spawn: it is usable, but it can never be restarted from here.
        self.adopted = False
        self.unloaded = False
        self._expected_gpu_driver = None
        self._expected_prefill = None
        self._expected_selection = []
        self._expected_launch: ModelLaunch | None = None
        self._direction_snapshot: tempfile.TemporaryDirectory | None = None
        self._lock = threading.Lock()
        self._closing = threading.Event()
        self._log_path = _REPO_ROOT / "gui" / "server.log"

    def _read_props(self, timeout: float = 2.0) -> dict[str, Any]:
        try:
            with urllib.request.urlopen(f"{self.base_url}/props", timeout=timeout) as response:
                props = json.load(response)
            if isinstance(props, dict) and props.get("model_path") and props.get("ctx_size"):
                return props
        except (OSError, ValueError):
            pass
        return {}

    def _server_reachable(self, timeout: float = 2.0) -> bool:
        return bool(self._read_props(timeout))

    def _owns_listener(self) -> bool:
        """Linux: correlate the listening socket inode with our actual child FD.

        An arbitrary /props responder, even for the same model, cannot qualify
        readiness for a child that has not bound its port.
        """
        if self._process is None or self._process.poll() is not None:
            return False
        try:
            proc = Path("/proc") / str(self._process.pid)
            sockets = set()
            for fd in (proc / "fd").iterdir():
                try:
                    sockets.add(fd.readlink().as_posix())
                except OSError:
                    continue  # an unrelated descriptor can close during inspection
            for filename in ("tcp", "tcp6"):
                table = proc / "net" / filename
                if not table.exists():
                    continue
                for line in table.read_text().splitlines()[1:]:
                    fields = line.split()
                    if (fields[3] == "0A" and int(fields[1].rsplit(":", 1)[1], 16) == self.port
                            and f"socket:[{fields[9]}]" in sockets):
                        return True
        except (OSError, ValueError, IndexError):
            pass
        return False

    def _server_command(self, argv: list[str]) -> list[str]:
        """Private launchers can wrap their owned child in a resource scope."""
        return argv

    def _spawn(self, extra_args: list[str]) -> None:
        if self._closing.is_set():
            raise RuntimeError("interface is closing")
        runtime_manifest = {}
        if _RUNTIME_ROOT:
            runtime_manifest = _verify_runtime(Path(_RUNTIME_ROOT))
        iq1s = (IQ1S_TRIAL_ENABLED and "--model-id" in extra_args
                and extra_args[extra_args.index("--model-id") + 1] == IQ1S_TRIAL_ID)
        if iq1s and "--accelerator" in extra_args and extra_args[extra_args.index("--accelerator") + 1] != "cpu":
            raise RuntimeError("This experimental model is available for CPU testing only.")
        # Fail before changing conversations if another process occupies the port.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind((self.host, self.port))
        self._expected_gpu_driver = None
        self._expected_prefill = None
        self._expected_selection = list(extra_args)
        self.unloaded = False
        # SPAWN-1: the entry chain must go through the `orbit` CLI. The
        # native-server module (orbit.native_server.app) has no `__main__`
        # guard and its parser has no `server` subcommand: invoking it with
        # `python -m orbit.native_server.app server ...` is a SILENT no-op
        # (rc=0, no output, no server) — the GUI-owned server never came up
        # and the log stayed empty. The proven chain is
        # .venv/bin/orbit → orbit.terminal.cli.main → run_server(argv[1:]),
        # where `server` is a real subcommand.
        argv = [sys.executable, "-P", "-m", "orbit.terminal.cli"]
        argv += ["server", "--host", self.host, "--port", str(self.port), *self.server_args, *extra_args]
        env = dict(os.environ)
        if _RUNTIME_ROOT and runtime_manifest.get("private_model_registry") == "model_registry.private.json":
            env["ORBIT_PRIVATE_MODEL_REGISTRY"] = str(Path(_RUNTIME_ROOT).resolve() / "model_registry.private.json")
        else:
            env.pop("ORBIT_PRIVATE_MODEL_REGISTRY", None)
        env["PYTHONPATH"] = str(_SRC) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        model_id = extra_args[extra_args.index("--model-id") + 1] if "--model-id" in extra_args else None
        device = extra_args[extra_args.index("--accelerator") + 1] if "--accelerator" in extra_args else "cpu"
        defaults = {}
        if local_profile is not None:
            defaults, self._expected_gpu_driver, self._expected_prefill = local_profile.native_launch_profile(
                _RUNTIME_ROOT, runtime_manifest, model_id, device, env)
        for key, value in defaults.items():
            if key in {"ctx", "repack"} or (key in {"batch", "ubatch"} and self._expected_prefill is None):
                continue
            if device == "intel-gpu" and key in {"threads", "threads_batch"}:
                continue  # The selected GUI model already supplies these flags.
            flag = "--" + key.replace("_", "-")
            if flag not in extra_args:
                argv += [flag, str(value)]
        model_path = None
        if (hasattr(os, "posix_fadvise") and cgroup_memory_budget() is not None
                and extra_args[:1] in (["--model-id"], ["--model"])):
            # Remember the launch target while the model store configuration is
            # current. Cache release will never resolve a later selection.
            try:
                model_path = self._launch_model_path(self._parse_model_launch(extra_args))
            except (OSError, ValueError, KeyError):
                pass
        log = open(self._log_path, "ab")
        snapshot = None
        try:
            launch = self._expected_launch
            env.pop(DIGEST_ENV, None)
            if launch is not None and launch.lab_activation_digest:
                env[DIGEST_ENV] = launch.lab_activation_digest
            if launch is not None and launch.direction_bytes is not None:
                # Keep the validated bytes independent of subsequent edits to
                # the user's file, including when restoring the previous launch.
                snapshot = tempfile.TemporaryDirectory(prefix="orbit-direction-")
                direction = Path(snapshot.name) / "steering.direction"
                direction.write_bytes(launch.direction_bytes)
                argv[argv.index("--dir-steering-file") + 1] = str(direction)
            if self._closing.is_set():
                raise RuntimeError("interface is closing")
            self._process = subprocess.Popen(
                self._server_command(argv),
                cwd=str(_REPO_ROOT),
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=env,
            )
            self._owned_model_path = model_path
            self._direction_snapshot = snapshot
        except BaseException:
            if snapshot is not None:
                snapshot.cleanup()
            raise
        finally:
            log.close()

    def can_switch_model(self, *, connected: bool) -> bool:
        return self.manages and not self.adopted and (not connected or self.can_disconnect)

    def cpu_launch_defaults(self, model_id: str | None) -> dict:
        args = dict(zip(self.server_args, self.server_args[1:]))
        profile = {}
        if local_profile is not None:
            profile, _, _ = local_profile.native_launch_profile(
                _RUNTIME_ROOT, _RUNTIME_MANIFEST, model_id, "cpu", dict(os.environ),
            )
        counts = {}
        for name in ("threads", "threads_batch"):
            value = args.get("--" + name.replace("_", "-"))
            counts[name] = profile.get(name, int(value) if value is not None else None)
        return {**counts, "repack": args.get("--repack") or "auto"}

    def active_launch_options(self) -> dict:
        launch = self._expected_launch
        return launch.payload() if launch is not None and self.can_disconnect else ModelLaunch().payload()

    def _prefill_matches(self, props) -> bool:
        expected = getattr(self, '_expected_prefill', None)
        if expected is None:
            return True
        return all(type(props.get(k)) is int and props[k] == v for k, v in
                   zip(('progress_step', 'batch_size', 'ubatch_size'), expected))

    def _gpu_driver_matches(self) -> bool:
        expected = self._expected_gpu_driver
        if expected is None:
            return True
        if self._process is None or self._process.poll() is not None:
            return False
        path, digest = expected
        try:
            mapped = {line.split()[-1] for line in
                      Path(f"/proc/{self._process.pid}/maps").read_text().splitlines()
                      if "libvulkan_intel.so" in line}
            return mapped == {str(path)} and hashlib.sha256(path.read_bytes()).hexdigest() == digest
        except OSError:
            return False

    def start(self, extra_args: list[str] | None = None) -> None:
        if not self.manages:
            return
        with self._lock:
            if self._closing.is_set():
                raise RuntimeError("interface is closing")
            if self._server_reachable():
                # An orbit server is already up; use it as-is. Remember that
                # this GUI did not spawn it, so a model switch is refused
                # instead of silently failing to stop it (MODEL-SWITCH-1).
                self.adopted = True
                return
            self._spawn(list(extra_args or []))

    def wait_ready(self, timeout: float = _SERVER_READY_TIMEOUT) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                if self._closing.is_set():
                    return False
                # Check death BEFORE reachability: a spawned server that died
                # on an occupied port must never be masked by some other
                # server answering on the same URL (MODEL-SWITCH-1).
                if self._process is not None and self._process.poll() is not None:
                    return False  # died during startup
            if self._process is None:
                if self._server_reachable():
                    return True
            elif self._owns_listener():
                props = self._read_props()
                expected = self._expected_selection
                matches = bool(props)
                if "--model-id" in expected:
                    matches = matches and props.get("model_id") == expected[expected.index("--model-id") + 1]
                elif "--model" in expected:
                    matches = matches and Path(props.get("model_path", "")).resolve() == Path(expected[expected.index("--model") + 1]).resolve()
                if '--accelerator' in expected:
                    requested = expected[expected.index('--accelerator') + 1]
                    acceleration = props.get('acceleration') or {}
                    matches = matches and acceleration.get('active') == requested
                    if requested == 'intel-gpu':
                        matches = matches and acceleration.get('offloaded_layers', 0) > 0 and acceleration.get('gpu_weight_bytes', 0) > 0
                if self._expected_launch is not None:
                    matches = matches and self._expected_launch.matches(props)
                if matches and self._prefill_matches(props) and self._gpu_driver_matches() and self._process.poll() is None:
                    return True
            time.sleep(1.0)
        return False

    def matches_loaded(self, model_id: str | None, model_path: str | None, accelerator: str,
                       launch: ModelLaunch | None = None) -> bool:
        """Reuse only the live owned process and its actual model/device selection."""
        with self._lock:
            if not self.manages or self.adopted or self._process is None or self._process.poll() is not None or not self._owns_listener():
                return False
            props = self._read_props()
            if self._process.poll() is not None or not self._owns_listener():
                return False
            if not self._gpu_driver_matches() or not self._prefill_matches(props):
                return False
            if launch is not None and (
                launch != (self._expected_launch or ModelLaunch()) or not launch.matches(props)
            ):
                return False
            active = props.get('acceleration') or {}
            if active.get('active') != accelerator:
                return False
            if accelerator == 'intel-gpu' and (active.get('offloaded_layers', 0) <= 0 or active.get('gpu_weight_bytes', 0) <= 0):
                return False
            if model_id:
                return props.get('model_id') == model_id
            return bool(model_path and props.get('model_path') and
                        Path(model_path).resolve() == Path(props['model_path']).resolve())

    def _parse_model_launch(self, selection: list[str]) -> argparse.Namespace:
        from orbit.native_server.app import build_parser

        return build_parser().parse_args([*self.server_args, *selection])

    @staticmethod
    def _launch_model_path(args: argparse.Namespace) -> Path:
        from orbit.native_llama.model_registry import get_manifest, resolve_model, resolve_models_dir

        # A registered ID can appear on multiple discovery rows. Check the
        # canonical target the child resolves, including explicit overrides.
        if not args.model_id:
            if args.model is None:
                raise ValueError("Model launch has no explicit selection.")
            return _REPO_ROOT / args.model.expanduser()
        models_dir = resolve_models_dir(args.models_dir, start=_REPO_ROOT).path
        return resolve_model(
            get_manifest(args.model_id),
            models_dir=_REPO_ROOT / models_dir,
            hf_cache=_REPO_ROOT / args.hf_cache if args.hf_cache else None,
            target_override=_REPO_ROOT / args.model if args.model else None,
        ).target_path

    def cpu_switch_memory_error(self, selection: list[str]) -> str | None:
        budget = cgroup_memory_budget()
        if budget is None:
            return None
        args = self._parse_model_launch(selection)
        if args.low_memory:
            return None
        return cpu_model_memory_error(self._launch_model_path(args), budget)

    def restart(self, extra_args: list[str], launch: ModelLaunch | None = None) -> bool:
        """Stop the current server (if we own it) and start a new one.

        MODEL-SWITCH-1: when the GUI adopted an already-running server it
        did not spawn, the switch is refused honestly. Stopping a foreign
        process is not possible, and spawning our own would silently fail:
        the new server dies on the occupied port while the readiness poll
        stays fooled by the foreign server answering on it — the model
        would never change.
        """
        if not self.manages:
            return False
        with self._lock:
            if self._closing.is_set():
                raise RuntimeError("interface is closing")
            if self._process is None and self._server_reachable():
                raise AdoptedServerError(
                    "the GUI attached to an orbit server it did not start, so it "
                    "cannot restart it to switch models; stop that server "
                    "(or launch the GUI without the orbit server already running) "
                    "and retry the switch"
                )
            previous = list(self._expected_selection)
            previous_launch = self._expected_launch
            was_unloaded = self.unloaded
            if _RUNTIME_ROOT:
                _verify_runtime(Path(_RUNTIME_ROOT))
            # GUI selections place the model ID or path first, ahead of
            # accelerator and launch options. Keep the cache on same-file reloads.
            self.stop_locked(release_weights=previous[:2] != extra_args[:2])
            self._expected_launch = launch
            try:
                self._spawn([*extra_args, *launch.flags()] if launch is not None else extra_args)
            except (OSError, RuntimeError) as exc:
                spawn_error = exc
            else:
                spawn_error = None
        if spawn_error is None and self.wait_ready():
            self.adopted = False
            return True

        with self._lock:
            self.stop_locked(release_weights=previous[:2] != extra_args[:2])
            self._expected_selection = previous
            self._expected_launch = previous_launch
            self.unloaded = was_unloaded
            restore = bool(previous and not self._closing.is_set())
            if restore:
                try:
                    self._spawn(previous)
                except (OSError, RuntimeError) as exc:
                    _log(f"[gui] Could not restore the previous model: {exc}\n")
                    restore = False
        if restore and not self.wait_ready():
            self.stop()
        if spawn_error is not None:
            raise spawn_error
        return False

    def stop_locked(self, *, deadline: float | None = None, release_weights: bool = False) -> None:
        process = self._process
        if process is None:
            return
        model_path = self._owned_model_path
        def remaining(maximum):
            return maximum if deadline is None else max(0.0, min(maximum, deadline - time.monotonic()))
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=remaining(15))
            except subprocess.TimeoutExpired:
                process.kill()
                # A shutdown deadline never becomes an unbounded wait.
                process.wait(timeout=remaining(10))
        self._process = None
        self._owned_model_path = None
        if release_weights and model_path is not None:
            release_model_pages(model_path)
        if self._direction_snapshot is not None:
            self._direction_snapshot.cleanup()
            self._direction_snapshot = None
        timeout = remaining(30)
        if timeout:
            try:
                _wait_for_port_free(self.base_url, timeout=timeout)
            except Exception:
                pass

    def request_shutdown(self) -> None:
        self._closing.set()

    def stop(self, *, deadline: float | None = None) -> None:
        acquired = self._lock.acquire() if deadline is None else self._lock.acquire(
            timeout=max(0.0, deadline - time.monotonic()))
        if not acquired:
            # Only a recorded Popen child can be signalled. The shutdown latch
            # prevents a request from starting/reviving a subsequent model.
            process = self._process
            if process is not None and process.poll() is None:
                process.kill()
            raise TimeoutError("owned server shutdown lock deadline")
        try:
            self.stop_locked(**({"deadline": deadline} if deadline is not None else {}))
        finally:
            self._lock.release()

    @property
    def can_disconnect(self) -> bool:
        process = self._process
        return self.manages and not self.adopted and process is not None and process.poll() is None

    def disconnect_owned(self) -> None:
        with self._lock:
            if not self.manages or self.adopted:
                raise AdoptedServerError("This server was started externally. Stop it from its own terminal to unload the model.")
            if not self._owns_listener() and self._server_reachable():
                raise AdoptedServerError("The active server is not owned by this GUI. Stop it from its own terminal.")
            self.stop_locked(release_weights=True)
            self._expected_selection = []
            self._expected_launch = None
            self.unloaded = True

    def lab_model_props(self, *, require_steering: bool = True) -> dict[str, Any]:
        if not self.manages or self.adopted or not self._owns_listener():
            raise ValueError("Load a model in this GUI to use LAB.")
        props = self._read_props()
        if not self._owns_listener():
            raise ValueError("LAB requires a GUI-managed model.")
        if require_steering and (props.get("model_id") != IQ1S_TRIAL_ID
                or (props.get("acceleration") or {}).get("active") != "cpu"
                or not steering_supported(IQ1S_TRIAL_ID)):
            raise ValueError("Steering experiments require a GUI-managed Inkling IQ1_S on CPU.")
        if not require_steering and (props.get("model_compatibility") or {}).get("verified") is not True:
            raise ValueError("Load a verified model to run a LAB baseline.")
        if props.get("in_flight") is not False:
            raise ValueError("Wait for the current response to finish.")
        return props

    def lab_selection(self) -> tuple[list[str], ModelLaunch | None]:
        with self._lock:
            props = self.lab_model_props()
            launch = self._expected_launch
            flags = launch.flags() if launch is not None else []
            selection = list(self._expected_selection)
            if flags and selection[-len(flags):] != flags:
                raise ValueError("Could not verify the current model configuration.")
            base = selection[:-len(flags)] if flags else selection
            if (base[:2] != ["--model-id", IQ1S_TRIAL_ID]
                    or set((*base, *self.server_args)) & {"--dir-steering-file", "--dir-steering-scale"}
                    or "directional_steering" not in props or not (launch or ModelLaunch()).matches(props)):
                raise ValueError("Load Inkling IQ1_S on CPU using Models to evaluate steering scales.")
            return base, launch

    def _wait_for_lab_capture(self, process, offset, on_pair) -> int:
        deadline = time.monotonic() + 180
        with self._log_path.open("rb") as log:
            log.seek(offset)
            while True:
                try:
                    result = process.wait(timeout=max(0.0, min(0.75, deadline - time.monotonic())))
                except subprocess.TimeoutExpired:
                    if time.monotonic() >= deadline:
                        raise
                    result = None
                while line := log.readline(4096):
                    if not line.endswith(b"\n"):
                        # The extractor may still be writing this line.
                        if len(line) < 4096:
                            log.seek(-len(line), os.SEEK_CUR)
                            break
                        continue
                    pair = re.fullmatch(rb"Captured pair ([0-9]{1,3})/([0-9]{1,3})\r?\n", line)
                    if pair is not None:
                        on_pair(int(pair[1]), int(pair[2]))
                if result is not None:
                    return result

    def capture_lab_direction(self, target: Path, contrast: Path, output: Path, models_dir: Path | None,
                              *, on_pair=None) -> None:
        """Run the standard extractor between two launches of the same model."""
        argv = [sys.executable, "-P", "-m", "orbit.terminal.cli", "build-direction",
                "--target-prompts", str(target), "--contrast-prompts", str(contrast),
                "--out", str(output), "--component", "ffn_out",
                "--threads", str(min(6, available_threads()))]
        if models_dir is not None:
            argv += ["--models-dir", str(models_dir.expanduser().resolve())]
        env = {**os.environ, "PYTHONPATH": str(_SRC)}
        with self._lock:
            if self._closing.is_set():
                raise RuntimeError("Orbit is closing.")
            self.lab_model_props()
            if _RUNTIME_ROOT:
                _verify_runtime(Path(_RUNTIME_ROOT))
            selection = list(self._expected_selection)
            self.stop_locked()
            capture = None
            error = None
            try:
                with self._log_path.open("ab") as log:
                    offset = log.tell()
                    if self._closing.is_set():
                        raise RuntimeError("Orbit is closing.")
                    capture = subprocess.Popen(argv, cwd=_REPO_ROOT, env=env,
                                               stdout=log, stderr=subprocess.STDOUT,
                                               start_new_session=True)
                    self._process = capture
            except OSError as exc:
                error = exc
        try:
            if capture is not None:
                result = (self._wait_for_lab_capture(capture, offset, on_pair) if on_pair is not None
                          else capture.wait(timeout=180))
                if result != 0:
                    error = RuntimeError("FFN extraction failed. See the Orbit server log.")
        except subprocess.TimeoutExpired:
            error = RuntimeError("FFN extraction exceeded the time limit.")
        finally:
            with self._lock:
                if capture is not None and self._process is capture:
                    self.stop_locked()
                if self._closing.is_set():
                    raise RuntimeError("Orbit is closing.")
                self._spawn(selection)
            if not self.wait_ready():
                self.stop()
                raise RuntimeError("Orbit could not reconnect the model after extraction.")
        if error is not None:
            raise error


def discover_model_rows(models_dir: Path | None = None) -> list[dict[str, Any]]:
    from orbit.native_llama.model_discovery import discover_models
    from orbit.native_llama.model_registry import get_manifest
    from orbit.native_llama.native_families import native_family
    from orbit.native_llama.native_names import runtime_library_filename

    result = discover_models(models_dir=models_dir)
    rows = []
    for row in result.rows:
        available = row.local == "AVAILABLE"
        verified = row.support == "VERIFIED"
        ready = True
        if row.model_id:
            family = native_family(get_manifest(row.model_id).native_family)
            ready = any((folder / runtime_library_filename("llama")).is_file()
                        for folder in (family.root / "lib", family.root / "build/llama.cpp/bin"))
        gpu_ready = False
        cpu_only_trial = IQ1S_TRIAL_ENABLED and row.model_id == IQ1S_TRIAL_ID
        if row.model_id and not cpu_only_trial and get_manifest(row.model_id).native_family == 'mainline-support':
            gpu = native_family('mainline-vulkan')
            gpu_ready = any(all((folder / name).is_file() for name in
                ('libllama.so', 'libggml-vulkan.so', 'liborbit-chat-bridge.so.identity.json'))
                for folder in (gpu.root / 'lib', gpu.root / 'build/llama.cpp/bin'))
        rows.append({"intel_gpu_ready": gpu_ready, "model": row.model, "available": available,
                     "verified": verified, "backend_ready": ready,
                     "selectable": available and verified and ready,
                     "steering_supported": steering_supported(row.model_id),
                     "model_id": row.model_id,
                     "path": row.path_or_action if available else None})
    rows.sort(key=lambda row: (not (row["available"] and row["verified"]), row["model"].casefold()))
    return rows


class GuiState:
    """One shared ChatRuntime, one turn at a time — like one terminal tab."""

    def __init__(
        self,
        *,
        base_url: str,
        workdir: Path,
        manager: ServerManager,
        session_root: Path | None = None,
        models_dir: Path | None = None,
    ) -> None:
        self.workdir = workdir
        self.models_dir = models_dir
        self._context_cache = (None, 0)
        self.session_root = session_root  # None -> SessionStore default
        self.settings = GuiSettings()
        self.manager = manager
        self.backend = LlamaServerBackend(base_url=base_url, timeout=900.0)
        self.backend.thinking = self.settings.think
        self.backend.reasoning_effort = self.settings.reasoning_effort
        self.runtime = ChatRuntime(
            backend=self.backend,
            context_tokens=None,
            diagnostic_session_id=str(workdir),
            user_turn_namespace="gui_" + uuid.uuid4().hex,
            **self._runtime_evidence_args(),
            **({"artifact_verification_mode": "owned-v1"} if _RUNTIME_ROOT else {}),
        )
        self.answer_metrics: dict[str, Any] = {}
        self.session_store: SessionStore | None = None
        self.session_name: str | None = None
        self.session_model: str | None = None
        # Cumulative token usage across turns, tracked server-side so a page
        # refresh (which resets the browser) does not lose the counters.
        self.cumulative_tokens = {"prompt": 0, "completion": 0, "cached": 0}
        # One turn at a time: the runtime's message list is shared state.
        self.busy = threading.Lock()
        self.abort_event = threading.Event()
        self.script_lock = threading.Lock()
        self.script_approval = None
        self.lab_direction_draft: LabDirectionDraft | None = None
        self.lab_trace: LabTrace | None = None

    # -- server ----------------------------------------------------------

    def _runtime_evidence_args(self) -> dict[str, Any]:
        if self.session_root is None:
            return {}
        if "evidence_root" in ChatRuntime.__dataclass_fields__:
            return {"evidence_root": self.session_root}
        # Previously sealed runtimes accept an injected store only.
        return {"evidence_store": EvidenceStore.for_workdir(self.workdir, root=self.session_root)}

    def connect_backend(self, base_url: str) -> None:
        """Point at a (possibly restarted) server with a fresh backend.

        Every caller starts a new conversation around the fresh runtime, so
        the cumulative usage counters reset here too.
        """
        self.backend = LlamaServerBackend(base_url=base_url, timeout=900.0)
        self.backend.thinking = self.settings.think
        self.backend.reasoning_effort = self.settings.reasoning_effort
        self.runtime = ChatRuntime(
            backend=self.backend,
            context_tokens=None,
            diagnostic_session_id=str(self.workdir),
            user_turn_namespace="gui_" + uuid.uuid4().hex,
            **self._runtime_evidence_args(),
            **({"artifact_verification_mode": "owned-v1"} if _RUNTIME_ROOT else {}),
        )
        self.cumulative_tokens = {"prompt": 0, "completion": 0, "cached": 0}
        self.answer_metrics = {}
        self._context_cache = (None, 0)

    # -- settings ----------------------------------------------------------

    def apply_settings(self, settings: GuiSettings) -> None:
        self.settings = settings
        # The runtime wrapped the backend in ContextManagedBackend, which
        # proxies attribute writes to the inner backend; setting both keeps
        # thinking consistent exactly as the terminal's /think command does.
        self.backend.thinking = settings.think
        self.backend.reasoning_effort = settings.reasoning_effort
        self.runtime.thinking_mode = settings.think

    def _context_cache_key(self) -> tuple:
        return (len(self.runtime.messages), self.settings.tools, self.settings.selected_tools,
                self.settings.think, self.settings.reasoning_effort)

    # -- status ----------------------------------------------------------

    def status_payload(self) -> dict[str, Any]:
        # Status must never join an inference request or tokenize a mutating history.
        props = {}
        try:
            with urllib.request.urlopen(f"{self.backend.base_url}/props", timeout=2) as response:
                props = json.load(response)
        except (OSError, ValueError):
            pass
        if not isinstance(props, dict):
            props = {}
        compatibility = props.get("model_compatibility")
        if not isinstance(compatibility, dict):
            compatibility = {}
        context_length = props.get("ctx_size")
        if type(context_length) is not int or context_length <= 0:
            context_length = None
        if context_length is not None:
            self.runtime.context_tokens = context_length
        model_path = props.get("model_path")
        used = self._context_cache[1]
        if self.busy.acquire(blocking=False):
            try:
                key = self._context_cache_key()
                if key != self._context_cache[0] and props:
                    used = self.context_used_tokens(props=props)
                    self._context_cache = (key, used)
            finally:
                self.busy.release()
        return {
            "connected": bool(props),
            "model": Path(model_path).name if isinstance(model_path, str) and model_path else None,
            "model_id": props.get("model_id"),
            "acceleration": props.get("acceleration"),
            "directional_steering": props.get("directional_steering"),
            "launch_options": self.manager.active_launch_options(),
            "context_length": context_length,
            "context_used": used,
            "message_count": len(self.runtime.messages),
            "busy": self.busy.locked(),
            "settings": self.settings.as_payload(),
            "tool_choices": TOOL_CHOICES if _CUSTOM_TOOLS_SUPPORTED else {},
            "runtime_root": str(_SRC.parent),
            "script_workspace_supported": workspace_supported(props),
            "terminal_scope_supported": terminal_scope_supported(props),
            "session": self._session_payload(),
            "cumulative_tokens": dict(self.cumulative_tokens),
            "manage_server": self.manager.manages,
            "can_switch": self.manager.can_switch_model(connected=bool(props)),
            "can_disconnect": self.manager.can_disconnect,
            "model_unloaded": self.manager.unloaded and not props,
            "reasoning_effort_levels": props.get("reasoning_effort_levels", []),
            "reasoning_required": compatibility.get("reasoning_behavior") == "always",
            "verified": compatibility.get("verified", False),
            "workdir": str(self.workdir),
        }

    # -- history ----------------------------------------------------------

    def history_payload(self) -> dict[str, Any]:
        """Current conversation as the GUI transcript view.

        A page refresh reloads the front-end, which then re-renders the
        still-open session from here: the runtime's message list survives in
        the server process, so a refresh must not show an empty transcript.
        """
        return {
            "session": self._session_payload(),
            "cumulative_tokens": dict(self.cumulative_tokens),
            "messages": _view_messages(self.runtime.persistent_messages(), self.answer_metrics),
        }

    def context_used_tokens(self, *, props=None) -> int | None:
        """Exact token count of the live conversation, as the server renders it.

        None when the count is unavailable (non-native backend, empty
        history, or a counting error) — the GUI then simply hides the
        context gauge rather than showing a wrong number.
        """
        messages = self.runtime.messages
        if not messages:
            return 0
        route = getattr(self.runtime, "route_prompt_version", "full-v1")
        if props is not None and ROUTE_PROMPT_OVERRIDES:
            route = ("full-v1" if self.settings.tools == "off" else route_prompt_version_for_props(props,
                effective_reasoning_effort(props, self.settings.reasoning_effort, thinking=self.settings.think),
                thinking=self.settings.think))
        if route == "native-auto-v1":
            # Public history omits the private reasoning/tool transcript.
            # Completed AUTO requests publish their observed count below;
            # an unmeasured restored/edited transcript has no exact count yet.
            return None
        count = None
        counter = getattr(self.backend, "count_chat_tokens", None)
        if callable(counter):
            try:
                allowed = self.settings.restrict_tools(available_tool_names(self.settings.runtime_tool_mode, props or {}))
                tools = tool_definitions(allowed) if self.settings.tools != "off" else []
                count = counter(
                    messages,
                    tools=tools,
                    thinking=self.settings.think,
                )
            except Exception:
                count = None
        if count is None or count.tokens is None or count.tokens < 0:
            return None
        return count.tokens

    def record_native_context(self, result) -> None:
        if getattr(self.runtime, "route_prompt_version", "full-v1") != "native-auto-v1":
            return
        prompt, output = result.prompt_tokens, result.completion_tokens
        count = prompt + output if type(prompt) is int and type(output) is int and min(prompt, output) >= 0 else None
        self._context_cache = (self._context_cache_key(), count)

    # -- sessions ----------------------------------------------------------

    def _session_payload(self) -> dict[str, Any]:
        return {
            "name": self.session_name,
            "model": self.session_model,
            "message_count": len(self.runtime.messages),
        }

    def list_sessions(self) -> list[dict[str, Any]]:
        if self.session_root is not None:
            summaries = SessionStore.list_for_workdir(self.workdir, root=self.session_root)
        else:
            summaries = SessionStore.list_for_workdir(self.workdir)
        out = []
        for summary in summaries:
            out.append(
                {
                    "file": summary.store.path.name,
                    "updated_at": summary.updated_at,
                    "first_prompt": summary.first_prompt,
                }
            )
        return out

    def _sessions_root(self) -> Path:
        if self.session_root is not None:
            return self.session_root
        return SessionStore.for_workdir(self.workdir).path.parent

    def _metrics_path(self) -> Path | None:
        if self.session_store is None:
            return None
        return self.session_store.path.parent / ".gui-metrics" / self.session_store.path.name

    def _load_answer_metrics(self) -> None:
        self.answer_metrics = {}
        path = self._metrics_path()
        try:
            if path is not None and path.stat().st_size <= 2_000_000:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    for row in data.values():
                        if isinstance(row, dict) and "source_links" in row:
                            row["source_links"] = clean_source_links(row["source_links"])
                        if isinstance(row, dict) and "search_results" in row:
                            row["search_results"] = clean_search_results(row["search_results"])
                    self.answer_metrics = data
        except (OSError, ValueError):
            pass

    def _save_answer_metrics(self) -> None:
        path = self._metrics_path()
        if path is None or not self.answer_metrics:
            return
        temporary = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
                temporary = Path(handle.name)
                json.dump(self.answer_metrics, handle, ensure_ascii=False)
            os.replace(temporary, path)
        except OSError as exc:
            _log(f"[gui] Could not save answer metrics: {exc}")
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass

    def record_answer_metrics(self, content: str, metrics: dict[str, Any]) -> None:
        messages = self.runtime.persistent_messages()
        keys = list(_message_metric_keys(messages))
        for index in range(len(messages) - 1, -1, -1):
            if messages[index].get("role") == "assistant" and messages[index].get("content") == content:
                self.answer_metrics[keys[index]] = metrics
                # A bounded sidecar never changes inference messages or session schema.
                while len(self.answer_metrics) > 2000:
                    del self.answer_metrics[next(iter(self.answer_metrics))]
                break

    def _listed_session_path(self, file_name: str) -> Path | None:
        root = self._sessions_root().resolve()
        target = root / file_name
        if (Path(file_name).name != file_name or target.suffix != ".json"
                or target.is_symlink() or not target.is_file()
                or file_name not in {row["file"] for row in self.list_sessions()}):
            return None
        return target

    def session_load(self, file_name: str) -> dict[str, Any]:
        target = self._listed_session_path(file_name)
        if target is None:
            return {"ok": False, "error": "invalid session file"}
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"ok": False, "error": "invalid session file"}
        if not isinstance(data, dict) or data.get("workdir") != str(self.workdir.resolve()):
            return {"ok": False, "error": "session belongs to another workspace"}
        store = SessionStore(target)
        messages, warning = store.load_resumable()
        if warning is not None or messages is None:
            return {"ok": False, "error": warning or "session cannot be resumed"}
        # Rebuild a fresh runtime around the restored history.
        self.connect_backend(self.backend.base_url)
        self.runtime.messages.extend(messages)
        self.session_store = store
        self.session_name = target.name
        self._load_answer_metrics()
        self.session_model = data.get("model")
        return {"ok": True, "session": self._session_payload(), "messages": _view_messages(messages, self.answer_metrics)}

    def session_new(self) -> dict[str, Any]:
        self.connect_backend(self.backend.base_url)
        if self.session_root is not None:
            self.session_store = SessionStore.new_for_workdir(self.workdir, root=self.session_root)
        else:
            self.session_store = SessionStore.new_for_workdir(self.workdir)
        self.session_name = self.session_store.path.name
        self.session_model = None
        return {"ok": True, "session": self._session_payload(), "messages": []}

    def session_save(self) -> dict[str, Any]:
        messages = self.runtime.persistent_messages()
        if not messages:
            return {"ok": False, "error": "nothing to save yet"}
        if self.session_store is None:
            if self.session_root is not None:
                self.session_store = SessionStore.new_for_workdir(self.workdir, root=self.session_root)
            else:
                self.session_store = SessionStore.new_for_workdir(self.workdir)
            self.session_name = self.session_store.path.name
        model = None
        try:
            model = self.backend.display_model_name() or self.backend.model
        except Exception:
            pass
        try:
            self.session_store.save(
                messages=messages,
                workdir=self.workdir,
                model=model or "unknown",
                base_url=self.backend.base_url,
                workflow_mode="CHAT",
            )
        except OSError as exc:
            return {"ok": False, "error": f"cannot write session: {exc}"}
        self.session_model = model
        self._save_answer_metrics()
        return {"ok": True, "session": self._session_payload()}

    def session_delete(self, file_name: str) -> dict[str, Any]:
        # Admit only a listed conversation in this workspace. Unlink the leaf
        # itself, never a resolved symlink destination or retained evidence.
        target = self._listed_session_path(file_name)
        if target is None:
            return {"ok": False, "error": "invalid session file"}
        current = self.session_store is not None and self.session_store.path.resolve() == target
        try:
            target.unlink()
        except OSError as exc:
            return {"ok": False, "error": f"cannot delete session: {exc}"}
        if current:
            self.connect_backend(self.backend.base_url)
            self.session_store = None
            self.session_name = None
            self.session_model = None
        metrics_root = target.parent / ".gui-metrics"
        try:
            if not metrics_root.is_symlink() and metrics_root.resolve() == metrics_root:
                (metrics_root / file_name).unlink(missing_ok=True)
        except OSError as exc:
            _log(f"[gui] Could not remove answer metrics: {exc}")
        return {"ok": True, "deleted": file_name, "current_cleared": current}

    def session_clear_all(self) -> dict[str, Any]:
        metric_paths = [self._sessions_root() / ".gui-metrics" / row["file"] for row in self.list_sessions()]
        if self.session_root is not None:
            removed = SessionStore.clear_for_workdir(self.workdir, root=self.session_root)
        else:
            removed = SessionStore.clear_for_workdir(self.workdir)
        self.connect_backend(self.backend.base_url)
        self.session_store = None
        self.session_name = None
        self.session_model = None
        for path in metric_paths:
            path.unlink(missing_ok=True)
        return {"ok": True, "removed": removed}

    def compact_tools(self) -> dict[str, Any]:
        """Compact old tool results: summarise each in one line."""
        try:
            report = self.runtime.compact_old_tool_results(
                temperature=self.settings.temperature, should_cancel=self.abort_event.is_set,
            )
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        if report.cancelled:
            return {"ok": False, "reason": "cancelled"}
        items = []
        for item in report.items:
            items.append({
                "tool": item.tool,
                "before_tokens": item.before_tokens,
                "after_tokens": item.after_tokens,
                "saved_tokens": item.saved_tokens,
                "changed": item.changed,
                "reason": item.reason,
            })
        self._context_cache = (None, 0)
        return {
            "ok": True,
            "saved_tokens": report.saved_tokens,
            "items": items,
            "context_used": self.context_used_tokens(),
        }

    def compact_memory(self) -> dict[str, Any]:
        """Compact conversation memory: generate a concise summary and replace old messages."""
        try:
            refresh = self.runtime.compact_memory_now(
                temperature=self.settings.temperature, should_cancel=self.abort_event.is_set,
            )
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        self._context_cache = (None, 0)
        return {
            "ok": refresh.changed,
            "reason": refresh.reason,
            "tokens_before": refresh.estimated_tokens_before,
            "tokens_after": refresh.estimated_tokens_after,
            "saved_tokens": max(0, refresh.estimated_tokens_before - refresh.estimated_tokens_after),
            "context_used": self.context_used_tokens(),
        }

    def reset_conversation(self) -> dict[str, Any]:
        self.runtime.reset()
        self.answer_metrics = {}
        self._context_cache = (None, 0)
        self.session_store = None
        self.session_name = None
        self.session_model = None
        self.cumulative_tokens = {"prompt": 0, "completion": 0, "cached": 0}
        return {"ok": True, "message_count": len(self.runtime.messages)}


def _message_metric_keys(messages: list[Any]):
    digest = hashlib.sha256()
    for message in messages:
        digest.update(json.dumps(message, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        digest.update(b"\n")
        yield digest.hexdigest()


def _view_messages(messages: list[Any], metrics: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Transcript view with optional metrics; inference messages stay unchanged."""
    view = []
    for message, key in zip(messages, _message_metric_keys(messages)):
        role = message.get("role") if isinstance(message, dict) else None
        if role not in ("user", "assistant"):
            continue
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            continue
        item = {"role": role, "content": content}
        if role == "assistant" and metrics and isinstance(metrics.get(key), dict):
            item["metrics"] = metrics[key]
        view.append(item)
    return view


def _step_payload(step: Any) -> dict[str, Any]:
    return {
        "loop": step.loop,
        "phase": step.phase,
        "finish_reason": step.finish_reason,
        "prompt_tokens": step.prompt_tokens,
        "completion_tokens": step.completion_tokens,
        "cached_tokens": step.cached_tokens,
        "generation_tokens_per_second": step.generation_tokens_per_second,
        "tool_calls": step.tool_calls,
        "retry_reason": step.retry_reason,
    }


def _progress_payload(progress: Any) -> dict[str, Any]:
    return {
        "phase": progress.phase,
        "current": progress.current,
        "total": progress.total,
        "percent": progress.percent,
        "evaluated_current": progress.evaluated_current,
        "evaluated_total": progress.evaluated_total,
        "cached_tokens": progress.cached_tokens,
        "tokens_per_second": progress.tokens_per_second,
    }


def run_turn(state: GuiState, prompt: str, events: "queue.Queue[dict[str, Any] | None]", *, abort_event: threading.Event | None = None) -> None:
    """One analyst line -> one runtime turn, streamed as event dicts.

    Mirrors the terminal REPL's turn: checkpoint the history, stream every
    delta/progress/tool event, and rewind to the checkpoint on abort or
    error so a failed turn leaves no dangling user message.
    """
    turn_abort = abort_event if abort_event is not None else state.abort_event
    settings = state.settings
    tools_enabled = settings.tools != "off"
    checkpoint = len(state.runtime.messages)
    started = time.monotonic()
    splitter = _ReasoningDeltaSplitter()
    turn_usage = {"prompt": 0, "completion": 0, "cached": 0}

    def _account_usage(usage: Any) -> None:
        state.cumulative_tokens["prompt"] += usage.prompt_tokens or 0
        state.cumulative_tokens["completion"] += usage.completion_tokens or 0
        state.cumulative_tokens["cached"] += usage.cached_tokens or 0
        turn_usage["prompt"] += usage.prompt_tokens or 0
        turn_usage["completion"] += usage.completion_tokens or 0
        turn_usage["cached"] += usage.cached_tokens or 0

    def _autosave() -> None:
        """Persist the conversation after a completed turn.

        The in-memory history survives a page refresh (the server holds it),
        but it does not survive a server restart or an accidental reset.
        Saving after every successful turn keeps the on-disk session in sync
        with what the transcript shows, silently (best-effort).
        """
        try:
            result = state.session_save()
            if result.get("ok"):
                emit({"type": "saved", "session": result["session"]})
        except Exception:
            pass  # best-effort: a save failure must not break the turn

    def emit(event: dict[str, Any]) -> None:
        events.put(event)

    def _check_abort() -> None:
        if turn_abort.is_set():
            raise GuiStreamAbort()

    def authorize_script(plan):
        approval = script_approval.ScriptApproval(plan)
        with state.script_lock:
            state.script_approval = approval
        try:
            emit(approval.payload())
            approval.wait(_check_abort)
        finally:
            with state.script_lock:
                state.script_approval = None
            emit({"type": "script_approval_closed", "id": approval.token})
        return True

    def on_script_start():
        emit({"type": "phase", "phase": "script_execution"})

    def on_script_result(plan, result):
        emit({"type": "script_result", "sha256": plan.digest, "returncode": result.returncode})

    def on_visible(text: str) -> None:
        if text:
            emit({"type": "delta", "text": text})

    def on_reasoning(text: str) -> None:
        if text:
            emit({"type": "reasoning", "text": text})

    def on_delta(text: str) -> None:
        _check_abort()
        splitter.write(text, emit_visible=on_visible, emit_reasoning=on_reasoning)

    def on_progress(progress: Any) -> None:
        _check_abort()
        emit({"type": "progress", "progress": _progress_payload(progress)})

    def on_tool_call(name: str, args: str) -> None:
        _check_abort()
        emit({"type": "tool_call", "text": format_tool_call_event(name, args)})

    search_results = []

    def on_tool_result(name: str, chars: int, source: str | None, content: str | None) -> None:
        _check_abort()
        hits = search_result_links(content) if name == "web_search" else []
        if hits:
            search_results[:] = clean_search_results(search_results + hits)
        emit(
            {
                "type": "tool_result",
                "text": format_tool_result_event(name, chars, source, content),
                **({"search_results": list(search_results)} if hits else {}),
            }
        )

    def on_model_step(step: Any) -> None:
        if step.prompt_tokens or step.completion_tokens or step.cached_tokens:
            _account_usage(step)
        emit({"type": "step", "step": _step_payload(step)})

    def on_phase_start(phase: Any) -> None:
        _check_abort()
        emit({"type": "phase", "phase": phase.phase})

    try:
        _check_abort()
        props = state.backend.backend_props() if tools_enabled or _RUNTIME_ROOT else {}
        if local_profile is None:
            allowed_tools = allowed_tool_names_for_spec(settings.runtime_tool_mode)
        else:
            allowed_tools = local_profile.apply_client_profile(
                state.runtime, settings.runtime_tool_mode, props=props, thinking=settings.think,
                effort=settings.reasoning_effort, manifest=_RUNTIME_MANIFEST, overrides=ROUTE_PROMPT_OVERRIDES,
            )
        allowed_tools = settings.restrict_tools(allowed_tools)
        if tools_enabled and (settings.tools != "custom" or allowed_tools):
            from orbit.runtime.shell_guardrails import shell_interrupt_scope
            with shell_interrupt_scope(_check_abort):
                options = dict(
                    temperature=settings.temperature,
                    max_tokens=settings.max_tokens,
                    workdir=state.workdir,
                    on_final_delta=on_delta,
                    on_progress=on_progress,
                    on_tool_call=on_tool_call,
                    on_model_step=on_model_step,
                    on_phase_start=on_phase_start,
                )
                if settings.tools == "script":
                    result = script_approval.ask_script_workspace(
                        state.runtime, prompt, props=props, approve=authorize_script, check_abort=_check_abort,
                        on_script_start=on_script_start, on_script_result=on_script_result,
                        on_tool_result=on_tool_result, **options,
                    )
                else:
                    options["allowed_tool_names"] = allowed_tools
                    if settings.tools == "custom":
                        options["allow_workspace_media"] = "exec_shell_full_command" in allowed_tools
                    if (script_approval and os.environ.get("ORBIT_IQ1_INLINE_SCRIPT") == "1"
                            and state.runtime.route_prompt_version == "native-auto-v1"):
                        with script_approval.approved_script_turn(state.runtime, authorize_script, _check_abort,
                                                   on_start=on_script_start, on_result=on_script_result) as report:
                            def tool_result(*args):
                                on_tool_result(*args)
                                report(*args)
                            result = state.runtime.ask_auto(prompt, on_tool_result=tool_result, **options)
                    else:
                        result = state.runtime.ask_auto(prompt, on_tool_result=on_tool_result, **options)
        else:
            result = state.runtime.ask_chat(
                prompt,
                temperature=settings.temperature,
                max_tokens=settings.max_tokens,
                on_final_delta=on_delta,
                on_progress=on_progress,
                on_model_step=on_model_step,
                on_phase_start=on_phase_start,
            )
        _check_abort()
        if state.runtime.last_analysis_request:
            # The route asked for artifact ANALYSIS, which this GUI does not
            # run. Follow the terminal's refusal path: answer nothing, rewind
            # the unanswered turn, and say why.
            state.runtime.restore_message_count(checkpoint)
            state._context_cache = (None, None)
            state.runtime.last_analysis_request = None
            emit(
                {
                    "type": "notice",
                    "text": (
                        "The model asked to open an ANALYSIS session on an artifact. "
                        "ANALYSIS is not available in this GUI; run the terminal client "
                        "(orbit, then /analysis <path>) for that. This turn was not "
                        "answered and the history was rewound."
                    ),
                }
            )
        else:
            # Usage is accounted from the per-step events only: the final
            # result's usage is the last step again (same call), so adding
            # it here would double-count that call.
            metrics = {
                "usage": {
                    "prompt_tokens": turn_usage["prompt"],
                    "completion_tokens": turn_usage["completion"],
                    "cached_tokens": turn_usage["cached"],
                    "generation_tokens_per_second": result.generation_tokens_per_second,
                },
                "elapsed": round(time.monotonic() - started, 2),
                "finish_reason": result.finish_reason,
                "source_links": current_source_links(state.runtime, result.content),
            }
            if search_results:
                metrics["search_results"] = search_results
            state.record_answer_metrics(result.content, metrics)
            state.record_native_context(result)
            _autosave()
            emit(
                {
                    "type": "done",
                    "content": result.content,
                    "reasoning": result.reasoning_content,
                    "model": result.model,
                    "finish_reason": result.finish_reason,
                    "usage": {
                        "prompt_tokens": result.prompt_tokens,
                        "completion_tokens": result.completion_tokens,
                        "cached_tokens": result.cached_tokens,
                        "prompt_tokens_per_second": result.prompt_tokens_per_second,
                        "generation_tokens_per_second": result.generation_tokens_per_second,
                    },
                    "elapsed": metrics["elapsed"],
                    "source_links": metrics["source_links"],
                }
            )
    except _SCRIPT_ERRORS as exc:
        state.runtime.restore_message_count(checkpoint)
        state._context_cache = (None, None)
        emit({"type": "notice", "text": str(exc)})
    except GuiStreamAbort:
        state.runtime.restore_message_count(checkpoint)
        state._context_cache = (None, None)
        emit({"type": "aborted"})
    except (ContextAdmissionError, RecoverableBackendError, TimeoutError) as exc:
        state.runtime.restore_message_count(checkpoint)
        state._context_cache = (None, None)
        emit({"type": "error", "message": str(exc)})
    except Exception as exc:  # defensive: the stream must always terminate
        state.runtime.restore_message_count(checkpoint)
        state._context_cache = (None, None)
        emit({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
    finally:
        events.put(None)


class GuiRequestHandler(BaseHTTPRequestHandler):
    server: "GuiServer"
    protocol_version = "HTTP/1.1"

    # -- plumbing ----------------------------------------------------------

    def log_message(self, fmt: str, *args: Any) -> None:
        if not self.server.closing:
            _log(f"[gui] {self.address_string()} {fmt % args}")

    def _host_allowed(self) -> bool:
        host = (self.headers.get("Host") or "").strip()
        if not host:
            return False
        if host.startswith("[") and "]" in host:
            hostname = host.split("]", 1)[0] + "]"
        else:
            hostname = host.rsplit(":", 1)[0].strip("[]").lower()
        return hostname in _LOOPBACK_HOSTS

    def _api_guard(self) -> bool:
        """Host check + custom header check for every /api call."""
        if not self._host_allowed():
            self._send_json({"error": "host not allowed"}, status=403)
            return False
        if self.headers.get(GUI_HEADER) != GUI_HEADER_VALUE:
            self._send_json({"error": "missing GUI header"}, status=403)
            return False
        return True

    def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any] | None:
        if hasattr(self, "_request_payload"):
            return self._request_payload
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            self.close_connection = True
            return None
        if length < 0 or length > _MAX_BODY_BYTES or self.headers.get("Transfer-Encoding"):
            self.close_connection = True
            return None
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
        return payload if isinstance(payload, dict) else None

    def _serve_static(self, name: str) -> None:
        path = (_STATIC_DIR / name).resolve()
        if not path.is_file() or _STATIC_DIR.resolve() not in path.parents:
            self._send_json({"error": "not found"}, status=404)
            return
        content_type = _CONTENT_TYPES.get(path.suffix.lower(), "application/octet-stream")
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    # -- routing ------------------------------------------------------------

    def do_GET(self) -> None:
        # Never reinterpret an unread request body as a subsequent HTTP request.
        self.close_connection = True
        if not self._host_allowed():
            self._send_json({"error": "host not allowed"}, status=403)
            return
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html", "/lab"):
            self._serve_static("index.html")
        elif path.startswith("/static/"):
            self._serve_static(path[len("/static/"):])
        elif path == "/api/status":
            if self._api_guard():
                self._send_json(self.server.state.status_payload())
        elif path == "/api/models":
            if self._api_guard():
                try:
                    manager = self.server.state.manager
                    rows = discover_model_rows(self.server.state.models_dir)
                    for row in rows:
                        row["cpu_defaults"] = manager.cpu_launch_defaults(row["model_id"])
                except Exception as exc:
                    self._send_json({"error": f"{type(exc).__name__}: {exc}"}, status=500)
                    return
                self._send_json({"models": rows, "manage_server": manager.manages,
                                 "can_switch": manager.can_switch_model(connected=manager._server_reachable()),
                                 "launch_options": manager.active_launch_options(),
                                 "max_threads": available_threads()})
        elif path == "/api/sessions":
            if self._api_guard():
                self._send_json({"sessions": self.server.state.list_sessions()})
        elif path == "/api/history":
            if self._api_guard():
                state = self.server.state
                if not state.busy.acquire(blocking=False):
                    self._send_json({"error": "A response is still running. The saved conversation will be available when it finishes."}, status=409)
                    return
                try:
                    self._send_json(state.history_payload())
                finally:
                    state.busy.release()
        elif path == "/api/lab/experts":
            self._send_json(expert_snapshot(self.server.state.backend.base_url))
        elif path == "/api/lab":
            if self._api_guard():
                self._send_json({"custom_prompts": list(LAB_DIRECTIONS), "max_scales": MAX_LAB_SCALES})
        elif path == "/api/lab/progress":
            if self._api_guard():
                trace = self.server.state.lab_trace
                query = urllib.parse.urlsplit(self.path).query
                known = urllib.parse.parse_qs(query)
                stage = known.get("stage", [""])[0]
                cursor = known.get("cursor", [""])[0]
                self._send_json({"trace": trace.snapshot(
                    known.get("bank", [None])[0], known.get("sample", [None])[0],
                    stage=int(stage) if re.fullmatch(r"[0-9]{1,2}", stage) else None,
                    history_cursor=int(cursor) if re.fullmatch(r"[0-9]{1,6}", cursor) else 0,
                    history_run=known.get("run", [None])[0],
                ) if trace is not None else None})
        else:
            self._send_json({"error": "not found"}, status=404)

    def do_POST(self) -> None:
        # In particular, rejected cross-origin requests must not smuggle their
        # unread body into the next BaseHTTPRequestHandler parse cycle.
        self.close_connection = True
        self.__dict__.pop("_request_payload", None)
        if not self._host_allowed():
            self._send_json({"error": "host not allowed"}, status=403)
            return
        path = self.path.split("?", 1)[0]
        if not path.startswith("/api/"):
            self._send_json({"error": "not found"}, status=404)
            return
        if not self._api_guard():
            return
        direction_upload = path == "/api/model-directions"
        upload = direction_upload or path == "/api/attachments"
        binary_upload = upload and self.headers.get_content_type() == "application/octet-stream"
        if direction_upload and not binary_upload:
            self._send_json({"error": "Choose a local direction file."}, status=415)
            return
        if not binary_upload:
            self._request_payload = self._read_json_body()
            if self._request_payload is None:
                self._send_json({"error": "invalid body"}, status=400)
                return
        state = self.server.state

        if upload:
            if direction_upload and (not state.manager.can_switch_model(connected=state.manager._server_reachable())
                                     or not steering_supported(IQ1S_TRIAL_ID)):
                self._send_json({"error": "Direction files require a GUI-managed server with steering support."}, status=409)
                return
            if not state.busy.acquire(blocking=False):
                self._send_json({"error": "Wait for the current turn to finish."}, status=409)
                return
            try:
                if not direction_upload and not state.settings.can_attach_files:
                    response, status = {"error": "Enable Read workspace files to attach files."}, 403
                elif binary_upload:
                    lengths = self.headers.get_all("Content-Length", [])
                    if len(lengths) != 1 or self.headers.get("Transfer-Encoding"):
                        raise ValueError("The upload requires a single Content-Length.")
                    try:
                        size = int(lengths[0])
                    except ValueError:
                        raise ValueError("Invalid upload length.") from None
                    name = urllib.parse.unquote(self.headers.get("X-Orbit-Filename", ""), errors="strict")
                    previous_timeout = self.connection.gettimeout()
                    self.connection.settimeout(15)
                    try:
                        store = import_direction_stream if direction_upload else import_document_stream
                        document = store(state.workdir, name, self.rfile, size)
                    finally:
                        self.connection.settimeout(previous_timeout)
                    response, status = {"attachment": document}, 201
                else:
                    payload = self._request_payload
                    document = import_document(state.workdir, payload.get("name"), payload.get("content"))
                    response, status = {"attachment": document}, 201
            except AttachmentTooLarge as exc:
                response, status = {"error": str(exc)}, 413
            except TimeoutError:
                response, status = {"error": "The upload timed out."}, 408
            except ValueError as exc:
                response, status = {"error": str(exc)}, 400
            except OSError:
                response, status = {"error": "Could not save the file in the workspace."}, 500
            finally:
                state.busy.release()
            # Clients can start the next operation as soon as the response arrives.
            self._send_json(response, status=status)
            return

        if path == "/api/settings":
            payload = self._read_json_body()
            if payload is None:
                self._send_json({"error": "invalid body"}, status=400)
                return
            try:
                settings = _parse_settings(payload)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=400)
                return
            if not state.busy.acquire(blocking=False):
                self._send_json({"error": "a turn is running"}, status=409)
                return
            try:
                needs_profile = settings.reasoning_effort is not None or settings.tools in {"script", "terminal"}
                props = state.backend.backend_props() if needs_profile else {}
                if settings.tools == "script" and not workspace_supported(props):
                    self._send_json({"error": "Script workspace requires the verified IQ1_S CPU backend."}, status=400)
                    return
                if settings.tools == "terminal" and not terminal_scope_supported(props):
                    self._send_json({"error": "Terminal only requires the verified IQ1_S CPU backend."}, status=400)
                    return
                if settings.reasoning_effort is not None and settings.reasoning_effort not in props.get("reasoning_effort_levels", []):
                    self._send_json({"error": "This backend does not support the selected reasoning effort."}, status=400)
                    return
                state.apply_settings(settings)
            finally:
                state.busy.release()
            self._send_json(state.status_payload())
            return

        if path == "/api/disconnect":
            self._handle_disconnect(state)
            return

        if path == "/api/lab/experts/profile":
            if not self._acquire_workspace(state, "Wait for the current operation to finish."):
                return
            try:
                payload = self._request_payload
                if payload.get("action") not in ("apply", "clear", "suggest", "forget", "mode"):
                    raise ValueError("Select or clear an expert profile.")
                response, status = expert_snapshot(state.backend.base_url, payload), 200
            except ValueError as exc:
                response, status = {"error": str(exc)}, 400
            finally:
                state.busy.release()
            self._send_json(response, status=status)
            return
        if path in ("/api/lab/experts", "/api/lab/experts/run"):
            self._handle_experts(state, self._request_payload, run=path.endswith("/run"))
            return

        if path in ("/api/lab/run", "/api/lab/evaluate"):
            self._handle_lab(state, evaluate=path == "/api/lab/evaluate")
            return

        if path == "/api/lab/save":
            self._save_lab_direction(state)
            return

        if path == "/api/model":
            payload = self._read_json_body()
            model_id = payload.get("model_id") if payload else None
            model_path = payload.get("path") if payload else None
            if not isinstance(model_id, str) and not isinstance(model_path, str):
                self._send_json({"error": "model_id or path required"}, status=400)
                return
            accelerator = payload.get('accelerator', 'cpu')
            if accelerator not in ('cpu', 'intel-gpu'):
                self._send_json({'error': 'Choose CPU or Intel GPU.'}, status=400)
                return
            self._handle_model_switch(state, model_id, model_path, accelerator, payload.get("launch_options"))
            return

        if path == "/api/reset":
            payload = self._send_reset(state)
            return

        if path == "/api/abort":
            state.abort_event.set()
            self._send_json({"ok": True})
            return

        if path == "/api/script-decision":
            payload = self._read_json_body() or {}
            with state.script_lock:
                approval = state.script_approval
                accepted = (approval is not None and not state.abort_event.is_set()
                            and approval.decide(payload.get("id"), payload.get("sha256"), payload.get("approve")))
            self._send_json({"ok": accepted}, status=200 if accepted else 409)
            return

        if path == "/api/session/new":
            if not state.busy.acquire(blocking=False):
                self._send_json({"error": "a turn is running"}, status=409)
                return
            try:
                self._send_json(state.session_new())
            finally:
                state.busy.release()
            return

        if path == "/api/session/load":
            payload = self._read_json_body()
            file_name = payload.get("file") if payload else None
            if not isinstance(file_name, str) or not file_name.strip():
                self._send_json({"error": "file required"}, status=400)
                return
            if not state.busy.acquire(blocking=False):
                self._send_json({"error": "a turn is running"}, status=409)
                return
            try:
                self._send_json(state.session_load(file_name.strip()))
            finally:
                state.busy.release()
            return

        if path == "/api/session/delete":
            payload = self._read_json_body()
            file_name = payload.get("file") if payload else None
            if not isinstance(file_name, str) or not file_name.strip():
                self._send_json({"error": "file required"}, status=400)
                return
            if not state.busy.acquire(blocking=False):
                self._send_json({"error": "a turn is running"}, status=409)
                return
            try:
                self._send_json(state.session_delete(file_name))
            finally:
                state.busy.release()
            return

        if path == "/api/session/save":
            if not state.busy.acquire(blocking=False):
                self._send_json({"error": "a turn is running"}, status=409)
                return
            try:
                self._send_json(state.session_save())
            finally:
                state.busy.release()
            return

        if path == "/api/session/clear-all":
            if not state.busy.acquire(blocking=False):
                self._send_json({"error": "a turn is running"}, status=409)
                return
            try:
                self._send_json(state.session_clear_all())
            finally:
                state.busy.release()
            return

        if path == "/api/chat":
            payload = self._read_json_body()
            prompt = payload.get("prompt") if payload else None
            if not isinstance(prompt, str) or not prompt.strip():
                self._send_json({"error": "empty prompt"}, status=400)
                return
            self._handle_chat(state, prompt.strip())
            return

        if path == "/api/compact":
            if not state.busy.acquire(blocking=False):
                self._send_json({"error": "a turn is running"}, status=409)
                return
            try:
                state.abort_event = threading.Event()
                payload = self._read_json_body()
                kind = (payload.get("type") if payload else "") or "tools"
                if kind == "tools":
                    self._send_json(state.compact_tools())
                elif kind == "memory":
                    self._send_json(state.compact_memory())
                else:
                    self._send_json({"error": "unknown type: " + str(kind)}, status=400)
            finally:
                state.busy.release()
            return

        self._send_json({"error": "not found"}, status=404)

    def _send_reset(self, state: GuiState) -> None:
        if not state.busy.acquire(blocking=False):
            self._send_json({"error": "a turn is running"}, status=409)
            return
        try:
            self._send_json(state.reset_conversation())
        finally:
            state.busy.release()

    # -- model switching ------------------------------------------------------

    def _acquire_workspace(self, state, conflict):
        if state.busy.acquire(blocking=False):
            return True
        self._send_json({"error": conflict}, status=409)
        return False

    def _handle_experts(self, state: GuiState, payload: dict, *, run: bool) -> None:
        prompt = payload.get("prompt")
        limit = payload.get("max_tokens", 128)
        enabled = True if run else payload.get("enabled")
        if run and (not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 8000
                    or type(limit) is not int or not 1 <= limit <= 2048):
            self._send_json({"error": "Enter a prompt and a token limit between 1 and 2,048."}, status=400)
            return
        if type(enabled) is not bool:
            self._send_json({"error": "Choose whether to track expert routing."}, status=400)
            return
        if not self._acquire_workspace(state, "Wait for the current operation to finish."):
            return
        try:
            response = self._expert_action(state, enabled, run, prompt, limit)
            status = 200
        except GuiStreamAbort:
            response, status = {"error": "Inference stopped. The trace is partial."}, 409
        except (RecoverableBackendError, OSError, ValueError) as exc:
            response, status = {"error": str(exc)}, 409
        finally:
            state.busy.release()
        self._send_json(response, status=status)

    def _expert_action(self, state, enabled, run, prompt, limit):
        url = state.backend.base_url
        previous = expert_snapshot(url)
        if not previous.get("available") or previous.get("status") == "running":
            raise ValueError("Load a supported Qwen4 model on CPU and wait until it is idle.")
        current = expert_snapshot(url, enabled)
        if current.get("enabled") is not enabled:
            raise ValueError("Could not change tracking. Check the model and try again.")
        if not run:
            return current
        try:
            state.abort_event = threading.Event()
            def check_stop(_):
                if state.abort_event.is_set():
                    raise GuiStreamAbort()

            backend = LlamaServerBackend(base_url=url, timeout=900, thinking=False)
            result = backend.chat_stream([{"role": "user", "content": prompt}], tools=None,
                                         temperature=0.0, max_tokens=limit, on_delta=check_stop,
                                         on_progress=check_stop)
            return {"answer": result.content, "finish_reason": result.finish_reason,
                    "completion_tokens": result.completion_tokens}
        finally:
            if not previous["enabled"]:
                expert_snapshot(url, False)

    def _handle_lab(self, state: GuiState, *, evaluate: bool = False) -> None:
        payload = self._read_json_body() or {}
        if "experiment" in payload or payload.get("variant", "custom") != "custom":
            self._send_json({"error": "Enter a test prompt directly."}, status=400)
            return
        prompt = payload.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 2000 or "\x00" in prompt:
            self._send_json({"error": "Enter a test prompt of 1 to 2,000 characters."}, status=400)
            return
        prompt = prompt.strip()
        if evaluate:
            direction = LAB_DIRECTIONS.get(prompt)
            if direction is None:
                self._send_json({"error": "Use a supported test prompt to evaluate scales."}, status=400)
                return
            goal = payload.get("expected_result")
            if not isinstance(goal, str) or not goal.strip() or len(goal) > 800 or "\x00" in goal:
                self._send_json({"error": "Enter an expected result of 1 to 800 characters."}, status=400)
                return
            try:
                scales = parse_lab_scales(payload["scales"]) if "scales" in payload else direction.trial_scales()
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=400)
                return
        if not state.busy.acquire(blocking=False):
            self._send_json({"error": "Wait for the current response to finish."}, status=409)
            return
        try:
            try:
                props = state.manager.lab_model_props(require_steering=evaluate)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=409)
                return
            if not evaluate and "directional_steering" not in props:
                self._send_json({"error": "Orbit could not verify that steering is off."}, status=409)
                return
            if evaluate:
                model_path = props.get("model_path")
                model = Path(model_path) if isinstance(model_path, str) and model_path else None
                state.lab_direction_draft = None
                trace = state.lab_trace = LabTrace(scales)
                try:
                    result = self._evaluate_lab_goal(state, direction, prompt, goal.strip(), trace, model)
                except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired):
                    trace.update("failed")
                    raise
                self._send_json(result)
            elif props["directional_steering"] is not None:
                try:
                    base, original = state.manager.lab_selection()
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, status=409)
                    return
                if original is None:
                    self._send_json({"error": "Orbit could not verify the current steering configuration."}, status=409)
                    return
                try:
                    neutral_props = self._select_lab_launch(state.manager, base, self._neutral_lab_launch(original))
                    result = self._run_lab_prompt(state.manager, neutral_props, prompt)
                finally:
                    state._context_cache = (None, None)
                    self._restore_lab_launch(state.manager, base, original)
                self._send_json(result)
            else:
                self._send_json(self._run_lab_prompt(state.manager, props, prompt))
        except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
            self._send_json({"error": str(exc)}, status=500)
        finally:
            if evaluate:
                state._context_cache = (None, None)
            state.busy.release()

    def _run_lab_prompt(self, manager: ServerManager, props: dict, prompt: str, *, on_progress=None) -> dict:
        backend = LlamaServerBackend(base_url=manager.base_url, timeout=120, thinking=False)
        if "none" in props.get("reasoning_effort_levels", []):
            backend.reasoning_effort = "none"
        runtime = ChatRuntime(backend=backend)
        start = time.monotonic()
        result = runtime.ask_chat(prompt, temperature=0.0, max_tokens=480, on_final_delta=lambda _text: None,
                                  **({"on_progress": on_progress} if on_progress is not None else {}))
        return {
            "prompt": prompt, "answer": result.content, "finish_reason": result.finish_reason,
            "elapsed": round(time.monotonic() - start, 2), "steering": props.get("directional_steering"),
            "prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens,
            "configuration": {
                **{key: props.get(key) for key in (
                    "model_path", "ctx_size", "native_threads", "native_threads_batch",
                    "batch_size", "ubatch_size", "orbit_build",
                )},
                "repack": props.get("cpu_repack", manager.active_launch_options().get("repack")),
            },
        }

    def _evaluate_lab_goal(self, state: GuiState, direction: LabDirection, prompt: str, goal: str,
                           trace: LabTrace, model: Path | None) -> dict:
        manager = state.manager
        base, original = manager.lab_selection()
        neutral = self._neutral_lab_launch(original)

        def run(step: str, launch: ModelLaunch, message: str) -> dict:
            trace.update(step, activity="connecting")
            props = self._select_lab_launch(manager, base, launch)
            scale = launch.direction_scale or 0
            trace.update(step, activity="running", scale=scale)

            def progress(event):
                activations = None
                if scale and event.phase == "generation" and event.lab_activations is not None:
                    activations = {"id": f"{trace.id}:{step}:{event.current}", "step": step,
                                   "token": event.current, "scale": scale, "stages": event.lab_activations}
                trace.update(step, activity="running", scale=scale, progress=_progress_payload(event),
                             activations=activations)

            return self._run_lab_prompt(manager, props, message, on_progress=progress)

        def capture_progress(done, total):
            trace.update("extract", activity="normalizing" if done == total else "capturing",
                         progress={"current": done, "total": total, "phase": "pairs"})

        with tempfile.TemporaryDirectory(prefix="orbit-lab-") as sandbox:
            directory = Path(sandbox)
            target, contrast = direction.write_examples(directory)
            output = directory / "bank.direction"
            manager.capture_lab_direction(target, contrast, output, state.models_dir, on_pair=capture_progress)
            inspection = direction_inspection(output, model)
            trace.bank = inspection
            digest = request_digest(with_chat_system_prompt([{"role": "user", "content": prompt}]))
            candidates = [replace(ModelLaunch.parse(
                {**neutral.payload(), "direction_file": str(output), "direction_scale": scale},
                workdir=state.workdir, model_id=IQ1S_TRIAL_ID, accelerator="cpu"), lab_activation_digest=digest)
                          for scale in trace.scales]
            trials = []
            try:
                trials.append(run("baseline", neutral, prompt))
                for index, launch in enumerate(candidates, 1):
                    trials.append(run(f"trial{index}", launch, prompt))
                if any(trial["configuration"] != trials[0]["configuration"] for trial in trials[1:]):
                    raise RuntimeError("The model configuration changed during the comparison.")
                review = run("review", neutral, goal_review_prompt(prompt, goal, trials))
            finally:
                trace.update("restore", activity="connecting")
                self._restore_lab_launch(manager, base, original)

            verdicts, winner = goal_verdicts(trials, review)
            recommendation = None
            if winner is not None:
                winning_launch = candidates[winner - 1]
                draft = LabDirectionDraft(uuid.uuid4().hex, direction.name, winning_launch.direction_scale, winning_launch.direction_bytes)
                state.lab_direction_draft = draft
                recommendation = {"draft": draft.id, "scale": draft.scale}
                trace.suggested_scale = draft.scale
            trace.update("done")
            return {"trials": trials, "verdicts": verdicts, "inspection": inspection,
                    "recommendation": recommendation}

    @staticmethod
    def _neutral_lab_launch(original: ModelLaunch | None) -> ModelLaunch:
        return replace(original or ModelLaunch(), direction_file=None, direction_scale=None,
                       direction_sha256=None, direction_component=None, direction_bytes=None,
                       lab_activation_digest=None)

    @staticmethod
    def _select_lab_launch(manager: ServerManager, base: list[str], launch: ModelLaunch | None) -> dict:
        expected = launch or ModelLaunch()
        if not manager.matches_loaded(IQ1S_TRIAL_ID, None, "cpu", launch=expected):
            if not manager.restart(base, launch=launch):
                raise RuntimeError("Could not reconnect the model for the LAB run.")
        props = manager.lab_model_props()
        if "directional_steering" not in props or not expected.matches(props):
            raise RuntimeError("LAB could not verify the active steering settings.")
        return props

    def _restore_lab_launch(self, manager: ServerManager, base: list[str], original: ModelLaunch | None) -> None:
        try:
            self._select_lab_launch(manager, base, original)
        except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
            # A failed restart can leave the preceding trial loaded.
            try:
                manager.disconnect_owned()
            except AdoptedServerError:
                pass
            raise RuntimeError("Could not restore the original model settings. Load the model again.") from exc

    def _save_lab_direction(self, state: GuiState) -> None:
        key = (self._read_json_body() or {}).get("draft")
        if not state.busy.acquire(blocking=False):
            self._send_json({"error": "Wait for the current response to finish."}, status=409)
            return
        try:
            draft = state.lab_direction_draft
            if draft is None or key != draft.id:
                self._send_json({"error": "This LAB recommendation has expired. Evaluate the scales again."}, status=409)
                return
            try:
                direction = import_direction_stream(state.workdir, f"{draft.direction_name}.ff.direction",
                                                    BytesIO(draft.bank), len(draft.bank))
            except (OSError, ValueError) as exc:
                self._send_json({"error": str(exc)}, status=500)
                return
            state.lab_direction_draft = None
            self._send_json({"direction": direction, "scale": draft.scale})
        finally:
            state.busy.release()

    def _handle_disconnect(self, state: GuiState) -> None:
        if not state.busy.acquire(blocking=False):
            self._send_json({"error": "Finish or stop the response before disconnecting the model."}, status=409)
            return
        try:
            try:
                state.manager.disconnect_owned()
            except AdoptedServerError as exc:
                self._send_json({"error": str(exc)}, status=409)
                return
            except (OSError, subprocess.TimeoutExpired) as exc:
                self._send_json({"error": f"Could not stop the model: {exc}"}, status=500)
                return
            state._context_cache = (None, None)
            self._send_json({"ok": True, "message": "Model unloaded. Its memory has been released."})
        finally:
            state.busy.release()

    def _handle_model_switch(self, state: GuiState, model_id: str | None, model_path: str | None,
                             accelerator: str = "cpu", launch_options: Any = None) -> None:
        manager = state.manager
        if accelerator not in ("cpu", "intel-gpu"):
            self._send_json({"error": "Choose CPU or Intel GPU."}, status=400)
            return
        if not manager.manages:
            self._send_json(
                {
                    "error": (
                        "the GUI does not manage the orbit server; restart it yourself with "
                        "a different --model-id / --model, or relaunch the GUI with --manage-server"
                    )
                },
                status=409,
            )
            return
        if manager.adopted:
            self._send_json({"error": "Orbit was started externally. Switching models requires a server managed by this GUI."}, status=409)
            return
        if not state.busy.acquire(blocking=False):
            self._send_json({"error": "Finish or stop the response before switching models."}, status=409)
            return
        try:
            rows = discover_model_rows(state.models_dir)
            selected = next((r for r in rows if r['available'] and r['verified']
                             and (r.get('intel_gpu_ready', False) if accelerator == 'intel-gpu' else r['backend_ready']) and
                             ((model_id and r["model_id"] == model_id) or
                              (not model_id and model_path and r["path"] and
                               Path(r["path"]).resolve() == Path(model_path).resolve()))), None)
            if selected is None:
                self._send_json({"error": "Model unavailable, unsupported, or its native backend needs building."}, status=400)
                return
            try:
                launch = (ModelLaunch.parse(launch_options, workdir=state.workdir, model_id=selected["model_id"],
                                            accelerator=accelerator) if launch_options is not None else None)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=400)
                return
            if launch is not None and manager._read_props().get("in_flight") is True:
                self._send_json({"error": "Finish or stop the active response before applying startup settings."}, status=409)
                return
            extra = (["--model-id", selected["model_id"]] if selected["model_id"]
                     else ["--model", str(selected["path"])])
            extra += ['--accelerator', accelerator]
            if accelerator == 'intel-gpu':
                extra += ['--threads', '1', '--threads-batch', '1']
            try:
                options = {'launch': launch} if launch is not None else {}
                ok = manager.matches_loaded(selected['model_id'], selected['path'], accelerator, **options)
                if not ok:
                    if accelerator == "cpu":
                        memory_error = manager.cpu_switch_memory_error(extra)
                        if memory_error:
                            self._send_json({"error": memory_error}, status=409)
                            return
                    ok = manager.restart(extra, **options)
            except AdoptedServerError as exc:
                self._send_json({"error": str(exc)}, status=409)
                return
            except subprocess.TimeoutExpired:
                self._send_json({"error": "Model shutdown timed out. Wait for it to stop before switching again."}, status=503)
                return
            except (OSError, RuntimeError, KeyError, ValueError) as exc:
                self._send_json({"error": f"Server startup failed: {exc}"}, status=500)
                return
            if not ok:
                self._send_json({"error": "Server startup failed: see gui/server.log. Your conversation has been preserved."}, status=500)
                return
            # Reset history only after successful restart, never on a refused switch.
            state.connect_backend(manager.base_url)
            props = state.backend.backend_props()
            settings = state.settings
            if ((settings.tools == "script" and not workspace_supported(props))
                    or (settings.tools == "terminal" and not terminal_scope_supported(props))):
                settings = replace(settings, tools="on")
            if settings.reasoning_effort not in props.get("reasoning_effort_levels", []):
                settings = replace(settings, reasoning_effort=None)
            state.apply_settings(settings)
            state.session_store = None
            state.session_name = None
            state.session_model = None
            self._send_json(state.status_payload())
        finally:
            state.busy.release()

    # -- the SSE turn --------------------------------------------------------

    def _handle_chat(self, state: GuiState, prompt: str) -> None:
        if not state.busy.acquire(blocking=False):
            self._send_json({"error": "a turn is already running"}, status=409)
            return
        worker: threading.Thread | None = None
        try:
            events: "queue.Queue[dict[str, Any] | None]" = queue.Queue()
            turn_abort = threading.Event()
            state.abort_event = turn_abort
            def owned_turn() -> None:
                try:
                    run_turn(state, prompt, events, abort_event=turn_abort)
                finally:
                    state.busy.release()
            worker = self.server.start_owned_thread(owned_turn)
            if worker is None:
                turn_abort.set()
                self._send_json({"error": "interface is closing"}, status=503)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            while True:
                try:
                    event = events.get(timeout=1)
                except queue.Empty:
                    self.wfile.write(b": keep-alive\n\n")
                    self.wfile.flush()
                    continue
                if event is None:
                    break
                chunk = b"data: " + json.dumps(event, ensure_ascii=False).encode("utf-8") + b"\n\n"
                self.wfile.write(chunk)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            # The tab went away mid-turn: stop the model, do not leak the lock.
            turn_abort.set()
        finally:
            if worker is not None:
                if worker.is_alive():
                    turn_abort.set()
                worker.join(timeout=2)
            else:
                state.busy.release()
            # The worker owns the lock until inference/rollback actually ends.
            # Never clear cancellation or unlock while it is still alive.
            # HTTP/1.1 keep-alive cannot continue after a streaming body whose
            # length the client never knew; close the connection.
            self.close_connection = True


def _parse_settings(payload: dict[str, Any]) -> GuiSettings:
    tools = payload.get("tools", "on")
    if tools not in ("on", "off", "custom", "script", "terminal"):
        raise ValueError("tools must be 'on', 'off', 'custom', 'script' or 'terminal'")
    selected = payload.get("selected_tools", [])
    if (not isinstance(selected, list) or len(selected) > len(TOOL_CHOICES)
            or any(not isinstance(tool, str) or tool not in TOOL_CHOICES for tool in selected)
            or len(set(selected)) != len(selected)):
        raise ValueError("selected_tools must contain unique supported tool names.")
    if tools == "custom":
        if not _CUSTOM_TOOLS_SUPPORTED:
            raise ValueError("Custom tools require a runtime that supports file scoping.")
        if not selected:
            raise ValueError("Select at least one tool or choose Off.")
    think = payload.get("think", False)
    if not isinstance(think, bool):
        raise ValueError("think must be a boolean")
    max_tokens = payload.get("max_tokens", 2048)
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or not 16 <= max_tokens <= 8192:
        raise ValueError("max_tokens must be an integer in [16, 8192]")
    temperature = payload.get("temperature", 0.0)
    if not isinstance(temperature, (int, float)) or isinstance(temperature, bool) or not 0.0 <= float(temperature) <= 2.0:
        raise ValueError("temperature must be a number in [0.0, 2.0]")
    effort = parse_reasoning_effort(payload.get("reasoning_effort"))
    if tools == "script":
        if think or effort not in (None, "none"):
            raise ValueError("Script workspace uses minimum reasoning effort.")
        effort = "none"
    return GuiSettings(
        reasoning_effort=effort,
        tools=tools,
        selected_tools=tuple(tool for tool in TOOL_CHOICES if tool in selected),
        think=False if effort is not None else think,
        max_tokens=max_tokens,
        temperature=float(temperature),
    )


class GuiServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], state: GuiState) -> None:
        self.state = state
        self.closing = False
        self._owned_lock = threading.Lock()
        self._owned_threads: set[threading.Thread] = set()
        self._inbound: set[socket.socket] = set()
        super().__init__(address, GuiRequestHandler)

    def start_owned_thread(self, target, *, connection=None):
        def run():
            try:
                target()
            finally:
                with self._owned_lock:
                    self._owned_threads.discard(threading.current_thread())
                    if connection is not None:
                        self._inbound.discard(connection)
        with self._owned_lock:
            if self.closing:
                return None
            thread = threading.Thread(target=run, daemon=True)
            self._owned_threads.add(thread)
            if connection is not None:
                self._inbound.add(connection)
            try:
                thread.start()
            except BaseException:
                self._owned_threads.discard(thread)
                self._inbound.discard(connection)
                raise
            return thread

    def process_request(self, request, client_address):
        thread = self.start_owned_thread(
            lambda: self.process_request_thread(request, client_address),
            connection=request)
        if thread is None:
            self.shutdown_request(request)

    def handle_error(self, request, client_address):
        if not self.closing:
            # Avoid the default daemon-thread traceback's buffered stderr.
            _log("[gui] request failed: " + str(sys.exc_info()[1]))

    def begin_shutdown(self):
        with self._owned_lock:
            self.closing = True
            self.state.abort_event.set()
            self.state.manager.request_shutdown()
            connections = tuple(self._inbound)
        for connection in connections:
            try:
                connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def server_close(self, *, deadline=None):
        self.begin_shutdown()
        super().server_close()
        # The manager is stopped first by main, unblocking owned inference.
        # An externally started backend is never killed or waited on forever.
        deadline = time.monotonic() + 5.0 if deadline is None else deadline
        while True:
            with self._owned_lock:
                pending = [t for t in self._owned_threads
                           if t is not threading.current_thread()]
            if not pending or time.monotonic() >= deadline:
                break
            for thread in pending:
                thread.join(timeout=max(0.0, deadline - time.monotonic()))
        with self._owned_lock:
            pending_count = sum(t is not threading.current_thread()
                                for t in self._owned_threads)
        if pending_count:
            _log(f"[gui] unclean shutdown: {pending_count} owned threads still active")
        return pending_count == 0


def _startup_model_args(models_dir: Path | None = None) -> list[str]:
    """Args that select an actually-present model for the GUI-owned spawn.

    The orbit server's default startup model may be MISSING on this machine
    (the spawn then dies honestly with "target model not found" and the GUI
    comes up with no backend). Instead the GUI starts on the first AVAILABLE
    verified model — the same choice the user can make from the model panel.
    Local-only models (no model_id) are selected by physical path.
    """
    try:
        rows = discover_model_rows(models_dir)
    except Exception:
        return []  # discovery is best-effort; the server default still applies
    rows.sort(key=lambda row: row.get("model_id") != "inkling2-mini-ud-q4-k-m")
    for row in rows:
        if row.get("selectable"):
            if row.get("model_id"):
                return ["--model-id", row["model_id"]]
            if row.get("path"):
                return ["--model", str(row["path"])]
    return []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="orbit-gui", description="Local Orbit GUI bridge")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Local port (default {DEFAULT_PORT}).")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (loopback only).")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="Orbit native server base URL.")
    parser.add_argument("--workdir", default=".", help="Working directory for the session and its tools.")
    parser.add_argument(
        "--manage-server",
        action="store_true",
        help="The bridge owns the orbit server subprocess (allows model switching from the GUI).",
    )
    parser.add_argument("--start-unloaded", action="store_true", help="Start the managed GUI without loading a model; Models can load one later.")
    parser.add_argument("--accelerator", choices=("cpu", "intel-gpu"), default="cpu")
    parser.add_argument("--model-id", help="Initial model for the managed server.")
    parser.add_argument("--models-dir", type=Path, help="Model store (default: Orbit configuration).")
    parser.add_argument("--session-dir", type=Path, help="Optional separate conversation store.")
    parser.add_argument("--ctx", type=int, default=8192)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--threads-batch", type=int, default=6)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--ubatch", type=int, default=128)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535 or min(args.ctx, args.threads, args.threads_batch, args.batch, args.ubatch) <= 0:
        parser.error("ports and server parameters must be positive")

    if args.start_unloaded and not args.manage_server:
        parser.error("--start-unloaded requires --manage-server")

    host = args.host.strip("[]").lower()
    if host not in _LOOPBACK_HOSTS:
        parser.error("refusing to bind a non-loopback host: this GUI drives local shell tools")

    workdir = Path(args.workdir).expanduser().resolve()
    if not workdir.is_dir():
        parser.error("workdir must be an existing directory")
    fixed = ["--ctx", str(args.ctx), "--threads", str(args.threads),
             "--threads-batch", str(args.threads_batch), "--batch", str(args.batch),
             "--ubatch", str(args.ubatch), "--think", "off", "--repack", "off"]
    if args.models_dir:
        fixed += ["--models-dir", str(args.models_dir.expanduser().resolve())]
    try:
        manager = ServerManager(base_url=args.base_url, manages=args.manage_server, server_args=fixed)
    except ValueError as exc:
        parser.error(str(exc))
    state = GuiState(base_url=manager.base_url, workdir=workdir, manager=manager,
                     models_dir=args.models_dir, session_root=args.session_dir)
    server = GuiServer((host, args.port), state)
    if args.start_unloaded:
        manager.unloaded = True
    if args.manage_server and not args.start_unloaded:
        try:
            selection = ["--model-id", args.model_id] if args.model_id else _startup_model_args(args.models_dir)
            selection += ['--accelerator', args.accelerator]
            if args.accelerator == 'intel-gpu':
                selection += ['--threads', '1', '--threads-batch', '1']
            manager.start(selection)
        except Exception:
            server.server_close()
            manager.stop()
            raise
    url = f"http://127.0.0.1:{args.port}/"
    print(f"[gui] Orbit GUI on {url}")
    print(f"[gui] bridging to orbit server at {args.base_url}")
    if args.manage_server:
        print("[gui] managing the orbit server subprocess (model switching enabled)")
        print("[gui] model unloaded; choose a model in Models" if args.start_unloaded else "[gui] loading model; the page will show when it is ready")
    print("[gui] Ctrl-C to stop")
    def stop_signal(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop_signal)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[gui] stopped")
    finally:
        deadline = time.monotonic() + 65.0
        server.begin_shutdown()
        try:
            manager.stop(deadline=deadline)
        finally:
            drained = server.server_close(deadline=deadline)
    return 0 if drained else 1


if __name__ == "__main__":
    raise SystemExit(main())
