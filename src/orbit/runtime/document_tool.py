from __future__ import annotations

import hashlib
import os
import re
import selectors
import shutil
import subprocess
import tempfile
from pathlib import Path
from time import monotonic
from typing import Any

from orbit.runtime.document_text import load_docx_text
from orbit.runtime.file_tools import (
    MAX_FULL_DOCUMENT_BYTES, PDF_EXTRACT_TIMEOUT, StableTextSnapshot, _read_stable_regular_file, load_text_file,
)


MAX_PDF_BYTES = 32 * 1024 * 1024
MAX_WORKSPACE_PATH_CHARS = 4096
MAX_WORKSPACE_CURSOR_CHARS = 88
WORKSPACE_PAGE_CHARS = 1_200
DISPLAY_MAX_LINES = 200
DISPLAY_MAX_BYTES = 64 * 1024
FILE_DISPLAY_MARKER = "file_display_result: true"
WORKSPACE_READ_MARKER = "workspace_read: true"


def execute_read_file(arguments: dict[str, Any], *, workdir: Path) -> str:
    path = arguments.get("path")
    if not isinstance(path, str) or not path:
        return "error: read_file requires a non-empty path"
    loaded = load_text_file(path, workdir=workdir, max_bytes=MAX_FULL_DOCUMENT_BYTES)
    if isinstance(loaded, str):
        return loaded
    target, text = loaded
    return _display(target, text, arguments=arguments, workdir=workdir)


def read_file_definition() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read UTF-8 text, PDF text or the body of a DOCX file inside the workspace. "
                "Use the exact path supplied by the user and the returned cursor to continue reading."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "minLength": 1, "maxLength": MAX_WORKSPACE_PATH_CHARS},
                    "cursor": {"type": "string", "maxLength": MAX_WORKSPACE_CURSOR_CHARS},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    }


def execute_workspace_read(arguments: dict[str, Any], *, workdir: Path) -> str:
    path = arguments.get("path")
    if not isinstance(path, str) or not path.strip():
        return "error: read_file requires a non-empty path"
    suffix = Path(path).suffix.lower()
    if suffix == ".docx":
        loaded = load_docx_text(path, workdir=workdir)
    elif suffix == ".pdf":
        loaded = _load_workspace_pdf(path, workdir=workdir)
    else:
        loaded = load_text_file(path, workdir=workdir, max_bytes=MAX_FULL_DOCUMENT_BYTES)
    if isinstance(loaded, str):
        return loaded
    target, text = loaded
    if isinstance(target, StableTextSnapshot):
        target = target.target
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    cursor = arguments.get("cursor")
    offset = 0
    if cursor is not None:
        parsed = _parse_workspace_cursor(cursor)
        if parsed is None:
            return "error: invalid read_file cursor"
        expected_digest, offset = parsed
        if expected_digest != digest:
            return "error: file changed since the previous page; restart from the first page"
        if offset >= len(text):
            return "error: read_file cursor is at or beyond the end of the file"
    end = min(len(text), offset + WORKSPACE_PAGE_CHARS)
    following = f"r1:{digest}:{end}" if end < len(text) else "none"
    return "\n".join([
        WORKSPACE_READ_MARKER,
        f"path: {_relative(target, workdir)}",
        f"chars: {len(text)}",
        f"sha256: {digest}",
        f"coverage: {'complete' if offset == 0 and end == len(text) else 'partial'}",
        f"char_range: {offset}-{end}",
        f"next_cursor: {following}",
        "content:",
        text[offset:end],
    ])


def _parse_workspace_cursor(cursor: object) -> tuple[str, int] | None:
    if not isinstance(cursor, str) or len(cursor) > MAX_WORKSPACE_CURSOR_CHARS:
        return None
    match = re.fullmatch(r"r1:([0-9a-f]{64}):([1-9][0-9]*)", cursor)
    return (match[1], int(match[2])) if match else None


def _load_workspace_pdf(path: str, *, workdir: Path) -> tuple[StableTextSnapshot, str] | str:
    snapshot = _read_stable_regular_file(path, workdir=workdir, max_bytes=MAX_PDF_BYTES)
    if isinstance(snapshot, str):
        return snapshot
    command = shutil.which("pdftotext")
    if command is None:
        return "error: PDF text extraction requires pdftotext"
    # Give the extractor the frozen bytes. It never reopens the model's path.
    with tempfile.TemporaryFile() as source:
        source.write(snapshot.raw)
        source.seek(0)
        try:
            with subprocess.Popen(
                [command, "-layout", "-", "-"], stdin=source, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            ) as process:
                try:
                    text = _read_pdf_output(process)
                finally:
                    if process.poll() is None:
                        process.kill()
        except (OSError, subprocess.TimeoutExpired):
            return "error: PDF text extraction failed or timed out"
    if isinstance(text, str):
        return text
    decoded = text.decode("utf-8", errors="replace")
    if not decoded.strip():
        return "error: no text extracted from PDF"
    return snapshot, decoded


def _read_pdf_output(process: subprocess.Popen) -> bytes | str:
    assert process.stdout is not None
    output = bytearray()
    deadline = monotonic() + PDF_EXTRACT_TIMEOUT
    with selectors.DefaultSelector() as events:
        events.register(process.stdout, selectors.EVENT_READ)
        while events.select(max(0, deadline - monotonic())):
            if monotonic() >= deadline:
                break
            chunk = os.read(process.stdout.fileno(), min(65536, MAX_FULL_DOCUMENT_BYTES + 1 - len(output)))
            if not chunk:
                if process.wait(timeout=max(0, deadline - monotonic())):
                    return "error: unable to extract PDF text"
                return bytes(output)
            output.extend(chunk)
            if len(output) > MAX_FULL_DOCUMENT_BYTES:
                return "error: extracted PDF text exceeds 1 MiB"
    return "error: PDF text extraction timed out"


def _display(target: Path, text: str, *, arguments: dict[str, Any], workdir: Path) -> str:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    cursor = arguments.get("cursor")
    start_line = arguments.get("start_line", 1)
    if cursor is not None:
        if "start_line" in arguments:
            return "error: cursor and start_line cannot be used together"
        parsed = _parse_cursor(cursor)
        if parsed is None:
            return "error: invalid read_file cursor"
        expected_digest, start_line = parsed
        if expected_digest != digest:
            return "error: file changed since the previous page; restart from the first page"
    line_count = arguments.get("line_count", 100)
    explicit_selection = any(key in arguments for key in ("start_line", "line_count", "cursor"))
    if not isinstance(start_line, int) or isinstance(start_line, bool) or start_line < 1:
        return "error: start_line must be an integer >= 1"
    if not isinstance(line_count, int) or isinstance(line_count, bool) or not 1 <= line_count <= DISPLAY_MAX_LINES:
        return f"error: line_count must be between 1 and {DISPLAY_MAX_LINES}"
    lines = text.splitlines(keepends=True)
    total_lines = len(lines)
    if total_lines == 0:
        return "\n".join(
            [
                FILE_DISPLAY_MARKER,
                f"path: {_relative(target, workdir)}",
                "bytes: 0",
                "lines: 0",
                f"sha256: {digest}",
                "coverage: complete",
                f"selection: {'explicit' if explicit_selection else 'default'}",
                "line_range: none",
                "next_cursor: none",
                "content:",
                "",
            ]
        )
    if start_line > max(1, total_lines):
        return f"error: start_line out of range: {start_line}, total lines {total_lines}"
    selected = "".join(lines[start_line - 1 : start_line - 1 + line_count]) if lines else ""
    selected_bytes = len(selected.encode("utf-8"))
    if selected_bytes > DISPLAY_MAX_BYTES:
        return (
            f"error: selected display page is {selected_bytes} bytes, max {DISPLAY_MAX_BYTES}; "
            "request fewer lines"
        )
    shown = min(line_count, max(0, total_lines - start_line + 1))
    end_line = start_line + shown - 1 if shown else start_line
    complete = start_line == 1 and end_line == total_lines
    return "\n".join(
        [
            FILE_DISPLAY_MARKER,
            f"path: {_relative(target, workdir)}",
            f"bytes: {len(text.encode('utf-8'))}",
            f"lines: {total_lines}",
            f"sha256: {digest}",
            f"coverage: {'complete' if complete else 'partial'}",
            f"selection: {'explicit' if explicit_selection else 'default'}",
            f"line_range: {start_line}-{end_line}",
            f"next_cursor: {f'v1:{digest}:{end_line + 1}' if end_line < total_lines else 'none'}",
            "content:",
            selected,
        ]
    )


def _parse_cursor(value: object) -> tuple[str, int] | None:
    if not isinstance(value, str):
        return None
    match = re.fullmatch(r"v1:([0-9a-f]{64}):([1-9][0-9]*)", value)
    if match is None:
        return None
    return match.group(1), int(match.group(2))


def _relative(target: Path, workdir: Path) -> str:
    return str(target.relative_to(workdir.expanduser().resolve()))
