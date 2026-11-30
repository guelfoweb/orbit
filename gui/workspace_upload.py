"""Import a browser-selected document as an ordinary workspace file."""

import base64
import re
from io import BytesIO
from pathlib import Path
from tempfile import mkdtemp
from typing import BinaryIO


MAX_DIRECTION_BYTES = 1 << 20
MAX_TEXT_ATTACHMENT_BYTES = 720 * 1024
MAX_DOCUMENT_ATTACHMENT_BYTES = 32 * 1024 * 1024
DOCUMENT_HEADERS = {".pdf": b"%PDF-", ".docx": b"PK\x03\x04"}
TEXT_TYPES = {".txt", ".md", ".csv", ".json", ".log"}


class AttachmentTooLarge(ValueError):
    pass


def _read_chunk(source: BinaryIO, size: int) -> bytes:
    chunk = source.read(size)
    if len(chunk) != size:
        raise ValueError("The upload ended before the entire file arrived.")
    return chunk


def _upload_name(name: str) -> Path:
    if (not isinstance(name, str) or not name or len(name) > 255
            or any(char in name for char in "/\\")
            or any(ord(char) < 32 or ord(char) == 127 for char in name)):
        raise ValueError("Invalid filename.")
    return Path(name)


def import_document_stream(workdir: Path, name: str, source: BinaryIO, size: int) -> dict:
    name_path = _upload_name(name)
    suffix = name_path.suffix.lower()
    document_header = DOCUMENT_HEADERS.get(suffix)
    if document_header is None and suffix not in TEXT_TYPES:
        raise ValueError("Choose a TXT, MD, CSV, JSON, LOG, PDF or DOCX file.")
    maximum = MAX_DOCUMENT_ATTACHMENT_BYTES if document_header else MAX_TEXT_ATTACHMENT_BYTES
    if size > maximum:
        limit = "32 MiB" if document_header else "720 KiB"
        raise AttachmentTooLarge(f"Files of this type must be {limit} or smaller.")
    if size <= 0:
        raise ValueError("Choose a nonempty file.")

    first = _read_chunk(source, min(size, 64 * 1024) if document_header else size)
    if document_header:
        if not first.startswith(document_header):
            raise ValueError(f"The file does not have a {suffix[1:].upper()} header.")
    else:
        try:
            first.decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError("Text documents must use UTF-8.") from None
        if b"\x00" in first:
            raise ValueError("The text document contains binary data.")

    return _store_upload(workdir, name_path, suffix, first, source, size)


def import_direction_stream(workdir: Path, name: str, source: BinaryIO, size: int) -> dict:
    name_path = _upload_name(name)
    if size > MAX_DIRECTION_BYTES:
        raise AttachmentTooLarge("Direction files must be 1 MiB or smaller.")
    if size <= 0:
        raise ValueError("Choose a nonempty direction file.")

    from orbit.native_llama.directional_steering import SteeringDirection

    def validate(path: Path) -> None:
        direction = SteeringDirection.read(path)
        if (direction.layers, direction.width) != (48, 2304):
            raise ValueError("The direction file does not match the Inkling IQ1_S graph.")

    first = _read_chunk(source, min(size, 64 * 1024))
    return _store_upload(workdir, name_path, ".direction", first, source, size,
                         prefix="direction-", validate=validate)


def _store_upload(workdir: Path, name: Path, suffix: str, first: bytes, source: BinaryIO,
                  size: int, *, prefix="file-", validate=None) -> dict:
    workdir = workdir.resolve()
    root = workdir / "attachments"
    root.mkdir(exist_ok=True)
    if root.resolve() != root:
        raise ValueError("The workspace attachments directory must not be a symbolic link.")
    directory = Path(mkdtemp(prefix=prefix, dir=root))
    stem = re.sub(r"[^a-zA-Z0-9._-]+", "-", name.stem).strip(".-")[:80] or "document"
    target = directory / (stem + suffix)
    partial = directory / ".upload"
    try:
        with partial.open("xb") as file:
            file.write(first)
            remaining = size - len(first)
            while remaining:
                chunk = _read_chunk(source, min(remaining, 64 * 1024))
                file.write(chunk)
                remaining -= len(chunk)
        if validate is not None:
            validate(partial)
        partial.rename(target)
    except (OSError, ValueError):
        partial.unlink(missing_ok=True)
        directory.rmdir()
        raise
    return {"name": name.name, "path": target.relative_to(workdir).as_posix(), "size": size}


def import_document(workdir: Path, name: str, encoded: str) -> dict:
    """Compatibility for the original JSON upload format."""
    if not isinstance(encoded, str):
        raise ValueError("File contents are required.")
    if len(encoded) > 4 * ((MAX_TEXT_ATTACHMENT_BYTES + 2) // 3):
        raise AttachmentTooLarge("JSON uploads must be 720 KiB or smaller.")
    try:
        data = base64.b64decode(encoded, validate=True)
    except ValueError:
        raise ValueError("The file contents are invalid.") from None
    if len(data) > MAX_TEXT_ATTACHMENT_BYTES:
        raise AttachmentTooLarge("JSON uploads must be 720 KiB or smaller.")
    return import_document_stream(workdir, name, BytesIO(data), len(data))
