"""Bounded main-body text extraction from a Word document."""

import hashlib
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile
from zlib import error as CompressionError

from .file_tools import StableTextSnapshot, _read_stable_regular_file


MAX_DOCX_BYTES = 32 * 1024 * 1024
MAX_DOCUMENT_XML_BYTES = 8 * 1024 * 1024
DOCX_TEXT_CHARS = 3_000
WORD_NAMESPACES = {
    "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}",
    "{http://purl.oclc.org/ooxml/wordprocessingml/main}",
}


class _WordBody:
    def __init__(self):
        self.body_depth = 0
        self.in_text = False
        self.paragraphs = []
        self.pending = []

    def start(self, tag, attributes):
        namespace, separator, name = tag.rpartition("}")
        if self.body_depth:
            self.body_depth += 1
        elif namespace + separator in WORD_NAMESPACES and name == "body":
            self.body_depth = 1
        if not self.body_depth or namespace + separator not in WORD_NAMESPACES:
            return
        if name == "p":
            self.pending.append([])
        elif self.pending and name == "t":
            self.in_text = True
        elif self.pending and name in {"tab", "br", "cr"}:
            self.pending[-1].append("\t" if name == "tab" else "\n")

    def data(self, text):
        if self.in_text and self.pending:
            self.pending[-1].append(text)

    def end(self, tag):
        if not self.body_depth:
            return
        namespace, separator, name = tag.rpartition("}")
        if namespace + separator in WORD_NAMESPACES:
            if name == "p" and self.pending:
                paragraph = "".join(self.pending.pop()).strip()
                if paragraph:
                    self.paragraphs.append(paragraph)
            elif name == "t":
                self.in_text = False
        self.body_depth -= 1

    def doctype(self, name, public_id, system_id):
        raise ElementTree.ParseError("Document type declarations are unsupported.")

    def close(self):
        return "\n".join(self.paragraphs)


def load_docx_text(path: str, *, workdir: Path) -> tuple[StableTextSnapshot, str] | str:
    snapshot = _read_stable_regular_file(path, workdir=workdir, max_bytes=MAX_DOCX_BYTES)
    if isinstance(snapshot, str):
        return snapshot
    try:
        with ZipFile(BytesIO(snapshot.raw)) as archive:
            member = archive.getinfo("word/document.xml")
            if member.file_size > MAX_DOCUMENT_XML_BYTES:
                return "error: Word document XML exceeds 8 MiB"
            with archive.open(member) as source:
                document = source.read(MAX_DOCUMENT_XML_BYTES + 1)
        if len(document) > MAX_DOCUMENT_XML_BYTES:
            return "error: Word document XML exceeds 8 MiB"
        parser = ElementTree.XMLParser(target=_WordBody())
        parser.feed(document)
        text = parser.close()
    except (BadZipFile, CompressionError, ElementTree.ParseError, KeyError, NotImplementedError,
            RuntimeError, ValueError, OSError):
        return "error: unable to extract main text from DOCX"

    if not text:
        return "error: no main-body text extracted from DOCX"
    return snapshot, text


def read_docx_text(path: str, *, workdir: Path, edge: str | None = None, lines: int = 0) -> str:
    loaded = load_docx_text(path, workdir=workdir)
    if isinstance(loaded, str):
        return loaded
    snapshot, text = loaded
    contents = text.splitlines()
    if edge == "start":
        selected = "\n".join(contents[:lines])
    elif edge == "end":
        selected = "\n".join(contents[-lines:]) if lines else ""
    else:
        selected = text
    if edge is None and len(selected) > DOCX_TEXT_CHARS:
        boundary = DOCX_TEXT_CHARS // 2 - 100
        opening, closing = selected[:boundary], selected[-boundary:]
        opening = opening.rsplit("\n", 1)[0] if "\n" in opening else opening
        closing = closing.split("\n", 1)[1] if "\n" in closing else closing
        excerpt = opening + "\n[... middle of document omitted ...]\n" + closing
        coverage = "main-body boundary excerpts"
    else:
        excerpt = selected[-DOCX_TEXT_CHARS:] if edge == "end" else selected[:DOCX_TEXT_CHARS]
        coverage = "main-body text" if excerpt == text else "main-body excerpt"
    relative = snapshot.target.relative_to(workdir.expanduser().resolve())
    return "\n".join([
        "docx_text: true",
        f"path: {relative}",
        f"bytes: {snapshot.size}",
        f"sha256: {hashlib.sha256(snapshot.raw).hexdigest()}",
        f"coverage: {coverage}",
        "content:",
        excerpt,
    ])
