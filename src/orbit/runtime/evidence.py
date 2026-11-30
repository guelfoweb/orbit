from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
import re
import shlex
import stat
from typing import Callable, Sequence
import uuid
from pathlib import Path
from urllib.parse import urlparse

from orbit.runtime.document_tool import WORKSPACE_READ_MARKER
from orbit.runtime.sessions import DEFAULT_SESSION_ROOT, SessionStore


RAW_REF_PREFIX = "evidence:"
INDEX_FILENAME = "index.json"
#: Phase name for deterministic VBA-source enrichment (the Office/OLE preflight).
#: Defined here, at the lower layer, so both the runtime that produces these
#: records and the classifier that must treat their content as inert agree on
#: one string. A record of this phase holds attacker-controlled macro source, so
#: its kind and status are decided by the phase, never by sniffing the content --
#: otherwise a macro line like `status: ok` would forge the card's framing.
ANALYSIS_OFFICE_PHASE = "analysis_office_vba"
#: The kind an Office VBA-source record carries. Inert: no content-derived
#: enrichment, always `ok` status.
VBA_SOURCE_KIND = "vba_source"
#: The tool name of a sandboxed static-analysis action, and the `_raw` sibling
#: that holds its full output. Their observation text leads with a `status:`
#: line, which the content sniffer would otherwise read as a network fetch --
#: so their kind is decided by the tool, never by the bytes.
ANALYSIS_ACTION_TOOL = "execute_analysis"
ANALYSIS_ACTION_RAW_TOOL = "execute_analysis_raw"
#: The kind a sandboxed analysis action carries. It describes HOW the evidence
#: was obtained (a local action in the offline sandbox), never a network fetch.
ANALYSIS_ACTION_KIND = "analysis_action"
HEAD_CHARS = 700
TAIL_CHARS = 300
COMPAT_INLINE_CHARS = 1200
RECENT_EVIDENCE_LIMIT = 2
RAW_EXCERPT_CHARS = 900
COMPACT_FINAL_RAW_EXCERPT_CHARS = 500
POST_TOOL_ROUTE_TEXT_CHARS = 180
POST_TOOL_ROUTE_OUTPUT_CHARS = 80
POST_TOOL_ROUTE_SMALL_RAW_CHARS = 200
ROUTE_OUTPUT_EXCERPT_CHARS = 400
WEB_FINAL_SNIPPET_CHARS = 220
RAW_MEMORY_CACHE_MAX_CHARS = 256 * 1024


@dataclass(frozen=True)
class EvidenceRecord:
    evidence_id: str
    tool_name: str
    kind: str
    raw_ref: str
    raw_sha256: str
    raw_chars: int
    raw_lines: int
    status: str
    metadata: dict[str, object]
    route_card: str
    final_card: str
    evidence_sequence: int | None = None
    tool_call_id: str | None = None
    user_turn_id: str | None = None
    producer_model_call_id: str | None = None
    produced_by_phase: str | None = None


class EvidenceStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.records: dict[str, EvidenceRecord] = {}
        self.raw_cache: dict[str, str] = {}

    @classmethod
    def for_workdir(cls, workdir: Path, *, root: Path = DEFAULT_SESSION_ROOT) -> "EvidenceStore":
        session_path = SessionStore.for_workdir(workdir, root=root).path
        store = cls(session_path.parent / f"{session_path.stem}.evidence")
        store.load_index()
        return store

    def clear_memory(self) -> None:
        self.cleanup_ephemeral()
        self.records.clear()
        self.raw_cache.clear()

    def load_index(self) -> None:
        self.records.clear()
        for evidence_id, value in self._load_index().items():
            if not isinstance(evidence_id, str) or not isinstance(value, dict):
                continue
            record = _record_from_index(value)
            if record is not None:
                self.records[record.evidence_id] = record
        self.cleanup_ephemeral()

    def add(self, tool_name: str, content: str, *, metadata: dict[str, object] | None = None) -> EvidenceRecord:
        record = build_evidence_record(
            tool_name,
            content,
            metadata or {},
            evidence_sequence=self._next_sequence(),
        )
        self.records[record.evidence_id] = record
        try:
            self.save(record, content)
        except OSError:
            # Preserve evidence when durable storage is unavailable.
            self.raw_cache[record.evidence_id] = content
            failed = _record_with_sidecar_status(record, "sidecar_write_failed")
            self.records[failed.evidence_id] = failed
            return failed
        if len(content) <= RAW_MEMORY_CACHE_MAX_CHARS:
            self.raw_cache[record.evidence_id] = content
        return record

    def save(self, record: EvidenceRecord, content: str) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / f"{record.evidence_id}.txt").write_bytes(content.encode("utf-8"))
        index = self._load_index()
        index[record.evidence_id] = asdict(record)
        tmp = self.root / f"{INDEX_FILENAME}.tmp"
        tmp.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.root / INDEX_FILENAME)

    def load_raw(self, evidence_id: str) -> str:
        if evidence_id in self.raw_cache:
            return self.raw_cache[evidence_id]
        path = self.root / f"{evidence_id}.txt"
        if not path.exists():
            raise FileNotFoundError(f"missing evidence sidecar: {evidence_id}")
        content = path.read_bytes().decode("utf-8")
        if len(content) <= RAW_MEMORY_CACHE_MAX_CHARS:
            self.raw_cache[evidence_id] = content
        return content

    def reattest_exact(self, evidence_id: str, *, expected_reference: str | None = None) -> str | None:
        """Return durable exact evidence only after identity and provenance checks."""
        record = self.records.get(evidence_id)
        if record is None or not _valid_evidence_id(evidence_id):
            return None
        if record.raw_ref != f"{RAW_REF_PREFIX}{evidence_id}":
            return None
        if expected_reference is not None and not _reference_matches(
            expected_reference, record
        ):
            return None
        if not record.tool_call_id or not record.user_turn_id or not record.produced_by_phase:
            return None
        if record.metadata.get("sidecar_status") is not None:
            return None
        if record.metadata.get("ephemeral") == "full_document_snapshot":
            return None
        path = self.root / f"{evidence_id}.txt"
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
        try:
            fd = os.open(path, flags)
        except OSError:
            return None
        try:
            before = os.fstat(fd)
            if not stat.S_ISREG(before.st_mode):
                return None
            raw = bytearray()
            while True:
                chunk = os.read(fd, 64 * 1024)
                if not chunk:
                    break
                raw.extend(chunk)
            after = os.fstat(fd)
        except OSError:
            return None
        finally:
            os.close(fd)
        if (before.st_dev, before.st_ino, before.st_size) != (after.st_dev, after.st_ino, after.st_size):
            return None
        try:
            content = bytes(raw).decode("utf-8")
        except UnicodeDecodeError:
            return None
        if hashlib.sha256(bytes(raw)).hexdigest() != record.raw_sha256:
            return None
        if len(content) != record.raw_chars or len(content.splitlines()) != record.raw_lines:
            return None
        return content

    def discard(self, evidence_id: str) -> bool:
        try:
            (self.root / f"{evidence_id}.txt").unlink(missing_ok=True)
        except OSError:
            return False
        self.records.pop(evidence_id, None)
        self.raw_cache.pop(evidence_id, None)
        index = self._load_index()
        index.pop(evidence_id, None)
        try:
            self._write_index(index)
        except OSError:
            return False
        return True

    def cleanup_ephemeral(self) -> None:
        ephemeral_ids = [
            record.evidence_id
            for record in self.records.values()
            if record.metadata.get("ephemeral") in {
                "full_document_snapshot",
            }
        ]
        for evidence_id in ephemeral_ids:
            self.discard(evidence_id)

    def recent_records(self, limit: int = RECENT_EVIDENCE_LIMIT) -> list[EvidenceRecord]:
        if limit <= 0:
            return []
        return list(self.records.values())[-limit:]

    def _next_sequence(self) -> int:
        sequences = [
            record.evidence_sequence
            for record in self.records.values()
            if isinstance(record.evidence_sequence, int)
        ]
        return (max(sequences) if sequences else 0) + 1

    def raw_excerpt(self, record: EvidenceRecord, *, max_chars: int = RAW_EXCERPT_CHARS) -> str:
        try:
            raw = self.load_raw(record.evidence_id)
        except (FileNotFoundError, OSError, UnicodeDecodeError):
            return f"raw_evidence_unavailable: {record.raw_ref}"
        return _bounded_text(raw, max_chars)

    def _load_index(self) -> dict[str, object]:
        path = self.root / INDEX_FILENAME
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return data if isinstance(data, dict) else {}

    def _write_index(self, index: dict[str, object]) -> None:
        if not index:
            try:
                (self.root / INDEX_FILENAME).unlink(missing_ok=True)
                self.root.rmdir()
            except OSError:
                pass
            return
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.root / f"{INDEX_FILENAME}.tmp"
        tmp.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.root / INDEX_FILENAME)


def build_evidence_record(
    tool_name: str,
    content: str,
    metadata: dict[str, object] | None = None,
    *,
    evidence_sequence: int | None = None,
    tool_call_id: str | None = None,
    user_turn_id: str | None = None,
    producer_model_call_id: str | None = None,
    produced_by_phase: str | None = None,
) -> EvidenceRecord:
    metadata = dict(metadata or {})
    tool_call_id = _optional_str(tool_call_id if tool_call_id is not None else metadata.get("tool_call_id"))
    user_turn_id = _optional_str(user_turn_id if user_turn_id is not None else metadata.get("user_turn_id"))
    producer_model_call_id = _optional_str(
        producer_model_call_id if producer_model_call_id is not None else metadata.get("producer_model_call_id")
    )
    produced_by_phase = _optional_str(
        produced_by_phase if produced_by_phase is not None else metadata.get("produced_by_phase")
    )
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    evidence_id = f"ev_{uuid.uuid4().hex[:12]}_{digest[:16]}"
    kind = _classify_kind(tool_name, content, metadata, produced_by_phase)
    if tool_name == "read_file":
        status = "ok" if content.startswith(WORKSPACE_READ_MARKER + "\n") else "error"
    else:
        status = _status_for(kind, content, metadata)
    enriched = _enriched_metadata(kind, content, metadata)
    raw_ref = f"{RAW_REF_PREFIX}{evidence_id}"
    raw_lines = len(content.splitlines())
    base = EvidenceRecord(
        evidence_id=evidence_id,
        tool_name=tool_name,
        kind=kind,
        raw_ref=raw_ref,
        raw_sha256=digest,
        raw_chars=len(content),
        raw_lines=raw_lines,
        status=status,
        metadata=enriched,
        route_card="",
        final_card="",
        evidence_sequence=evidence_sequence,
        tool_call_id=tool_call_id,
        user_turn_id=user_turn_id,
        producer_model_call_id=producer_model_call_id,
        produced_by_phase=produced_by_phase,
    )
    return EvidenceRecord(
        **{**asdict(base), "route_card": route_card(base), "final_card": final_card(base)}
    )


def _record_from_index(value: dict[str, object]) -> EvidenceRecord | None:
    try:
        metadata = value.get("metadata")
        record = EvidenceRecord(
            evidence_id=str(value["evidence_id"]),
            tool_name=str(value["tool_name"]),
            kind=str(value["kind"]),
            raw_ref=str(value["raw_ref"]),
            raw_sha256=str(value["raw_sha256"]),
            raw_chars=int(value["raw_chars"]),
            raw_lines=int(value["raw_lines"]),
            status=str(value["status"]),
            metadata=dict(metadata) if isinstance(metadata, dict) else {},
            route_card="",
            final_card="",
            evidence_sequence=_optional_int(value.get("evidence_sequence")),
            tool_call_id=_optional_str(value.get("tool_call_id")),
            user_turn_id=_optional_str(value.get("user_turn_id")),
            producer_model_call_id=_optional_str(value.get("producer_model_call_id")),
            produced_by_phase=_optional_str(value.get("produced_by_phase")),
        )
    except (KeyError, TypeError, ValueError):
        return None
    return EvidenceRecord(**{**asdict(record), "route_card": route_card(record), "final_card": final_card(record)})


def route_card(record: EvidenceRecord) -> str:
    lines = [
        "tool_evidence_card: true",
        f"tool: {record.tool_name}",
        f"kind: {record.kind}",
        f"status: {record.status}",
        f"raw_ref: {record.raw_ref}",
        f"sha256: {record.raw_sha256[:16]}",
        f"size: {record.raw_chars} chars, {record.raw_lines} lines",
    ]
    lines.extend(_card_metadata_lines(record, compact=True))
    return "\n".join(lines)


def final_card(record: EvidenceRecord) -> str:
    lines = [route_card(record), "evidence_excerpt:"]
    for excerpt in _excerpt_lines(record):
        lines.append(excerpt)
    return "\n".join(lines)


EVIDENCE_REFERENCE_PATTERN = r"\bevidence:(ev_[0-9a-f]{12}_[0-9a-f]{16})\b"


class EvidenceRehydrationError(RuntimeError):
    """Referenced evidence could not be re-attested exactly.

    Raised instead of returning partial or substituted content: a caller that
    asked for exact archived output must never be handed an approximation of
    it, because the whole point of a reference is that the bytes are the ones
    that were actually observed.
    """


def requested_evidence_ids(text: object) -> tuple[str, ...]:
    """The canonical evidence ids named in `text`, in first-seen order."""
    if not isinstance(text, str):
        return ()
    return tuple(dict.fromkeys(re.findall(EVIDENCE_REFERENCE_PATTERN, text)))


def rehydrated_evidence_block(
    store: "EvidenceStore",
    evidence_ids: Sequence[str],
    *,
    unsafe: Callable[[str], bool] | None = None,
) -> str:
    """Render exact archived output for `evidence_ids` as one system block.

    The shared half of what CHAT has always done: re-attest each id through
    `reattest_exact` -- which checks identity, provenance and the raw ref -- and
    fence the bytes with a per-record delimiter derived from their own digest,
    so nothing in the content can close the fence early.

    Raises `EvidenceRehydrationError` when any id cannot be re-attested. There
    is deliberately no partial result: a caller holding a reference needs the
    exact bytes or an explicit failure, never a silent gap.
    """
    parts = ["deterministic_evidence_rehydration: exact archived tool output"]
    for evidence_id in evidence_ids:
        raw = store.reattest_exact(evidence_id)
        record = store.records.get(evidence_id)
        if raw is None or record is None or (unsafe is not None and unsafe(raw)):
            raise EvidenceRehydrationError(evidence_id)
        delimiter = f"orbit-evidence-{record.raw_sha256}"
        parts.extend(
            [
                f"evidence_id: {evidence_id}",
                f"sha256: {record.raw_sha256}",
                f"exact_content_begin: {delimiter}",
                raw,
                f"exact_content_end: {delimiter}",
            ]
        )
    return "\n".join(parts)


def _withheld_notice_lines(record: EvidenceRecord) -> tuple[str, ...]:
    """The two lines naming an omission, so renderer and matcher share them."""
    return (
        "content_withheld: true",
        f"exact_content_ref: {record.raw_ref} "
        f"({record.raw_chars} chars archived, not lost)",
    )


def _reference_matches(expected: str, record: EvidenceRecord) -> bool:
    """Whether `expected` is this record's canonical reference, now or before.

    The current rendering is the only one produced from here on. The prior one
    is still accepted because a persisted reference is never rewritten: CHAT
    saves tool messages to a session file and reloads them verbatim, so a
    session written before the withheld-notice existed comes back carrying the
    older string. Rejecting it would not fail loudly -- the caller treats a
    failed re-attestation as `continue` -- it would quietly make that turn
    permanently non-compactable, and the context it pins is exactly the large
    output the notice is about.

    This is a tolerance, not a relaxation. Both accepted forms are generated
    here from the same record, so neither can be supplied by a caller that did
    not already hold the true identity: every other check in `reattest_exact`
    (raw_ref, provenance, O_NOFOLLOW open, dev/ino/size stability, digest,
    char and line count) is untouched and still has to pass.
    """
    current = tool_evidence_ref(record)
    if expected == current:
        return True
    notice = _withheld_notice_lines(record)
    if not current.endswith("\n".join(notice)):
        return False
    # The pre-notice rendering is exactly the current one without those lines.
    return expected == current[: -(len("\n".join(notice)) + 1)]


def tool_evidence_ref(record: EvidenceRecord) -> str:
    lines = [
        "tool_evidence_ref: true",
        f"evidence_id: {record.evidence_id}",
        f"raw_ref: {record.raw_ref}",
        f"tool: {record.tool_name}",
        f"kind: {record.kind}",
        f"status: {record.status}",
        f"size: {record.raw_chars} chars, {record.raw_lines} lines",
        f"sha256: {record.raw_sha256[:16]}",
    ]
    compat = _compat_excerpt(record)
    if compat:
        lines.append("compat_excerpt:")
        lines.append(compat)
    elif record.raw_chars > COMPAT_INLINE_CHARS:
        # Above COMPAT_INLINE_CHARS there is no excerpt at all -- no head, no
        # tail, and until now nothing saying so. `size:` was the only hint, so
        # a reader had to infer from a number that bytes it never saw exist.
        #
        # That silence is worst exactly where it costs most. An action printing
        # a large encoded blob -- the step that precedes transforming it --
        # comes back empty, while a small summarising step comes back whole.
        # Nothing said the bytes were one request away, so the cheapest
        # apparent next move was to observe something smaller instead.
        #
        # This states the omission and names the retrieval that already works.
        # It carries no content: the inline bound, the archive and the
        # rendering of everything else are untouched, and because it is part
        # of the canonical reference both runtimes stay identical.
        #
        # It does change what a re-attested reference looks like, though, and
        # a reference already written to a session file is never rewritten --
        # so `_reference_matches` accepts the pre-notice rendering too. Without
        # that, resuming an older CHAT session would silently pin its largest
        # turn in context forever.
        #
        # Gated on the size rather than written as a bare `else`, because
        # `_compat_excerpt` also returns "" for a result that genuinely has no
        # text -- an action that printed nothing, or whose excerpt metadata is
        # absent. Claiming withheld bytes there would assert evidence that does
        # not exist, which is the one thing this reference must never do.
        lines.extend(_withheld_notice_lines(record))
    return "\n".join(lines)


# Rendering bound reuses COMPAT_INLINE_CHARS (1200): the existing convention for
# how much evidence text Orbit is willing to inline verbatim. A cited value is an
# inline evidence excerpt by another name, so the same ceiling applies.
CITED_EVIDENCE_MAX_CHARS = COMPAT_INLINE_CHARS
CITATION_POLICY_MAX_IDS = 8


def citable_evidence_ids(
    store: "EvidenceStore | None",
    *,
    user_turn_id: str | None,
) -> tuple[str, ...]:
    """Current-turn evidence ids that would actually render.

    Single source of truth for both the trailing citation policy and
    citation-aware streaming suppression, so the two cannot diverge.
    Eligibility requires successful re-attestation under existing safety
    rules; stored metadata alone is never sufficient.
    """

    if store is None or not user_turn_id:
        return ()
    eligible: list[str] = []
    for record in store.records.values():
        if record.user_turn_id != user_turn_id:
            continue
        raw = store.reattest_exact(record.evidence_id)
        if raw is None or len(raw) > CITED_EVIDENCE_MAX_CHARS:
            continue
        if record.tool_name == "fetch_url" and raw.startswith("url_fetch: true\nstatus: "):
            if raw.split("\n", 2)[1] != "status: ok":
                continue
        if record.kind == "web_search" and record.status in {"none", "error"}:
            try:
                command = shlex.split(str(record.metadata.get("command") or ""))
            except ValueError:
                command = []
            if record.tool_name == "web_search" or (
                record.tool_name == "exec_shell_full_command" and command[:1] == ["orbit-web-search"]
            ):
                continue
        eligible.append(record.evidence_id)
    return tuple(sorted(eligible))


def build_citation_policy_context(
    store: "EvidenceStore | None",
    *,
    user_turn_id: str | None,
) -> str | None:
    """Trailing policy for evidence-backed finals; None when nothing is citable.

    Emitted outside the pinned final prefix, so the capability prefix hash and
    its cache semantics are untouched.
    """

    ids = citable_evidence_ids(store, user_turn_id=user_turn_id)
    if not ids:
        return None
    listed = list(ids)[:CITATION_POLICY_MAX_IDS]
    return "\n".join(
        [
            "exact_value_citation_policy: true",
            "Cite an exact evidence-backed value as evidence:<id> instead of retyping it.",
            "Write UNRESOLVED when an exact value is not available from the evidence.",
            "Do not invent or retype an exact value that the evidence does not support.",
            "citable_evidence_ids:",
            *(f"- {value}" for value in listed),
        ]
    )

_CITED_EVIDENCE_RE = re.compile(r"\bevidence:(ev_[0-9a-f]{12}_[0-9a-f]{16})\b")
UNRENDERABLE_CITATION_SUFFIX = " [unresolved evidence reference]"


def render_cited_evidence(
    text: str,
    store: "EvidenceStore | None",
    *,
    allowed_ids: frozenset[str] | None = None,
    unsafe_content: Callable[[str], bool] | None = None,
) -> str:
    """Replace `evidence:<id>` citations with re-attested exact bytes.

    Single pass, left to right. Substituted bytes are never rescanned, so
    evidence content cannot inject further citations. Any reference that does
    not re-attest, is not allowed for this turn, is unsafe, or exceeds the
    render bound is left literal and flagged. No value is ever invented.
    """

    if not text or store is None or "evidence:" not in text:
        return text

    out: list[str] = []
    cursor = 0
    for match in _CITED_EVIDENCE_RE.finditer(text):
        out.append(text[cursor : match.start()])
        cursor = match.end()
        evidence_id = match.group(1)
        rendered: str | None = None
        if allowed_ids is None or evidence_id in allowed_ids:
            raw = store.reattest_exact(evidence_id)
            if (
                raw is not None
                and len(raw) <= CITED_EVIDENCE_MAX_CHARS
                and not (unsafe_content is not None and unsafe_content(raw))
            ):
                rendered = raw
        out.append(rendered if rendered is not None else match.group(0) + UNRENDERABLE_CITATION_SUFFIX)
    out.append(text[cursor:])
    return "".join(out)


def _valid_evidence_id(value: str) -> bool:
    return re.fullmatch(r"ev_[0-9a-f]{12}_[0-9a-f]{16}", value) is not None


def build_route_evidence_context(store: EvidenceStore | None, *, limit: int = RECENT_EVIDENCE_LIMIT) -> str | None:
    records = store.recent_records(limit) if store is not None else []
    if not records:
        return None
    parts = ["available_evidence:"]
    for index, record in enumerate(records, start=1):
        parts.append(f"- evidence {index}:")
        parts.append(_route_operational_card(record))
    return "\n".join(parts)


def build_post_tool_route_evidence_context(store: EvidenceStore | None, *, limit: int = RECENT_EVIDENCE_LIMIT) -> str | None:
    records = store.recent_records(limit) if store is not None else []
    if not records:
        return None
    parts = ["available_evidence:"]
    for record in records:
        parts.append(_post_tool_route_card(record))
    return "\n".join(parts)


def build_final_evidence_context(store: EvidenceStore | None, *, limit: int = RECENT_EVIDENCE_LIMIT) -> str | None:
    records = store.recent_records(limit) if store is not None else []
    if not records:
        return None
    parts = ["evidence_context:"]
    for index, record in enumerate(records, start=1):
        parts.append(f"- evidence {index}:")
        parts.append(record.final_card)
        if _final_context_needs_raw_excerpt(record):
            parts.append("bounded_raw_excerpt:")
            parts.append(store.raw_excerpt(record) if store is not None else f"raw_evidence_unavailable: {record.raw_ref}")
    return "\n".join(parts)


def build_compact_final_evidence_context(store: EvidenceStore | None, *, limit: int = 1) -> str | None:
    records = store.recent_records(limit) if store is not None else []
    if not records:
        return None
    parts = ["evidence_context:"]
    for index, record in enumerate(records, start=1):
        parts.append(f"- evidence {index}:")
        parts.append(_compact_final_prompt_card(record))
        if _compact_final_context_needs_raw_excerpt(record):
            parts.append("bounded_raw_excerpt:")
            parts.append(
                store.raw_excerpt(record, max_chars=COMPACT_FINAL_RAW_EXCERPT_CHARS)
                if store is not None
                else f"raw_evidence_unavailable: {record.raw_ref}"
            )
    return "\n".join(parts)


def build_web_final_evidence_context(store: EvidenceStore | None) -> str | None:
    record = next(iter(store.recent_records(1)), None) if store is not None else None
    if record is None or record.kind != "web_search":
        return None
    snippets = record.metadata.get("top_snippets")
    if (not isinstance(snippets, list) or not snippets) and record.status not in {"none", "error"}:
        return None
    parts = [
        "evidence_context:",
        "- evidence 1:",
        "tool_evidence_card: true",
        "web_search_evidence: true",
        f"kind: {record.kind}",
        f"status: {record.status}",
    ]
    if record.status == "error":
        parts.extend(
            [
                "web_search_failed: true",
                "final_instruction: The web search failed. Report this failure briefly; do not answer from general knowledge as if the search succeeded.",
            ]
        )
    for key in ("query", "result_count", "error_message", "top_domains", "top_titles"):
        value = record.metadata.get(key)
        if value in (None, "", [], {}):
            continue
        if isinstance(value, list):
            parts.append(f"{key}: {'; '.join(str(item) for item in value[:3])}")
        else:
            parts.append(f"{key}: {value}")
    if isinstance(snippets, list) and snippets:
        parts.append("top_snippets:")
        for item in snippets[:3]:
            parts.append(f"- {_bounded_text(str(item), WEB_FINAL_SNIPPET_CHARS)}")
    return "\n".join(parts)


def _record_with_sidecar_status(record: EvidenceRecord, status: str) -> EvidenceRecord:
    metadata = dict(record.metadata)
    metadata["sidecar_status"] = status
    updated = EvidenceRecord(
        evidence_id=record.evidence_id,
        tool_name=record.tool_name,
        kind=record.kind,
        raw_ref=record.raw_ref,
        raw_sha256=record.raw_sha256,
        raw_chars=record.raw_chars,
        raw_lines=record.raw_lines,
        status=record.status,
        metadata=metadata,
        route_card="",
        final_card="",
        evidence_sequence=record.evidence_sequence,
        tool_call_id=record.tool_call_id,
        user_turn_id=record.user_turn_id,
        producer_model_call_id=record.producer_model_call_id,
        produced_by_phase=record.produced_by_phase,
    )
    return EvidenceRecord(**{**asdict(updated), "route_card": route_card(updated), "final_card": final_card(updated)})


def _optional_str(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _optional_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _classify_kind(
    tool_name: str,
    content: str,
    metadata: dict[str, object],
    produced_by_phase: str | None = None,
) -> str:
    # A phase that carries attacker-controlled content decides its own kind
    # BEFORE any content sniffing. VBA module source is macro text an author
    # controls, so a line like `status: ok` in it must not make the card read
    # `kind: fetch` -- nothing was fetched. Keyed on the producing phase, not on
    # the bytes, so the framing cannot be forged. Mirrors the new-kind isolation
    # used elsewhere to avoid cross-path coupling.
    if produced_by_phase == ANALYSIS_OFFICE_PHASE:
        return VBA_SOURCE_KIND
    # A sandboxed analysis action, decided by the TOOL, before any content
    # sniffing: its observation leads with `status: <word>`, which the fetch
    # heuristic below would otherwise read as a network fetch -- the misleading
    # `kind: fetch` this guard removes. Nothing was fetched; the result was
    # produced locally in the offline sandbox.
    if tool_name in (ANALYSIS_ACTION_TOOL, ANALYSIS_ACTION_RAW_TOOL):
        return ANALYSIS_ACTION_KIND
    command = str(metadata.get("command") or "")
    if tool_name == "write_artifact" and content.lstrip().lower().startswith("error:"):
        return "artifact_error"
    if tool_name == "write_artifact" and "artifact_publication: complete" in content:
        return "artifact"
    if tool_name == "verify_artifact":
        return "artifact_verification"
    if (
        tool_name == "read_file"
        or "full_document_snapshot: true" in content
        or "file_display_result: true" in content
    ):
        return "read"
    if tool_name == "web_search" or "web_search_results: true" in content or "orbit-web-search" in command:
        return "web_search"
    if (
        tool_name == "fetch_url"
        or "shell_output_html_cleaned: true" in content
        or re.search(r"^status:\s*\w+", content, re.MULTILINE)
    ):
        return "fetch"
    if re.search(r"\b(?:rg|grep|find)\b", command):
        return "grep_search"
    if tool_name == "exec_shell_full_command":
        return "shell"
    return "unknown"


def _status_for(kind: str, content: str, metadata: dict[str, object]) -> str:
    # Inert kind: the extraction that produced it either succeeded (record
    # exists) or was never added. Its status is not read from the content, so a
    # macro line like `shell_command_failed: true` cannot forge an error status.
    if kind == VBA_SOURCE_KIND:
        return "ok"
    if kind in {"artifact_error", "artifact_verification"} and content.lstrip().lower().startswith("error:"):
        return "error"
    if kind == "web_search":
        if content.lstrip().lower().startswith("error:"):
            return "error"
        if "results: none" in content:
            return "none"
        if "web_search_results: true" in content:
            return "ok"
    if "shell_command_failed: true" in content:
        return "error"
    status = metadata.get("status")
    return str(status) if isinstance(status, str) and status else "ok"


def _enriched_metadata(kind: str, content: str, metadata: dict[str, object]) -> dict[str, object]:
    enriched = dict(metadata)
    workspace_read = kind == "read" and content.startswith(WORKSPACE_READ_MARKER + "\n")
    if kind == "web_search":
        enriched.update(_web_metadata(content, metadata))
    elif kind in {"read", "shell", "grep_search", "unknown"} and not workspace_read:
        enriched.update(_shell_metadata(content))
    if kind == "read":
        header = content.split("\ncontent:\n", 1)[0] if workspace_read else content
        enriched.update(_document_metadata(header))
    if kind == "artifact":
        enriched.update(_artifact_metadata(content))
    if kind == "artifact_error":
        enriched["artifact_error_detail"] = content.strip()
    if kind == "artifact_verification":
        enriched.update(_artifact_verification_metadata(content))
    if kind == "grep_search":
        enriched.update(_grep_metadata(content, metadata))
    enriched = _enrich_excerpts(content, enriched)
    return enriched


def _document_metadata(content: str) -> dict[str, object]:
    metadata: dict[str, object] = {}
    for key in ("path", "bytes", "chars", "lines", "sha256"):
        value = _line_value(content, key)
        if isinstance(value, (str, int)) and not isinstance(value, bool) and str(value):
            metadata[f"document_{key}"] = value
    coverage = _line_value(content, "coverage")
    if isinstance(coverage, str) and coverage:
        metadata["document_coverage"] = coverage
    return metadata


def _artifact_metadata(content: str) -> dict[str, object]:
    return {
        "artifact_path": _line_value(content, "path") or "",
        "artifact_bytes": _line_value(content, "bytes") or "",
        "artifact_sha256": _line_value(content, "sha256") or "",
        "artifact_overwrite": _line_value(content, "overwrite") or "",
        "artifact_publication_action": _line_value(content, "publication_action") or "",
        "created_parent_directories": _line_value(content, "created_parent_directories") or "",
        "artifact_directory_sync": _line_value(content, "directory_sync") or "",
        "verification_required": _line_value(content, "verification_required") or "",
        "artifact_verification_completed": _line_value(content, "verification_completed") or "",
    }


def _artifact_verification_metadata(content: str) -> dict[str, object]:
    return {
        "artifact_path": _line_value(content, "path") or "",
        "artifact_bytes": _line_value(content, "bytes") or "",
        "artifact_sha256": _line_value(content, "sha256") or "",
        "artifact_overwrite": _line_value(content, "overwrite") or "",
        "artifact_publication_action": _line_value(content, "publication_action") or "",
        "created_parent_directories": _line_value(content, "created_parent_directories") or "",
        "artifact_directory_sync": _line_value(content, "directory_sync") or "",
        "artifact_verification_completed": _line_value(content, "verification_completed") or "",
        "artifact_check": _line_value(content, "check") or "",
        "artifact_verification_status": _line_value(content, "status") or "",
        "artifact_verification_detail": _line_value(content, "detail") or "",
        "artifact_content_coverage": _line_value(content, "content_coverage") or "",
    }


def _web_metadata(content: str, metadata: dict[str, object]) -> dict[str, object]:
    query = _line_value(content, "query") or _web_query_from_command(str(metadata.get("command") or ""))
    titles = re.findall(r"^\d+\.\s+title:\s*(.+)$", content, re.MULTILINE)
    urls = re.findall(r"^\s+url:\s*(.+)$", content, re.MULTILINE)
    snippets = re.findall(r"^\s+snippet:\s*(.+)$", content, re.MULTILINE)
    domains = [_domain(url) for url in urls]
    error_message = content.strip() if content.lstrip().lower().startswith("error:") else ""
    return {
        "query": query or "",
        "result_count": len(titles),
        "error_message": _bounded_text(error_message, 240) if error_message else "",
        "top_titles": titles[:3],
        "top_domains": [domain for domain in domains[:3] if domain],
        "top_snippets": snippets[:3],
    }


def _shell_metadata(content: str) -> dict[str, object]:
    stdout = _section_text(content, "STDOUT:", "STDERR:")
    stderr = _section_text(content, "STDERR:", None)
    if stdout is None and stderr is None:
        stdout = content
    return {
        "exit_code": _line_value(content, "exit_code") or "",
        "stdout_chars": _section_chars(content, "STDOUT:", "STDERR:"),
        "stderr_chars": _section_chars(content, "STDERR:", None),
        "stdout_excerpt": _route_output_excerpt(stdout),
        "stderr_excerpt": _route_output_excerpt(stderr),
    }


def _grep_metadata(content: str, metadata: dict[str, object]) -> dict[str, object]:
    if "targeted_file_search: true" in content:
        path = _line_value(content, "path") or ""
        match_count = _optional_int(_line_value(content, "match_count"))
        return {
            "query": _grep_query_from_command(str(metadata.get("command") or "")),
            "match_count": match_count if match_count is not None else "",
            "files_count": 1 if path else "",
            "file_paths": [path] if path else [],
            "first_matches": _targeted_grep_matches(content, path=path),
            "search_coverage": _line_value(content, "search_coverage") or "",
            "semantic_coverage": _line_value(content, "semantic_coverage") or "",
        }
    stdout = _section_text(content, "STDOUT:", "STDERR:")
    source = stdout if stdout is not None else content
    lines = [line.strip() for line in source.splitlines() if line.strip() and line.strip() != "(empty)"]
    matches: list[str] = []
    file_paths: list[str] = []
    for line in lines:
        parsed = _parse_grep_line(line)
        if parsed is None:
            if _looks_like_path(line):
                file_paths.append(line)
            continue
        path, line_number, excerpt = parsed
        file_paths.append(path)
        if line_number:
            matches.append(f"{path}:{line_number}: {excerpt}")
        else:
            matches.append(f"{path}: {excerpt}")
    unique_paths = _unique_preserving_order(file_paths)
    return {
        "query": _grep_query_from_command(str(metadata.get("command") or "")),
        "match_count": len(matches) if matches else "",
        "files_count": len(unique_paths) if unique_paths else "",
        "file_paths": unique_paths[:8],
        "first_matches": matches[:5],
    }


def _targeted_grep_matches(content: str, *, path: str) -> list[str]:
    separator = "\ncontent:\n"
    if separator not in content:
        return []
    body = content.split(separator, 1)[1]
    matches: list[str] = []
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line or line in {"(no lexical matches)", "[truncated]"}:
            continue
        if path and not line.startswith(f"{path}:"):
            line = f"{path}:{line}"
        matches.append(_bounded_text(line, 300))
        if len(matches) == 5:
            break
    return matches


def _card_metadata_lines(record: EvidenceRecord, *, compact: bool) -> list[str]:
    keys = (
        "command",
        "query",
        "result_count",
        "top_domains",
        "top_titles",
        "file_paths",
        "exit_code",
        "stdout_chars",
        "stderr_chars",
        "stdout_excerpt",
        "stderr_excerpt",
        "match_count",
        "files_count",
        "first_matches",
        "sidecar_status",
        "artifact_path",
        "artifact_bytes",
        "artifact_sha256",
        "artifact_overwrite",
        "artifact_publication_action",
        "created_parent_directories",
        "artifact_directory_sync",
        "artifact_verification_completed",
        "artifact_check",
        "artifact_verification_status",
        "artifact_verification_detail",
        "artifact_content_coverage",
        "verification_required",
        "artifact_error_detail",
    )
    lines: list[str] = []
    for key in keys:
        value = record.metadata.get(key)
        if value in (None, "", [], {}):
            continue
        if isinstance(value, list):
            joined = "; ".join(str(item) for item in value[:2 if compact else 4])
            lines.append(f"{key}: {joined}")
        else:
            lines.append(f"{key}: {value}")
    return lines


def _compact_final_card(record: EvidenceRecord) -> str:
    lines = [
        "tool_evidence_card: true",
        f"tool: {record.tool_name}",
        f"kind: {record.kind}",
        f"status: {record.status}",
        f"raw_ref: {record.raw_ref}",
        f"sha256: {record.raw_sha256[:16]}",
        f"size: {record.raw_chars} chars, {record.raw_lines} lines",
    ]
    lines.extend(_card_metadata_lines(record, compact=True))
    return "\n".join(lines)


def _compact_final_prompt_card(record: EvidenceRecord) -> str:
    if not _should_use_small_final_prompt_card(record):
        return _compact_final_card(record)
    lines = [
        "tool_evidence_card: true",
        f"kind: {record.kind}",
        f"status: {record.status}",
    ]
    for key in _small_final_prompt_metadata_keys(record):
        value = record.metadata.get(key)
        if value in (None, "", [], {}):
            continue
        if isinstance(value, list):
            joined = "; ".join(str(item) for item in value[:2])
            lines.append(f"{key}: {joined}")
        else:
            lines.append(f"{key}: {value}")
    return "\n".join(lines)


def _should_use_small_final_prompt_card(record: EvidenceRecord) -> bool:
    if record.raw_chars > COMPACT_FINAL_RAW_EXCERPT_CHARS:
        return False
    return record.kind in {
        "artifact",
        "artifact_error",
        "artifact_verification",
        "shell",
        "grep_search",
        "unknown",
    }


def _small_final_prompt_metadata_keys(record: EvidenceRecord) -> tuple[str, ...]:
    if record.kind == "grep_search":
        return ("query", "exit_code", "match_count", "files_count", "file_paths", "first_matches")
    if record.kind == "artifact":
        return (
            "artifact_path",
            "artifact_bytes",
            "artifact_sha256",
            "artifact_overwrite",
            "artifact_publication_action",
            "created_parent_directories",
            "artifact_directory_sync",
            "verification_required",
        )
    if record.kind == "artifact_verification":
        return (
            "artifact_path",
            "artifact_bytes",
            "artifact_sha256",
            "artifact_overwrite",
            "artifact_publication_action",
            "created_parent_directories",
            "artifact_directory_sync",
            "artifact_verification_completed",
            "artifact_check",
            "artifact_verification_status",
            "artifact_verification_detail",
            "artifact_content_coverage",
        )
    if record.kind == "artifact_error":
        return ("artifact_error_detail",)
    return ("exit_code", "stdout_excerpt", "stderr_excerpt", "sidecar_status")


def _final_context_needs_raw_excerpt(record: EvidenceRecord) -> bool:
    if record.kind == "web_search" and record.metadata.get("top_snippets"):
        return False
    if record.kind == "grep_search" and (
        record.metadata.get("first_matches") or record.metadata.get("file_paths")
    ):
        return False
    return True


def _compact_final_context_needs_raw_excerpt(record: EvidenceRecord) -> bool:
    if record.status != "error" and record.kind in {"shell", "unknown"} and (
        record.metadata.get("stdout_excerpt") or record.metadata.get("stderr_excerpt")
    ):
        return False
    return _final_context_needs_raw_excerpt(record)


def _post_tool_route_card(record: EvidenceRecord) -> str:
    return _route_operational_card(record)


def _route_operational_card(record: EvidenceRecord) -> str:
    tool_name = _short_tool_name(record.tool_name)
    fields = [
        "tool_evidence_card=true",
        "result_available=true",
        f"k={record.kind}",
        f"st={record.status}",
    ]
    if tool_name != record.kind:
        fields.insert(1, f"t={tool_name}")
    if record.kind == "grep_search":
        keys = ("query", "match_count", "files_count", "file_paths", "search_coverage", "semantic_coverage")
    elif record.kind == "web_search":
        keys = ("query", "result_count", "top_domains")
    elif record.kind == "artifact":
        keys = (
            "artifact_path",
            "artifact_bytes",
            "artifact_sha256",
            "artifact_overwrite",
            "artifact_publication_action",
            "created_parent_directories",
            "artifact_directory_sync",
            "verification_required",
        )
    elif record.kind == "artifact_error":
        keys = ("artifact_error_detail",)
    elif record.kind == "artifact_verification":
        keys = (
            "artifact_path",
            "artifact_bytes",
            "artifact_sha256",
            "artifact_overwrite",
            "artifact_publication_action",
            "created_parent_directories",
            "artifact_directory_sync",
            "artifact_verification_completed",
            "artifact_check",
            "artifact_verification_status",
            "artifact_verification_detail",
            "artifact_content_coverage",
        )
    elif record.kind in {"shell", "unknown"}:
        keys = ("exit_code", "stdout_chars", "stderr_chars", "stdout_excerpt", "stderr_excerpt")
        if record.raw_chars <= POST_TOOL_ROUTE_SMALL_RAW_CHARS:
            keys = ("command", *keys)
    else:
        keys = ("query", "command", "result_count", "top_domains", "top_titles")
    for key in keys:
        value = record.metadata.get(key)
        if value in (None, "", [], {}):
            continue
        if key in {"stdout_chars", "stderr_chars"} and value == 0:
            continue
        max_chars = (
            POST_TOOL_ROUTE_OUTPUT_CHARS
            if key in {"stdout_excerpt", "stderr_excerpt"}
            else POST_TOOL_ROUTE_TEXT_CHARS
        )
        if isinstance(value, list):
            items = [_bounded_text(str(item), max_chars) for item in value[:1]]
            fields.append(f"{_route_key(key)}={' | '.join(items)}")
        else:
            fields.append(f"{_route_key(key)}={_bounded_text(str(value), max_chars)}")
    return "; ".join(fields)


def _short_tool_name(tool_name: str) -> str:
    return "shell" if tool_name == "exec_shell_full_command" else tool_name


def _route_key(key: str) -> str:
    return {
        "command": "observed_cmd",
        "exit_code": "exit",
        "stdout_chars": "stdout",
        "stderr_chars": "stderr",
        "result_count": "results",
        "match_count": "matches",
        "files_count": "files",
        "file_paths": "paths",
        "top_domains": "domains",
        "top_titles": "titles",
        "top_snippets": "snippets",
    }.get(key, key)


def _excerpt_lines(record: EvidenceRecord) -> list[str]:
    snippets = record.metadata.get("top_snippets")
    if isinstance(snippets, list) and snippets:
        return [f"- {str(item)}" for item in snippets[:3]]
    matches = record.metadata.get("first_matches")
    if isinstance(matches, list) and matches:
        return [f"- {str(item)}" for item in matches[:5]]
    paths = record.metadata.get("file_paths")
    if isinstance(paths, list) and paths:
        return [f"- {str(item)}" for item in paths[:5]]
    head = record.metadata.get("head_excerpt")
    tail = record.metadata.get("tail_excerpt")
    lines = []
    if isinstance(head, str) and head:
        lines.append(head)
    if isinstance(tail, str) and tail and tail != head:
        lines.append("[tail]")
        lines.append(tail)
    return lines or ["[no textual excerpt]"]


def _line_value(content: str, key: str) -> str | None:
    match = re.search(rf"^{re.escape(key)}:\s*(.+)$", content, re.MULTILINE)
    return match.group(1).strip() if match else None


def _section_chars(content: str, start: str, end: str | None) -> int:
    section = _section_text(content, start, end)
    if section is None:
        return 0
    stripped = section.strip()
    return 0 if stripped == "(empty)" else len(stripped)


def _section_text(content: str, start: str, end: str | None) -> str | None:
    if start not in content:
        return None
    section = content.split(start, 1)[1]
    if end and end in section:
        section = section.split(end, 1)[0]
    return section.strip()


def _parse_grep_line(line: str) -> tuple[str, str, str] | None:
    match = re.match(r"^(.+?):(\d+):(.*)$", line)
    if match and _looks_like_path(match.group(1)):
        return match.group(1), match.group(2), match.group(3).strip()
    match = re.match(r"^(.+?):(.*)$", line)
    if match and _looks_like_path(match.group(1)):
        return match.group(1), "", match.group(2).strip()
    return None


def _looks_like_path(value: str) -> bool:
    if not value or value.startswith(("shell_", "exit_code", "STDOUT", "STDERR")):
        return False
    if any(char.isspace() for char in value):
        return False
    return "/" in value or value.startswith(".") or "." in value


def _unique_preserving_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def _grep_query_from_command(command: str) -> str:
    if not command:
        return ""
    try:
        parts = shlex.split(command)
    except ValueError:
        return ""
    if not parts:
        return ""
    for index, part in enumerate(parts):
        if part in {"grep", "rg"} or part.endswith(("/grep", "/rg")):
            for candidate in parts[index + 1 :]:
                if candidate.startswith("-"):
                    continue
                return candidate
    return ""


def _web_query_from_command(command: str) -> str:
    if not command:
        return ""
    try:
        parts = shlex.split(command)
    except ValueError:
        return ""
    if not parts:
        return ""
    for index, part in enumerate(parts):
        if part in {"orbit-web-search", "orbit_web_search"} or part.endswith(("/orbit-web-search", "/orbit_web_search")):
            if index + 1 < len(parts):
                return parts[index + 1]
    return ""


def _domain(url: str) -> str:
    parsed = urlparse(url)
    return parsed.netloc or parsed.path.split("/", 1)[0]


def _text_excerpts(content: str) -> dict[str, str]:
    stripped = content.strip()
    if len(stripped) <= HEAD_CHARS + TAIL_CHARS + 20:
        return {"head_excerpt": stripped, "tail_excerpt": ""}
    return {
        "head_excerpt": stripped[:HEAD_CHARS].rstrip(),
        "tail_excerpt": stripped[-TAIL_CHARS:].lstrip(),
    }


def _bounded_text(content: str, max_chars: int) -> str:
    stripped = content.strip()
    if len(stripped) <= max_chars:
        return stripped
    marker = "\n[...bounded...]\n"
    if max_chars <= len(marker) + 20:
        return stripped[:max_chars].rstrip()
    remaining = max_chars - len(marker)
    tail_chars = min(TAIL_CHARS, max(10, remaining // 2))
    head_chars = max(0, remaining - tail_chars)
    return f"{stripped[:head_chars].rstrip()}{marker}{stripped[-tail_chars:].lstrip()}"


def _route_output_excerpt(content: str | None) -> str:
    if content is None:
        return ""
    stripped = content.strip()
    if not stripped or stripped == "(empty)":
        return ""
    return _bounded_text(stripped, ROUTE_OUTPUT_EXCERPT_CHARS).replace("\n", " | ")


def _compat_excerpt(record: EvidenceRecord) -> str:
    if record.raw_chars > COMPAT_INLINE_CHARS:
        return ""
    head = record.metadata.get("head_excerpt")
    return head if isinstance(head, str) else ""


def _enrich_excerpts(content: str, metadata: dict[str, object]) -> dict[str, object]:
    enriched = dict(metadata)
    enriched.update(_text_excerpts(content))
    return enriched

class DeferredCitationSink:
    """Hold streamed final text until it is provably citation-free.

    Evidence is usually produced mid-turn, so eligibility cannot be decided at
    entry: a raw `evidence:<id>` could stream before the tool ran. Text is
    accumulated and released only by `finalize()`, once no citation became
    possible. If a citation did become possible the caller emits the rendered
    final instead, so `displayed == returned` always holds. Per call; no
    cross-turn state. Cost: sessions with an evidence store see the final as one
    block rather than token-by-token.
    """

    def __init__(self, sink, eligible) -> None:
        self._sink = sink
        self._eligible = eligible
        self._buffering: bool = False
        self._pending = ""

    @property
    def buffering(self) -> bool:
        return bool(self._buffering)

    def write(self, text: str) -> None:
        if self._buffering:
            return
        self._pending += text
        if self._eligible() or RAW_REF_PREFIX in self._pending:
            self._buffering = True

    def finalize(self) -> None:
        """Emit the accumulated text when no citation ever became possible."""
        if self._buffering or not self._pending:
            return
        if self._eligible() or RAW_REF_PREFIX in self._pending:
            self._buffering = True
            return
        self._sink(self._pending)
        self._pending = ""
