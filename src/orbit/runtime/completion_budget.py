from __future__ import annotations

from dataclasses import dataclass


DEFAULT_MAX_TOKENS = 256

REQUIRED_REASONING_RESERVE_TOKENS = 1024

ROUTE_MAX_TOKENS = 64
SCOPED_ROUTE_MAX_TOKENS = 512
TOOL_CALL_MAX_TOKENS = 96
FILE_RECOVERY_TOOL_CALL_MAX_TOKENS = 64
CHAT_DEFAULT_MAX_TOKENS = 192
CHAT_USER_MAX_TOKENS = 4096

FINAL_SMALL_MAX_TOKENS = 96
FINAL_SHELL_ERROR_MAX_TOKENS = 128
FINAL_SYSTEM_INFO_MAX_TOKENS = 160
FINAL_MEDIUM_MAX_TOKENS = 192
FINAL_WEB_SEARCH_MAX_TOKENS = 192
FINAL_READ_MAX_TOKENS = 256
FULL_DOCUMENT_FINAL_MAX_TOKENS = 1024
# Finalization answers from frozen evidence in a session of its own, so the
# per-call limits of the investigation that produced that evidence do not
# apply: inheriting one truncated a report mid-section while thousands of
# context tokens went unused.
FINALIZATION_FINAL_MAX_TOKENS = 4096

CHAT_FINAL_RETRY_MAX_TOKENS = 128
CHAT_FINAL_RETRY_AFTER_LENGTH_MAX_TOKENS = 192
FINAL_REPAIR_MAX_TOKENS = 128
FINAL_REPAIR_AFTER_LENGTH_MAX_TOKENS = 192
FINAL_REPAIR_CAP_MAX_TOKENS = 160


@dataclass(frozen=True)
class CompletionBudget:
    requested_max_tokens: int

    def internal(self, cap: int) -> int:
        return max(1, min(self.requested_max_tokens, cap))

    def user_visible(self) -> int:
        return max(1, self.requested_max_tokens)


def resolve_max_tokens(
    completion_kind: str,
    requested_max_tokens: int | None = None,
    evidence_kind: str | None = None,
    evidence_chars: int | None = None,
    previous_finish_reason: str | None = None,
) -> int:
    """Resolve bounded output budgets from structural runtime state only."""

    requested = _positive_or_none(requested_max_tokens)
    kind = completion_kind.strip().lower()
    evidence = (evidence_kind or "").strip().lower()
    previous = (previous_finish_reason or "").strip().lower()

    if kind == "route":
        return _internal(requested, ROUTE_MAX_TOKENS)
    if kind == "route_scoped":
        return _internal(requested, SCOPED_ROUTE_MAX_TOKENS)
    if kind == "tool_call":
        return _internal(requested, TOOL_CALL_MAX_TOKENS)
    if kind == "tool_call_file_recovery":
        return _internal(requested, FILE_RECOVERY_TOOL_CALL_MAX_TOKENS)
    if kind == "chat":
        if requested is None:
            return CHAT_DEFAULT_MAX_TOKENS
        # Chat is user-visible output: an explicit CLI/REPL limit must remain
        # authoritative. Internal route, tool, retry, and repair phases keep
        # their separate bounded caps.
        return _floor_and_cap(requested, 64, CHAT_USER_MAX_TOKENS)
    if kind == "final_from_tool":
        return _final_from_tool_tokens(requested, evidence, evidence_chars)
    if kind == "finalization":
        # An explicit caller limit stays authoritative, as it does for
        # full_document; exact admission, not this cap, decides what fits.
        if requested is None:
            return FINALIZATION_FINAL_MAX_TOKENS
        return requested
    if kind == "full_document":
        # Full-document output is user-visible: an explicit CLI/REPL limit stays
        # authoritative and is never silently reduced. Exact full-document
        # admission fails closed when the requested budget does not fit the
        # active context, so the cap here is only the unspecified default.
        if requested is None:
            return FULL_DOCUMENT_FINAL_MAX_TOKENS
        return requested
    if kind == "chat_final_retry":
        target = CHAT_FINAL_RETRY_AFTER_LENGTH_MAX_TOKENS if previous == "length" else CHAT_FINAL_RETRY_MAX_TOKENS
        return _floor_and_cap(requested, target, target)
    if kind == "final_from_tool_retry":
        target = CHAT_FINAL_RETRY_AFTER_LENGTH_MAX_TOKENS if previous == "length" else CHAT_FINAL_RETRY_MAX_TOKENS
        return _floor_and_cap(requested, target, target)
    if kind == "repair":
        target = FINAL_REPAIR_AFTER_LENGTH_MAX_TOKENS if previous == "length" else FINAL_REPAIR_MAX_TOKENS
        cap = FINAL_REPAIR_AFTER_LENGTH_MAX_TOKENS if previous == "length" else FINAL_REPAIR_CAP_MAX_TOKENS
        return _floor_and_cap(requested, target, cap)
    return _floor_and_cap(requested, DEFAULT_MAX_TOKENS, DEFAULT_MAX_TOKENS)


def _final_from_tool_tokens(requested: int | None, evidence_kind: str, evidence_chars: int | None) -> int:
    # This is the CHAT final-from-tool budget; its `kind` cases are CHAT tool
    # kinds. The ANALYSIS `analysis_action` kind (execute_analysis) deliberately
    # has no case here and never reaches this function: execute_analysis is not a
    # CHAT tool, ANALYSIS and CHAT use separate evidence stores, and the ANALYSIS
    # report path does not use this budget. If that ever changes, give
    # analysis_action an explicit case rather than letting it fall to the default.
    if evidence_kind == "web_search":
        return _floor_and_cap(requested, FINAL_WEB_SEARCH_MAX_TOKENS, FINAL_WEB_SEARCH_MAX_TOKENS)
    if evidence_kind in {"read", "fetch"}:
        return _floor_and_cap(requested, FINAL_READ_MAX_TOKENS, FINAL_READ_MAX_TOKENS)
    if evidence_kind == "shell_error":
        return _floor_and_cap(requested, FINAL_SHELL_ERROR_MAX_TOKENS, FINAL_SHELL_ERROR_MAX_TOKENS)
    if evidence_kind == "system_info":
        return _floor_and_cap(requested, FINAL_SYSTEM_INFO_MAX_TOKENS, FINAL_SYSTEM_INFO_MAX_TOKENS)
    if evidence_kind in {"shell", "unknown", "grep_search", "directory_listing"} and evidence_chars is not None and evidence_chars <= 500:
        return _floor_and_cap(requested, FINAL_SMALL_MAX_TOKENS, FINAL_SMALL_MAX_TOKENS)
    if evidence_kind in {"shell", "unknown", "grep_search", "directory_listing"}:
        return _floor_and_cap(requested, FINAL_MEDIUM_MAX_TOKENS, FINAL_MEDIUM_MAX_TOKENS)
    return _floor_and_cap(requested, FINAL_MEDIUM_MAX_TOKENS, DEFAULT_MAX_TOKENS)


def _internal(requested: int | None, cap: int) -> int:
    if requested is None:
        return cap
    return max(1, min(requested, cap))


def _floor_and_cap(requested: int | None, floor: int, cap: int) -> int:
    base = floor if requested is None else max(requested, floor)
    return max(1, min(base, cap))


def _positive_or_none(value: int | None) -> int | None:
    if value is None:
        return None
    return max(1, int(value))


def reasoning_decision_budget(base_budget: int, backend: object) -> int:
    """Reserve bounded internal generation for mandatory native reasoning.

    The base budget still bounds the ordinary decision phase. An explicitly
    always-reasoning native backend adds 1024 tokens to its total generation
    ceiling. This does not force a reasoning stop or guarantee visible output;
    exhausting the combined ceiling remains a normal length failure. Context
    admission receives the complete ceiling before inference. This internal
    reserve leaves dedicated CHAT/final policies and retry counts unchanged.
    Any prose returned by an internal phase shares its combined ceiling.
    """
    capability = getattr(backend, "requires_native_reasoning", None)
    if not callable(capability) or capability() is not True:
        return base_budget
    return base_budget + REQUIRED_REASONING_RESERVE_TOKENS


def reasoning_final_budget(base_budget: int, backend: object) -> int:
    """Preserve the final-answer allowance alongside required reasoning.

    Only native profiles explicitly declaring mandatory separated reasoning
    receive the same bounded internal reserve as decision phases. The combined
    ceiling reaches exact context admission before every existing post-tool
    final/retry/repair call. Visible-answer policy, retry counts, CHAT and
    ANALYSIS finalization budgets remain unchanged; length is still bounded.
    """
    return reasoning_decision_budget(base_budget, backend)
