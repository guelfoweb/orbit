from __future__ import annotations

import os
import re
import shlex
from dataclasses import replace
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit

from orbit.backend import ChatResult
from orbit.backend.base import Message, StreamProgress, ToolCallParseError
from orbit.post_tool_final_reuse_config import resolve_post_tool_final_reuse
from orbit.runtime.artifacts import (
    ARTIFACT_TOOL_NAME,
    ARTIFACT_VERIFY_TOOL_NAME,
    ARTIFACT_VERIFICATION_PROMPT,
    ArtifactPublication,
    ArtifactGenerationError,
    PendingArtifact,
    begin_artifact_generation,
)
from orbit.runtime.capabilities import LocalCapabilities
from orbit.runtime.command_request import command_like_tool_call, command_tool_call_from_tool_calls
from orbit.runtime.completion_budget import reasoning_decision_budget, resolve_max_tokens
from orbit.runtime.evidence import EvidenceStore
from orbit.runtime.kv_diag import model_call_context
from orbit.runtime.messages import (
    with_chat_system_prompt,
    with_tool_call_system_prompt,
)
from orbit.runtime import native_auto
from orbit.runtime.post_tool_final_reuse import evaluate_post_tool_final_reuse
from orbit.runtime.shell_guardrails import (
    SHELL_FULL_COMPLETION_GUARD_PROMPT,
    SHELL_FULL_ANALYSIS_COMPLETION_GUARD_PROMPT,
    SHELL_FULL_CONTENT_EVIDENCE_GUARD_PROMPT,
    SHELL_FULL_CONTRACT_RETRY_PROMPT,
    SHELL_FULL_EMPTY_RESULT_CHECK_PROMPT,
    build_shell_full_file_recovery_guard_prompt,
    build_shell_full_url_recovery_guard_prompt,
    extract_requested_user_url,
    is_explicit_url_fetch_shell_command,
    looks_like_url_content_evidence,
    looks_like_url_fetch_failure,
    SHELL_FULL_MINIMAL_PATCH_GUARD_PROMPT,
    SHELL_FULL_SEMANTIC_REPAIR_PROMPT,
    is_incomplete_shell_json_or_command_error,
    is_content_evidence_shell_command,
    is_metadata_only_shell_command,
    is_mutating_shell_command,
    is_mutative_user_request,
    is_repairable_shell_error,
    is_shell_full_contract_error,
    is_shell_full_execution_error,
    looks_like_broad_file_rewrite,
    requires_direct_content_evidence,
    requires_url_content_evidence,
    SHELL_FULL_READ_ONLY_MUTATION_RETRY_PROMPT,
    shell_repair_prompt,
    should_verify_shell_mutation,
)
from orbit.runtime.tool_arguments import parse_tool_arguments_or_empty
from orbit.runtime.tool_backends import HybridToolExecutor, ToolExecution
from orbit.runtime.tool_calls import execute_tool_call
from orbit.runtime.tool_contract import (
    CanonicalToolDecision,
    validate_canonical_tool_call_payload,
)
from orbit.runtime.tool_healing import (
    ToolAttemptDetector,
    begin_tool_healing_attempt,
    build_tool_call_repair,
    observe_tool_attempt_shadow,
    record_tool_healing_terminal,
)
from orbit.runtime.tool_loop_state import (
    EVIDENCE_CANDIDATE_PATHS_FOUND,
    EVIDENCE_DIRECT_READ_FAILED,
    RECONSIDER_ANALYSIS_COMPLETION,
    RECONSIDER_COMPLETION,
    RECONSIDER_CONTENT_EVIDENCE,
    RECONSIDER_FILE_RECOVERY,
    RECONSIDER_MINIMAL_PATCH,
    RECONSIDER_URL_RECOVERY,
    ToolLoopState,
    ToolTurnState,
)
from orbit.runtime.tool_message import assistant_tool_call_message, tool_result_message
from orbit.runtime.tools import INDEPENDENT_TOOL_NAMES, RUNTIME_TOOL_NAMES, ToolResult, default_tool_names
from orbit.runtime.turn_trace import ModelPhaseStart, ModelStepMetrics
from orbit.runtime.web import fetch_url_result_error, fetch_url_result_has_text, fetch_url_result_status
from orbit.tool_contract_config import resolve_tool_call_canonical_gate
from orbit.tool_healing_config import resolve_tool_call_healing


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        return default


TOOL_CALL_MAX_TOKENS = 96
MUTATIVE_TOOL_CALL_MAX_TOKENS = _env_int("ORBIT_MUTATIVE_TOOL_CALL_MAX_TOKENS", 256)
FILE_RECOVERY_TOOL_CALL_MAX_TOKENS = 64
MAX_SHELL_REPAIR_RETRIES = 2


def run_tool_loop(
    runtime,
    *,
    temperature: float,
    max_tokens: int,
    workdir,
    max_loops: int,
    on_final_delta: Callable[[str], None] | None,
    on_progress: Callable[[StreamProgress], None] | None,
    on_tool_call: Callable[[str, str], None] | None,
    on_tool_result: Callable[[str, int, str, str], None] | None,
    on_model_step: Callable[[ModelStepMetrics], None] | None,
    on_phase_start: Callable[[ModelPhaseStart], None] | None,
    tool_names: tuple[str, ...] | None,
    initial_tool_calls: list[dict[str, object]] | dict[str, object] | None = None,
    initial_finish_reason: str | None = None,
    allow_native_auto_followup: bool = False,
    local_capabilities: LocalCapabilities | None = None,
    user_turn_id: str | None = None,
) -> ChatResult:
    allowed_tool_names = tool_names or default_tool_names()
    if ARTIFACT_TOOL_NAME in allowed_tool_names and ARTIFACT_VERIFY_TOOL_NAME not in allowed_tool_names:
        allowed_tool_names = (*allowed_tool_names, ARTIFACT_VERIFY_TOOL_NAME)
    executor = HybridToolExecutor(
        backend=runtime.backend if hasattr(runtime.backend, "server_tools") else None,
        workdir=workdir,
        allowed_tool_names=allowed_tool_names,
        user_prompt=_last_user_text(runtime.messages),
    )
    evidence_store = runtime.evidence_store
    if evidence_store is None:
        root = getattr(runtime, "evidence_root", None)
        options = {"root": root} if root is not None else {}
        evidence_store = EvidenceStore.for_workdir(Path(workdir), **options)
        runtime.evidence_store = evidence_store
    tools = executor.tool_definitions()
    canonical_gate_enabled = resolve_tool_call_canonical_gate().enabled
    healing_enabled = canonical_gate_enabled and resolve_tool_call_healing().enabled
    post_tool_final_reuse_enabled = resolve_post_tool_final_reuse().enabled
    last_result: ChatResult | None = None
    state = ToolLoopState(allowed_tool_names)
    user_prompt = _last_user_text(runtime.messages)
    turn = ToolTurnState(
        requested_user_path=_extract_requested_user_path(user_prompt),
        requested_user_url=extract_requested_user_url(user_prompt),
    )
    repair = turn.repair_state
    shell_full_enabled = "exec_shell_full_command" in allowed_tool_names
    independent_enabled = bool(set(allowed_tool_names).intersection(INDEPENDENT_TOOL_NAMES))
    direct_content_required = requires_direct_content_evidence(user_prompt)
    url_content_required = requires_url_content_evidence(user_prompt)
    capability_context = local_capabilities.format_prompt_summary() if local_capabilities is not None else None
    suppress_tool_delta = (
        (lambda _delta: None) if on_final_delta is not None and (shell_full_enabled or independent_enabled) else None
    )
    terminal_attempt_ids: set[str] = set()
    canonical_decisions: dict[str, CanonicalToolDecision] = {}
    artifact_verification_required = False
    artifact_path_pending_verification: str | None = None
    artifact_pending_verification: PendingArtifact | None = None
    artifact_publication_completed: ArtifactPublication | None = None
    artifact_finalization_required = False
    active_tools = tools
    active_allowed_tool_names = allowed_tool_names
    offer_auto_followup = False
    failed_web_target: tuple[str, str] | None = None
    attempted_web_targets: set[tuple[str, str]] = set()

    # These local helpers still couple policy and runtime counters in one place.
    # The state objects only store turn-local facts; they do not decide tasks.

    def answer_from_tool_results(**kwargs) -> ChatResult:
        return runtime._answer_from_tool_results(workdir=Path(workdir), **kwargs)

    def web_evidence_unavailable() -> ChatResult:
        content = "I couldn’t verify this from the available web sources."
        runtime.messages.append({"role": "assistant", "content": content})
        if on_final_delta is not None:
            on_final_delta(content)
        return ChatResult(
            content=content, model=None, finish_reason="stop", tool_calls=[],
            prompt_tokens=None, completion_tokens=None, cached_tokens=None,
            prompt_tokens_per_second=None, generation_tokens_per_second=None,
        )

    def observe_native_web_lookup(
        tool_call: dict[str, object], execution: ToolExecution,
    ) -> tuple[str, str] | None:
        if turn.requested_user_url or (
            not allow_native_auto_followup and execution.result.name != "web_search"
        ):
            return None
        target = _web_call_target(tool_call)
        if target is None:
            return None
        attempted_web_targets.add(target)
        return target if _web_evidence_available(target, execution) is False else None

    def can_offer_native_followup() -> bool:
        return (
            allow_native_auto_followup and canonical_gate_enabled and (shell_full_enabled or independent_enabled)
            and post_tool_final_reuse_enabled and max_loops > 1
            and not repair.shell_error_final_pending and not has_pending_internal_request()
        )

    def write_artifact(arguments: dict[str, object]) -> ToolExecution:
        nonlocal artifact_path_pending_verification, artifact_pending_verification
        nonlocal artifact_publication_completed
        path = arguments.get("path")
        overwrite = arguments.get("overwrite", False)
        create_parents = arguments.get("create_parents", False)
        if (
            not set(arguments).issubset({"path", "overwrite", "create_parents"})
            or not isinstance(path, str)
            or not isinstance(overwrite, bool)
            or not isinstance(create_parents, bool)
        ):
            return ToolExecution(
                ToolResult(ARTIFACT_TOOL_NAME, "error: invalid artifact arguments"),
                "orbit-artifact",
                "rejected_schema",
                "invalid_arguments",
            )
        if on_phase_start:
            on_phase_start(
                ModelPhaseStart(
                    "artifact_content",
                    streamed=False,
                    attempt=1,
                    reason="model_selected_artifact",
                )
            )
        try:
            with model_call_context(phase="artifact_content", tools_mode="on"):
                pending = begin_artifact_generation(
                    backend=runtime.backend,
                    user_request=user_prompt or "",
                    path=path,
                    overwrite=overwrite,
                    create_parents=create_parents,
                    workdir=Path(workdir),
                    temperature=temperature,
                    on_progress=on_progress,
                )
        except ArtifactGenerationError as exc:
            if on_model_step:
                on_model_step(
                    ModelStepMetrics.from_result(
                        loop=state.tool_rounds + 1,
                        result=exc.result,
                        phase="artifact_content",
                    )
                )
            if exc.result.finish_reason == "cancelled":
                raise
            return ToolExecution(
                ToolResult(ARTIFACT_TOOL_NAME, f"error: {exc}"),
                "orbit-artifact",
                "runtime_error",
                "artifact_generation_incomplete",
            )
        except TimeoutError:
            raise
        except (OSError, RuntimeError, ValueError) as exc:
            return ToolExecution(
                ToolResult(ARTIFACT_TOOL_NAME, f"error: artifact generation did not complete: {exc}"),
                "orbit-artifact",
                "runtime_error",
                "artifact_generation_failed",
            )
        if on_model_step:
            on_model_step(
                ModelStepMetrics.from_result(
                    loop=state.tool_rounds + 1,
                    result=pending.generation,
                    phase="artifact_content",
                )
            )
        artifact_pending_verification = pending
        artifact_path_pending_verification = pending.path
        artifact_publication_completed = pending.publication
        return ToolExecution(
            ToolResult(ARTIFACT_TOOL_NAME, pending.evidence()),
            "orbit-artifact",
        )

    def verify_artifact(arguments: dict[str, object]) -> ToolExecution:
        nonlocal artifact_pending_verification
        pending = artifact_pending_verification
        if pending is None:
            return ToolExecution(
                ToolResult(ARTIFACT_VERIFY_TOOL_NAME, "error: no artifact request is pending verification"),
                "orbit-artifact",
                "rejected_guardrail",
                "artifact_verification_not_pending",
            )
        if set(arguments) != {"check"}:
            pending.abort()
            artifact_pending_verification = None
            return ToolExecution(
                ToolResult(ARTIFACT_VERIFY_TOOL_NAME, "error: invalid artifact verification arguments"),
                "orbit-artifact",
                "rejected_schema",
                "invalid_arguments",
            )
        try:
            content = pending.verify(arguments)
        except (OSError, RuntimeError, UnicodeError, ValueError) as exc:
            pending.abort()
            artifact_pending_verification = None
            return ToolExecution(
                ToolResult(ARTIFACT_VERIFY_TOOL_NAME, f"error: artifact verification failed: {exc}"),
                "orbit-artifact",
                "runtime_error",
                "artifact_verification_failed",
            )
        artifact_pending_verification = None
        return ToolExecution(
            ToolResult(ARTIFACT_VERIFY_TOOL_NAME, content),
            "orbit-artifact",
        )

    def abort_pending_artifact() -> None:
        nonlocal artifact_pending_verification
        if artifact_pending_verification is not None:
            artifact_pending_verification.abort()
            artifact_pending_verification = None

    def balance_cancelled_artifact_call(tool_call: dict[str, object]) -> None:
        cancellation = ToolResult(
            ARTIFACT_TOOL_NAME,
            "error: artifact generation was cancelled; no artifact was published",
        )
        runtime.messages.append(tool_result_message(tool_call, cancellation))
        if on_tool_result is not None:
            on_tool_result(
                cancellation.name,
                len(cancellation.content),
                "orbit-artifact",
                cancellation.content,
            )

    def artifact_failure_result(result: ChatResult, message: str) -> ChatResult:
        abort_pending_artifact()
        failure = replace(
            result,
            content=message,
            finish_reason="stop",
            tool_calls=[],
        )
        runtime.messages.append({"role": "assistant", "content": message})
        if on_final_delta is not None:
            on_final_delta(message)
        return failure

    executor.artifact_writer = write_artifact
    executor.artifact_verifier = verify_artifact

    def observe_shadow(result: ChatResult, *, attempt_id: str | None, phase: str = "tool_call"):
        return observe_tool_attempt_shadow(
            text=result.content,
            tool_calls=result.tool_calls,
            tool_definitions=active_tools,
            allowed_tool_names=active_allowed_tool_names,
            workdir=Path(workdir),
            user_prompt=user_prompt,
            finish_reason=result.finish_reason,
            output_tokens=result.completion_tokens,
            phase=phase,
            attempt_id=attempt_id,
        )

    def record_post_tool_final_reuse_fallback(reason: str) -> None:
        if not post_tool_final_reuse_enabled:
            return
        runtime.post_tool_final_reuse_fallback_count += 1
        runtime.post_tool_final_reuse_last_reason = reason

    def record_terminal(
        *,
        attempt_id: str | None,
        report,
        result: ChatResult | None,
        outcome: str,
        reason: str | None,
        phase: str,
    ) -> None:
        if attempt_id is None or attempt_id in terminal_attempt_ids:
            return
        record_tool_healing_terminal(
            attempt_id=attempt_id,
            report=report,
            active_tool_calls=result.tool_calls if result is not None else [],
            active_outcome=outcome,
            terminal_reason=reason,
            phase=phase,
            tool_definitions=active_tools,
            allowed_tool_names=active_allowed_tool_names,
            workdir=Path(workdir),
            user_prompt=user_prompt,
            canonical_decision=canonical_decisions.get(attempt_id),
            canonical_evaluated=attempt_id in canonical_decisions,
        )
        terminal_attempt_ids.add(attempt_id)

    def canonical_preflight(
        tool_call: dict[str, object],
        *,
        attempt_id: str | None = None,
        decision: CanonicalToolDecision | None = None,
    ) -> CanonicalToolDecision | None:
        if not canonical_gate_enabled:
            return None
        resolved = decision or validate_canonical_tool_call_payload(
            tool_call,
            tool_definitions=active_tools,
            allowed_tool_names=active_allowed_tool_names,
            workdir=Path(workdir),
            user_prompt=user_prompt,
        )
        if attempt_id is not None:
            canonical_decisions[attempt_id] = resolved
        return resolved

    def loop_guardrails_allowed(decision: CanonicalToolDecision | None) -> bool:
        return (
            decision is None
            or (
                decision.schema_outcome.accepted
                and decision.permission_outcome.accepted
                and decision.operational_limit_outcome.accepted
            )
        )

    def observed_model_call(invoke, *, phase: str):
        attempt_id = begin_tool_healing_attempt()
        try:
            result = invoke()
        except Exception as exc:
            timeout = isinstance(exc, TimeoutError) or "timed out" in str(exc).lower()
            record_terminal(
                attempt_id=attempt_id,
                report=None,
                result=None,
                outcome="timeout" if timeout else "runtime_error",
                reason="model_timeout" if timeout else "model_error",
                phase=phase,
            )
            raise
        report = observe_shadow(result, attempt_id=attempt_id, phase=phase)
        return result, report, attempt_id

    def has_required_direct_evidence() -> bool:
        return (
            turn.content_evidence_satisfied
            or turn.url_content_evidence_satisfied
            or turn.url_failure_evidence_satisfied
        )

    def should_nudge_completion() -> bool:
        return (
            shell_full_enabled
            and turn.can_reconsider(RECONSIDER_COMPLETION)
            and turn.shell_commands_seen > 0
            and not turn.shell_mutation_attempted
            and is_mutative_user_request(user_prompt)
        )

    def request_completion_guard() -> None:
        turn.pending_completion_guard = True
        turn.mark_reconsider(RECONSIDER_COMPLETION)
        runtime.completion_guard_nudges += 1

    def should_nudge_minimal_patch(
        *,
        broad_rewrite_seen: bool,
        length_truncated: bool = False,
        existing_file_rewrite: bool = False,
    ) -> bool:
        return (
            shell_full_enabled
            and turn.can_reconsider(RECONSIDER_MINIMAL_PATCH)
            and is_mutative_user_request(user_prompt)
            and (turn.shell_commands_seen > 0 or existing_file_rewrite)
            and not turn.shell_mutation_succeeded
            and (broad_rewrite_seen or length_truncated)
        )

    def request_minimal_patch_guard() -> None:
        turn.pending_minimal_patch_guard = True
        turn.mark_reconsider(RECONSIDER_MINIMAL_PATCH)
        runtime.minimal_patch_guard_nudges += 1

    def request_mutation_semantic_repair() -> None:
        repair.mutation_semantic_repair_pending = True
        repair.mutation_semantic_repair_used = True
        runtime.mutation_semantic_repairs += 1

    def request_mutation_verification() -> None:
        repair.shell_empty_result_check_pending = True
        repair.shell_empty_result_check_used = True
        repair.mutation_verification_pending = True
        runtime.mutation_verifications += 1

    def should_nudge_content_evidence(*, model_concluded: bool = False) -> bool:
        requested_path_exists = _requested_user_path_exists(turn.requested_user_path, workdir=workdir)
        return (
            shell_full_enabled
            and turn.can_reconsider(RECONSIDER_CONTENT_EVIDENCE)
            and direct_content_required
            and not has_required_direct_evidence()
            and not repair.shell_error_final_pending
            and turn.metadata_only_observations > 0
            and not (turn.requested_user_path and requested_path_exists)
            and (
                turn.metadata_only_observations >= 2
                or (model_concluded and state.tool_rounds > 0)
            )
        )

    def request_content_evidence_guard() -> None:
        turn.pending_content_evidence_guard = True
        turn.mark_reconsider(RECONSIDER_CONTENT_EVIDENCE)
        runtime.content_evidence_guard_nudges += 1

    def should_nudge_analysis_completion(result_tool_calls: list[dict[str, object]] | None) -> bool:
        if (
            not shell_full_enabled
            or not turn.can_reconsider(RECONSIDER_ANALYSIS_COMPLETION)
            or not turn.can_reconsider(RECONSIDER_FILE_RECOVERY)
            or is_mutative_user_request(user_prompt)
            or not turn.content_evidence_satisfied
            or state.tool_rounds <= 0
            or not result_tool_calls
        ):
            return False
        for tool_call in result_tool_calls:
            command = _shell_command_from_tool_call(tool_call)
            if not command:
                continue
            if is_mutating_shell_command(command):
                return False
            if not is_content_evidence_shell_command(command):
                return True
        return False

    def request_analysis_completion_guard() -> None:
        turn.pending_analysis_completion_guard = True
        turn.mark_reconsider(RECONSIDER_ANALYSIS_COMPLETION)

    def should_nudge_file_recovery(result_tool_calls: list[dict[str, object]] | None) -> bool:
        if (
            not shell_full_enabled
            or not turn.can_reconsider(RECONSIDER_FILE_RECOVERY)
            or not turn.requested_user_path
            or not result_tool_calls
            or turn.content_evidence_satisfied
        ):
            return False
        if turn.evidence_state not in {EVIDENCE_DIRECT_READ_FAILED, EVIDENCE_CANDIDATE_PATHS_FOUND}:
            return False
        for tool_call in result_tool_calls:
            command = _shell_command_from_tool_call(tool_call)
            if not command:
                continue
            if _is_direct_content_read_for_known_path(
                command,
                requested_path=turn.requested_user_path,
                candidate_paths=turn.candidate_paths,
            ):
                return False
            if turn.evidence_state == EVIDENCE_DIRECT_READ_FAILED and _is_targeted_file_discovery(command, requested_path=turn.requested_user_path):
                return False
            if _looks_like_discovery_command(command):
                return True
        return False

    def request_file_recovery_guard(
        *,
        last_command: str | None = None,
        last_failure_content: str | None = None,
        requested_path_exists: bool = False,
    ) -> None:
        if not turn.requested_user_path:
            return
        turn.pending_file_recovery_guard = True
        turn.mark_reconsider(RECONSIDER_FILE_RECOVERY)
        turn.pending_file_recovery_guard_prompt = build_shell_full_file_recovery_guard_prompt(
            requested_path=turn.requested_user_path,
            last_error=turn.last_error,
            candidate_paths=turn.candidate_paths,
            requested_path_exists=requested_path_exists,
            last_command=last_command,
            last_failure_content=last_failure_content,
        )

    def request_url_recovery_guard(
        *,
        last_command: str | None = None,
        last_failure_content: str | None = None,
        fetch_attempted: bool = False,
    ) -> None:
        if not turn.requested_user_url:
            return
        turn.pending_url_recovery_guard = True
        turn.mark_reconsider(RECONSIDER_URL_RECOVERY)
        turn.pending_url_recovery_guard_prompt = build_shell_full_url_recovery_guard_prompt(
            requested_url=turn.requested_user_url,
            last_command=last_command,
            last_failure_content=last_failure_content,
            fetch_attempted=fetch_attempted or turn.url_fetch_attempted,
        )

    def file_recovery_retry_prompt(*, requested_path_exists: bool) -> str:
        details = [
            "The previous response still did not read the requested file contents.",
        ]
        if turn.requested_user_path:
            details.append(f"Requested file: {turn.requested_user_path}")
        if requested_path_exists:
            details.append("The requested file exists in the workdir.")
        details.extend(
            [
                "Before answering, use one appropriate exec_shell_full_command to obtain real file content evidence.",
                "Use commands such as cat, sed -n, head, tail, or grep/rg on the file contents.",
                "Do not answer from metadata, listings, or assumptions.",
                "Return only the tool call.",
            ]
        )
        return " ".join(details)

    def url_recovery_retry_prompt(*, fetch_attempted: bool) -> str:
        details = [
            "The previous response still did not obtain usable content or a real HTTP/network failure for the requested URL.",
        ]
        if turn.requested_user_url:
            details.append(f"Requested URL: {turn.requested_user_url}")
        if fetch_attempted or turn.url_fetch_attempted:
            details.append("A direct fetch attempt is still required to answer safely.")
        details.extend(
            [
                "Before answering, use fetch_url or another appropriate tool to retrieve the URL content or verify the real HTTP/network failure.",
                "Do not speculate from the URL alone.",
                "Return only the tool call.",
            ]
        )
        return " ".join(details)

    def has_pending_internal_request() -> bool:
        return turn.has_pending_internal_request()

    def should_handoff_to_final_from_tool() -> bool:
        return (
            has_required_direct_evidence()
            and turn.finalizable
            and not has_pending_internal_request()
            and not repair.shell_error_final_pending
            and not is_mutative_user_request(user_prompt)
        )

    def update_state_after_tool_result(
        tool_call: dict[str, object],
        tool_result,
        *,
        is_mutation_verification: bool,
        is_mutation_verification_repair: bool,
        is_mutation_semantic_repair: bool,
        is_content_evidence_guard: bool,
        is_completion_guard: bool,
        is_minimal_patch_guard: bool,
        execution_outcome: str,
        execution_reason: str | None,
    ) -> None:
        # This remains the main transition reducer for tool evidence and bounded
        # repair state. It updates turn-local state, while runtime counters stay
        # here to avoid leaking telemetry into the state objects themselves.
        nonlocal artifact_path_pending_verification, artifact_verification_required
        if tool_result.name == ARTIFACT_TOOL_NAME:
            turn.shell_mutation_attempted = True
            if execution_outcome == "executed":
                state.advance_after_mutation(tool_call)
                turn.shell_mutation_succeeded = True
                artifact_verification_required = True
                repair.mutation_verification_pending = True
                runtime.mutation_verifications += 1
            else:
                turn.last_error = execution_reason
            return
        if tool_result.name == ARTIFACT_VERIFY_TOOL_NAME:
            if execution_outcome != "executed":
                abort_pending_artifact()
                turn.last_error = execution_reason
                artifact_verification_required = False
                artifact_path_pending_verification = None
                repair.shell_error_final_pending = True
                turn.mark_exhausted()
            return
        if tool_result.name not in {"exec_shell_full_command", "fetch_url"}:
            return
        command = _shell_command_from_tool_call(tool_call)
        raw_arguments = _shell_raw_arguments_from_tool_call(tool_call)
        command_is_mutating = bool(command and is_mutating_shell_command(command))
        read_only_mutation_rejected = (
            execution_outcome == "rejected_policy"
            and execution_reason == "policy_read_only_mutation"
        )
        command_is_content_evidence = bool(command and is_content_evidence_shell_command(command))
        command_is_url_fetch = bool(
            command
            and turn.requested_user_url
            and is_explicit_url_fetch_shell_command(command, requested_url=turn.requested_user_url)
        )
        tool_output_kind = _classify_shell_output_kind(command, tool_result.content, requested_path=turn.requested_user_path)
        turn.set_tool_result_kind(tool_output_kind)
        if command:
            turn.shell_commands_seen += 1
        if command_is_url_fetch:
            turn.url_fetch_attempted = True
        if tool_result.name == "fetch_url":
            turn.url_fetch_attempted = True
        if command_is_mutating and not read_only_mutation_rejected:
            turn.shell_mutation_attempted = True
        if is_content_evidence_guard:
            runtime.content_evidence_guard_commands += 1
        if is_mutation_semantic_repair:
            runtime.mutation_semantic_repair_commands += 1
        if is_minimal_patch_guard:
            runtime.minimal_patch_guard_commands += 1
            if command_is_mutating:
                runtime.minimal_patch_guard_successes += 1
            else:
                runtime.minimal_patch_guard_failures += 1
        if (
            is_incomplete_shell_json_or_command_error(tool_result.content)
            and should_nudge_minimal_patch(
                broad_rewrite_seen=looks_like_broad_file_rewrite(command) or looks_like_broad_file_rewrite(raw_arguments),
                length_truncated=True,
            )
        ):
            request_minimal_patch_guard()
            return
        if is_completion_guard:
            runtime.completion_guard_commands += 1
            if command_is_mutating:
                runtime.completion_guard_successes += 1
            else:
                runtime.completion_guard_failures += 1
        if read_only_mutation_rejected:
            repair.read_only_mutation_retry_pending = True
            return
        if is_shell_full_contract_error(tool_result.content):
            if command and is_metadata_only_shell_command(command):
                turn.metadata_only_rejections += 1
            if (
                url_content_required
                and turn.requested_user_url
                and not has_required_direct_evidence()
                and turn.can_reconsider(RECONSIDER_URL_RECOVERY)
            ):
                request_url_recovery_guard(
                    last_command=command,
                    last_failure_content=tool_result.content,
                    fetch_attempted=command_is_url_fetch,
                )
                repair.contract_retry_pending = True
                return
            requested_path_exists = _requested_user_path_exists(turn.requested_user_path, workdir=workdir)
            if (
                turn.requested_user_path
                and not turn.content_evidence_satisfied
                and turn.can_reconsider(RECONSIDER_FILE_RECOVERY)
            ):
                request_file_recovery_guard(
                    last_command=command,
                    last_failure_content=tool_result.content,
                    requested_path_exists=requested_path_exists,
                )
                repair.contract_retry_pending = True
                return
            if should_nudge_content_evidence():
                request_content_evidence_guard()
            else:
                repair.contract_retry_pending = True
            if is_content_evidence_guard:
                runtime.content_evidence_guard_failures += 1
            return
        if execution_outcome.startswith("rejected_"):
            repair.shell_error_final_pending = True
            turn.last_error = execution_reason
            turn.mark_exhausted()
            return
        if is_shell_full_execution_error(tool_result.content):
            if command_is_url_fetch:
                turn.mark_url_failure_evidence(_summarize_shell_error(tool_result.content))
                repair.shell_error_final_pending = True
                turn.mark_exhausted()
                return
            direct_requested_read_failed = bool(
                turn.requested_user_path
                and command
                and _looks_like_direct_requested_read(command, turn.requested_user_path)
            )
            if tool_output_kind == "file_not_found" or direct_requested_read_failed:
                turn.mark_direct_read_failed(_summarize_shell_error(tool_result.content))
            if is_mutation_verification:
                if (
                    is_repairable_shell_error(tool_result.content)
                    and not repair.mutation_verification_repair_used
                ):
                    repair.mutation_verification_repair_used = True
                    repair.mutation_verification_repair_pending = True
                    runtime.mutation_verification_repairs += 1
                    repair.shell_repair_prompt_pending = shell_repair_prompt(tool_result.content)
                    return
                runtime.mutation_verification_failures += 1
                repair.shell_error_final_pending = True
                turn.mark_exhausted()
                return
            if is_mutation_verification_repair:
                runtime.mutation_verification_failures += 1
                repair.shell_error_final_pending = True
                turn.mark_exhausted()
                return
            if is_mutation_semantic_repair:
                if is_repairable_shell_error(tool_result.content) and repair.shell_repair_retries < MAX_SHELL_REPAIR_RETRIES:
                    repair.shell_repair_retries += 1
                    repair.shell_repair_prompt_pending = shell_repair_prompt(tool_result.content)
                    return
                runtime.mutation_semantic_repair_failures += 1
                repair.shell_error_final_pending = True
                turn.mark_exhausted()
                return
            requested_path_exists = _requested_user_path_exists(turn.requested_user_path, workdir=workdir)
            requested_pdf_path = bool(turn.requested_user_path and turn.requested_user_path.lower().endswith(".pdf"))
            if (
                is_repairable_shell_error(tool_result.content)
                and direct_requested_read_failed
                and requested_pdf_path
                and requested_path_exists
                and turn.can_reconsider(RECONSIDER_FILE_RECOVERY)
            ):
                request_file_recovery_guard(
                    last_command=command,
                    last_failure_content=tool_result.content,
                    requested_path_exists=True,
                )
                return
            if (
                is_repairable_shell_error(tool_result.content)
                and direct_requested_read_failed
                and repair.shell_repair_retries < MAX_SHELL_REPAIR_RETRIES
            ):
                repair.shell_repair_retries += 1
                repair.shell_repair_prompt_pending = shell_repair_prompt(tool_result.content)
                return
            # A shell command that actually executed and returned a non-zero
            # result is still valid evidence. Do not open a generic repair loop
            # here; bounded finalization can explain the failure from evidence.
            repair.shell_error_final_pending = True
            turn.mark_exhausted()
            return
        if command and is_metadata_only_shell_command(command):
            turn.metadata_only_observations += 1
            if should_nudge_content_evidence():
                request_content_evidence_guard()
        fetch_url_status = fetch_url_result_status(tool_result.content) if tool_result.name == "fetch_url" else None
        fetch_url_success = bool(tool_result.name == "fetch_url" and fetch_url_status == "ok" and fetch_url_result_has_text(tool_result.content))
        fetch_url_failure = bool(
            tool_result.name == "fetch_url"
            and fetch_url_status in {"http_error", "network_error", "timeout", "unsupported_content", "empty_body"}
        )
        if command_is_mutating:
            turn.shell_mutation_succeeded = True
        if tool_result.content.strip():
            if command_is_url_fetch and not command_is_mutating:
                if looks_like_url_content_evidence(tool_result.content):
                    turn.mark_url_content_evidence()
                elif looks_like_url_fetch_failure(tool_result.content):
                    turn.mark_url_failure_evidence(_summarize_shell_error(tool_result.content))
                elif url_content_required and turn.requested_user_url and turn.can_reconsider(RECONSIDER_URL_RECOVERY):
                    request_url_recovery_guard(
                        last_command=command,
                        last_failure_content=tool_result.content,
                        fetch_attempted=True,
                    )
                    return
            if fetch_url_success:
                turn.mark_url_content_evidence()
            elif fetch_url_failure:
                turn.mark_url_failure_evidence(fetch_url_result_error(tool_result.content))
            elif tool_result.name == "fetch_url" and url_content_required and turn.requested_user_url and turn.can_reconsider(RECONSIDER_URL_RECOVERY):
                request_url_recovery_guard(
                    last_failure_content=tool_result.content,
                    fetch_attempted=True,
                )
                return
            if command_is_content_evidence and not command_is_mutating and not command_is_url_fetch:
                turn.mark_direct_content_read()
                if is_content_evidence_guard:
                    runtime.content_evidence_guard_successes += 1
            if tool_output_kind == "discovery_result":
                discovered = _extract_candidate_paths_from_output(tool_result.content)
                if discovered:
                    turn.mark_candidate_paths_found(_merge_candidate_paths(turn.candidate_paths, discovered))
            if (
                (is_mutation_verification or is_mutation_verification_repair)
                and not repair.mutation_semantic_repair_used
                and not artifact_verification_required
            ):
                request_mutation_semantic_repair()
            if has_required_direct_evidence() or repair.shell_error_final_pending:
                turn.mark_finalizable()
            return
        if tool_result.name == "fetch_url" and url_content_required and turn.requested_user_url and turn.can_reconsider(RECONSIDER_URL_RECOVERY):
            request_url_recovery_guard(fetch_attempted=True)
            return
        if is_content_evidence_guard:
            runtime.content_evidence_guard_failures += 1
        if is_mutation_verification_repair and command_is_mutating and not repair.mutation_semantic_repair_used:
            request_mutation_semantic_repair()
            return
        if is_mutation_verification or is_mutation_verification_repair:
            runtime.mutation_verification_failures += 1
            repair.shell_error_final_pending = True
            turn.mark_exhausted()
            return
        if is_mutation_semantic_repair:
            if command_is_mutating:
                request_mutation_verification()
                return
            runtime.mutation_semantic_repair_failures += 1
            repair.shell_error_final_pending = True
            turn.mark_exhausted()
            return
        if (
            command
            and should_verify_shell_mutation(command, user_prompt=_last_user_text(runtime.messages))
        ):
            request_mutation_verification()
    if initial_tool_calls:
        if initial_finish_reason not in {"stop", "tool_calls"}:
            return ChatResult(
                content="error: initial tool completion did not finish",
                model=None, finish_reason=initial_finish_reason, tool_calls=[],
                prompt_tokens=None, completion_tokens=None, cached_tokens=None,
                prompt_tokens_per_second=None, generation_tokens_per_second=None,
            )
        calls = [initial_tool_calls] if isinstance(initial_tool_calls, dict) else list(initial_tool_calls)
        initial_decision: CanonicalToolDecision | None = None
        if canonical_gate_enabled:
            if len(calls) != 1:
                return ChatResult(
                    content="error: canonical tool call rejected: multiple_candidates",
                    model=None,
                    finish_reason="stop",
                    tool_calls=[],
                    prompt_tokens=None,
                    completion_tokens=None,
                    cached_tokens=None,
                    prompt_tokens_per_second=None,
                    generation_tokens_per_second=None,
                )
            initial_decision = canonical_preflight(calls[0])
            assert initial_decision is not None
        if loop_guardrails_allowed(initial_decision) and any(
            _should_guard_existing_file_rewrite(
                tool_call,
                workdir=workdir,
                should_nudge_minimal_patch=should_nudge_minimal_patch,
            )
            for tool_call in calls
        ):
            request_minimal_patch_guard()
        else:
            state.increment_round()
            runtime.messages.append(assistant_tool_call_message("", calls))
            for tool_call in calls:
                signature = state.mark_tool_call(tool_call)
                if on_tool_call:
                    on_tool_call(*signature)
                try:
                    execution = execute_tool_call(
                        tool_call,
                        chunk_budget=state.chunk_budget,
                        executor=executor,
                        canonical_decision=initial_decision,
                    )
                except ArtifactGenerationError as exc:
                    abort_pending_artifact()
                    balance_cancelled_artifact_call(tool_call)
                    return exc.result
                tool_result = execution.result
                update_state_after_tool_result(
                    tool_call,
                    tool_result,
                    is_mutation_verification=False,
                    is_mutation_verification_repair=False,
                    is_mutation_semantic_repair=False,
                    is_content_evidence_guard=False,
                    is_completion_guard=False,
                    is_minimal_patch_guard=False,
                    execution_outcome=execution.terminal_outcome,
                    execution_reason=execution.terminal_reason,
                )
                if (
                    execution.terminal_outcome == "executed"
                    and _tool_call_is_mutating(tool_call)
                    and tool_result.name != ARTIFACT_TOOL_NAME
                ):
                    state.advance_after_mutation(tool_call)
                if on_tool_result:
                    on_tool_result(tool_result.name, len(tool_result.content), execution.source, tool_result.content)
                history_message = tool_result_message(
                    tool_call,
                    tool_result,
                    evidence_store=evidence_store,
                    metadata=_tool_evidence_metadata(
                        tool_call,
                        source=execution.source,
                        user_turn_id=user_turn_id,
                        produced_by_phase="initial_tool_call",
                    ),
                )
                runtime.messages.append(history_message)
                failed_web_target = observe_native_web_lookup(tool_call, execution)
                offer_auto_followup = (
                    can_offer_native_followup()
                    and (execution.terminal_outcome == "executed" or failed_web_target is not None)
                    and not _tool_call_is_mutating(tool_call)
                )
                if failed_web_target is None and not offer_auto_followup and should_handoff_to_final_from_tool():
                    return answer_from_tool_results(
                        temperature=temperature,
                        max_tokens=max_tokens,
                        on_final_delta=on_final_delta,
                        on_progress=on_progress,
                        on_model_step=on_model_step,
                        on_phase_start=on_phase_start,
                        loop=state.tool_rounds + 1,
                        use_tool_prompt=state.used_tool_call_prompt or _is_empty_web_search_result(tool_result),
                    )
        if (
            not repair.shell_error_final_pending
            and not repair.contract_retry_pending
            and repair.shell_repair_prompt_pending is None
            and not has_pending_internal_request()
        ):
            requested_path_exists = _requested_user_path_exists(turn.requested_user_path, workdir=workdir)
            if (
                turn.requested_user_path
                and turn.metadata_only_observations > 0
                and not turn.content_evidence_satisfied
                and requested_path_exists
                and turn.can_reconsider(RECONSIDER_FILE_RECOVERY)
            ):
                request_file_recovery_guard(requested_path_exists=True)
            elif should_nudge_content_evidence(model_concluded=True):
                request_content_evidence_guard()
        if (
            not repair.shell_error_final_pending
            and not repair.contract_retry_pending
            and repair.shell_repair_prompt_pending is None
            and not has_pending_internal_request()
            and should_nudge_completion()
        ):
            request_completion_guard()
        offer_auto_followup = (
            offer_auto_followup and not repair.shell_error_final_pending and not has_pending_internal_request()
        )
        if failed_web_target is not None and not offer_auto_followup:
            return web_evidence_unavailable()
        if repair.shell_error_final_pending or not has_pending_internal_request():
            if not (turn.pending_completion_guard or offer_auto_followup):
                return answer_from_tool_results(
                    temperature=temperature,
                    max_tokens=max_tokens,
                    on_final_delta=on_final_delta,
                    on_progress=on_progress,
                    on_model_step=on_model_step,
                    on_phase_start=on_phase_start,
                    loop=state.tool_rounds + 1,
                    use_tool_prompt=state.used_tool_call_prompt,
                    compact_window=repair.shell_error_final_pending,
                )
        if state.round_limit_reached() and not has_pending_internal_request():
            if failed_web_target is not None:
                return web_evidence_unavailable()
            return answer_from_tool_results(
                temperature=temperature,
                max_tokens=max_tokens,
                on_final_delta=on_final_delta,
                on_progress=on_progress,
                on_model_step=on_model_step,
                on_phase_start=on_phase_start,
                loop=state.tool_rounds + 1,
                use_tool_prompt=state.used_tool_call_prompt,
            )
    for loop_index in range(1, max_loops + 1):
        if failed_web_target is not None and not offer_auto_followup:
            return web_evidence_unavailable()
        executing_mutation_verification = repair.mutation_verification_pending
        executing_mutation_verification_repair = repair.mutation_verification_repair_pending
        executing_mutation_semantic_repair = repair.mutation_semantic_repair_pending
        executing_read_only_mutation_retry = repair.read_only_mutation_retry_pending
        executing_shell_repair = repair.shell_repair_prompt_pending is not None
        executing_shell_empty_result_check = repair.shell_empty_result_check_pending
        executing_content_evidence_guard = turn.pending_content_evidence_guard
        executing_analysis_completion_guard = turn.pending_analysis_completion_guard
        executing_file_recovery_guard = turn.pending_file_recovery_guard
        executing_url_recovery_guard = turn.pending_url_recovery_guard
        executing_completion_guard = turn.pending_completion_guard
        executing_minimal_patch_guard = turn.pending_minimal_patch_guard
        strict_internal_tool_request = (
            repair.contract_retry_pending
            or executing_mutation_verification
            or executing_mutation_verification_repair
            or executing_read_only_mutation_retry
            or executing_shell_repair
            or executing_shell_empty_result_check
            or executing_content_evidence_guard
            or executing_completion_guard
            or executing_minimal_patch_guard
        )
        active_tools = tools
        active_allowed_tool_names = allowed_tool_names
        if executing_mutation_verification and artifact_verification_required:
            active_allowed_tool_names = tuple(
                name for name in allowed_tool_names if name == ARTIFACT_VERIFY_TOOL_NAME
            )
            active_tools = [
                definition
                for definition in tools
                if definition.get("function", {}).get("name") in active_allowed_tool_names
            ]
        elif ARTIFACT_VERIFY_TOOL_NAME in active_allowed_tool_names:
            active_allowed_tool_names = tuple(
                name for name in active_allowed_tool_names if name != ARTIFACT_VERIFY_TOOL_NAME
            )
            active_tools = [
                definition
                for definition in tools
                if definition.get("function", {}).get("name") in active_allowed_tool_names
            ]
        call_messages = with_tool_call_system_prompt(runtime.messages)
        if capability_context:
            call_messages = [*call_messages, {"role": "system", "content": capability_context}]
        if executing_mutation_verification and artifact_verification_required:
            path_line = (
                f"\nExact artifact path: {artifact_path_pending_verification}"
                if artifact_path_pending_verification
                else ""
            )
            call_messages = [
                *call_messages,
                {"role": "user", "content": ARTIFACT_VERIFICATION_PROMPT + path_line},
            ]
        elif repair.shell_repair_prompt_pending is not None:
            call_messages = [*call_messages, {"role": "user", "content": repair.shell_repair_prompt_pending}]
        elif repair.shell_empty_result_check_pending:
            call_messages = [*call_messages, {"role": "user", "content": SHELL_FULL_EMPTY_RESULT_CHECK_PROMPT}]
        elif repair.mutation_semantic_repair_pending:
            call_messages = [*call_messages, {"role": "user", "content": SHELL_FULL_SEMANTIC_REPAIR_PROMPT}]
        elif repair.read_only_mutation_retry_pending:
            call_messages = [*call_messages, {"role": "user", "content": SHELL_FULL_READ_ONLY_MUTATION_RETRY_PROMPT}]
        elif turn.pending_content_evidence_guard:
            call_messages = [*call_messages, {"role": "user", "content": SHELL_FULL_CONTENT_EVIDENCE_GUARD_PROMPT}]
        elif turn.pending_analysis_completion_guard:
            call_messages = [*call_messages, {"role": "user", "content": SHELL_FULL_ANALYSIS_COMPLETION_GUARD_PROMPT}]
        elif turn.pending_file_recovery_guard:
            call_messages = [*call_messages, {"role": "user", "content": turn.pending_file_recovery_guard_prompt or ""}]
        elif turn.pending_url_recovery_guard:
            call_messages = [*call_messages, {"role": "user", "content": turn.pending_url_recovery_guard_prompt or ""}]
        elif turn.pending_minimal_patch_guard:
            call_messages = [*call_messages, {"role": "user", "content": SHELL_FULL_MINIMAL_PATCH_GUARD_PROMPT}]
        elif turn.pending_completion_guard:
            call_messages = [*call_messages, {"role": "user", "content": SHELL_FULL_COMPLETION_GUARD_PROMPT}]
        state.used_tool_call_prompt = True
        tool_max_tokens = _tool_call_max_tokens(
            max_tokens,
            mutative=(
                repair.shell_repair_prompt_pending is not None
                or repair.shell_empty_result_check_pending
                or repair.mutation_semantic_repair_pending
                or repair.read_only_mutation_retry_pending
                or turn.pending_content_evidence_guard
                or turn.pending_analysis_completion_guard
                or turn.pending_url_recovery_guard
                or turn.pending_minimal_patch_guard
                or turn.pending_completion_guard
                or repair.mutation_verification_pending
                or repair.mutation_verification_repair_pending
                or (shell_full_enabled and is_mutative_user_request(user_prompt))
            ),
            file_recovery=turn.pending_file_recovery_guard,
        )
        tool_max_tokens = reasoning_decision_budget(tool_max_tokens, runtime.backend)
        artifact_verification_round = executing_mutation_verification and artifact_verification_required
        tool_delta_callback = (
            suppress_tool_delta
            if artifact_verification_round
            or (
                (shell_full_enabled or independent_enabled)
                and (state.tool_rounds > 0 or repair.contract_retry_pending)
            )
            else on_final_delta
        )
        auto_followup = offer_auto_followup and not has_pending_internal_request()
        offer_auto_followup = False
        if auto_followup:
            # Keep the rendered catalog stable across the observation. A new
            # analysis handoff is still unavailable inside the active loop.
            followup_tools = native_auto.catalog(active_allowed_tool_names)

            def native_followup():
                result = runtime._request_native_auto(
                    followup_tools, temperature=temperature, max_tokens=max_tokens, on_progress=on_progress,
                    on_model_step=on_model_step, on_phase_start=on_phase_start, after_tool=True,
                    web_recovery=failed_web_target is not None,
                )
                call, analysis = native_auto.admit(result, followup_tools)
                if failed_web_target is not None:
                    retry_target = _web_call_target(call) if call is not None else None
                    if retry_target is None or retry_target in attempted_web_targets:
                        raise ToolCallParseError("Web recovery requires a different web lookup.")
                if analysis is not None:
                    raise ToolCallParseError("Artifact analysis cannot begin after an AUTO tool observation.")
                return result

        if on_phase_start and not auto_followup:
            on_phase_start(
                ModelPhaseStart(
                    "tool_call",
                    streamed=tool_delta_callback is not suppress_tool_delta and on_final_delta is not None,
                    attempt=state.tool_rounds + 1,
                    reason="model_tool_call",
                )
            )
        try:
            result, shadow_report, attempt_id = observed_model_call(
                native_followup if auto_followup else lambda: runtime._chat_tool_call_once(
                    call_messages,
                    temperature=temperature,
                    max_tokens=tool_max_tokens,
                    tools=active_tools,
                    on_final_delta=tool_delta_callback,
                    on_progress=on_progress,
                ),
                phase="tool_call",
            )
        except ToolCallParseError:
            if not auto_followup:
                if artifact_verification_round:
                    abort_pending_artifact()
                raise
            if failed_web_target is not None:
                return web_evidence_unavailable()
            return answer_from_tool_results(
                temperature=temperature, max_tokens=max_tokens, on_final_delta=on_final_delta,
                on_progress=on_progress, on_model_step=on_model_step, on_phase_start=on_phase_start,
                loop=state.tool_rounds + 2, use_tool_prompt=False,
            )
        except BaseException:
            if artifact_verification_round:
                abort_pending_artifact()
            raise
        produced_by_phase: str | None = "tool_call"
        last_result = result
        if on_model_step and not auto_followup:
            on_model_step(
                ModelStepMetrics.from_result(
                    loop=loop_index,
                    result=result,
                    phase=(
                        "tool_call"
                        if result.tool_calls
                        else "post_tool_route" if state.tool_rounds > 0 else None
                    ),
                )
            )
        if repair.contract_retry_pending and not result.tool_calls:
            record_terminal(
                attempt_id=attempt_id,
                report=shadow_report,
                result=result,
                outcome="superseded",
                reason="contract_retry",
                phase=produced_by_phase,
            )
            retry_prompt = SHELL_FULL_CONTRACT_RETRY_PROMPT
            if executing_file_recovery_guard and turn.requested_user_path:
                retry_prompt = file_recovery_retry_prompt(
                    requested_path_exists=_requested_user_path_exists(turn.requested_user_path, workdir=workdir)
                )
            elif executing_url_recovery_guard and turn.requested_user_url:
                retry_prompt = url_recovery_retry_prompt(fetch_attempted=turn.url_fetch_attempted)
            retry_messages = [*call_messages, {"role": "user", "content": retry_prompt}]
            if on_phase_start:
                on_phase_start(ModelPhaseStart("tool_call_retry", streamed=False, attempt=state.tool_rounds + 1, reason="tool_contract_retry"))
            result, shadow_report, attempt_id = observed_model_call(
                lambda: runtime._chat_tool_call_once(
                    retry_messages,
                    temperature=temperature,
                    max_tokens=tool_max_tokens,
                    tools=active_tools,
                    on_final_delta=suppress_tool_delta,
                    on_progress=on_progress,
                ),
                phase="tool_call_retry",
            )
            produced_by_phase = "tool_call_retry"
            last_result = result
            repair.contract_retry_pending = False
            if on_model_step:
                on_model_step(
                    ModelStepMetrics.from_result(
                        loop=loop_index + 1,
                        result=result,
                        phase="tool_call_retry" if result.tool_calls else None,
                    )
                )
            elif result.tool_calls:
                repair.contract_retry_pending = False
        turn.clear_pending_after_model_call()
        if (
            executing_mutation_verification
            and artifact_verification_required
            and result.finish_reason not in {"stop", "tool_calls"}
        ):
            abort_pending_artifact()
            artifact_verification_required = False
            artifact_path_pending_verification = None
            record_terminal(
                attempt_id=attempt_id,
                report=shadow_report,
                result=result,
                outcome="rejected_guardrail",
                reason="artifact_verification_incomplete",
                phase=produced_by_phase or "tool_call",
            )
            return artifact_failure_result(
                result,
                "error: artifact was published but verification did not complete",
            )
        truncated_tool_attempt = (
            result.finish_reason == "length"
            and not result.tool_calls
            and ToolAttemptDetector()
            .detect(
                text=result.content,
                tool_calls=[],
                registered_tool_names=active_allowed_tool_names,
            )
            .detected
        )
        if (
            result.finish_reason == "length"
            and (result.tool_calls or truncated_tool_attempt)
            and should_nudge_minimal_patch(
                broad_rewrite_seen=any(
                    looks_like_broad_file_rewrite(_shell_raw_arguments_from_tool_call(tool_call))
                    for tool_call in result.tool_calls
                )
                or looks_like_broad_file_rewrite(result.content),
                length_truncated=True,
            )
        ):
            record_terminal(
                attempt_id=attempt_id,
                report=shadow_report,
                result=result,
                outcome="rejected_guardrail",
                reason="minimal_patch_guard",
                phase=produced_by_phase or "tool_call",
            )
            request_minimal_patch_guard()
            continue
        if result.finish_reason == "length" and not result.tool_calls and state.tool_rounds > 0:
            if artifact_verification_required:
                abort_pending_artifact()
                artifact_verification_required = False
                artifact_path_pending_verification = None
                return artifact_failure_result(
                    result,
                    "error: artifact was published but verification did not complete",
                )
            record_post_tool_final_reuse_fallback("finish_reason")
            record_terminal(
                attempt_id=attempt_id,
                report=shadow_report,
                result=result,
                outcome="rejected_parse",
                reason="length_after_tool_result",
                phase=produced_by_phase or "tool_call",
            )
            return answer_from_tool_results(
                temperature=temperature,
                max_tokens=max_tokens,
                on_final_delta=on_final_delta,
                on_progress=on_progress,
                on_model_step=on_model_step,
                on_phase_start=on_phase_start,
                loop=loop_index + 1,
                use_tool_prompt=state.used_tool_call_prompt,
                compact_window=True,
            )
        if result.finish_reason == "length" and not result.tool_calls:
            record_terminal(
                attempt_id=attempt_id,
                report=shadow_report,
                result=result,
                outcome="superseded",
                reason="length_retry",
                phase=produced_by_phase or "tool_call",
            )
            result, shadow_report, attempt_id = observed_model_call(
                lambda: _backend_tool_retry(runtime, call_messages, temperature, max(max_tokens, tool_max_tokens), active_tools),
                phase="tool_call_retry",
            )
            produced_by_phase = "tool_call_retry"
            if on_model_step:
                on_model_step(ModelStepMetrics.from_result(loop=loop_index + 1, result=result, phase="tool_call_retry" if result.tool_calls else None))
        if not result.tool_calls and _is_empty_final_response(result):
            record_terminal(
                attempt_id=attempt_id,
                report=shadow_report,
                result=result,
                outcome="superseded",
                reason="empty_retry",
                phase=produced_by_phase or "tool_call",
            )
            result, shadow_report, attempt_id = observed_model_call(
                lambda: _backend_tool_retry(runtime, call_messages, temperature, tool_max_tokens, active_tools),
                phase="tool_call_retry",
            )
            produced_by_phase = "tool_call_retry"
            if on_model_step:
                on_model_step(ModelStepMetrics.from_result(loop=loop_index + 1, result=result, phase="tool_call_retry" if result.tool_calls else None))
            if not result.tool_calls and _is_empty_final_response(result):
                record_terminal(
                    attempt_id=attempt_id,
                    report=shadow_report,
                    result=result,
                    outcome="rejected_parse",
                    reason="empty_after_retry",
                    phase=produced_by_phase,
                )
                if executing_mutation_verification and artifact_verification_required:
                    artifact_verification_required = False
                    artifact_path_pending_verification = None
                    return artifact_failure_result(
                        result,
                        "error: artifact was published but verification did not complete",
                    )
                return runtime._chat_final(
                    with_chat_system_prompt(runtime.messages),
                    temperature=temperature,
                    max_tokens=max_tokens,
                    on_final_delta=on_final_delta,
                    on_progress=on_progress,
                    on_model_step=on_model_step,
                    on_phase_start=on_phase_start,
                    loop=loop_index + 2,
                )
        # Parsing, normalization and formal healing cannot confer execution
        # authority on an incomplete completion (including retry results).
        if result.finish_reason not in {"stop", "tool_calls"}:
            abort_pending_artifact()
            record_terminal(
                attempt_id=attempt_id, report=shadow_report, result=result,
                outcome="cancelled" if result.finish_reason == "cancelled" else "rejected_guardrail",
                reason="model_cancelled" if result.finish_reason == "cancelled" else "incomplete_tool_completion",
                phase=produced_by_phase or "tool_call",
            )
            if not result.tool_calls and state.tool_rounds > 0 and shell_full_enabled:
                # Preserve the existing post-tool finalization path using
                # committed evidence only. Never reuse incomplete prose or
                # reconsider/dispatch a tool from this completion.
                record_post_tool_final_reuse_fallback("finish_reason")
                turn.mark_finalizable()
                return answer_from_tool_results(
                    temperature=temperature, max_tokens=max_tokens,
                    on_final_delta=on_final_delta, on_progress=on_progress,
                    on_model_step=on_model_step, on_phase_start=on_phase_start,
                    loop=loop_index + 1, use_tool_prompt=state.used_tool_call_prompt,
                )
            return replace(result, tool_calls=[])
        if canonical_gate_enabled and len(result.tool_calls) > 1:
            record_terminal(
                attempt_id=attempt_id,
                report=shadow_report,
                result=result,
                outcome="rejected_schema",
                reason="multiple_candidates",
                phase=produced_by_phase or "tool_call",
            )
            result = replace(
                result,
                content="error: canonical tool call rejected: multiple_candidates",
                finish_reason="stop",
                tool_calls=[],
            )
        if result.tool_calls and not auto_followup:
            route_tool_call = command_tool_call_from_tool_calls(result.tool_calls, active_allowed_tool_names)
            if route_tool_call is not None:
                if canonical_gate_enabled and _is_exact_canonical_tool_call(result.tool_calls[0]):
                    route_tool_call = result.tool_calls[0]
                result = replace(result, content="", finish_reason="tool_calls", tool_calls=[route_tool_call])
        if not result.tool_calls:
            if executing_mutation_verification and artifact_verification_required:
                abort_pending_artifact()
                artifact_verification_required = False
                artifact_path_pending_verification = None
                record_terminal(
                    attempt_id=attempt_id,
                    report=shadow_report,
                    result=result,
                    outcome="rejected_guardrail",
                    reason="artifact_verification_missing",
                    phase=produced_by_phase or "tool_call",
                )
                return artifact_failure_result(
                    result,
                    "error: artifact was published but verification was not selected",
                )
            if not auto_followup:
                route_tool_call = command_like_tool_call(result.content, active_allowed_tool_names)
                if route_tool_call is not None:
                    result = replace(result, content="", finish_reason="tool_calls", tool_calls=[route_tool_call])
        repaired_decision: CanonicalToolDecision | None = None
        if not result.tool_calls and healing_enabled and not auto_followup:
            repaired = build_tool_call_repair(
                text=result.content,
                tool_calls=result.tool_calls,
                tool_definitions=active_tools,
                allowed_tool_names=active_allowed_tool_names,
                workdir=Path(workdir),
                user_prompt=user_prompt,
                finish_reason=result.finish_reason,
                attempt_id=attempt_id,
            )
            if repaired.tool_call is not None:
                repaired_decision = repaired.canonical_decision
                assert repaired_decision is not None and repaired_decision.accepted
                result = replace(
                    result,
                    content="",
                    finish_reason="tool_calls",
                    tool_calls=[repaired.tool_call],
                )
        canonical_decision: CanonicalToolDecision | None = None
        if result.tool_calls and executing_mutation_verification and artifact_verification_required:
            verification_call = result.tool_calls[0]
            function = verification_call.get("function")
            name = function.get("name") if isinstance(function, dict) else None
            verification_decision = validate_canonical_tool_call_payload(
                verification_call,
                tool_definitions=active_tools,
                allowed_tool_names=active_allowed_tool_names,
                workdir=Path(workdir),
                user_prompt=user_prompt,
            )
            arguments = (
                verification_decision.normalized_call.arguments
                if verification_decision.accepted and verification_decision.normalized_call is not None
                else {}
            )
            verification_check = arguments.get("check")
            path = artifact_path_pending_verification
            invalid_verification = (
                len(result.tool_calls) != 1
                or not verification_decision.accepted
                or name != ARTIFACT_VERIFY_TOOL_NAME
                or not path
                or verification_check
                not in {
                    "content",
                    "text_integrity",
                }
            )
            if invalid_verification:
                abort_pending_artifact()
                artifact_verification_required = False
                artifact_path_pending_verification = None
                record_terminal(
                    attempt_id=attempt_id,
                    report=shadow_report,
                    result=result,
                    outcome="rejected_guardrail",
                    reason="artifact_verification_not_read_only",
                    phase=produced_by_phase or "tool_call",
                )
                return artifact_failure_result(
                    result,
                    "error: artifact was published but verification was invalid",
                )
            canonical_decision = verification_decision
        if result.tool_calls and canonical_gate_enabled and canonical_decision is None:
            canonical_decision = canonical_preflight(
                result.tool_calls[0],
                attempt_id=attempt_id,
                decision=repaired_decision,
            )
            assert canonical_decision is not None
        if failed_web_target is None and result.tool_calls and loop_guardrails_allowed(canonical_decision) and any(
            _should_guard_existing_file_rewrite(
                tool_call,
                workdir=workdir,
                should_nudge_minimal_patch=should_nudge_minimal_patch,
            )
            for tool_call in result.tool_calls
        ):
            record_terminal(
                attempt_id=attempt_id,
                report=shadow_report,
                result=result,
                outcome="rejected_guardrail",
                reason="existing_file_rewrite_guard",
                phase=produced_by_phase or "tool_call",
            )
            request_minimal_patch_guard()
            continue
        if (failed_web_target is None and result.tool_calls and loop_guardrails_allowed(canonical_decision)
                and should_nudge_analysis_completion(result.tool_calls)):
            record_terminal(
                attempt_id=attempt_id,
                report=shadow_report,
                result=result,
                outcome="rejected_guardrail",
                reason="analysis_completion_guard",
                phase=produced_by_phase or "tool_call",
            )
            request_analysis_completion_guard()
            continue
        if (failed_web_target is None and result.tool_calls and loop_guardrails_allowed(canonical_decision)
                and should_nudge_file_recovery(result.tool_calls)):
            record_terminal(
                attempt_id=attempt_id,
                report=shadow_report,
                result=result,
                outcome="rejected_guardrail",
                reason="file_recovery_guard",
                phase=produced_by_phase or "tool_call",
            )
            request_file_recovery_guard()
            continue
        if result.tool_calls and state.has_seen_tool_call(result.tool_calls[0]):
            record_terminal(
                attempt_id=attempt_id,
                report=shadow_report,
                result=result,
                outcome="rejected_guardrail",
                reason="repeated_tool_call",
                phase=produced_by_phase or "tool_call",
            )
            if failed_web_target is not None:
                return web_evidence_unavailable()
            turn.mark_finalizable()
            return answer_from_tool_results(
                temperature=temperature,
                max_tokens=max_tokens,
                on_final_delta=on_final_delta,
                on_progress=on_progress,
                on_model_step=on_model_step,
                on_phase_start=on_phase_start,
                loop=loop_index + 1,
                use_tool_prompt=state.used_tool_call_prompt,
            )
        if not result.tool_calls:
            executed_internal_tool_prompt = (
                executing_mutation_verification
                or executing_mutation_verification_repair
                or executing_mutation_semantic_repair
                or executing_read_only_mutation_retry
                or executing_shell_repair
                or executing_shell_empty_result_check
                or executing_content_evidence_guard
                or executing_analysis_completion_guard
                or executing_file_recovery_guard
                or executing_url_recovery_guard
                or executing_completion_guard
                or executing_minimal_patch_guard
            )
            if (
                executing_mutation_semantic_repair
                and result.content.strip().upper() != "OK"
            ):
                runtime.mutation_semantic_repair_failures += 1
            if executing_content_evidence_guard:
                runtime.content_evidence_guard_failures += 1
            if executing_completion_guard:
                runtime.completion_guard_failures += 1
            if executing_minimal_patch_guard:
                runtime.minimal_patch_guard_failures += 1
            if state.tool_rounds > 0 and (shell_full_enabled or auto_followup):
                if (
                    url_content_required
                    and turn.requested_user_url
                    and not has_required_direct_evidence()
                    and not repair.url_content_retry_used
                ):
                    record_terminal(
                        attempt_id=attempt_id,
                        report=shadow_report,
                        result=result,
                        outcome="superseded",
                        reason="url_content_retry",
                        phase=produced_by_phase or "tool_call",
                    )
                    repair.url_content_retry_used = True
                    turn.pending_url_recovery_guard = True
                    turn.pending_url_recovery_guard_prompt = url_recovery_retry_prompt(fetch_attempted=turn.url_fetch_attempted)
                    continue
                if (
                    turn.requested_user_path
                    and (turn.metadata_only_rejections > 0 or turn.metadata_only_observations > 0)
                    and not turn.content_evidence_satisfied
                    and _requested_user_path_exists(turn.requested_user_path, workdir=workdir)
                    and not repair.file_content_retry_used
                ):
                    record_terminal(
                        attempt_id=attempt_id,
                        report=shadow_report,
                        result=result,
                        outcome="superseded",
                        reason="file_content_retry",
                        phase=produced_by_phase or "tool_call",
                    )
                    repair.file_content_retry_used = True
                    turn.pending_file_recovery_guard = True
                    turn.pending_file_recovery_guard_prompt = file_recovery_retry_prompt(requested_path_exists=True)
                    continue
                if should_nudge_content_evidence(model_concluded=True):
                    record_terminal(
                        attempt_id=attempt_id,
                        report=shadow_report,
                        result=result,
                        outcome="superseded",
                        reason="content_evidence_guard",
                        phase=produced_by_phase or "tool_call",
                    )
                    request_content_evidence_guard()
                    continue
                if should_nudge_completion():
                    record_terminal(
                        attempt_id=attempt_id,
                        report=shadow_report,
                        result=result,
                        outcome="superseded",
                        reason="completion_guard",
                        phase=produced_by_phase or "tool_call",
                    )
                    request_completion_guard()
                    continue
                record_terminal(
                    attempt_id=attempt_id,
                    report=shadow_report,
                    result=result,
                    outcome="cancelled" if result.finish_reason == "cancelled" else "executed",
                    reason="model_cancelled" if result.finish_reason == "cancelled" else "no_tool_call",
                    phase=produced_by_phase or "tool_call",
                )
                turn.mark_finalizable()
                if post_tool_final_reuse_enabled:
                    reuse_decision = evaluate_post_tool_final_reuse(
                        content=result.content,
                        finish_reason=result.finish_reason,
                        tool_calls=result.tool_calls,
                        phase=(
                            "post_tool_route"
                            if produced_by_phase == "tool_call" and state.tool_rounds > 0
                            else produced_by_phase
                        ),
                        messages=runtime.messages,
                        tool_rounds=state.tool_rounds,
                        output_was_suppressed=tool_delta_callback is suppress_tool_delta,
                        pending_internal_request=has_pending_internal_request(),
                        executed_internal_tool_prompt=executed_internal_tool_prompt,
                        shell_error_pending=repair.shell_error_final_pending,
                        shadow_attempt_detected=bool(
                            shadow_report is not None and shadow_report.attempt_detected
                        ),
                    )
                    runtime.post_tool_final_reuse_last_reason = reuse_decision.reason
                    if reuse_decision.eligible:
                        runtime.post_tool_final_reuse_eligible_count += 1
                        runtime.post_tool_final_reuse_reused_count += 1
                        runtime.post_tool_final_reuse_avoided_model_calls += 1
                        runtime.messages.append({"role": "assistant", "content": result.content})
                        if on_final_delta is not None and result.content:
                            on_final_delta(result.content)
                        return result
                    runtime.post_tool_final_reuse_fallback_count += 1
                return answer_from_tool_results(
                    temperature=temperature,
                    max_tokens=max_tokens,
                    on_final_delta=on_final_delta,
                    on_progress=on_progress,
                    on_model_step=on_model_step,
                    on_phase_start=on_phase_start,
                    loop=loop_index + 1,
                    use_tool_prompt=state.used_tool_call_prompt,
                )
            if (
                shell_full_enabled
                and url_content_required
                and turn.requested_user_url
                and not has_required_direct_evidence()
                and not executed_internal_tool_prompt
            ):
                record_terminal(
                    attempt_id=attempt_id,
                    report=shadow_report,
                    result=result,
                    outcome="superseded",
                    reason="url_recovery_guard",
                    phase=produced_by_phase or "tool_call",
                )
                request_url_recovery_guard(fetch_attempted=turn.url_fetch_attempted)
                continue
            terminal_outcome = "cancelled" if result.finish_reason == "cancelled" else "executed"
            terminal_reason = "model_cancelled" if result.finish_reason == "cancelled" else "no_tool_call"
            if result.finish_reason != "cancelled" and shadow_report is not None and shadow_report.attempt_detected:
                terminal_outcome = "rejected_parse"
                terminal_reason = "active_normalizer_rejected"
            record_terminal(
                attempt_id=attempt_id,
                report=shadow_report,
                result=result,
                outcome=terminal_outcome,
                reason=terminal_reason,
                phase=produced_by_phase or "tool_call",
            )
            if state.tool_rounds == 0 and not executed_internal_tool_prompt:
                runtime.messages.append({"role": "assistant", "content": result.content})
            return result
        runtime.messages.append(assistant_tool_call_message(result.content, result.tool_calls))
        state.increment_round()
        turn.increment_round()
        for tool_call in result.tool_calls:
            signature = state.mark_tool_call(tool_call)
            if on_tool_call:
                on_tool_call(*signature)
            try:
                execution = execute_tool_call(
                    tool_call,
                    chunk_budget=state.chunk_budget,
                    executor=executor,
                    canonical_decision=canonical_decision,
                )
            except ArtifactGenerationError as exc:
                abort_pending_artifact()
                balance_cancelled_artifact_call(tool_call)
                record_terminal(
                    attempt_id=attempt_id,
                    report=shadow_report,
                    result=exc.result,
                    outcome="cancelled",
                    reason="artifact_generation_cancelled",
                    phase="artifact_content",
                )
                return exc.result
            except Exception as exc:
                timeout = isinstance(exc, TimeoutError) or "timed out" in str(exc).lower()
                record_terminal(
                    attempt_id=attempt_id,
                    report=shadow_report,
                    result=result,
                    outcome="timeout" if timeout else "runtime_error",
                    reason="executor_timeout" if timeout else "executor_exception",
                    phase=produced_by_phase or "tool_call",
                )
                raise
            record_terminal(
                attempt_id=attempt_id,
                report=shadow_report,
                result=result,
                outcome=execution.terminal_outcome,
                reason=execution.terminal_reason,
                phase=produced_by_phase or "tool_call",
            )
            tool_result = execution.result
            update_state_after_tool_result(
                tool_call,
                tool_result,
                is_mutation_verification=executing_mutation_verification,
                is_mutation_verification_repair=executing_mutation_verification_repair,
                is_mutation_semantic_repair=executing_mutation_semantic_repair,
                is_content_evidence_guard=executing_content_evidence_guard,
                is_completion_guard=executing_completion_guard,
                is_minimal_patch_guard=executing_minimal_patch_guard,
                execution_outcome=execution.terminal_outcome,
                execution_reason=execution.terminal_reason,
            )
            if (
                executing_mutation_verification
                and artifact_verification_required
                and execution.terminal_outcome == "executed"
                and tool_result.name == ARTIFACT_VERIFY_TOOL_NAME
                and "artifact_verification: complete" in tool_result.content
                and "status: pass" in tool_result.content
                and artifact_publication_completed is not None
            ):
                artifact_verification_required = False
                artifact_path_pending_verification = None
                artifact_publication_completed = None
                artifact_finalization_required = True
            if (
                execution.terminal_outcome == "executed"
                and _tool_call_is_mutating(tool_call)
                and tool_result.name != ARTIFACT_TOOL_NAME
            ):
                state.advance_after_mutation(tool_call)
            if on_tool_result:
                on_tool_result(tool_result.name, len(tool_result.content), execution.source, tool_result.content)
            history_message = tool_result_message(
                tool_call,
                tool_result,
                evidence_store=evidence_store,
                metadata=_tool_evidence_metadata(
                    tool_call,
                    source=execution.source,
                    user_turn_id=user_turn_id,
                    produced_by_phase=produced_by_phase,
                ),
            )
            runtime.messages.append(history_message)
            if failed_web_target is not None:
                recovery_target = _web_call_target(tool_call)
                if recovery_target is None or _web_evidence_available(recovery_target, execution) is not True:
                    return web_evidence_unavailable()
                turn.mark_finalizable()
                return answer_from_tool_results(
                    temperature=temperature,
                    max_tokens=max_tokens,
                    on_final_delta=on_final_delta,
                    on_progress=on_progress,
                    on_model_step=on_model_step,
                    on_phase_start=on_phase_start,
                    loop=loop_index + 1,
                    use_tool_prompt=False,
                    compact_window=True,
                )
            failed_web_target = observe_native_web_lookup(tool_call, execution)
            if failed_web_target is not None:
                if (not can_offer_native_followup() or state.round_limit_reached() or loop_index >= max_loops):
                    return web_evidence_unavailable()
                offer_auto_followup = True
                continue
            if (tool_result.name == "read_file" and execution.terminal_outcome == "executed"
                    and can_offer_native_followup() and not state.round_limit_reached()
                    and loop_index < max_loops
                    and "\ncoverage: partial\n" in tool_result.content.split("\ncontent:\n", 1)[0]):
                offer_auto_followup = True
                continue
            if artifact_finalization_required:
                turn.mark_finalizable()
                return answer_from_tool_results(
                    temperature=temperature,
                    max_tokens=max_tokens,
                    on_final_delta=on_final_delta,
                    on_progress=on_progress,
                    on_model_step=on_model_step,
                    on_phase_start=on_phase_start,
                    loop=loop_index + 1,
                    use_tool_prompt=True,
                )
            if should_handoff_to_final_from_tool():
                return answer_from_tool_results(
                    temperature=temperature,
                    max_tokens=max_tokens,
                    on_final_delta=on_final_delta,
                    on_progress=on_progress,
                    on_model_step=on_model_step,
                    on_phase_start=on_phase_start,
                    loop=loop_index + 1,
                    use_tool_prompt=state.used_tool_call_prompt or _is_empty_web_search_result(tool_result),
                )
        if offer_auto_followup:
            continue
        if repair.shell_error_final_pending:
            turn.mark_finalizable()
            return answer_from_tool_results(
                temperature=temperature,
                max_tokens=max_tokens,
                on_final_delta=on_final_delta,
                on_progress=on_progress,
                on_model_step=on_model_step,
                on_phase_start=on_phase_start,
                loop=loop_index + 1,
                use_tool_prompt=state.used_tool_call_prompt,
            )
        if state.round_limit_reached() and not has_pending_internal_request():
            if should_nudge_completion():
                request_completion_guard()
                continue
            turn.mark_exhausted()
            return answer_from_tool_results(
                temperature=temperature,
                max_tokens=max_tokens,
                on_final_delta=on_final_delta,
                on_progress=on_progress,
                on_model_step=on_model_step,
                on_phase_start=on_phase_start,
                loop=loop_index + 1,
                use_tool_prompt=state.used_tool_call_prompt,
            )
    if failed_web_target is not None:
        return web_evidence_unavailable()
    if artifact_pending_verification is not None or artifact_verification_required:
        base_result = last_result or ChatResult(
            content="",
            model=None,
            finish_reason=None,
            tool_calls=[],
            prompt_tokens=None,
            completion_tokens=None,
            cached_tokens=None,
            prompt_tokens_per_second=None,
            generation_tokens_per_second=None,
        )
        return artifact_failure_result(
            base_result,
            "error: artifact was published but verification could not run within the bounded tool loop",
        )
    return last_result or ChatResult(
        content="error: tool loop did not produce a response",
        model=None,
        finish_reason=None,
        tool_calls=[],
        prompt_tokens=None,
        completion_tokens=None,
        cached_tokens=None,
        prompt_tokens_per_second=None,
        generation_tokens_per_second=None,
    )


def _bounded_internal_max_tokens(max_tokens: int, internal_max: int) -> int:
    return max(1, min(max_tokens, internal_max))


def _backend_tool_retry(runtime, messages, temperature: float, max_tokens: int, tools) -> ChatResult:
    with model_call_context(phase="tool_call_retry", tools_mode="on"):
        return runtime.backend.chat(messages, temperature=temperature, max_tokens=max_tokens, tools=tools)


def _is_exact_canonical_tool_call(tool_call: dict[str, object]) -> bool:
    function = tool_call.get("function")
    if not isinstance(function, dict):
        return False
    return function.get("name") in RUNTIME_TOOL_NAMES and function.get("name") != ARTIFACT_VERIFY_TOOL_NAME


def _tool_call_max_tokens(
    max_tokens: int,
    *,
    mutative: bool,
    file_recovery: bool = False,
) -> int:
    if file_recovery:
        return resolve_max_tokens("tool_call_file_recovery", max_tokens)
    internal_max = MUTATIVE_TOOL_CALL_MAX_TOKENS if mutative else TOOL_CALL_MAX_TOKENS
    if mutative:
        return _bounded_internal_max_tokens(max_tokens, internal_max)
    return resolve_max_tokens("tool_call", max_tokens)


def _is_empty_final_response(result: ChatResult) -> bool:
    return not result.tool_calls and result.finish_reason == "stop" and not result.content.strip()


def _is_empty_web_search_result(tool_result) -> bool:
    if getattr(tool_result, "name", None) not in {"exec_shell_full_command", "web_search"}:
        return False
    content = getattr(tool_result, "content", None)
    if not isinstance(content, str):
        return False
    lowered = content.lower()
    return "web_search_results: true" in lowered and re.search(r"(?m)^results:\s*none\s*$", lowered) is not None


def _recent_tool_observations(messages: list[Message]) -> list[str]:
    observations: list[str] = []
    for message in reversed(messages):
        if message.get("role") != "tool":
            continue
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            observations.append(content)
        if len(observations) == 2:
            break
    observations.reverse()
    return observations


def _with_authoritative_user_request(instruction: str, user_prompt: str | None) -> str:
    return (
        f"{instruction}\n\n"
        "Latest user request (authoritative; compare every explicit requirement):\n"
        f"{user_prompt or ''}"
    )


def _last_user_text(messages: list[Message]) -> str | None:
    for message in reversed(messages):
        if message.get("role") != "user":
            continue
        content = message.get("content")
        return content if isinstance(content, str) else None
    return None


def _shell_command_from_tool_call(tool_call: dict[str, object]) -> str | None:
    function = tool_call.get("function")
    if not isinstance(function, dict):
        return None
    if function.get("name") != "exec_shell_full_command":
        return None
    args = parse_tool_arguments_or_empty(function.get("arguments"))
    command = args.get("command") if isinstance(args, dict) else None
    return command if isinstance(command, str) and command.strip() else None


def _web_call_target(tool_call: dict[str, object]) -> tuple[str, str] | None:
    function = tool_call.get("function")
    if not isinstance(function, dict):
        return None
    if function.get("name") == "web_search":
        query = parse_tool_arguments_or_empty(function.get("arguments")).get("query")
        if isinstance(query, str) and query.strip():
            return "search", " ".join(query.split()).casefold()
        return None
    if function.get("name") == "fetch_url":
        url = parse_tool_arguments_or_empty(function.get("arguments")).get("url")
        if not isinstance(url, str):
            return None
        try:
            parts = urlsplit(url)
        except ValueError:
            return None
        if parts.scheme not in {"http", "https"} or not parts.hostname:
            return None
        return "fetch", parts._replace(netloc=parts.netloc.lower(), path=parts.path or "/", fragment="").geturl()
    command = _shell_command_from_tool_call(tool_call)
    if command:
        try:
            parts = shlex.split(command)
        except ValueError:
            return None
        if len(parts) >= 2 and parts[0] == "orbit-web-search":
            query = " ".join(" ".join(parts[1:]).split()).casefold()
            return ("search", query) if query else None
    return None


def _web_evidence_available(target: tuple[str, str], execution: ToolExecution) -> bool | None:
    if execution.terminal_outcome not in {"executed", "runtime_error"}:
        return None
    content = execution.result.content
    if target[0] == "fetch" and content.startswith("url_fetch: true\nstatus: "):
        status = fetch_url_result_status(content)
        if status in {"http_error", "network_error", "timeout", "unsupported_content", "empty_body"}:
            return False
        if status == "ok":
            return execution.terminal_outcome == "executed" and fetch_url_result_has_text(content)
    elif target[0] == "search":
        if content.startswith("web_search_results: true\n"):
            return execution.terminal_outcome == "executed" and "\nresults:\n1. title: " in content
        if content.startswith(("error: web search unavailable:", "error: web search failed after ")):
            return False
    return None


def _tool_call_is_mutating(tool_call: dict[str, object]) -> bool:
    function = tool_call.get("function")
    if not isinstance(function, dict):
        return False
    if function.get("name") == ARTIFACT_TOOL_NAME:
        return True
    command = _shell_command_from_tool_call(tool_call)
    return bool(command and is_mutating_shell_command(command))


def _shell_raw_arguments_from_tool_call(tool_call: dict[str, object]) -> str | None:
    function = tool_call.get("function")
    if not isinstance(function, dict):
        return None
    if function.get("name") != "exec_shell_full_command":
        return None
    arguments = function.get("arguments")
    return arguments if isinstance(arguments, str) and arguments.strip() else None


def _tool_evidence_metadata(
    tool_call: dict[str, object],
    *,
    source: str,
    user_turn_id: str | None = None,
    produced_by_phase: str | None = None,
) -> dict[str, object]:
    metadata: dict[str, object] = {"source": source}
    if user_turn_id is not None:
        metadata["user_turn_id"] = user_turn_id
    if produced_by_phase is not None:
        metadata["produced_by_phase"] = produced_by_phase
    command = _shell_command_from_tool_call(tool_call)
    if command:
        metadata["command"] = command
    function = tool_call.get("function")
    if isinstance(function, dict):
        name = function.get("name")
        if isinstance(name, str):
            metadata["tool_call_name"] = name
        args = parse_tool_arguments_or_empty(function.get("arguments"))
        if isinstance(args, dict):
            query = args.get("query")
            url = args.get("url")
            if isinstance(query, str) and query.strip():
                metadata["query"] = query
            if isinstance(url, str) and url.strip():
                metadata["url"] = url
    return metadata


def _should_guard_existing_file_rewrite(
    tool_call: dict[str, object],
    *,
    workdir,
    should_nudge_minimal_patch,
    include_simple_redirects: bool = False,
) -> bool:
    command = _shell_command_from_tool_call(tool_call)
    raw_arguments = _shell_raw_arguments_from_tool_call(tool_call)
    broad_rewrite_seen = _looks_like_preexecution_broad_rewrite(
        command,
        include_simple_redirects=include_simple_redirects,
    ) or _looks_like_preexecution_broad_rewrite(
        raw_arguments,
        include_simple_redirects=include_simple_redirects,
    )
    target_source = command or raw_arguments
    if not broad_rewrite_seen or not target_source:
        return False
    existing_file_rewrite = _targets_existing_file(target_source, workdir=workdir)
    if not existing_file_rewrite:
        return False
    return should_nudge_minimal_patch(
        broad_rewrite_seen=True,
        existing_file_rewrite=True,
    )


def _looks_like_preexecution_broad_rewrite(
    text: str | None,
    *,
    include_simple_redirects: bool = False,
) -> bool:
    if not text:
        return False
    return bool(
        re.search(r"\bcat\s+<<\s*['\"]?\w+['\"]?\s*>\s*[^\s]+", text)
        or re.search(r"\bcat\s*>\s*[^\s]+\s*<<\s*['\"]?\w+['\"]?", text)
        or (
            include_simple_redirects
            and re.search(r"\b(?:echo|printf)\b[^\n;&|]*?(?<!>)>(?!>)\s*[^\s]+", text)
        )
        or re.search(r"\btee\b.*\s>\s*", text)
        or re.search(r"\btee\s+(?:-a\s+)?['\"]?[^'\"\s;|&]+", text)
        or re.search(r"\bdd\b.*\bof=", text)
    )


def _targets_existing_file(command: str, *, workdir) -> bool:
    for candidate in _rewrite_target_candidates(command):
        try:
            path = Path(workdir, candidate).expanduser().resolve()
            root = Path(workdir).expanduser().resolve()
            path.relative_to(root)
        except (OSError, ValueError):
            continue
        if path.is_file():
            return True
    return False


def _rewrite_target_candidates(command: str) -> list[str]:
    candidates: list[str] = []
    for match in re.finditer(r"(?:^|[\s;|&])>{1,2}\s*(['\"]?)([^'\"\s;|&]+)\1", command):
        candidates.append(match.group(2))
    for match in re.finditer(r"\btee\s+(?:-a\s+)?(['\"]?)([^'\"\s;|&]+)\1", command):
        candidates.append(match.group(2))
    for match in re.finditer(r"\bof=(['\"]?)([^'\"\s;|&]+)\1", command):
        candidates.append(match.group(2))
    for match in re.finditer(r"\bPath\(\s*['\"]([^'\"]+)['\"]\s*\).*?\bwrite_(?:text|bytes)\s*\(", command):
        candidates.append(match.group(1))
    return candidates


_USER_PATH_RE = re.compile(
    r"(?:[\"'`])([^\"'`\n]+?\.[A-Za-z0-9]{1,8})(?:[\"'`])|(?:^|[\s(])([A-Za-z0-9_./-]+?\.[A-Za-z0-9]{1,8})(?=$|[\s),:;])"
)
_FILENAME_ONLY_RE = re.compile(r"^[A-Za-z0-9_.-]+\.[A-Za-z0-9]{1,8}$")
_DISCOVERY_COMMAND_RE = re.compile(r"^\s*(?:find|ls|tree|fd|locate|rg\s+--files|rg\b(?!.*(?:cat|sed|head|tail)))", re.IGNORECASE)
_FILE_NOT_FOUND_RE = re.compile(
    r"(?:No such file or directory|cannot open|can't open|not found|missing file|impossibile.*trovare|non trovat\w*)",
    re.IGNORECASE,
)


def _extract_requested_user_path(prompt: str | None) -> str | None:
    if not prompt:
        return None
    for match in _USER_PATH_RE.finditer(prompt):
        candidate = match.group(1) or match.group(2)
        if candidate:
            return candidate.strip()
    return None


def _requested_user_path_exists(requested_path: str | None, *, workdir) -> bool:
    if not requested_path:
        return False
    root = Path(workdir).expanduser().resolve()
    target = (root / requested_path).resolve()
    try:
        target.relative_to(root)
    except ValueError:
        return False
    return target.is_file()


def _looks_like_discovery_command(command: str) -> bool:
    return bool(_DISCOVERY_COMMAND_RE.search(command))


def _is_targeted_file_discovery(command: str, *, requested_path: str) -> bool:
    if not _looks_like_discovery_command(command):
        return False
    basename = Path(requested_path).name
    return requested_path in command or basename in command


def _classify_shell_output_kind(command: str | None, content: str, *, requested_path: str | None) -> str:
    stripped = content.strip()
    if not stripped:
        return "empty"
    if is_shell_full_contract_error(stripped):
        return "metadata_listing"
    if stripped.startswith("shell_command_failed: true"):
        if requested_path and command and _looks_like_direct_requested_read(command, requested_path) and _FILE_NOT_FOUND_RE.search(stripped):
            return "file_not_found"
        return "error"
    if command and _looks_like_discovery_command(command):
        return "discovery_result"
    if requested_path and command and _looks_like_direct_requested_read(command, requested_path):
        return "direct_content"
    if command and is_content_evidence_shell_command(command):
        return "direct_content"
    return "other"


def _looks_like_direct_requested_read(command: str, requested_path: str) -> bool:
    basename = Path(requested_path).name
    return requested_path in command or basename in command


def _extract_candidate_paths_from_output(content: str) -> list[str]:
    candidates: list[str] = []
    for line in content.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("shell_"):
            continue
        if "/" not in stripped and not _FILENAME_ONLY_RE.match(stripped):
            continue
        if "." not in stripped:
            continue
        candidates.append(stripped)
    return candidates


def _merge_candidate_paths(existing: list[str], discovered: list[str]) -> list[str]:
    merged = list(existing)
    for path in discovered:
        if path not in merged:
            merged.append(path)
    return merged


def _is_direct_content_read_for_known_path(command: str, *, requested_path: str, candidate_paths: list[str]) -> bool:
    if not is_content_evidence_shell_command(command):
        return False
    if _looks_like_direct_requested_read(command, requested_path):
        return True
    return any(path in command or Path(path).name in command for path in candidate_paths)


def _summarize_shell_error(content: str) -> str:
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    if not lines:
        return "unknown shell error"
    for line in lines:
        if line.startswith("stderr:"):
            return line.removeprefix("stderr:").strip() or lines[-1]
    return lines[-1]
