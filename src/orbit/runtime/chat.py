from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable
import json
import re

from orbit.backend import ChatBackend, ChatResult
from orbit.backend.base import Message, NativeAutoMixedOutputError, RecoverableBackendError, StreamConsumerAbort, StreamProgress
from orbit.runtime import native_auto
from orbit.runtime.capabilities import LocalCapabilities, discover_local_capabilities
from orbit.runtime.client_state import ClientState
from orbit.runtime.command_evidence import AcquiredEvidence
from orbit.runtime.completion_budget import reasoning_decision_budget, resolve_max_tokens
from orbit.runtime.context_manager import (
    ContextAdmissionError,
    ContextManagedBackend,
    ContextPlan,
    DEFAULT_NEXT_ACTION_RESERVE,
    plan_exact_context,
)
from orbit.runtime.document_workflow import DocumentRequest, NEED_MORE, SHELL, select_document
from orbit.runtime.environments import (
    ContinueEnvironment,
    DocumentSearchEnvironment,
    FileInputEnvironment,
    FinalFromToolEnvironment,
    FullDocumentPreflightEnvironment,
    PureChatEnvironment,
    ToolLoopEnvironment,
    TransportEnvironment,
    is_empty_final_response as _is_empty_final_response,
    is_tool_argument_json_error as _is_tool_argument_json_error,
    merge_chat_results as _merge_chat_results,
    needs_final_completion_repair as _needs_final_completion_repair,
    pdf_extraction_repair_prompt as _pdf_extraction_repair_prompt,
    contradicts_successful_pdf_extraction as _contradicts_successful_pdf_extraction,
    unsupported_tool_mode_result as _unsupported_tool_mode_result,
)
from orbit.runtime.evidence import (
    EvidenceRehydrationError,
    EvidenceStore,
    build_compact_final_evidence_context,
    build_final_evidence_context,
    build_post_tool_route_evidence_context,
    build_route_evidence_context,
    build_web_final_evidence_context,
    rehydrated_evidence_block,
    requested_evidence_ids,
    render_cited_evidence,
    build_citation_policy_context,
    DeferredCitationSink,
    citable_evidence_ids,
)
from orbit.runtime.final_policy import (
    has_list_like_tool_result as _has_list_like_tool_result,
)
from orbit.runtime.file_input_resolver import FileInputResolver
from orbit.runtime.kv_diag import (
    route_history_continuation_context,
    current_phase,
    emit_evidence_lineage,
    emit_route_outcome,
    instrument_backend,
    model_call_context,
    user_request,
)
from orbit.runtime.media import AudioInput, ImageInput
from orbit.runtime.messages import (
    DEFAULT_SYSTEM_PROMPT,
    TOOL_CALL_JSON_RETRY_PROMPT,
    message_content,
    with_chat_system_prompt,
    with_final_tool_system_prompt,
    with_media_system_prompt,
    with_command_system_prompt,
    with_tool_call_system_prompt,
    with_visible_chat_system_prompt,
)

from orbit.runtime.command_request import (
    ToolRoute,
    command_stream_state,
    classify_route_output,
    decision_tool_names,
    admit_route_content,
    parse_command_decision_from_tool_calls,
    command_tool_call_from_tool_calls,
)
from orbit.runtime.results import error_result
from orbit.runtime.session_memory import MEMORY_PREFIX, MemoryRefresh, estimate_message_tokens, maybe_refresh_memory
from orbit.runtime.shell_guardrails import is_metadata_only_shell_command
from orbit.runtime.thinking_mode import (
    ThinkingMode,
    contains_control_channel_markup,
    last_assistant_has_open_reasoning,
)
from orbit.runtime.tool_message import assistant_tool_call_message, tool_result_message
from orbit.runtime.tool_result_compaction import (
    ToolResultCompactionReport,
    compact_tool_results,
    persistent_messages as persistent_tool_result_messages,
)
from orbit.runtime.tools import INDEPENDENT_TOOL_NAMES, ToolResult
from orbit.runtime.turn_trace import ModelPhaseStart, ModelStepMetrics
from orbit.tool_contract_config import resolve_tool_call_canonical_gate


FINAL_FROM_TOOL_COMPACT_MIN_RAW_CHARS = 512
FINAL_SMALL_EVIDENCE_MAX_RAW_CHARS = 500
FINAL_SMALL_EVIDENCE_KINDS = {"shell", "unknown", "grep_search"}
_ROUTE_TOOL_RETRY_PROMPT_RE = re.compile(
    r"\b(?:search|online|web|url|http|https|read|show|print|inspect|analy[sz]e|review|list|find|grep|curl|fetch|directory|folder|file|path|pdf|html|source|current\s+directory|computer|system|specs?)\b|[/\\]|[A-Za-z0-9_.-]+\.[A-Za-z0-9]{1,8}\b",
    re.IGNORECASE,
)
_EXPLICIT_WEB_SEARCH_RE = re.compile(
    r"\b(?:search\s+(?:online|the\s+web|web)|web\s+search|look\s+up\s+online|find\s+online|cerca\s+(?:online|sul\s+web|nel\s+web))\b",
    re.IGNORECASE,
)
_FILE_CONTENT_ACTION_RE = re.compile(
    r"\b(?:read|show|print|explain|summari[sz]e|analy[sz]e|review|inspect|open|cat|leggi|spiega|riassumi|analizza|mostra)\b",
    re.IGNORECASE,
)
_FILE_LIKE_REFERENCE_RE = re.compile(
    r"(?:[\"'`])[^\"'`\n]+?\.[A-Za-z0-9]{1,8}(?:[\"'`])|(?:^|[\s(])[A-Za-z0-9_./-]+?\.[A-Za-z0-9]{1,8}(?=$|[\s),:;])",
    re.IGNORECASE,
)


def _delta_was_buffered(visible_delta, effective_delta) -> bool:
    """True when raw deltas were withheld and a rendered emit is still owed."""
    if visible_delta is None:
        return False
    if effective_delta is None:
        return True
    return bool(getattr(effective_delta, "buffering", False))


@dataclass
class ChatRuntime:
    backend: ChatBackend
    system_prompt: str | None = None
    messages: list[Message] = field(default_factory=list)
    thinking_mode: bool = False
    client_state: ClientState = field(default_factory=ClientState)
    context_tokens: int | None = None
    last_memory_refresh: MemoryRefresh | None = None
    last_memory_refresh_message_count: int | None = None
    memory_refreshes: int = 0
    total_memory_tokens_saved: int = 0
    last_memory_refresh_attempt: MemoryRefresh | None = None
    mutation_verifications: int = 0
    mutation_verification_repairs: int = 0
    mutation_verification_failures: int = 0
    completion_guard_nudges: int = 0
    completion_guard_commands: int = 0
    completion_guard_successes: int = 0
    completion_guard_failures: int = 0
    minimal_patch_guard_nudges: int = 0
    minimal_patch_guard_commands: int = 0
    minimal_patch_guard_successes: int = 0
    minimal_patch_guard_failures: int = 0
    mutation_semantic_repairs: int = 0
    mutation_semantic_repair_commands: int = 0
    mutation_semantic_repair_failures: int = 0
    content_evidence_guard_nudges: int = 0
    content_evidence_guard_commands: int = 0
    content_evidence_guard_successes: int = 0
    content_evidence_guard_failures: int = 0
    local_capabilities: LocalCapabilities = field(default_factory=discover_local_capabilities)
    diagnostic_session_id: str = "default"
    evidence_store: EvidenceStore | None = None
    evidence_root: Path | None = field(default=None, kw_only=True)
    user_turn_namespace: str | None = field(default=None, kw_only=True)
    user_turn_counter: int = 0
    current_user_turn_id: str | None = None
    current_turn_evidence_sequence_start: int = 0
    _compact_document_read: tuple[DocumentRequest, str] | None = field(default=None, init=False, repr=False)
    completed_evidence_ids: set[str] = field(default_factory=set, repr=False)
    # Set when the route asked for artifact analysis. The caller owns the
    # transition: this runtime has no analysis session and must not start one,
    # so it reports the request and answers nothing.
    last_analysis_request: str | None = None
    last_chat_projection_used: bool = False
    last_chat_projection_fallback_reason: str | None = None
    last_chat_projection_omitted_evidence_count: int = 0
    last_chat_projection_estimated_tokens_saved: int = 0
    post_tool_final_reuse_eligible_count: int = 0
    post_tool_final_reuse_reused_count: int = 0
    post_tool_final_reuse_fallback_count: int = 0
    post_tool_final_reuse_avoided_model_calls: int = 0
    post_tool_final_reuse_last_reason: str | None = None
    last_context_plan: ContextPlan | None = field(default=None, repr=False)
    last_context_rehydrated_ids: tuple[str, ...] = field(default=(), repr=False)
    context_compactions: int = 0
    context_tokens_saved: int = 0

    def __post_init__(self) -> None:
        if self.user_turn_namespace is not None and (
            not isinstance(self.user_turn_namespace, str)
            or re.fullmatch(r"[A-Za-z0-9_-]{1,64}", self.user_turn_namespace) is None
        ):
            raise ValueError("user_turn_namespace must contain 1-64 letters, digits, underscores or hyphens")
        self.backend = ContextManagedBackend(instrument_backend(self.backend), self._prepare_model_context)
        if hasattr(self.backend, "thinking"):
            self.thinking_mode = bool(getattr(self.backend, "thinking"))
        if not self.messages and self.system_prompt:
            self.messages.append({"role": "system", "content": self.system_prompt})

    def refresh_local_capabilities(self) -> LocalCapabilities:
        self.local_capabilities = discover_local_capabilities()
        return self.local_capabilities

    def _begin_user_turn(self) -> str:
        self.last_analysis_request = None
        self.user_turn_counter += 1
        self.current_user_turn_id = (
            f"turn_{self.user_turn_namespace}_{self.user_turn_counter}"
            if self.user_turn_namespace is not None else f"turn_{self.user_turn_counter}"
        )
        sequences = (
            [record.evidence_sequence for record in self.evidence_store.records.values()]
            if self.evidence_store is not None
            else []
        )
        self.current_turn_evidence_sequence_start = max(
            (sequence for sequence in sequences if isinstance(sequence, int)),
            default=0,
        )
        self._reset_chat_projection_diagnostics()
        return self.current_user_turn_id

    @user_request
    def ask(
        self,
        prompt: str,
        *,
        temperature: float,
        max_tokens: int,
        images: list[ImageInput] | None = None,
        audios: list[AudioInput] | None = None,
        on_final_delta: Callable[[str], None] | None = None,
        on_progress: Callable[[StreamProgress], None] | None = None,
        on_model_step: Callable[[ModelStepMetrics], None] | None = None,
        on_phase_start: Callable[[ModelPhaseStart], None] | None = None,
    ) -> ChatResult:
        self._begin_user_turn()
        _visible_delta = on_final_delta
        _delta_sink = self._suppress_final_delta_for_citations(on_final_delta)
        on_final_delta = (
            _delta_sink.write if isinstance(_delta_sink, DeferredCitationSink) else _delta_sink
        )

        user_content = message_content(prompt, images or [], audios or [])
        result = self._pure_chat_environment().ask_user_content(
            user_content,
            temperature=temperature,
            max_tokens=max_tokens,
            call_messages=self.messages,
            on_final_delta=on_final_delta,
            on_progress=on_progress,
            on_model_step=on_model_step,
            on_phase_start=on_phase_start,
            loop=1,
        )
        return self._remember_visible_result_streamed(_visible_delta, _delta_sink, result)

    @user_request
    def ask_chat(
        self,
        prompt: str,
        *,
        temperature: float,
        max_tokens: int,
        on_final_delta: Callable[[str], None] | None = None,
        on_progress: Callable[[StreamProgress], None] | None = None,
        on_model_step: Callable[[ModelStepMetrics], None] | None = None,
        on_phase_start: Callable[[ModelPhaseStart], None] | None = None,
    ) -> ChatResult:
        self._begin_user_turn()
        _visible_delta = on_final_delta
        _delta_sink = self._suppress_final_delta_for_citations(on_final_delta)
        on_final_delta = (
            _delta_sink.write if isinstance(_delta_sink, DeferredCitationSink) else _delta_sink
        )

        self.last_memory_refresh = None
        call_messages = with_chat_system_prompt([*self.messages, {"role": "user", "content": prompt}])
        result = self._pure_chat_environment().ask_user_content(
            prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            call_messages=call_messages,
            on_final_delta=on_final_delta,
            on_progress=on_progress,
            on_model_step=on_model_step,
            on_phase_start=on_phase_start,
            loop=1,
        )
        return self._remember_visible_result_streamed(_visible_delta, _delta_sink, result)

    @user_request
    def answer_from_acquired_evidence(
        self,
        prompt: str,
        *,
        evidence: AcquiredEvidence,
        workdir: Path,
        temperature: float,
        max_tokens: int,
        on_final_delta: Callable[[str], None] | None = None,
        on_progress: Callable[[StreamProgress], None] | None = None,
        on_model_step: Callable[[ModelStepMetrics], None] | None = None,
        on_phase_start: Callable[[ModelPhaseStart], None] | None = None,
    ) -> ChatResult:
        """Answer once from evidence acquired explicitly by a slash command."""
        checkpoint = len(self.messages)
        turn_id = self._begin_user_turn()
        _visible_delta = on_final_delta
        _delta_sink = self._suppress_final_delta_for_citations(on_final_delta)
        on_final_delta = (
            _delta_sink.write if isinstance(_delta_sink, DeferredCitationSink) else _delta_sink
        )

        self.last_memory_refresh = None
        if self.evidence_store is None:
            options = {"root": self.evidence_root} if self.evidence_root is not None else {}
            self.evidence_store = EvidenceStore.for_workdir(workdir, **options)
        self.messages.append({"role": "user", "content": prompt})
        call_id = f"slash_{turn_id}"
        tool_call = {
            "id": call_id,
            "type": "function",
            "function": {
                "name": evidence.tool_name,
                "arguments": json.dumps(evidence.arguments, ensure_ascii=False, separators=(",", ":")),
            },
        }
        self.messages.append(assistant_tool_call_message("", [tool_call]))
        tool_message = tool_result_message(
            tool_call,
            ToolResult(name=evidence.tool_name, content=evidence.content),
            evidence_store=self.evidence_store,
            metadata={
                **evidence.arguments,
                "source": evidence.source,
                "tool_call_id": call_id,
                "user_turn_id": turn_id,
                "produced_by_phase": "slash_command",
            },
        )
        self.messages.append(tool_message)
        evidence_id = tool_message.get("evidence_id")
        try:
            result = self._answer_from_tool_results(
                temperature=temperature,
                max_tokens=max_tokens,
                on_final_delta=on_final_delta,
                on_progress=on_progress,
                on_model_step=on_model_step,
                on_phase_start=on_phase_start,
                loop=1,
                use_tool_prompt=True,
                workdir=workdir,
            )
        except BaseException:
            self._discard_acquired_evidence(evidence_id)
            self.restore_message_count(checkpoint)
            raise
        if result.finish_reason in {"cancelled", "timeout"}:
            self._discard_acquired_evidence(evidence_id)
            self.restore_message_count(checkpoint)
        return self._remember_visible_result_streamed(_visible_delta, _delta_sink, result)

    def _discard_acquired_evidence(self, evidence_id: object) -> None:
        if isinstance(evidence_id, str) and self.evidence_store is not None:
            self.evidence_store.discard(evidence_id)

    @user_request
    def answer_full_document_command(
        self,
        prompt: str,
        *,
        path: str,
        workdir: Path,
        temperature: float,
        max_tokens: int,
        on_final_delta: Callable[[str], None] | None = None,
        on_progress: Callable[[StreamProgress], None] | None = None,
        on_model_step: Callable[[ModelStepMetrics], None] | None = None,
        on_phase_start: Callable[[ModelPhaseStart], None] | None = None,
    ) -> ChatResult:
        """Run the existing exact full-document admission without a route call."""
        self._begin_user_turn()
        _visible_delta = on_final_delta
        _delta_sink = self._suppress_final_delta_for_citations(on_final_delta)
        on_final_delta = (
            _delta_sink.write if isinstance(_delta_sink, DeferredCitationSink) else _delta_sink
        )

        self.last_memory_refresh = None
        self.messages.append({"role": "user", "content": prompt})
        base = ChatResult(
            content="",
            model=None,
            finish_reason="stop",
            tool_calls=[],
            prompt_tokens=0,
            completion_tokens=0,
            cached_tokens=0,
            prompt_tokens_per_second=None,
            generation_tokens_per_second=None,
        )
        result = self._full_document_preflight_environment().answer_path(
            prompt,
            path=path,
            route_result=base,
            temperature=temperature,
            max_tokens=max_tokens,
            workdir=workdir,
            on_final_delta=on_final_delta,
            on_progress=on_progress,
            on_model_step=on_model_step,
            on_phase_start=on_phase_start,
        )
        return self._remember_visible_result_streamed(_visible_delta, _delta_sink, result)

    @user_request
    def continue_last_response(
        self,
        *,
        temperature: float,
        max_tokens: int,
        on_final_delta: Callable[[str], None] | None = None,
        on_progress: Callable[[StreamProgress], None] | None = None,
        on_model_step: Callable[[ModelStepMetrics], None] | None = None,
        on_phase_start: Callable[[ModelPhaseStart], None] | None = None,
    ) -> ChatResult:
        _visible_delta = on_final_delta
        _delta_sink = self._suppress_final_delta_for_citations(on_final_delta)
        on_final_delta = (
            _delta_sink.write if isinstance(_delta_sink, DeferredCitationSink) else _delta_sink
        )
        result = self._continue_environment().continue_last_response(
            temperature=temperature,
            max_tokens=max_tokens,
            on_final_delta=on_final_delta,
            on_progress=on_progress,
            on_model_step=on_model_step,
            on_phase_start=on_phase_start,
        )
        return self._remember_visible_result_streamed(_visible_delta, _delta_sink, _tool_loop_result_value(result))

    @user_request
    def ask_with_tools(
        self,
        prompt: str,
        *,
        temperature: float,
        max_tokens: int,
        workdir,
        max_loops: int = 10,
        on_final_delta: Callable[[str], None] | None = None,
        on_progress: Callable[[StreamProgress], None] | None = None,
        on_tool_call: Callable[[str, str], None] | None = None,
        on_tool_result: Callable[[str, int, str, str], None] | None = None,
        on_model_step: Callable[[ModelStepMetrics], None] | None = None,
        on_phase_start: Callable[[ModelPhaseStart], None] | None = None,
        tool_names: tuple[str, ...] | None = None,
    ) -> ChatResult:
        self._begin_user_turn()
        _visible_delta = on_final_delta
        _delta_sink = self._suppress_final_delta_for_citations(on_final_delta)
        on_final_delta = (
            _delta_sink.write if isinstance(_delta_sink, DeferredCitationSink) else _delta_sink
        )
        self.last_memory_refresh = None
        self.messages.append({"role": "user", "content": prompt})
        self._stream_tool_thinking_plan(
            temperature=temperature,
            max_tokens=max_tokens,
            on_final_delta=on_final_delta,
            on_progress=on_progress,
            on_model_step=on_model_step,
            on_phase_start=on_phase_start,
        )
        try:
            result = self._run_tool_loop(
                temperature=temperature,
                max_tokens=max_tokens,
                workdir=workdir,
                max_loops=max_loops,
                on_final_delta=on_final_delta,
                on_progress=on_progress,
                on_tool_call=on_tool_call,
                on_tool_result=on_tool_result,
                on_model_step=on_model_step,
                on_phase_start=on_phase_start,
                tool_names=tool_names,
            )
            return self._remember_visible_result_streamed(_visible_delta, _delta_sink, result.result)
        finally:
            if self.evidence_store is not None:
                self.evidence_store.cleanup_ephemeral()

    @user_request
    def ask_auto(
        self,
        prompt: str,
        *,
        temperature: float,
        max_tokens: int,
        workdir,
        max_loops: int = 10,
        on_final_delta: Callable[[str], None] | None = None,
        on_progress: Callable[[StreamProgress], None] | None = None,
        on_tool_call: Callable[[str, str], None] | None = None,
        on_tool_result: Callable[[str, int, str, str], None] | None = None,
        on_model_step: Callable[[ModelStepMetrics], None] | None = None,
        on_phase_start: Callable[[ModelPhaseStart], None] | None = None,
        allowed_tool_names: tuple[str, ...] | None = None,
        allow_workspace_media: bool = True,
    ) -> ChatResult:
        self._begin_user_turn()
        _visible_delta = on_final_delta
        _delta_sink = self._suppress_final_delta_for_citations(on_final_delta)
        on_final_delta = (
            _delta_sink.write if isinstance(_delta_sink, DeferredCitationSink) else _delta_sink
        )

        self.last_memory_refresh = None
        resolution = self._file_input_environment(workdir).resolve(
            prompt,
            allowed_tool_names=allowed_tool_names,
            allow_workspace_media=allow_workspace_media,
        )
        media_result = self._ask_media_if_referenced(
            prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            resolution=resolution,
            on_final_delta=on_final_delta,
            on_progress=on_progress,
            on_model_step=on_model_step,
            on_phase_start=on_phase_start,
        )
        if media_result is not None:
            return self._remember_visible_result_streamed(_visible_delta, _delta_sink, media_result)
        self.messages.append({"role": "user", "content": prompt})
        document_search = self._document_search_environment().answer_if_eligible(
            prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            workdir=workdir,
            allowed_tool_names=allowed_tool_names,
            on_final_delta=on_final_delta,
            on_progress=on_progress,
            on_model_step=on_model_step,
            on_phase_start=on_phase_start,
        )
        if document_search is not None:
            return self._remember_visible_result_streamed(_visible_delta, _delta_sink, document_search)
        document = self._select_compact_document(workdir, allowed_tool_names)
        if document is not None:
            proposal = self._document_completion(
                document.plan_messages(self.messages[-1]), phase="document_plan", temperature=temperature,
                max_tokens=max_tokens, on_progress=on_progress, on_model_step=on_model_step,
                on_phase_start=on_phase_start, loop=1,
            )
            call = document.admit(proposal.content, workdir) if proposal is not None else None
            if call is not None:
                from orbit.runtime.shell_guardrails import compact_document_read_scope

                command = json.loads(call["function"]["arguments"])["command"]
                self._compact_document_read = (document, call["id"])
                try:
                    with compact_document_read_scope(command):
                        bundle = self._run_tool_loop_for_request(
                            temperature=temperature, max_tokens=max_tokens, workdir=workdir, max_loops=max_loops,
                            on_final_delta=on_final_delta, on_progress=on_progress, on_tool_call=on_tool_call,
                            on_tool_result=on_tool_result, on_model_step=on_model_step, on_phase_start=on_phase_start,
                            tool_names=allowed_tool_names, initial_tool_calls=call, initial_finish_reason="stop",
                        )
                    return self._remember_visible_result_streamed(_visible_delta, _delta_sink, _tool_loop_result_value(bundle))
                finally:
                    self._compact_document_read = None
        self._stream_tool_thinking_plan(
            temperature=temperature,
            max_tokens=max_tokens,
            on_final_delta=on_final_delta,
            on_progress=on_progress,
            on_model_step=on_model_step,
            on_phase_start=on_phase_start,
        )
        if resolution.bypass_tool_route:
            bundle = self._run_tool_loop_for_request(
                temperature=temperature,
                max_tokens=max_tokens,
                workdir=workdir,
                max_loops=max_loops,
                on_final_delta=on_final_delta,
                on_progress=on_progress,
                on_tool_call=on_tool_call,
                on_tool_result=on_tool_result,
                on_model_step=on_model_step,
                on_phase_start=on_phase_start,
                tool_names=("exec_shell_full_command",),
            )
            return self._remember_visible_result_streamed(_visible_delta, _delta_sink, _tool_loop_result_value(bundle))
        auto_tools = self._native_auto_catalog(allowed_tool_names)
        if auto_tools:
            first = self._request_native_auto(
                auto_tools, temperature=temperature, max_tokens=max_tokens, on_progress=on_progress,
                on_model_step=on_model_step, on_phase_start=on_phase_start,
            )
            call, analysis = native_auto.admit(first, auto_tools)
            if analysis is not None:
                self.last_analysis_request = analysis
            elif call is not None:
                bundle = self._run_tool_loop_for_request(
                    temperature=temperature, max_tokens=max_tokens, workdir=workdir, max_loops=max_loops,
                    on_final_delta=on_final_delta, on_progress=on_progress, on_tool_call=on_tool_call,
                    on_tool_result=on_tool_result, on_model_step=on_model_step, on_phase_start=on_phase_start,
                    tool_names=allowed_tool_names, initial_tool_calls=call, initial_finish_reason=first.finish_reason,
                    allow_native_auto_followup=True,
                )
                first = _tool_loop_result_value(bundle)
            else:
                self.messages.append({"role": "assistant", "content": first.content})
                if on_final_delta is not None:
                    on_final_delta(first.content)
            return self._remember_visible_result_streamed(_visible_delta, _delta_sink, first)
        independent_tools = tuple(name for name in INDEPENDENT_TOOL_NAMES if name in (allowed_tool_names or ()))
        command_max_tokens = reasoning_decision_budget(
            resolve_max_tokens("route_scoped" if independent_tools else "route", max_tokens), self.backend,
        )
        streamed_final_retry = False
        retried_empty_final = False
        route_abort_reason: str | None = None
        scoped_route_guidance = []
        if independent_tools:
            instructions = {
                "web_search": 'For a web search return {"tool":"web_search","arguments":{"query":"search terms"}}.',
                "read_file": 'To read text, PDF or DOCX return {"tool":"read_file","arguments":{"path":"exact workspace path"}}.',
            }
            scope = ", ".join(allowed_tool_names)
            scoped_route_guidance = [{"role": "system", "content": (
                "Use only these enabled tools: " + scope + ". "
                + " ".join(instructions[name] for name in independent_tools)
            )}]
        command_messages = [*self._route_messages(), *scoped_route_guidance]
        with self._temporary_backend_thinking(False):
            if on_phase_start:
                on_phase_start(ModelPhaseStart("route", streamed=False, attempt=1, reason="tool_decision"))
            with model_call_context(phase="route", tools_mode="on"):
                if on_progress is None:
                    first = self.backend.chat(command_messages, temperature=temperature, max_tokens=command_max_tokens)
                else:
                    route_stream_filter = _RouteDecisionStreamAbort()
                    try:
                        first = self.backend.chat_stream(
                            command_messages,
                            temperature=temperature,
                            max_tokens=command_max_tokens,
                            on_delta=(lambda _text: None) if independent_tools else route_stream_filter.write,
                            on_progress=on_progress,
                        )
                    except _RouteNotCommandAbort as exc:
                        route_abort_reason = "route_not_command"
                        first = ChatResult(
                            content=exc.content,
                            model=None,
                            finish_reason="length",
                            tool_calls=[],
                            prompt_tokens=None,
                            completion_tokens=exc.chunks,
                            cached_tokens=None,
                            prompt_tokens_per_second=None,
                            generation_tokens_per_second=None,
                        )
        if on_model_step:
            on_model_step(ModelStepMetrics.from_result(loop=1, result=first, phase="route"))
        content_admission = admit_route_content(first.content, independent_tools=independent_tools)
        decision = (parse_command_decision_from_tool_calls(first.tool_calls, independent_tools=independent_tools)
                    or (content_admission.decision if content_admission is not None else None))
        route_outcome_emitted = False
        if decision is not None:
            _emit_route_outcome_for_result(first, decision=decision, outcome=_route_parsed_outcome(decision))
            route_outcome_emitted = True
        if decision is None:
            explicit_web_search = _requires_explicit_web_search_tool(prompt, allowed_tool_names)
            file_content_evidence = _requires_file_content_evidence_retry(prompt, allowed_tool_names, first.finish_reason)
            if _should_force_tool_route_retry(
                prompt,
                allowed_tool_names,
                first.finish_reason,
            ) and not _should_skip_route_repair(first):
                retry_reason = (
                    "explicit_web_search"
                    if explicit_web_search
                    else "file_content_evidence"
                    if file_content_evidence
                    else "length_without_decision_tool_related"
                )
                _emit_route_outcome_for_result(
                    first,
                    decision=None,
                    outcome="route_other_retry",
                    retry_reason=retry_reason,
                )
                route_outcome_emitted = True
                with self._temporary_backend_thinking(False):
                    route_retry_messages = _route_retry_messages(
                        self.messages,
                        explicit_web_search=explicit_web_search,
                        file_content_evidence=file_content_evidence,
                    )
                    route_retry_messages = [*self._with_route_evidence_context(route_retry_messages), *scoped_route_guidance]
                    if on_phase_start:
                        on_phase_start(
                            ModelPhaseStart(
                                "route_retry",
                                streamed=False,
                                attempt=2,
                                reason=retry_reason,
                            )
                        )
                    if on_progress is None:
                        with model_call_context(phase="route_retry", tools_mode="on"):
                            route_retry = self.backend.chat(
                                route_retry_messages,
                                temperature=temperature,
                                max_tokens=command_max_tokens,
                            )
                    else:
                        with model_call_context(phase="route_retry", tools_mode="on"):
                            route_retry = self.backend.chat_stream(
                                route_retry_messages,
                                temperature=temperature,
                                max_tokens=command_max_tokens,
                                on_delta=lambda _text: None,
                                on_progress=on_progress,
                            )
                if on_model_step:
                    on_model_step(ModelStepMetrics.from_result(loop=2, result=route_retry, phase="route_retry"))
                retry_admission = admit_route_content(route_retry.content, independent_tools=independent_tools)
                retry_decision = (parse_command_decision_from_tool_calls(route_retry.tool_calls, independent_tools=independent_tools)
                                  or (retry_admission.decision if retry_admission is not None else None))
                if retry_decision is not None:
                    _emit_route_outcome_for_result(route_retry, decision=retry_decision, outcome=_route_parsed_outcome(retry_decision))
                    route_outcome_emitted = True
                else:
                    _emit_route_outcome_for_result(
                        route_retry,
                        decision=None,
                        outcome="route_retry_invalid_output",
                        retry_reason=retry_reason,
                    )
                if retry_decision is not None:
                    first = route_retry
                    decision = retry_decision
                    content_admission = retry_admission
            if decision is None:
                if explicit_web_search or file_content_evidence:
                    bundle = self._run_tool_loop_for_request(
                        temperature=temperature,
                        max_tokens=max_tokens,
                        workdir=workdir,
                        max_loops=max_loops,
                        on_final_delta=on_final_delta,
                        on_progress=on_progress,
                        on_tool_call=on_tool_call,
                        on_tool_result=on_tool_result,
                        on_model_step=on_model_step,
                        on_phase_start=on_phase_start,
                        tool_names=("exec_shell_full_command",),
                    )
                    return self._remember_visible_result_streamed(_visible_delta, _delta_sink, _tool_loop_result_value(bundle))
                route_requires_chat_final = contains_control_channel_markup(first.content)
                if route_requires_chat_final and first.finish_reason != "length":
                    if not route_outcome_emitted:
                        _emit_route_outcome_for_result(
                            first,
                            decision=None,
                            outcome="route_invalid_output",
                            retry_reason="control_channel_markup",
                        )
                        route_outcome_emitted = True
                    with self._route_history_continuation():
                        first = self._transport_environment().chat_final(
                            self._with_final_evidence_context(with_chat_system_prompt(self.messages)),
                            temperature=temperature,
                            max_tokens=resolve_max_tokens("chat", max_tokens),
                            on_final_delta=on_final_delta,
                            on_progress=on_progress,
                            on_model_step=on_model_step,
                            on_phase_start=on_phase_start,
                            loop=2,
                        )
                    retried_empty_final = True
                if first.finish_reason == "length":
                    retry_reason = route_abort_reason or "length_without_decision"
                    if not route_outcome_emitted:
                        _emit_route_outcome_for_result(
                            first,
                            decision=None,
                            outcome="route_no_decision_length_retry",
                            retry_reason=retry_reason,
                        )
                        route_outcome_emitted = True
                    if on_phase_start:
                        on_phase_start(
                            ModelPhaseStart(
                                "chat_final_retry",
                                streamed=on_final_delta is not None,
                                attempt=2,
                                reason=retry_reason,
                            )
                        )
                    retry_messages = self._chat_final_retry_messages()
                    retry_max_tokens = self._chat_final_retry_max_tokens(
                        max_tokens,
                        previous_finish_reason=first.finish_reason,
                    )
                    if on_final_delta is None:
                        with self._route_history_continuation(), model_call_context(phase="chat_final_retry", tools_mode="on"):
                            first = self.backend.chat(
                                retry_messages,
                                temperature=temperature,
                                max_tokens=retry_max_tokens,
                            )
                    else:
                        streamed_final_retry = True
                        with self._route_history_continuation(), model_call_context(phase="chat_final_retry", tools_mode="on"):
                            first = self.backend.chat_stream(
                                retry_messages,
                                temperature=temperature,
                                max_tokens=retry_max_tokens,
                                on_delta=on_final_delta,
                                on_progress=on_progress,
                            )
                    if on_model_step:
                        on_model_step(ModelStepMetrics.from_result(loop=2, result=first, phase="chat_final_retry"))
                if _is_empty_final_response(first):
                    if not route_outcome_emitted:
                        _emit_route_outcome_for_result(
                            first,
                            decision=None,
                            outcome="route_invalid_output",
                            retry_reason="empty_response",
                        )
                        route_outcome_emitted = True
                    retried_empty_final = True
                    with self._route_history_continuation():
                        first = self._transport_environment().chat_final(
                            self._with_final_evidence_context(self.messages),
                            temperature=temperature,
                            max_tokens=resolve_max_tokens("chat", max_tokens),
                            on_final_delta=on_final_delta,
                            on_progress=on_progress,
                            on_model_step=on_model_step,
                            on_phase_start=on_phase_start,
                            loop=2,
                        )
                if not route_outcome_emitted:
                    _emit_route_outcome_for_result(
                        first,
                        decision=None,
                        outcome="route_direct_final_stop",
                        retry_reason=None,
                    )
                self.messages.append({"role": "assistant", "content": first.content})
                if on_final_delta and not streamed_final_retry and not retried_empty_final:
                    on_final_delta(first.content)
                return self._remember_visible_result_streamed(_visible_delta, _delta_sink, first)
        if decision.route == ToolRoute.ANALYSIS and decision.artifact:
            if allowed_tool_names is not None and "exec_shell_full_command" not in allowed_tool_names:
                result = _unsupported_tool_mode_result(first)
                self.messages.append({"role": "assistant", "content": result.content})
                if on_final_delta:
                    on_final_delta(result.content)
                return self._remember_visible_result_streamed(_visible_delta, _delta_sink, result)
            # Reported, not acted on: opening a session is the caller's job,
            # and running a filesystem tool first would both answer the wrong
            # question and spend a model call the analysis step needs.
            self.last_analysis_request = decision.artifact
            return self._remember_visible_result_streamed(_visible_delta, _delta_sink, first)
        if decision.route == ToolRoute.CHAT:
            chat_messages = self._chat_final_messages()
            with self._route_history_continuation(), model_call_context(phase="chat_final", tools_mode="on"):
                result = self._chat_final(
                    chat_messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    on_final_delta=on_final_delta,
                    on_progress=on_progress,
                    on_model_step=on_model_step,
                    on_phase_start=on_phase_start,
                    loop=2,
                )
            self.messages.append({"role": "assistant", "content": result.content})
            return self._remember_visible_result_streamed(_visible_delta, _delta_sink, result)
        if decision.route == ToolRoute.MEDIA:
            if allowed_tool_names is not None:
                result = _unsupported_tool_mode_result(first)
                self.messages.append({"role": "assistant", "content": result.content})
                if on_final_delta:
                    on_final_delta(result.content)
                return self._remember_visible_result_streamed(_visible_delta, _delta_sink, result)
            return self._remember_visible_result_streamed(_visible_delta, _delta_sink, self._ask_referenced_media(
                prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                resolution=resolution,
                on_final_delta=on_final_delta,
                on_progress=on_progress,
                on_model_step=on_model_step,
                on_phase_start=on_phase_start,
                command_result=first,
            ))
        if decision.route == ToolRoute.FILESYSTEM:
            preflight = self._full_document_preflight_environment().answer_if_eligible(
                prompt,
                route_result=(replace(first, tool_calls=[content_admission.tool_call])
                              if not first.tool_calls and content_admission is not None
                              and content_admission.tool_call is not None else first),
                temperature=temperature,
                max_tokens=max_tokens,
                workdir=workdir,
                allowed_tool_names=allowed_tool_names,
                on_final_delta=on_final_delta,
                on_progress=on_progress,
                on_model_step=on_model_step,
                on_phase_start=on_phase_start,
            )
            if preflight is not None:
                return self._remember_visible_result_streamed(_visible_delta, _delta_sink, preflight)
        tools = decision_tool_names(decision, prompt)
        if allowed_tool_names is not None:
            allowed = set(allowed_tool_names)
            artifact_workflow = "write_artifact" in tools and "write_artifact" in allowed
            tools = tuple(
                tool
                for tool in tools
                if tool in allowed
            )
            if artifact_workflow:
                tools = (*tools, "verify_artifact")
            if (
                not tools
                and decision.route in {ToolRoute.FILESYSTEM, ToolRoute.FILE_EDIT, ToolRoute.WEB}
                and "exec_shell_full_command" in allowed
            ):
                tools = ("exec_shell_full_command",)
        if not tools:
            result = _unsupported_tool_mode_result(first)
            self.messages.append({"role": "assistant", "content": result.content})
            if on_final_delta:
                on_final_delta(result.content)
            return self._remember_visible_result_streamed(_visible_delta, _delta_sink, result)
        bundle = self._run_tool_loop_for_request(
            temperature=temperature,
            max_tokens=max_tokens,
            workdir=workdir,
            max_loops=max_loops,
            on_final_delta=on_final_delta,
            on_progress=on_progress,
            on_tool_call=on_tool_call,
            on_tool_result=on_tool_result,
            on_model_step=on_model_step,
            on_phase_start=on_phase_start,
            tool_names=tools,
            initial_tool_calls=(
                command_tool_call_from_tool_calls(first.tool_calls, tools)
                or (content_admission.tool_call if content_admission is not None else None)
            ),
            initial_finish_reason=first.finish_reason,
        )
        return self._remember_visible_result_streamed(_visible_delta, _delta_sink, _tool_loop_result_value(bundle))


    def _render_cited_evidence(self, result: ChatResult) -> ChatResult:
        """Render `evidence:<id>` citations in a visible final as exact bytes."""
        if self.evidence_store is None or not isinstance(result.content, str) or "evidence:" not in result.content:
            return result
        allowed = frozenset(citable_evidence_ids(self.evidence_store, user_turn_id=self.current_user_turn_id))
        rendered = render_cited_evidence(
            result.content,
            self.evidence_store,
            allowed_ids=allowed,
            unsafe_content=_unsafe_rehydrated_evidence,
        )
        if rendered == result.content:
            return result
        return replace(result, content=rendered)

    def _native_auto_catalog(self, allowed_tool_names):
        if (self.thinking_mode or getattr(self.backend, "reasoning_effort", None) not in (None, "none")
                or self.system_prompt not in (None, DEFAULT_SYSTEM_PROMPT)
                or not resolve_tool_call_canonical_gate().enabled):
            return []
        supported = getattr(self.backend, "supports_native_auto_tools", None)
        return native_auto.catalog(allowed_tool_names) if callable(supported) and supported() else []

    def _request_native_auto(self, tools, *, temperature, max_tokens, on_progress, on_model_step, on_phase_start,
                             after_tool=False, web_recovery=False):
        messages = with_chat_system_prompt(self.messages)
        messages[0]["content"] = native_auto.SYSTEM_PROMPT
        names = {tool["function"]["name"] for tool in tools}
        if "exec_shell_full_command" in names and "read_file" not in names:
            messages.insert(1, {"role": "system", "content": native_auto.FILE_ACCESS_PROMPT})
        if names.intersection(INDEPENDENT_TOOL_NAMES):
            guidance = "Use only advertised tools. "
            if "read_file" in names:
                guidance += "Read named or attached files with read_file. "
            if "web_search" in names:
                guidance += "Use web_search for searches by query. "
            messages.insert(1, {"role": "system", "content": guidance.strip()})
        if web_recovery and messages[-1].get("role") == "tool":
            messages[-1]["content"] = "The web lookup returned no usable evidence."
        else:
            native_auto.restore_latest_observation(messages, self.evidence_store)
        if after_tool:
            instruction = native_auto.FOLLOWUP_PROMPT
            if web_recovery:
                instruction = (native_auto.SCOPED_WEB_RECOVERY_PROMPT if "web_search" in names
                               else native_auto.WEB_RECOVERY_PROMPT)
            messages.append({"role": "system", "content": instruction})
        elif any(message.get("role") == "assistant" and message.get("content")
                 for message in messages[:-1]):
            messages.append({"role": "system", "content": native_auto.CONVERSATION_PROMPT})
        phase = "native_auto_after_tool" if after_tool else "native_auto"
        first_attempt = 2 if after_tool else 1
        max_tokens = reasoning_decision_budget(resolve_max_tokens("chat", max_tokens), self.backend)
        for attempt in range(first_attempt, 3):
            reason = "tool_decision" if attempt == first_attempt else "mixed_output_retry"
            if on_phase_start is not None:
                on_phase_start(ModelPhaseStart(phase, streamed=False, attempt=attempt, reason=reason))
            with model_call_context(phase=phase, tools_mode="on"), self._temporary_backend_thinking(False):
                try:
                    if on_progress is None:
                        result = self.backend.chat(messages, temperature=temperature, max_tokens=max_tokens, tools=tools)
                    else:
                        result = self.backend.chat_stream(
                            messages, temperature=temperature, max_tokens=max_tokens, tools=tools,
                            on_delta=lambda _text: None, on_progress=on_progress,
                        )
                except NativeAutoMixedOutputError as exc:
                    if after_tool:
                        raise
                    if attempt == 2:
                        raise RecoverableBackendError(
                            "The model could not complete a reply or a tool call. Please try again."
                        ) from exc
                    # Preserve the request and catalog. Only the next completion can authorize a call.
                    messages = [*messages, {"role": "system", "content": native_auto.MIXED_OUTPUT_RETRY_PROMPT}]
                    continue
            if on_model_step is not None:
                on_model_step(ModelStepMetrics.from_result(loop=attempt, result=result, phase=phase))
            return result

    def _select_compact_document(self, workdir, allowed_tool_names):
        if (self.thinking_mode or getattr(self.backend, "reasoning_effort", None) not in (None, "none")
                or (allowed_tool_names is not None and SHELL not in allowed_tool_names)):
            return None
        store = self.evidence_store
        sequence = self.current_turn_evidence_sequence_start
        if store is None and len(self.messages) >= 5 and self.messages[-3].get("role") == "tool":
            options = {"root": self.evidence_root} if self.evidence_root is not None else {}
            store = EvidenceStore.for_workdir(Path(workdir), **options)
            sequence = max((record.evidence_sequence for record in store.records.values()
                            if type(record.evidence_sequence) is int), default=0)
        request = select_document(self.messages, store, sequence, workdir)
        supported = getattr(self.backend, "supports_compact_document_workflow", None)
        if request is None or not callable(supported) or supported() is not True:
            return None
        self.evidence_store = store
        self.current_turn_evidence_sequence_start = sequence
        return request

    def _document_completion(self, messages, *, phase, temperature, max_tokens, on_progress,
                             on_model_step, on_phase_start, loop):
        if on_phase_start:
            on_phase_start(ModelPhaseStart("route" if phase == "document_plan" else "final_from_tool",
                                           streamed=False, attempt=1, reason=phase))
        effort = getattr(self.backend, "reasoning_effort", None)
        try:
            self.backend.reasoning_effort = "none"
            with self._temporary_backend_thinking(False), model_call_context(phase=phase, tools_mode="off"):
                if on_progress is None:
                    result = self.backend.chat(messages, temperature=temperature, max_tokens=max_tokens)
                else:
                    result = self.backend.chat_stream(messages, temperature=temperature, max_tokens=max_tokens,
                                                      on_delta=lambda _text: None, on_progress=on_progress)
        except (ContextAdmissionError, RecoverableBackendError):
            return None
        finally:
            self.backend.reasoning_effort = effort
        if on_model_step:
            on_model_step(ModelStepMetrics.from_result(loop=loop, result=result, phase=phase))
        if result.finish_reason == "stop" and not result.tool_calls and result.content.strip():
            return result
        return None

    def _answer_compact_document(self, *, temperature, max_tokens, on_final_delta, on_progress,
                                 on_model_step, on_phase_start, loop):
        if self._compact_document_read is None:
            return None
        document, call_id = self._compact_document_read
        view = document.answer_messages(self.messages, self.evidence_store, self.current_turn_evidence_sequence_start,
                                        self.current_user_turn_id, call_id)
        if view is None:
            return None
        answer = self._document_completion(
            view, phase="document_answer", temperature=temperature, max_tokens=max_tokens,
            on_progress=on_progress, on_model_step=on_model_step, on_phase_start=on_phase_start, loop=loop,
        )
        if answer is None or NEED_MORE in answer.content:
            return None
        self.messages.append({"role": "assistant", "content": answer.content})
        if on_final_delta is not None:
            on_final_delta(answer.content)
        return answer

    def _remember_visible_result_streamed(
        self,
        visible_delta: "Callable[[str], None] | None",
        effective_delta: "Callable[[str], None] | None",
        result: ChatResult,
    ) -> ChatResult:
        finalize = getattr(effective_delta, "finalize", None)
        if callable(finalize):
            finalize()
        return self._remember_visible_result(
            result,
            visible_delta=visible_delta,
            suppressed=_delta_was_buffered(visible_delta, effective_delta),
        )

    def _remember_visible_result(
        self,
        result: ChatResult,
        visible_delta: "Callable[[str], None] | None" = None,
        suppressed: bool = False,
    ) -> ChatResult:
        result = self._render_cited_evidence(result)
        if suppressed and visible_delta is not None and result.content:
            visible_delta(result.content)
        self.client_state.update_from_result(result, thinking=self._thinking())
        turn_id = self.current_user_turn_id
        if turn_id and self.evidence_store is not None:
            produced_records = [
                record
                for record in self.evidence_store.records.values()
                if record.user_turn_id == turn_id
                and isinstance(record.evidence_sequence, int)
                and record.evidence_sequence > self.current_turn_evidence_sequence_start
            ]
            produced_ids = {record.evidence_id for record in produced_records}
            if produced_ids and result.finish_reason == "stop" and result.content.strip():
                self.completed_evidence_ids.update(produced_ids)
            elif produced_ids:
                self.completed_evidence_ids.difference_update(produced_ids)
        return result

    def _ask_media_if_referenced(
        self,
        prompt: str,
        *,
        temperature: float,
        max_tokens: int,
        resolution,
        on_final_delta: Callable[[str], None] | None,
        on_progress: Callable[[StreamProgress], None] | None,
        on_model_step: Callable[[ModelStepMetrics], None] | None,
        on_phase_start: Callable[[ModelPhaseStart], None] | None = None,
    ) -> ChatResult | None:
        if resolution.error:
            return None
        if not resolution.has_media:
            return None
        user_content = message_content(prompt, resolution.images, resolution.audios)
        call_messages = with_media_system_prompt([*self.messages, {"role": "user", "content": user_content}])
        result = self._pure_chat_environment().ask_user_content(
            user_content,
            temperature=temperature,
            max_tokens=max_tokens,
            call_messages=call_messages,
            on_final_delta=on_final_delta,
            on_progress=on_progress,
            on_model_step=on_model_step,
            on_phase_start=on_phase_start,
            loop=1,
        )
        return result

    def _ask_referenced_media(
        self,
        prompt: str,
        *,
        temperature: float,
        max_tokens: int,
        resolution,
        on_final_delta: Callable[[str], None] | None,
        on_progress: Callable[[StreamProgress], None] | None,
        on_model_step: Callable[[ModelStepMetrics], None] | None,
        on_phase_start: Callable[[ModelPhaseStart], None] | None = None,
        command_result: ChatResult,
    ) -> ChatResult:
        if resolution.error:
            result = error_result(resolution.error, command_result)
            self.messages.append({"role": "assistant", "content": result.content})
            if on_final_delta:
                on_final_delta(result.content)
            return result
        if not resolution.has_media:
            result = error_result("error: MEDIA route requested but no local image/audio path was found in the prompt", command_result)
            self.messages.append({"role": "assistant", "content": result.content})
            if on_final_delta:
                on_final_delta(result.content)
            return result

        self.messages[-1] = {"role": "user", "content": message_content(prompt, resolution.images, resolution.audios)}
        call_messages = with_media_system_prompt(self.messages)
        result = self._transport_environment().chat_final(
            call_messages,
            temperature=temperature,
            max_tokens=max_tokens,
            on_final_delta=on_final_delta,
            on_progress=on_progress,
            on_model_step=on_model_step,
            on_phase_start=on_phase_start,
            loop=2,
        )
        self.messages.append({"role": "assistant", "content": result.content})
        return result

    def _run_tool_loop(
        self,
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
        on_phase_start: Callable[[ModelPhaseStart], None] | None = None,
        tool_names: tuple[str, ...] | None,
        initial_tool_calls: list[dict[str, object]] | dict[str, object] | None = None,
        initial_finish_reason: str | None = None,
        allow_native_auto_followup: bool = False,
        ):
        return self._tool_loop_environment().run(
            temperature=temperature,
            max_tokens=max_tokens,
            workdir=workdir,
            max_loops=max_loops,
            on_final_delta=on_final_delta,
            on_progress=on_progress,
            on_tool_call=on_tool_call,
            on_tool_result=on_tool_result,
            on_model_step=on_model_step,
            on_phase_start=on_phase_start,
            tool_names=tool_names,
            initial_tool_calls=initial_tool_calls,
            initial_finish_reason=initial_finish_reason,
            allow_native_auto_followup=allow_native_auto_followup,
            local_capabilities=self.local_capabilities,
            user_turn_id=self.current_user_turn_id,
        )
    def _stream_tool_thinking_plan(
        self,
        *,
        temperature: float,
        max_tokens: int,
        on_final_delta: Callable[[str], None] | None,
        on_progress: Callable[[StreamProgress], None] | None,
        on_model_step: Callable[[ModelStepMetrics], None] | None,
        on_phase_start: Callable[[ModelPhaseStart], None] | None = None,
    ) -> None:
        if not self._thinking().should_stream_tool_plan(
            has_delta_sink=on_final_delta is not None,
            backend_supports_streaming=hasattr(self.backend, "chat_stream"),
        ):
            return
        planning_messages = [
            *with_chat_system_prompt(self.messages),
            {
                "role": "user",
                "content": (
                    "Think briefly about the approach only. "
                    "Do not answer the user yet. "
                    "Do not call tools in this step."
                ),
            },
        ]
        thought_filter = _ThoughtOnlyDeltaFilter(on_final_delta)
        with self._transport_environment().backend_thinking(True):
            if on_phase_start:
                on_phase_start(ModelPhaseStart("tool_plan", streamed=True, attempt=1, reason="pre_tool_thinking"))
            with model_call_context(phase="tool_plan", tools_mode="on"):
                result = self.backend.chat_stream(
                    planning_messages,
                    temperature=temperature,
                    max_tokens=resolve_max_tokens("route", max_tokens),
                    on_delta=thought_filter.write,
                    on_progress=on_progress,
                )
        thought_filter.finish()
        if on_model_step:
            on_model_step(ModelStepMetrics.from_result(loop=1, result=result, phase="tool_plan"))

    def _answer_from_tool_results(
        self,
        *,
        temperature: float,
        max_tokens: int,
        on_final_delta: Callable[[str], None] | None,
        on_progress: Callable[[StreamProgress], None] | None,
        on_model_step: Callable[[ModelStepMetrics], None] | None,
        on_phase_start: Callable[[ModelPhaseStart], None] | None = None,
        loop: int,
        use_tool_prompt: bool,
        compact_window: bool = False,
        workdir: Path | None = None,
    ) -> ChatResult:
        return self._final_from_tool_environment().answer(
            temperature=temperature,
            max_tokens=max_tokens,
            on_final_delta=on_final_delta,
            on_progress=on_progress,
            on_model_step=on_model_step,
            on_phase_start=on_phase_start,
            loop=loop,
            use_tool_prompt=use_tool_prompt,
            compact_window=compact_window,
            workdir=workdir,
        ).result

    def _chat_final(
        self,
        messages: list[Message],
        *,
        temperature: float,
        max_tokens: int,
        on_final_delta: Callable[[str], None] | None,
        on_progress: Callable[[StreamProgress], None] | None,
        on_model_step: Callable[[ModelStepMetrics], None] | None,
        on_phase_start: Callable[[ModelPhaseStart], None] | None = None,
        loop: int,
    ) -> ChatResult:
        result = self._transport_environment().chat_final(
            messages,
            temperature=temperature,
            max_tokens=resolve_max_tokens("chat", max_tokens),
            on_final_delta=on_final_delta,
            on_progress=on_progress,
            on_model_step=on_model_step,
            on_phase_start=on_phase_start,
            loop=loop,
        )
        return result

    def _chat_once(
        self,
        messages: list[Message],
        *,
        temperature: float,
        max_tokens: int,
        on_final_delta: Callable[[str], None] | None,
        on_progress: Callable[[StreamProgress], None] | None,
    ) -> ChatResult:
        return self._transport_environment().chat_once(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            on_final_delta=on_final_delta,
            on_progress=on_progress,
        )

    def _chat_tool_call_once(
        self,
        messages: list[Message],
        *,
        temperature: float,
        max_tokens: int,
        tools: list[dict[str, object]],
        on_final_delta: Callable[[str], None] | None,
        on_progress: Callable[[StreamProgress], None] | None,
    ) -> ChatResult:
        return self._transport_environment().chat_tool_call_once(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools,
            on_final_delta=on_final_delta,
            on_progress=on_progress,
        )

    def _temporary_backend_thinking(self, value: bool):
        return self._transport_environment().backend_thinking(value)

    def reset(self) -> None:
        self.messages.clear()
        if self.evidence_store is not None:
            self.evidence_store.clear_memory()
        self.client_state.reset()
        self.completed_evidence_ids.clear()
        self.current_turn_evidence_sequence_start = 0
        self._reset_chat_projection_diagnostics()
        self.post_tool_final_reuse_eligible_count = 0
        self.post_tool_final_reuse_reused_count = 0
        self.post_tool_final_reuse_fallback_count = 0
        self.post_tool_final_reuse_avoided_model_calls = 0
        self.post_tool_final_reuse_last_reason = None
        self.last_context_plan = None
        self.last_context_rehydrated_ids = ()
        self.context_compactions = 0
        self.context_tokens_saved = 0
        self.last_memory_refresh = None
        self.last_memory_refresh_message_count = None
        self.last_memory_refresh_attempt = None
        if self.system_prompt:
            self.messages.append({"role": "system", "content": self.system_prompt})

    def compact_old_tool_results(self, *, temperature: float) -> ToolResultCompactionReport:
        with model_call_context(phase="explicit_tool_compact", tools_mode="off"):
            return compact_tool_results(self.messages, backend=self.backend, temperature=temperature)

    def compact_memory_now(self, *, temperature: float) -> MemoryRefresh:
        before_count = len(self.messages)
        with model_call_context(phase="explicit_memory_compact", tools_mode="off"):
            result = maybe_refresh_memory(
                self.messages,
                backend=self.backend,
                context_tokens=self.context_tokens,
                temperature=temperature,
                force=True,
            )
        if result.changed:
            self.last_memory_refresh = result
            self.last_memory_refresh_message_count = len(self.messages)
            self.memory_refreshes += 1
            self.total_memory_tokens_saved += max(0, result.estimated_tokens_before - result.estimated_tokens_after)
        elif len(self.messages) != before_count:
            self.messages[:] = self.messages[:before_count]
        self.last_memory_refresh_attempt = result
        return result

    def persistent_messages(self) -> list[Message]:
        return persistent_tool_result_messages(self.messages)

    def restore_message_count(self, count: int) -> None:
        if count < 0:
            count = 0
        del self.messages[count:]
        self.client_state.reset()
        self.completed_evidence_ids.clear()
        self.current_turn_evidence_sequence_start = 0
        self._reset_chat_projection_diagnostics()
        self.last_memory_refresh = None
        if self.last_memory_refresh_message_count is not None and self.last_memory_refresh_message_count > len(self.messages):
            self.last_memory_refresh_message_count = None

    def can_continue_last_response(self) -> bool:
        return self.client_state.can_continue or last_assistant_has_open_reasoning(self.messages)

    @property
    def last_visible_finish_reason(self) -> str | None:
        return self.client_state.last_finish_reason

    @last_visible_finish_reason.setter
    def last_visible_finish_reason(self, value: str | None) -> None:
        self.client_state.last_finish_reason = value
        if value == "length" and not self.client_state.continuation_kind:
            self.client_state.continuation_kind = "final_answer"

    def _thinking(self) -> ThinkingMode:
        return ThinkingMode(enabled=self.thinking_mode)

    def _continue_environment(self) -> ContinueEnvironment:
        return ContinueEnvironment(runtime=self, transport=self._transport_environment())

    def _transport_environment(self) -> TransportEnvironment:
        return TransportEnvironment(runtime=self)

    def _pure_chat_environment(self) -> PureChatEnvironment:
        return PureChatEnvironment(runtime=self, transport=self._transport_environment())

    def _tool_loop_environment(self) -> ToolLoopEnvironment:
        return ToolLoopEnvironment(runtime=self)

    def _run_tool_loop_for_request(self, **kwargs):
        try:
            return self._run_tool_loop(**kwargs)
        finally:
            if self.evidence_store is not None:
                self.evidence_store.cleanup_ephemeral()

    def _full_document_preflight_environment(self) -> FullDocumentPreflightEnvironment:
        return FullDocumentPreflightEnvironment(runtime=self, transport=self._transport_environment())

    def _document_search_environment(self) -> DocumentSearchEnvironment:
        transport = self._transport_environment()
        return DocumentSearchEnvironment(
            runtime=self,
            transport=transport,
            full_document=FullDocumentPreflightEnvironment(runtime=self, transport=transport),
        )

    def _final_from_tool_environment(self) -> FinalFromToolEnvironment:
        return FinalFromToolEnvironment(runtime=self, transport=self._transport_environment())

    def _file_input_environment(self, workdir) -> FileInputEnvironment:
        return FileInputEnvironment(FileInputResolver(workdir=workdir))

    def _suppress_final_delta_for_citations(
        self, on_final_delta: "Callable[[str], None] | None"
    ) -> "Callable[[str], None] | None":
        """Withhold raw streaming whenever citations are possible this session.

        Evidence is usually produced mid-turn, after this decision point, so a
        narrower entry-time predicate would leave a window in which a raw
        `evidence:<id>` streams to the user. Withholding whenever an evidence
        store is present keeps `displayed == returned`; the rendered final is
        emitted exactly once by `_remember_visible_result`. No cross-turn state.
        """
        if on_final_delta is None or self.evidence_store is None:
            return on_final_delta
        return DeferredCitationSink(
            on_final_delta,
            lambda: citable_evidence_ids(
                self.evidence_store, user_turn_id=self.current_user_turn_id
            ),
        )

    def _with_citation_policy(self, messages: list[Message]) -> list[Message]:
        policy = build_citation_policy_context(
            self.evidence_store, user_turn_id=self.current_user_turn_id
        )
        if not policy:
            return messages
        return [*messages, {"role": "system", "content": policy}]

    def _with_final_tool_prompt(self) -> list[Message]:
        return self._with_citation_policy(with_final_tool_system_prompt(self.messages))

    def _compact_final_from_tool_messages(self) -> list[Message]:
        messages: list[Message] = []
        latest_user = _latest_user_message(self.messages)
        if latest_user is not None:
            messages.append(latest_user)
        context = build_compact_final_evidence_context(self.evidence_store)
        self._emit_evidence_lineage_context(context_kind="compact_final", consumer_phase="final_from_tool", limit=1)
        final_messages = with_final_tool_system_prompt(messages)
        if not context:
            return self._with_citation_policy(final_messages)
        return self._with_citation_policy([*final_messages, {"role": "system", "content": context}])

    def _web_final_from_tool_messages(self) -> list[Message]:
        messages: list[Message] = []
        latest_user = _latest_user_message(self.messages)
        if latest_user is not None:
            messages.append(latest_user)
        final_messages = with_final_tool_system_prompt(messages)
        context = build_web_final_evidence_context(self.evidence_store)
        if not context:
            return self._with_citation_policy(final_messages)
        return self._with_citation_policy([*final_messages, {"role": "system", "content": context}])

    def _should_use_web_final_view(self, *, use_tool_prompt: bool) -> bool:
        if self.evidence_store is None:
            return False
        record = next(iter(self.evidence_store.recent_records(1)), None)
        if record is None or record.kind != "web_search":
            return False
        if record.status in {"none", "error"}:
            return True
        if use_tool_prompt:
            return False
        snippets = record.metadata.get("top_snippets")
        return isinstance(snippets, list) and bool(snippets)

    def _should_use_final_small_evidence_view(self, *, use_tool_prompt: bool) -> bool:
        if use_tool_prompt or self.evidence_store is None:
            return False
        record = next(iter(self.evidence_store.recent_records(1)), None)
        if record is None:
            return False
        if record.kind not in FINAL_SMALL_EVIDENCE_KINDS:
            return False
        if record.raw_chars > FINAL_SMALL_EVIDENCE_MAX_RAW_CHARS:
            return False
        return not _latest_tool_message_has_legacy_direct_content(self.messages)

    def _should_compact_final_from_tool_window(self) -> bool:
        if self.evidence_store is None:
            return False
        record = next(iter(self.evidence_store.recent_records(1)), None)
        if record is None:
            return False
        if record.kind in {
            "web_search",
            "fetch",
            "artifact",
            "artifact_verification",
            "artifact_error",
        }:
            return False
        return record.raw_chars >= FINAL_FROM_TOOL_COMPACT_MIN_RAW_CHARS

    def _with_route_evidence_context(self, messages: list[Message]) -> list[Message]:
        context = build_route_evidence_context(self.evidence_store)
        if not context:
            return messages
        return [*messages, {"role": "system", "content": context}]

    def _route_messages(self) -> list[Message]:
        if self._should_use_post_tool_route_window():
            return self._post_tool_route_messages()
        return self._with_route_evidence_context(with_command_system_prompt(self.messages))

    def _route_history_continuation(self):
        """Declare the final calls whose reply extends the route history.

        True exactly when this turn's route prompt was rendered from
        `self.messages` as they stand (no post-tool window) and the final
        prompt is rendered from the same messages with no evidence context,
        so the reply appended afterwards is what the next route prompt will
        show right after this turn's route prompt. With evidence in the
        session both projections change, and nothing is declared. The
        backend decides on its own whether it can use the declaration.
        """
        plain = self.evidence_store is None or not self.evidence_store.recent_records(1)
        return route_history_continuation_context(plain and not self._should_use_post_tool_route_window())

    def _should_use_post_tool_route_window(self) -> bool:
        if self.evidence_store is None or not self.evidence_store.recent_records(1):
            return False
        return _latest_user_message(self.messages) is not None

    def _post_tool_route_messages(self) -> list[Message]:
        messages: list[Message] = []
        latest_user = _latest_user_message(self.messages)
        if latest_user is not None:
            messages.append(latest_user)
        route_messages = with_command_system_prompt(messages)
        context = build_post_tool_route_evidence_context(self.evidence_store)
        if not context:
            return route_messages
        return [*route_messages, {"role": "system", "content": context}]

    def _with_final_evidence_context(self, messages: list[Message]) -> list[Message]:
        context = build_final_evidence_context(self.evidence_store)
        self._emit_evidence_lineage_context(context_kind="final", consumer_phase="final", limit=2)
        if not context:
            return messages
        return [*messages, {"role": "system", "content": context}]

    def _chat_final_messages(self) -> list[Message]:
        if self.evidence_store is None or not self.evidence_store.recent_records(1):
            self.last_chat_projection_fallback_reason = "no_evidence"
            return self._with_final_evidence_context(with_chat_system_prompt(self.messages))
        messages: list[Message] = []
        assistant = _latest_operational_assistant_message(self.messages)
        latest_user = _latest_user_message(self.messages)
        # User before assistant: see _chat_final_retry_messages.
        if latest_user is not None:
            messages.append(latest_user)
        if assistant is not None:
            messages.append(assistant)
        visible_messages = self._covered_visible_chat_messages()
        if visible_messages is not None:
            candidate = with_visible_chat_system_prompt(visible_messages)
            fallback = with_chat_system_prompt(messages)
            context, _context_kind, _limit = self._chat_final_retry_evidence_context()
            if context:
                fallback.append({"role": "system", "content": context})
            candidate_tokens = estimate_message_tokens(candidate)
            fallback_tokens = estimate_message_tokens(fallback)
            if candidate_tokens < fallback_tokens:
                limit = 1 if self._should_compact_final_from_tool_window() else 2
                self.last_chat_projection_used = True
                self.last_chat_projection_fallback_reason = None
                self.last_chat_projection_omitted_evidence_count = len(self.evidence_store.recent_records(limit))
                self.last_chat_projection_estimated_tokens_saved = fallback_tokens - candidate_tokens
                self._emit_evidence_lineage_context(
                    context_kind="visible_covered",
                    consumer_phase="chat_final",
                    limit=limit,
                )
                return candidate
            self.last_chat_projection_fallback_reason = "visible_projection_not_smaller"
        return self._with_chat_final_retry_evidence_context(with_chat_system_prompt(messages), consumer_phase="chat_final")

    def _covered_visible_chat_messages(self) -> list[Message] | None:
        if self.last_visible_finish_reason != "stop":
            self.last_chat_projection_fallback_reason = "previous_final_not_complete"
            return None
        if self.evidence_store is None:
            self.last_chat_projection_fallback_reason = "evidence_store_unavailable"
            return None
        system_messages = [message for message in self.messages if message.get("role") == "system"]
        if len(system_messages) > 1 or any(
            isinstance(message.get("content"), str) and str(message["content"]).startswith(MEMORY_PREFIX)
            for message in system_messages
        ):
            self.last_chat_projection_fallback_reason = "session_memory_or_system_context"
            return None
        records = self.evidence_store.recent_records(1 if self._should_compact_final_from_tool_window() else 2)
        if not records:
            self.last_chat_projection_fallback_reason = "no_recent_evidence"
            return None
        for record in records:
            if record.evidence_id not in self.completed_evidence_ids:
                self.last_chat_projection_fallback_reason = "evidence_completion_unproven"
                return None
            if not _evidence_has_visible_final(self.messages, record.evidence_id):
                self.last_chat_projection_fallback_reason = "evidence_final_association_inconsistent"
                return None
        visible: list[Message] = []
        for message in self.messages:
            role = message.get("role")
            if role == "user":
                visible.append(dict(message))
                continue
            if role != "assistant" or message.get("tool_calls"):
                continue
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                visible.append({"role": "assistant", "content": content})
        if not visible:
            self.last_chat_projection_fallback_reason = "visible_history_empty"
            return None
        return visible

    def _reset_chat_projection_diagnostics(self) -> None:
        self.last_chat_projection_used = False
        self.last_chat_projection_fallback_reason = None
        self.last_chat_projection_omitted_evidence_count = 0
        self.last_chat_projection_estimated_tokens_saved = 0

    def _with_chat_final_retry_evidence_context(self, messages: list[Message], *, consumer_phase: str) -> list[Message]:
        context, context_kind, limit = self._chat_final_retry_evidence_context()
        self._emit_evidence_lineage_context(context_kind=context_kind, consumer_phase=consumer_phase, limit=limit)
        if not context:
            return messages
        return [*messages, {"role": "system", "content": context}]

    def _chat_final_retry_evidence_context(self) -> tuple[str | None, str, int]:
        if self._should_compact_final_from_tool_window():
            context = build_compact_final_evidence_context(self.evidence_store)
            return context, "compact_final", 1
        else:
            context = build_final_evidence_context(self.evidence_store)
            return context, "final", 2

    def _emit_evidence_lineage_context(self, *, context_kind: str, consumer_phase: str, limit: int) -> None:
        if self.evidence_store is None:
            return
        records = self.evidence_store.recent_records(limit)
        for index, record in enumerate(records, start=1):
            emit_evidence_lineage(
                {
                    "context_kind": context_kind,
                    "phase": consumer_phase,
                    "card_index": index,
                    "evidence_id": record.evidence_id,
                    "evidence_sequence": record.evidence_sequence,
                    "tool_call_id": record.tool_call_id,
                    "user_turn_id": record.user_turn_id,
                    "producer_model_call_id": record.producer_model_call_id,
                    "produced_by_phase": record.produced_by_phase,
                    "kind": record.kind,
                    "status": record.status,
                }
            )

    def _chat_final_retry_messages(self) -> list[Message]:
        # Retry from committed conversation in its original order. Route output
        # and retry/guard instructions are call-local, not part of self.messages.
        # Keep the existing evidence-card view of tool activity: neither tool
        # result bodies nor assistant tool-call envelopes belong in this final.
        messages = [
            dict(message)
            for message in self.messages
            if message.get("role") != "tool"
            and not (message.get("role") == "assistant" and message.get("tool_calls"))
        ]
        return self._with_chat_final_retry_evidence_context(with_chat_system_prompt(messages), consumer_phase="chat_final_retry")

    def chat_final_completion_repair_messages(self, repair_instruction: str) -> list[Message] | None:
        if self.evidence_store is None or not self.evidence_store.recent_records(1):
            return None
        latest_user = _latest_user_message(self.messages)
        if latest_user is None:
            return None
        window: list[Message] = []
        assistant = _latest_assistant_excerpt_message(self.messages)
        # User before assistant: see _chat_final_retry_messages.
        window.append(latest_user)
        if assistant is not None:
            window.append(assistant)
        messages = with_chat_system_prompt(window)
        context = build_compact_final_evidence_context(self.evidence_store)
        if context:
            messages.append({"role": "system", "content": context})
        messages.append({"role": "user", "content": repair_instruction})
        return messages

    def _chat_final_retry_max_tokens(self, max_tokens: int, *, previous_finish_reason: str | None = None) -> int:
        if self.evidence_store is not None and self.evidence_store.recent_records(1):
            return resolve_max_tokens(
                "chat_final_retry",
                max_tokens,
                previous_finish_reason=previous_finish_reason,
            )
        return max_tokens

    def _prepare_model_context(
        self,
        messages: list[Message],
        max_tokens: int,
        tools: list[dict[str, object]] | None,
        thinking: bool,
        artifact_content: bool,
    ) -> list[Message]:
        if current_phase() in {"full_document", "explicit_memory_compact", "explicit_tool_compact"} or self.context_tokens is None:
            return messages
        exact_admission = getattr(self.backend, "supports_exact_context_admission", None)
        if callable(exact_admission):
            exact_admission_status = exact_admission()
            if exact_admission_status is False:
                return messages
            if exact_admission_status is not True:
                raise ContextAdmissionError("context admission failed: exact-token-capability-unavailable")
        candidate, rehydrated_ids = self._with_explicit_evidence_rehydration(messages)
        available, covered = self._context_evidence_sets(messages)
        next_action_reserve = DEFAULT_NEXT_ACTION_RESERVE if _phase_may_require_next_action(current_phase()) else 0
        artifact_counter = getattr(self.backend, "count_artifact_content_tokens", None) if artifact_content else None
        if artifact_content and not callable(artifact_counter):
            raise ContextAdmissionError("context admission failed: exact-artifact-token-count-unavailable")
        plan = plan_exact_context(
            candidate,
            backend=self.backend,
            output_reserve=max_tokens,
            next_action_reserve=next_action_reserve,
            configured_context_tokens=self.context_tokens,
            tools=tools,
            thinking=thinking,
            available_evidence_ids=available,
            covered_evidence_ids=covered,
            count_chat_override=artifact_counter,
        )
        self.last_context_plan = plan
        self.last_context_rehydrated_ids = rehydrated_ids
        if not plan.admitted:
            raise ContextAdmissionError(f"context admission failed: {plan.reason or 'required-context-does-not-fit'}")
        if plan.status == "compacted":
            self.context_compactions += 1
            if plan.tokens_before is not None and plan.tokens_after is not None:
                self.context_tokens_saved += max(0, plan.tokens_before - plan.tokens_after)
        return [dict(message) for message in plan.messages]

    def _context_evidence_sets(self, messages: list[Message]) -> tuple[set[str], set[str]]:
        if self.evidence_store is None:
            return set(), set()
        available: set[str] = set()
        covered: set[str] = set()
        for message in messages:
            if message.get("role") != "tool":
                continue
            evidence_id = message.get("evidence_id")
            reference = message.get("content")
            if not isinstance(evidence_id, str) or not isinstance(reference, str):
                continue
            record = self.evidence_store.records.get(evidence_id)
            if record is None:
                continue
            if (
                record.tool_call_id != message.get("tool_call_id")
                or record.tool_name != message.get("name")
                or record.user_turn_id != message.get("user_turn_id")
            ):
                continue
            if self.evidence_store.reattest_exact(evidence_id, expected_reference=reference) is None:
                continue
            available.add(evidence_id)
            if evidence_id in self.completed_evidence_ids and _evidence_has_visible_final(messages, evidence_id):
                covered.add(evidence_id)
        return available, covered

    def _with_explicit_evidence_rehydration(
        self,
        messages: list[Message],
    ) -> tuple[list[Message], tuple[str, ...]]:
        if self.evidence_store is None:
            return messages, ()
        latest_user = _latest_user_message(messages)
        content = latest_user.get("content") if latest_user is not None else None
        if not isinstance(content, str):
            return messages, ()
        evidence_ids = requested_evidence_ids(content)
        if not evidence_ids:
            return messages, ()
        try:
            block = rehydrated_evidence_block(
                self.evidence_store, evidence_ids, unsafe=_unsafe_rehydrated_evidence
            )
        except EvidenceRehydrationError as exc:
            raise ContextAdmissionError(
                f"context admission failed: evidence-rehydration-unavailable:{exc.args[0]}"
            ) from exc
        return [*messages, {"role": "system", "content": block}], tuple(evidence_ids)

class _ThoughtOnlyDeltaFilter:
    _THOUGHT_START = "<|channel>thought\n"
    _THOUGHT_END = "<channel|>"

    def __init__(self, emit: Callable[[str], None]) -> None:
        self._emit = emit
        self._buffer = ""
        self._in_thought = False

    def write(self, text: str) -> None:
        if not text:
            return
        self._buffer += text
        self._drain(final=False)

    def finish(self) -> None:
        self._drain(final=True)

    def _drain(self, *, final: bool) -> None:
        while self._buffer:
            if self._in_thought:
                end = self._buffer.find(self._THOUGHT_END)
                if end < 0:
                    if final:
                        visible = self._buffer
                        self._buffer = ""
                        if visible:
                            self._emit(visible)
                    break
                visible = self._buffer[:end]
                if visible:
                    self._emit(visible)
                self._buffer = self._buffer[end + len(self._THOUGHT_END) :]
                self._in_thought = False
                continue
            start = self._buffer.find(self._THOUGHT_START)
            if start < 0:
                if final:
                    self._buffer = ""
                break
            self._buffer = self._buffer[start + len(self._THOUGHT_START) :]
            self._in_thought = True


class _RouteNotCommandAbort(StreamConsumerAbort):
    def __init__(self, content: str, *, chunks: int) -> None:
        super().__init__("route stream produced non-command prose")
        self.content = content
        self.chunks = chunks


class _RouteDecisionStreamAbort:
    """Buffer bounded route output; abort only empty/control-channel streams.

    A non-JSON prefix can still become a complete direct answer, which the
    non-streaming route path already accepts. Keep it private until the backend
    returns its terminal result. Its existing generation/context budget still
    bounds the call; an early prefix is never a completed CHAT decision.
    """

    _MAX_PENDING_WHITESPACE_CHUNKS = 8

    def __init__(self) -> None:
        self._buffer = ""
        self._chunks = 0

    def write(self, text: str) -> None:
        if not text:
            return
        self._chunks += 1
        self._buffer += text
        if not self._buffer.strip() and self._chunks >= self._MAX_PENDING_WHITESPACE_CHUNKS:
            raise _RouteNotCommandAbort(self._buffer, chunks=self._chunks)
        if (command_stream_state(self._buffer) == "not_command"
                and contains_control_channel_markup(self._buffer)):
            raise _RouteNotCommandAbort(self._buffer, chunks=self._chunks)


class _BufferedDeltaSink:
    def __init__(self) -> None:
        self.chunks: list[str] = []

    def write(self, text: str) -> None:
        if text:
            self.chunks.append(text)


def _tool_call_command(tool_call: dict[str, object] | None) -> str | None:
    if not isinstance(tool_call, dict):
        return None
    function = tool_call.get("function")
    if not isinstance(function, dict):
        return None
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return None
    if not isinstance(arguments, dict):
        return None
    command = arguments.get("command")
    return command if isinstance(command, str) else None


def _should_retry_route_as_tool_call(prompt: str, allowed_tool_names: tuple[str, ...] | None) -> bool:
    if "exec_shell_full_command" not in set(allowed_tool_names or ()):
        return False
    return bool(_ROUTE_TOOL_RETRY_PROMPT_RE.search(prompt))


def _requires_explicit_web_search_tool(prompt: str, allowed_tool_names: tuple[str, ...] | None) -> bool:
    if "exec_shell_full_command" not in set(allowed_tool_names or ()):
        return False
    return bool(_EXPLICIT_WEB_SEARCH_RE.search(prompt))


def _should_force_tool_route_retry(prompt: str, allowed_tool_names: tuple[str, ...] | None, finish_reason: str | None) -> bool:
    if _requires_explicit_web_search_tool(prompt, allowed_tool_names):
        return True
    if _requires_file_content_evidence_retry(prompt, allowed_tool_names, finish_reason):
        return True
    return finish_reason == "length" and _should_retry_route_as_tool_call(prompt, allowed_tool_names)


def _should_attempt_route_repair(result: ChatResult) -> bool:
    if result.tool_calls:
        return True
    text = result.content.strip()
    if not text:
        return False
    if command_stream_state(text) == "pending":
        return True
    if text.startswith("<|tool_call>"):
        return True
    if text.startswith("{") and any(key in text for key in ('"command"', '"url"', '"path"', '"route"', '"include_')):
        return True
    return False


def _should_skip_route_repair(result: ChatResult) -> bool:
    if result.finish_reason != "length" or _should_attempt_route_repair(result):
        return False
    text = result.content.strip()
    if not text:
        return True
    if result.completion_tokens is not None:
        return result.completion_tokens <= 2 and len(text) <= 16
    return len(text) <= 16


def _requires_file_content_evidence_retry(prompt: str, allowed_tool_names: tuple[str, ...] | None, finish_reason: str | None) -> bool:
    if finish_reason != "stop":
        return False
    if "exec_shell_full_command" not in set(allowed_tool_names or ()):
        return False
    return bool(_FILE_CONTENT_ACTION_RE.search(prompt) and _FILE_LIKE_REFERENCE_RE.search(prompt))


def _route_parsed_outcome(decision: RouteDecision) -> str:
    if decision.route == ToolRoute.CHAT:
        return "route_parsed_chat"
    return "route_parsed_tool"


def _emit_route_outcome_for_result(
    result: ChatResult,
    *,
    decision: RouteDecision | None,
    outcome: str,
    retry_reason: str | None = None,
) -> None:
    decision_type = decision.route.value if decision is not None else None
    parser_source = None
    if decision is not None:
        parser_source = "tool_calls" if parse_command_decision_from_tool_calls(result.tool_calls) is not None else "content"
    diagnostic = classify_route_output(
        result.content,
        parsed_decision=decision,
        parser_source=parser_source,
        direct_prose=outcome == "route_direct_final_stop",
        finish_reason=result.finish_reason,
        output_tokens=result.completion_tokens,
    )
    emit_route_outcome(
        outcome=outcome,
        finish_reason=result.finish_reason,
        decision_type=decision_type,
        output_chars=len(result.content),
        output_tokens=result.completion_tokens,
        retry_reason=retry_reason,
        route_output_class=diagnostic.classification.value,
        route_output_reason=diagnostic.reason,
        route_output_canonical=diagnostic.canonical,
        route_parser_accepted=diagnostic.parser_accepted,
    )


def _route_retry_messages(
    messages: list[Message],
    *,
    explicit_web_search: bool,
    file_content_evidence: bool = False,
) -> list[Message]:
    if explicit_web_search:
        reminder = (
            "The user explicitly asked for an online/web search. "
            "Do not answer from memory. "
            "Use the latest user request only, and ignore older tool results or file/page content unless that latest request refers to them. "
            "Return exactly one shell tool call now that performs the search. Output no prose."
        )
    elif file_content_evidence:
        reminder = (
            "The latest user request asks for a specific file's contents. "
            "Do not answer from directory listings, older tool results, or assumptions. "
            'Return a compact JSON command decision such as {"command":"cat requested-file"} that reads the requested file content. '
            "Output no prose."
        )
    else:
        reminder = (
            "The previous routing pass did not return a valid decision. "
            "Return exactly one shell tool call now if shell/web/file access is needed. Output no prose."
        )
    retry_messages = with_command_system_prompt(messages) if file_content_evidence else with_tool_call_system_prompt(messages)
    return [
        *retry_messages,
        {"role": "user", "content": reminder},
    ]


def _latest_user_message(messages: list[Message]) -> Message | None:
    for message in reversed(messages):
        if message.get("role") == "user":
            return dict(message)
    return None


def _latest_short_assistant_message(messages: list[Message], *, max_chars: int = 600) -> Message | None:
    for message in reversed(messages):
        if message.get("role") != "assistant":
            continue
        content = message.get("content")
        if isinstance(content, str) and content.strip() and len(content) <= max_chars:
            return {"role": "assistant", "content": content}
    return None


def _latest_operational_assistant_message(messages: list[Message], *, max_chars: int = 160) -> Message | None:
    return _latest_assistant_excerpt_message(messages, max_chars=max_chars)


def _evidence_has_visible_final(messages: list[Message], evidence_id: str) -> bool:
    tool_index = next(
        (
            index
            for index, message in enumerate(messages)
            if message.get("role") == "tool" and message.get("evidence_id") == evidence_id
        ),
        None,
    )
    if tool_index is None:
        return False
    if not _tool_has_associated_user(messages[:tool_index]):
        return False
    for message in messages[tool_index + 1 :]:
        role = message.get("role")
        if role == "user":
            return False
        if role != "assistant" or message.get("tool_calls"):
            continue
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return True
    return False


def _phase_may_require_next_action(phase: str | None) -> bool:
    return phase in {
        "route",
        "route_retry",
        "native_auto",
        "native_auto_after_tool",
        "tool_plan",
        "tool_call",
        "tool_call_json_retry",
        "tool_call_retry",
        "chat_thinking",
        "document_search_plan",
        "artifact_content",
    }


def _unsafe_rehydrated_evidence(content: str) -> bool:
    lowered = content.lower()
    return any(
        marker in lowered
        for marker in (
            "<bos>",
            "<eos>",
            "<start_of_turn>",
            "<end_of_turn>",
            "<|start_header_id|>",
            "<|end_header_id|>",
            "<|eot_id|>",
            "<|im_start|>",
            "<|im_end|>",
            "</s>",
            "<|endoftext|>",
            "<|fim_pad|>",
            "<|repo_name|>",
            "<|file_sep|>",
            "<|fim_prefix|>",
            "<|fim_middle|>",
            "<|fim_suffix|>",
            "<|turn>",
            "<turn|>",
            "<|channel>",
            "<channel|>",
            "<|tool_call>",
            "<tool_call|>",
            "<tool_call>",
            "</tool_call>",
            "<|tool_response>",
            "<tool_response|>",
            "<tool_response>",
            "</tool_response>",
            "<|think|>",
            "<think>",
            "</think>",
        )
    )


def _tool_has_associated_user(messages: list[Message]) -> bool:
    for message in reversed(messages):
        role = message.get("role")
        if role == "user":
            return True
        if role != "assistant" or message.get("tool_calls"):
            continue
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return False
    return False


def _latest_assistant_excerpt_message(messages: list[Message], *, max_chars: int = 140) -> Message | None:
    for message in reversed(messages):
        if message.get("role") != "assistant":
            continue
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            text = content.strip()
            if len(text) > max_chars:
                text = text[:max_chars].rstrip() + "..."
            return {"role": "assistant", "content": text}
    return None


def _latest_tool_message_has_legacy_direct_content(messages: list[Message]) -> bool:
    for message in reversed(messages):
        if message.get("role") != "tool":
            continue
        content = str(message.get("content", ""))
        return any(
            marker in content
            for marker in (
                "shell-full output",
                "large_file_excerpt: true",
                "pdf_text_result: true",
                "fetch_url_result: true",
            )
        )
    return False


def _tool_loop_result_value(result):
    return result.result if hasattr(result, "result") else result


def _merge_chat_results(first: ChatResult, second: ChatResult) -> ChatResult:
    def add_int(a: int | None, b: int | None) -> int | None:
        if a is None and b is None:
            return None
        return (a or 0) + (b or 0)

    return ChatResult(
        content=f"{first.content}{second.content}",
        model=second.model or first.model,
        finish_reason=second.finish_reason or first.finish_reason,
        tool_calls=second.tool_calls or first.tool_calls,
        prompt_tokens=add_int(first.prompt_tokens, second.prompt_tokens),
        completion_tokens=add_int(first.completion_tokens, second.completion_tokens),
        cached_tokens=add_int(first.cached_tokens, second.cached_tokens),
        prompt_tokens_per_second=second.prompt_tokens_per_second or first.prompt_tokens_per_second,
        generation_tokens_per_second=second.generation_tokens_per_second or first.generation_tokens_per_second,
    )


def _is_empty_final_response(result: ChatResult) -> bool:
    return not result.tool_calls and result.finish_reason == "stop" and not result.content.strip()


def _unsupported_tool_mode_result(result: ChatResult) -> ChatResult:
    return ChatResult(
        content="error: no suitable tool is available for this request",
        model=result.model,
        finish_reason="unsupported_command",
        tool_calls=[],
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        cached_tokens=result.cached_tokens,
        prompt_tokens_per_second=result.prompt_tokens_per_second,
        generation_tokens_per_second=result.generation_tokens_per_second,
    )


def _is_tool_argument_json_error(exc: RuntimeError) -> bool:
    text = str(exc)
    return "Failed to parse tool call arguments as JSON" in text


def _needs_final_completion_repair(content: str) -> bool:
    if "<channel|>" in content:
        tail = content.split("<channel|>", 1)[1].strip()
        if tail:
            return False
    lowered = content.strip().lower()
    if "final answer:" in lowered or "**final answer:**" in lowered:
        return False
    stripped = content.rstrip()
    if re.search(r"(?:^|\n)\s*#{1,6}\s*$", stripped):
        return True
    if re.search(r"(?:^|\n)\s*(?:[-*]|\d+\.)\s+\*\*[^*\n]+:\*\*\s*$", stripped):
        return True
    if re.search(r":\s*(?:\n\s*)?(?:#{1,6}|\*|-)?\s*$", stripped):
        return True
    if looks_like_incomplete_final(content):
        return True
    return content.count("`") % 2 == 1


_FILE_MISSING_RE = re.compile(
    r"(?:"
    r"file\b.*(?:not\s+found|missing|inaccessible)"
    r"|could\s+not\s+be\s+found"
    r"|cannot\s+confirm.*file"
    r"|non\s+[\w'\s]*trovat\w*"
    r"|potrebbe\s+non\s+essere\s+stato\s+trovat\w*"
    r"|impossibile.*trovare"
    r")",
    re.IGNORECASE,
)


def _contradicts_successful_pdf_extraction(messages: list[Message], content: str) -> bool:
    if not content.strip():
        return False
    has_pdf_success = any(
        message.get("role") == "tool"
        and isinstance(message.get("content"), str)
        and "shell_output_pdf_text: true" in str(message.get("content"))
        for message in messages
    )
    return has_pdf_success and _FILE_MISSING_RE.search(content) is not None


def _pdf_extraction_repair_prompt(messages: list[Message]) -> str:
    path = None
    for message in reversed(messages):
        if message.get("role") != "tool":
            continue
        content = message.get("content")
        if not isinstance(content, str) or "shell_output_pdf_text: true" not in content:
            continue
        for line in content.splitlines():
            if line.startswith("path: "):
                path = line.removeprefix("path: ").strip()
                break
        break
    path_text = f' for "{path}"' if path else ""
    return (
        "A successful PDF text extraction already exists"
        f"{path_text}. "
        "The previous answer incorrectly claimed the file was missing or inaccessible. "
        "Restate the answer using only the extracted PDF text already available. "
        "Do not say the file is missing. Do not call tools."
    )
