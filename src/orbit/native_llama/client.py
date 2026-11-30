from __future__ import annotations

import codecs
import copy
import ctypes
import hashlib
import json
from ctypes import POINTER, byref, c_char, c_float, cast, c_ubyte, create_string_buffer, c_void_p, sizeof
from dataclasses import dataclass, field, replace
import os
from pathlib import Path
import threading
import time

from orbit.final_prefix_config import FINAL_PREFIX_TOKEN_COUNT
from orbit.runtime.history_serialization import serialize_profile_messages

from .bindings import (
    ChatBridgeLibrary,
    GgmlAbortCallback,
    GgmlLogCallback,
    LlamaLibrary,
    LlamaChatMessage,
    LlamaProgressCallback,
    MtmdLibrary,
    llama_token,
    llama_pos,
    LLAMA_LAZY_MODE_OFF,
    LLAMA_LAZY_MODE_ON,
    LLAMA_LOAD_MODE_MMAP,
)
from .chat_bridge import chat_bridge_filename, validate_chat_bridge_artifact
from .directional_steering import (
    COMPONENTS as DIRECTIONAL_COMPONENTS,
    MODEL_ID as DIRECTIONAL_MODEL_ID,
    NativeDirectionalSteering,
    SteeringDirection,
    checked_scale,
    verify_model as verify_directional_model,
)
from .lab_activations import SAMPLE_INTERVAL, sampling_enabled
from .finish_parameter_order import reorder_finish_parameters, exact_finish_arguments
from .committed_identity import CommittedIdentity, AttributeBackedIdentity
from .mtp_session_lifecycle import MtpSessionLifecycle
from .final_prefix_store import FinalPrefixExperimentStatus, FinalPrefixStore
from .rolling_anchor_store import RollingAnchorStore
from .chat_template import NativeMessage, RoutePromptSegments, render_gemma4_chat, render_gemma4_route_prompt_segments
from .events import NativeCompletion, NativePhase, NativeProgress, NativeTimings
from .expert_usage import summarize_expert_usage
from . import client_status
from .kv_diag import build_prompt_component_tokens, emit_decode_kv_state, emit_prompt_cache_event, emit_route_prefix_anchor_event, emit_route_shadow_event, emit_strict_append_miss, enabled as kv_diag_enabled
from .multimodal import flatten_message_content, prepare_multimodal_messages
from .artifact_capabilities import verified_artifact_supports
from .rendered_prompt import RenderedChatPrompt, prompt_from_render
from .model_profiles import (
    INKLING2_IQ1S_PROFILE_ID,
    INKLING2_PROFILE_IDS,
    ORNITH15_PROFILE_ID,
    PROFILE_METADATA_KEYS,
    QWEN36_PROFILE_ID,
    QWEN38_FLASH_NEXT_PROFILE_ID,
    QWEN3_CODER_PROFILE_ID,
    SELF_MTP_CAPABILITY,
    NativeModelProfile,
    detect_native_model_profile,
    supports_low_memory_mode,
    verified_native_model_identity,
)
from .gguf_split import split_sibling_names
from .model_discovery import inspect_native_model_profile
from .research_admission import ResearchAdmission
from orbit.reasoning import current_reasoning_effort, REASONING_EFFORT_LEVELS, parse_reasoning_effort
from .aligned_prefix_cache import (
    AlignedPrefixCache, INKLING_AUTO_CHECKPOINT_BYTES, INKLING_AUTO_PREFIX_TOKENS,
    INKLING_AUTO_RECENT_MAX_TOKENS, enabled as aligned_prefix_enabled,
    qualified_config as aligned_prefix_config,
)
from .cache_profile_policy import (
    ROLLING_ROUTE_PROFILE_IDS, POST_FINAL_ROUTE_SHADOW_PROFILE_IDS,
    cache_policy_for_profile,
)
from .mtp_completion import MtpCompletionResult
from .mtp_decode_probe import MtpDecodeProbeResult, run_mtp_decode_probe
from .mtp_accept_probe import MtpAcceptProbeResult, run_mtp_accept_probe
from .mtp_dry_run import MtpDryRunResult, run_mtp_dry_run
from .mtp_probe import MtpProbeResult, run_mtp_probe
from .native_names import mtmd_bridge_filename, runtime_library_filename
from .paths import NativeLlamaPaths
from .rolling_route_anchor import (
    ROLLING_ANALYSIS_STRATEGY_ID,
    ROLLING_CONTROL_HISTORY_STRATEGY_ID,
    ROLLING_ROUTE_SHADOW_STRATEGY_ID,
    ROLLING_ROUTE_STRATEGY_ID,
    ROLLING_STEP_STRATEGY_ID,
    RollingRouteAnchorState,
    RollingRouteIdentity,
    capture_rolling_route_anchor,
    rolling_capture_boundary,
    rolling_step_boundary,
    invalidate_rolling_route_anchor,
    restore_rolling_route_anchor,
    rolling_route_reuse_start,
    rolling_route_should_replace,
    rolling_shadow_head,
)
from .prefix_anchor import (
    PrefixAnchorState,
    capture_prefix_anchor,
    compute_prefix_anchor_key,
    prefix_anchor_enabled,
    restore_prefix_anchor,
)
from .qwen_route_prefix import (
    QWEN_ROUTE_PREFIX_FORMAT_VERSION,
    QWEN38_ROUTE_PREFIX_FORMAT_VERSION,
    QWEN_ROUTE_PREFIX_TOKEN_COUNT,
    QWEN_ROUTE_TOKENIZER_IDENTITY,
    QwenRoutePrefixSpec,
    QwenRoutePrefixStatus,
    derive_qwen_route_prefix_spec,
    hash_text,
)
from .qwen36_shell_tool_prefix import (
    QWEN36_SHELL_TOOL_PREFIX_FORMAT_VERSION,
    QWEN36_SHELL_TOOL_PREFIX_TOKEN_COUNT,
    QWEN36_SHELL_TOOL_TOKENIZER_IDENTITY,
    Qwen36ShellToolPrefixSpec,
    derive_qwen36_shell_tool_prefix_spec,
    exact_qwen36_shell_tool_schema,
)
from .qwen3_coder import (
    QWEN3_CODER_ARTIFACT_GRAMMAR,
    QWEN3_CODER_ARTIFACT_PROTOCOL_ID,
    parse_qwen3_coder_artifact_content,
    qwen3_coder_artifact_messages,
    qwen3_coder_artifact_prompt,
)
from .ornith_analysis_prefix import (
    ORNITH_ANALYSIS_LINEAGE_ID,
    ORNITH_ANALYSIS_PREFIX_FORMAT_VERSION,
    ORNITH_ANALYSIS_PREFIX_TOKEN_COUNT,
    ORNITH_ANALYSIS_TOKENIZER_IDENTITY,
    derive_ornith_analysis_prefix_spec,
)
from .ornith_route_prefix import (
    ORNITH_ROUTE_PREFIX_FORMAT_VERSION,
    ORNITH_ROUTE_PREFIX_TOKEN_COUNT,
    ORNITH_ROUTE_TOKENIZER_IDENTITY,
    derive_ornith_route_prefix_spec,
)
from .qwen3_coder_route_prefix import (
    QWEN3_CODER_ROUTE_PREFIX_FORMAT_VERSION,
    QWEN3_CODER_ROUTE_PREFIX_TOKEN_COUNT,
    QWEN3_CODER_ROUTE_TOKENIZER_IDENTITY,
    derive_qwen3_coder_route_prefix_spec,
)
from .persistent_mtp import (
    PersistentMtpSessionRuntime,
    create_persistent_mtp_session,
    create_self_mtp_session,
    free_persistent_mtp_session,
    reset_persistent_mtp_session,
    run_persistent_mtp_completion,
)
from .session_state import DEFAULT_NATIVE_SESSION_ID, NativeSessionSnapshot, NativeSessionState

DEFAULT_MEDIA_MARKER = "<__media__>"


@dataclass(frozen=True)
class _ProfileParsedOutput:
    content: str
    reasoning_content: str
    tool_calls: tuple[dict[str, object], ...]


@dataclass
class _RequestTiming:
    started_ns: int
    first_generated_ns: int | None = None

    @classmethod
    def start(cls) -> _RequestTiming:
        return cls(started_ns=time.monotonic_ns())

    def mark_first_generated(self) -> None:
        if self.first_generated_ns is None:
            self.first_generated_ns = time.monotonic_ns()

    def backend_ttft_ms(self) -> float | None:
        if self.first_generated_ns is None:
            return None
        return max(0.0, (self.first_generated_ns - self.started_ns) / 1_000_000.0)


@dataclass(frozen=True)
class NativeClientConfig:
    context_tokens: int = 8192
    threads: int = 6
    threads_batch: int = 6
    batch_size: int = 256
    ubatch_size: int = 128
    progress_step: int = 64
    gpu_layers: int = 0
    thinking: bool = False
    mtp_probe_enabled: bool = False
    mtp_dry_run_enabled: bool = False
    mtp_accept_probe_enabled: bool = False
    mtp_decode_probe_enabled: bool = False
    use_mtp_experimental: bool = False
    final_prefix_experiment_enabled: bool = False
    final_prefix_reuse_source: str = "default"
    final_prefix_reuse_config_error: str | None = None
    final_prefix_reuse_legacy_detected: bool = False
    qwen_route_prefix_reuse_enabled: bool = False
    qwen_route_prefix_reuse_source: str = "default"
    qwen_route_prefix_reuse_config_error: str | None = None
    qwen36_shell_tool_prefix_reuse_enabled: bool = False
    qwen36_shell_tool_prefix_reuse_source: str = "default"
    qwen36_shell_tool_prefix_reuse_config_error: str | None = None
    qwen3_coder_route_prefix_reuse_enabled: bool = False
    qwen3_coder_route_prefix_reuse_source: str = "default"
    qwen3_coder_route_prefix_reuse_config_error: str | None = None
    ornith_route_prefix_reuse_enabled: bool = False
    ornith_route_prefix_reuse_source: str = "default"
    ornith_route_prefix_reuse_config_error: str | None = None
    ornith_analysis_prefix_reuse_enabled: bool = False
    ornith_analysis_prefix_reuse_source: str = "default"
    ornith_analysis_prefix_reuse_config_error: str | None = None
    moe_expert_usage_enabled: bool = False
    low_memory: bool = False
    # Tri-state CPU weight-repack control (llama.cpp `use_extra_bufts`). None
    # leaves the backend default (repack on); True/False force it. Resolved
    # upstream by the backend-invocation layer (see server_profile.resolve_cpu_repack)
    # so this object only carries the decided value. `low_memory` still forces
    # repack off independently, so this field only acts outside low-memory mode.
    use_extra_bufts: bool | None = None
    # Backend loading semantics (llama_model_params.load_mode / lazy_mode /
    # load_mtp). None keeps the qualified legacy-model pins from the 41abbfd
    # upgrade (mmap, no lazy tensor reads, NextN tensors loaded); a qualified
    # startup profile supplies the exact values its research qualification
    # ran with (see server_profile.QualifiedStartupProfile).
    load_mode: int | None = None
    lazy_mode: int | None = None
    load_mtp: bool | None = None
    directional_steering: SteeringDirection | None = field(default=None, repr=False)
    directional_steering_scale: float = field(default=0.0, repr=False)
    directional_steering_capture: str | None = field(default=None, repr=False)


@dataclass(frozen=True)
class _RouteAnchorRuntimePlan:
    segments: RoutePromptSegments
    prefix_tokens: list[int]
    prefix_hash: str
    metadata: dict[str, object]


@dataclass(frozen=True)
class _QwenRouteAnchorRuntimePlan:
    prefix_tokens: list[int]
    prefix_hash: str
    state_kwargs: dict[str, str | None]
    spec: QwenRoutePrefixSpec
    metadata: dict[str, object]
    profile_id: str = QWEN36_PROFILE_ID


@dataclass(frozen=True)
class _Qwen36ShellToolAnchorRuntimePlan:
    prefix_tokens: list[int]
    prefix_hash: str
    state_kwargs: dict[str, str | None]
    spec: Qwen36ShellToolPrefixSpec


@dataclass(frozen=True)
class NativeRoutePrefixPrefillResult:
    attempted: bool
    succeeded: bool
    skipped: bool
    skip_reason: str | None = None
    failed_reason: str | None = None
    prefix_hash: str | None = None
    prefix_token_count: int | None = None
    checkpoint_size_bytes: int | None = None
    prefill_ms: float | None = None
    decode_calls: int | None = None
    sampled_tokens: int = 0
    generated_tokens: int = 0
    sampler_touched: bool = False
    session_history_touched: bool = False
    restore_ready: bool = False

    def to_metadata(self) -> dict[str, object]:
        return {
            "attempted": self.attempted,
            "succeeded": self.succeeded,
            "skipped": self.skipped,
            "skip_reason": self.skip_reason,
            "failed_reason": self.failed_reason,
            "prefix_hash": self.prefix_hash,
            "prefix_token_count": self.prefix_token_count,
            "checkpoint_size_bytes": self.checkpoint_size_bytes,
            "prefill_ms": self.prefill_ms,
            "decode_calls": self.decode_calls,
            "sampled_tokens": self.sampled_tokens,
            "generated_tokens": self.generated_tokens,
            "sampler_touched": self.sampler_touched,
            "session_history_touched": self.session_history_touched,
            "restore_ready": self.restore_ready,
        }


def _measured_progress(
    phase: NativePhase,
    current: int,
    total: int,
    *,
    elapsed_us: int,
    evaluated_current: int | None = None,
    evaluated_total: int | None = None,
    cached_tokens: int | None = None,
) -> NativeProgress:
    elapsed_seconds = max(0.0, elapsed_us / 1_000_000.0)
    rate_tokens = evaluated_current if evaluated_current is not None else current
    rate = rate_tokens / elapsed_seconds if rate_tokens > 0 and elapsed_seconds > 0 else None
    return NativeProgress(
        phase=phase,
        current=current,
        total=total,
        evaluated_current=evaluated_current,
        evaluated_total=evaluated_total,
        cached_tokens=cached_tokens,
        elapsed_seconds=elapsed_seconds,
        tokens_per_second=rate,
    )


def _resolve_mtmd_bridge_path(paths: NativeLlamaPaths) -> Path | None:
    bridge = paths.build_bin / mtmd_bridge_filename()
    return bridge if bridge.exists() else None


def _resolve_chat_bridge_path(paths: NativeLlamaPaths) -> Path | None:
    bridge = paths.build_bin / chat_bridge_filename()
    return bridge if bridge.exists() else None


class NativeLlamaClient:
    def __init__(self, paths: NativeLlamaPaths, config: NativeClientConfig | None = None,
                 *, research_admission: ResearchAdmission | None = None) -> None:
        self.paths = paths
        self.config = config or NativeClientConfig()
        self._directional_steering: NativeDirectionalSteering | None = None
        self._steering_scale = checked_scale(self.config.directional_steering_scale)
        capture = self.config.directional_steering_capture
        direction = self.config.directional_steering
        if (self._steering_scale and direction is None
                or capture is not None and (capture not in DIRECTIONAL_COMPONENTS or direction is not None)):
            raise ValueError("invalid directional steering configuration")
        if (direction is not None or capture is not None) and (
            paths.model_id != DIRECTIONAL_MODEL_ID or paths.accelerator != "cpu"
            or paths.abi_profile != "mainline-b12611" or self.config.gpu_layers
            or research_admission is not None
        ):
            raise ValueError("directional steering requires the registered CPU Inkling 2 Mini UD-IQ1_S model")
        self._research_admission = research_admission
        self._research_attestation = None
        if research_admission is not None and (
            self.config.gpu_layers or self.config.low_memory or self.config.use_mtp_experimental
            or self.config.mtp_probe_enabled or self.config.mtp_dry_run_enabled
            or self.config.mtp_accept_probe_enabled or self.config.mtp_decode_probe_enabled
        ):
            raise ValueError("research admission supports CPU-only, MTP-off qualification")
        if getattr(paths, "accelerator", "cpu") not in ("cpu", "intel-gpu"):
            raise ValueError("unknown acceleration selection")
        gpu_requested = getattr(paths, "accelerator", "cpu") == "intel-gpu"
        self._gpu_prefix_backend_identity = None
        if gpu_requested and self.config.gpu_layers != -1:
            raise ValueError("Intel GPU requires full GPU layer offload")
        self._acceleration_status = {"requested": getattr(paths, "accelerator", "cpu"), "active": "cpu" if not self.config.gpu_layers else None, "device": "CPU" if not self.config.gpu_layers else None, "offloaded_layers": 0 if not self.config.gpu_layers else None}
        if getattr(paths, "abi_profile", "legacy") != "legacy":
            if ((self.config.gpu_layers and not gpu_requested) or self.config.low_memory or self.config.use_mtp_experimental
                    or self.config.mtp_probe_enabled or self.config.mtp_dry_run_enabled
                    or self.config.mtp_accept_probe_enabled or self.config.mtp_decode_probe_enabled
                    or paths.mmproj_model is not None or paths.draft_mtp_model is not None):
                raise ValueError("isolated mainline family supports CPU/text and MTP-off only")
            if _resolve_mtmd_bridge_path(paths) is None or _resolve_chat_bridge_path(paths) is None:
                raise RuntimeError("isolated mainline family requires both identity-verified native bridges")
            # Verify both compiled bridge identities before any model/context setup.
            bridge_identity = validate_chat_bridge_artifact(paths.build_bin, _resolve_chat_bridge_path(paths))
            if gpu_requested and "libggml-vulkan.so" not in bridge_identity.get("libraries", {}):
                raise RuntimeError("Intel GPU requires its identity-verified Vulkan library")
            if gpu_requested:
                self._gpu_prefix_backend_identity = bridge_identity["libraries"]["libggml-vulkan.so"]
        abi_options = ({"abi_profile": paths.abi_profile}
                       if getattr(paths, "abi_profile", "legacy") != "legacy" else {})
        self.lib = LlamaLibrary(paths.build_bin, **abi_options)
        mtmd_bridge = _resolve_mtmd_bridge_path(paths)
        self.mtmd = (
            MtmdLibrary(paths.build_bin, mtmd_bridge, **abi_options)
            if mtmd_bridge is not None
            else None
        )
        self.cancel_event = threading.Event()
        self._callbacks: list[object] = []
        self._model: c_void_p | None = None
        self._cpu_repack_enabled: bool | None = None
        self._vocab: c_void_p | None = None
        self.model_profile: NativeModelProfile | None = None
        self.chat_bridge: ChatBridgeLibrary | None = None
        self._chat_bridge_context: c_void_p | None = None
        self._active_profile_render: dict[str, object] | None = None
        self._profile_last_raw_output = ""
        self._profile_last_parsed_content = ""
        self._mtmd_ctx: c_void_p | None = None
        self._media_marker = (
            self.mtmd.lib.orbit_mtmd_default_marker().decode("utf-8", errors="replace")
            if self.mtmd is not None else DEFAULT_MEDIA_MARKER
        )
        self.supports_vision = False
        self.supports_audio = False
        self._session = NativeSessionState(session_id=DEFAULT_NATIVE_SESSION_ID)
        # Sole owner of committed-token identity. The session's
        # `committed_sequence_tokens` attribute is backed by this object rather
        # than holding a second copy, so there is one authoritative state and
        # nothing to keep in sync.
        self._committed_identity = CommittedIdentity(
            # Late-bound: `tokenize` depends on the vocab, which is loaded
            # after construction, so the owner must call through rather than
            # capture the bound method now.
            tokenize=lambda text: self.tokenize(text),
            coder_protocol=lambda: self._qwen3_coder_native_protocol(),
            session_id=lambda: getattr(self._session, "session_id", None),
            profile_id=lambda: getattr(
                getattr(self, "model_profile", None), "profile_id", None
            ),
        )
        self._session.bind_committed_identity(self._committed_identity)
        self.mtp_probe = MtpProbeResult(enabled=self.config.mtp_probe_enabled, initialized=False, error=None)
        self.mtp_dry_run = MtpDryRunResult(enabled=self.config.mtp_dry_run_enabled, success=False, error=None)
        self.mtp_accept_probe = MtpAcceptProbeResult(enabled=self.config.mtp_accept_probe_enabled, success=False, error=None)
        self.mtp_decode_probe = MtpDecodeProbeResult(enabled=self.config.mtp_decode_probe_enabled, success=False, error=None)
        self.last_mtp_completion = MtpCompletionResult(enabled=self.config.use_mtp_experimental, success=False, error=None)
        self.mtp_fallback_reason: str | None = None
        # Sole owner of the MTP runtime handle and the four session fields that
        # project it. Decision policy stays in the client; this records what
        # happened so the transitions cannot drift between call sites.
        self._mtp_lifecycle = MtpSessionLifecycle(
            lambda: self._session,
            free_runtime=lambda runtime: free_persistent_mtp_session(
                llama_root=self.paths.llama_root,
                paths=self.paths,
                runtime=runtime,
            ),
        )
        self._last_completion_used_mtp = False
        self._last_completion_generation_cap = 0
        self.last_target_only_token_hashes: list[int] = []
        self.last_committed_generated_tokens: list[int] = []
        self.last_target_only_first_sample_trace: dict[str, object] | None = None
        self._last_prompt_decode_batch_n_tokens = 0
        self._route_prefix_anchor_state = PrefixAnchorState()
        self._route_prefix_prefill_lock = threading.Lock()
        # Exactly one rolling route checkpoint per client, replaced in place.
        # Sole owner of the two rolling-anchor checkpoint slots. The fields
        # below are properties over it, so the existing readers keep working
        # with one authoritative copy and nothing to synchronise.
        self._rolling_anchors = RollingAnchorStore()
        self._rolling_route_identity_cache: RollingRouteIdentity | None = None
        # A second slot, not a second mechanism: same state type, same
        # primitives. Two slots exist because the route chain and an analysis
        # chain are different conversations that interleave, and one slot
        # would make each switch evict the other's still-valid checkpoint.

        self._reset_generation = 0
        self._qwen_route_prefix_anchor_state = PrefixAnchorState()
        self._qwen_route_prefix_spec: QwenRoutePrefixSpec | None = None
        self._qwen_route_prefix_status = QwenRoutePrefixStatus()
        self._qwen36_shell_tool_prefix_anchor_state = PrefixAnchorState()
        self._qwen36_shell_tool_prefix_spec: Qwen36ShellToolPrefixSpec | None = None
        self._qwen36_shell_tool_prefix_status = QwenRoutePrefixStatus()
        self._qwen36_shell_tool_prefix_lock = threading.RLock()
        self._qwen36_shell_tool_prefix_epoch = 0
        self._qwen3_coder_route_prefix_anchor_state = PrefixAnchorState()
        # Ornith renders through its own template, so its captured prefix is a
        # different token sequence and needs its own slot; it reuses the same
        # PrefixAnchorState type and the same restore path.
        self._ornith_route_prefix_anchor_state = PrefixAnchorState()
        # A separate lineage: the ANALYSIS opening is a different token
        # sequence from the route opening, so it gets its own slot rather
        # than competing for Ornith's route one.
        self._ornith_analysis_prefix_anchor_state = PrefixAnchorState()
        self._qwen3_coder_route_prefix_spec: QwenRoutePrefixSpec | None = None
        self._ornith_route_prefix_spec: QwenRoutePrefixSpec | None = None
        self._ornith_analysis_prefix_spec: QwenRoutePrefixSpec | None = None
        self._qwen3_coder_route_prefix_status = QwenRoutePrefixStatus()
        self._ornith_route_prefix_status = QwenRoutePrefixStatus()
        self._ornith_analysis_prefix_status = QwenRoutePrefixStatus()
        self._model_metadata_identity: dict[str, str] = {}
        self._qwen_native_build_identity: str | None = None
        # Sole owner of the final-prefix checkpoint and its status. The two
        # fields below are properties over it, so existing readers keep working
        # with one authoritative copy and nothing to synchronise.
        self._final_prefix = FinalPrefixStore()

    def session_snapshot(self, session_id: str = DEFAULT_NATIVE_SESSION_ID) -> NativeSessionSnapshot:
        if session_id != self._session.session_id:
            raise ValueError("only the default native session is supported in this experiment")
        return self._session.snapshot(backend_mode=self._current_backend_mode())

    def final_prefix_experiment_status(self) -> dict[str, object]:
        return client_status.final_prefix_experiment_status(self)

    def qwen_route_prefix_reuse_status(self) -> dict[str, object]:
        return client_status.qwen_route_prefix_reuse_status(self)

    def qwen3_coder_route_prefix_reuse_status(self) -> dict[str, object]:
        return client_status.qwen3_coder_route_prefix_reuse_status(self)

    def ornith_route_prefix_reuse_status(self) -> dict[str, object]:
        return client_status.ornith_route_prefix_reuse_status(self)

    def qwen36_shell_tool_prefix_reuse_status(self) -> dict[str, object]:
        return client_status.qwen36_shell_tool_prefix_reuse_status(self)

    def compatibility_diagnostics(self) -> dict[str, object]:
        return client_status.compatibility_diagnostics(self)

    def model_load_status(self) -> dict[str, bool | int | None]:
        return client_status.model_load_status(self)

    def moe_expert_usage_status(self) -> dict[str, object]:
        return client_status.moe_expert_usage_status(self)

    def reset_moe_expert_usage(self) -> dict[str, object]:
        if not self.config.moe_expert_usage_enabled:
            raise RuntimeError("MoE expert-usage telemetry is disabled")
        self.lib.reset_expert_usage()
        return self.moe_expert_usage_status()

    def _moe_expert_usage_shape(self) -> tuple[str, int, int, int] | None:
        architecture = self._model_metadata_identity.get("general.architecture", "").strip().lower()
        try:
            return (
                architecture,
                int(self._model_metadata_identity[f"{architecture}.block_count"]),
                int(self._model_metadata_identity[f"{architecture}.expert_count"]),
                int(self._model_metadata_identity[f"{architecture}.expert_used_count"]),
            ) if architecture in {"qwen3moe", "qwen35moe"} else None
        except (KeyError, ValueError):
            return None

    def _current_backend_mode(self) -> str:
        if not self.config.use_mtp_experimental:
            return "no-mtp"
        if self._last_completion_used_mtp:
            return "mtp"
        if self._session.mtp_enabled:
            return "mtp-ready"
        return "no-mtp"

    def set_quiet_logging(self) -> None:
        def log_cb(_level: int, _text: bytes, _data) -> None:
            return None

        cb = GgmlLogCallback(log_cb)
        self._callbacks.append(cb)
        self.lib.lib.llama_log_set(cb, None)

    def close(self) -> None:
        self._invalidate_aligned_prefix("client_closed")
        # Freeing the context destroys the KV the identity describes.
        self._invalidate_committed_sequence()
        lib = self.lib.lib
        self.lib.configure_expert_usage(False)
        self._invalidate_qwen_route_prefix("client_closed")
        self._invalidate_qwen36_shell_tool_prefix("client_closed")
        self._free_persistent_mtp_session()
        if self.chat_bridge is not None and self._chat_bridge_context:
            self.chat_bridge.free(self._chat_bridge_context)
            self._chat_bridge_context = None
        if self._mtmd_ctx:
            assert self.mtmd is not None
            self.mtmd.lib.orbit_mtmd_context_free(self._mtmd_ctx)
            self._mtmd_ctx = None
        # Each handle is cleared BEFORE it is freed. A diagnostic reader on
        # another thread (`native_thread_counts` behind `/props`) checks the
        # handle and then calls into the library; publishing None first turns
        # that race from a use-after-free into a None.
        sampler, self._session.sampler = self._session.sampler, None
        if sampler:
            lib.llama_sampler_free(sampler)
        ctx, self._session.ctx_tgt = self._session.ctx_tgt, None
        if ctx:
            lib.llama_free(ctx)
        steering = getattr(self, "_directional_steering", None)
        if steering is not None:
            steering.close()
            self._directional_steering = None
        model, self._model = self._model, None
        if model:
            lib.llama_model_free(model)
        # llama.cpp backend globals are process-wide; freeing them per client can
        # corrupt teardown after mixed target-only/MTP client lifetimes.

    def cancel(self) -> None:
        self._invalidate_aligned_prefix("cancelled")
        self._invalidate_final_prefix("cancelled")
        self._invalidate_qwen_route_prefix("cancelled")
        self._invalidate_qwen36_shell_tool_prefix("cancelled")
        self._session.cancel_requested = True
        self._session.continuation_ready = False
        self.cancel_event.set()

    def reset_cancel(self) -> None:
        self._session.cancel_requested = False
        self.cancel_event.clear()

    def native_thread_counts(self) -> "tuple[int, int] | None":
        """`(n_threads, n_threads_batch)` as the live context holds them.

        Diagnostic read-back, distinct from `config.threads`: the config is
        what Orbit resolved, this is what llama.cpp is running, and the two
        agree only if every retune along the startup path was undone. None
        before the context exists or on a backend without the getters, so a
        caller can publish it without a special case.
        """
        ctx = self._session.ctx_tgt
        if not ctx:
            return None
        lib = self.lib.lib
        read_threads = getattr(lib, "llama_n_threads", None)
        read_batch = getattr(lib, "llama_n_threads_batch", None)
        if read_threads is None or read_batch is None:
            return None
        try:
            return int(read_threads(ctx)), int(read_batch(ctx))
        except Exception:  # diagnostic: ctypes.ArgumentError included, never a failure
            return None

    def load(self, on_progress=None) -> None:
        admission = getattr(self, "_research_admission", None)
        if admission is not None:
            self._research_attestation = admission.attest(self.paths.model)
        if self._model or self._session.ctx_tgt:
            self._invalidate_qwen_route_prefix(
                "model_reload", profile_id=QWEN3_CODER_PROFILE_ID
            )
        if getattr(getattr(self, "model_profile", None), "profile_id", None) == QWEN38_FLASH_NEXT_PROFILE_ID:
            self._invalidate_qwen_route_prefix("model_reload", profile_id=QWEN38_FLASH_NEXT_PROFILE_ID)
        self._invalidate_qwen36_shell_tool_prefix("model_reload")
        # A reload installs a brand-new context: any recorded sequence refers
        # to memory that no longer exists, possibly from a different model.
        self._invalidate_committed_sequence()
        lib = self.lib.lib
        if self._steering_scale or self.config.directional_steering_capture:
            verify_directional_model(self.paths.model)
        lib.ggml_backend_load_all()
        self.lib.configure_expert_usage(self.config.moe_expert_usage_enabled)

        def load_cb(progress: float, _data) -> bool:
            if on_progress:
                on_progress(NativeProgress("load", int(progress * 100), 100))
            return not self.cancel_event.is_set()

        progress_cb = LlamaProgressCallback(load_cb)
        abort_cb = GgmlAbortCallback(lambda _data: self.cancel_event.is_set())
        self._callbacks.extend([progress_cb, abort_cb])

        model_params = self._model_load_params(progress_cb)
        model_params.n_gpu_layers = self.config.gpu_layers
        gpu_requested = getattr(self.paths, 'accelerator', 'cpu') == 'intel-gpu'
        if gpu_requested:
            from .acceleration import select_intel_device
            device, device_name, description = select_intel_device(lib)
            self._gpu_device_list = (c_void_p * 2)(device, None)
            model_params.devices = cast(self._gpu_device_list, c_void_p)
            model_params.use_extra_bufts = False
            model_params.load_mode = LLAMA_LOAD_MODE_MMAP
            self._cpu_repack_enabled = False


        self._model = lib.llama_model_load_from_file(str(self.paths.model).encode(), model_params)
        if not self._model:
            raise RuntimeError(f"failed to load model: {self.paths.model}")

        try:
            self._initialize_model_profile()
            self._validate_loaded_low_memory_profile()
            if gpu_requested:
                from .acceleration import loaded_intel_status
                self._acceleration_status = loaded_intel_status(lib, self._model, device_name, description)

        except Exception:
            lib.llama_model_free(self._model)
            self._model = None
            raise

        ctx_params = lib.llama_context_default_params()
        ctx_params.n_ctx = self.config.context_tokens
        ctx_params.n_batch = self.config.batch_size
        ctx_params.n_ubatch = self.config.ubatch_size
        ctx_params.n_threads = self.config.threads
        ctx_params.n_threads_batch = self.config.threads_batch
        if gpu_requested:
            ctx_params.offload_kqv = True
            ctx_params.op_offload = True
        ctx_params.n_outputs_max = 1 + MTP_DRAFT_N_MAX
        # Bounded recurrent rollback for the speculative tail. Zero unless MTP
        # was requested on an architecture that supports it, so ordinary
        # sessions pay nothing. This only ENABLES the primitive; the MTP
        # lifecycle still rebuilds target KV per completion.
        ctx_params.n_rs_seq = target_rs_budget_for_profile(
            getattr(self, "model_profile", None),
            mtp_requested=self.config.use_mtp_experimental,
        )
        ctx_params.abort_callback = abort_cb
        ctx_params.abort_callback_data = None
        ctx_params.no_perf = False

        try:
            self._initialize_directional_steering(ctx_params)
            self._session.ctx_tgt = lib.llama_init_from_model(self._model, ctx_params)
            if not self._session.ctx_tgt:
                raise RuntimeError("failed to create llama context")
        except Exception:
            self.close()
            raise

        self._vocab = lib.llama_model_get_vocab(self._model)
        sampler_params = lib.llama_sampler_chain_default_params()
        sampler_params.no_perf = False
        self._session.sampler = lib.llama_sampler_chain_init(sampler_params)
        lib.llama_sampler_chain_add(self._session.sampler, lib.llama_sampler_init_greedy())
        self._initialize_multimodal_context()
        self._initialize_mtp_probe()
        self._initialize_mtp_dry_run()
        self._initialize_mtp_accept_probe()
        self._initialize_mtp_decode_probe()
        self._initialize_persistent_mtp_session()

    def _initialize_directional_steering(self, params) -> None:
        capture = self.config.directional_steering_capture
        direction = self.config.directional_steering
        if capture is None and not self._steering_scale:
            return
        if self.model_profile.profile_id != INKLING2_IQ1S_PROFILE_ID or self.chat_bridge is None:
            raise ValueError("directional steering requires the verified IQ1_S graph and native bridge")
        component = capture if capture is not None else direction.component
        self._directional_steering = NativeDirectionalSteering(
            self.chat_bridge.lib, self._model, direction, component, self._steering_scale,
        )
        self._directional_steering.install(params)

    def directional_steering_status(self) -> dict[str, object] | None:
        if not getattr(self, "_steering_scale", 0.0) or self._directional_steering is None:
            return None
        direction = self.config.directional_steering
        return {
            "component": direction.component,
            "scale": self._steering_scale,
            "direction_sha256": direction.sha256,
            "layers": direction.layers,
            "width": direction.width,
        }

    def directional_steering_shape(self) -> tuple[int, int]:
        if self._directional_steering is None or self.config.directional_steering_capture is None:
            raise RuntimeError("the direction capture context is unavailable")
        return self._directional_steering.shape()

    def capture_directional_activations(self, prompt: str):
        if self._directional_steering is None or self.config.directional_steering_capture is None:
            raise RuntimeError("the direction capture context is unavailable")
        tokens = self.tokenize(self.apply_chat_template([{"role": "user", "content": prompt}], thinking=False))
        if not 0 < len(tokens) <= self.config.context_tokens:
            raise ValueError("capture prompt exceeds the context budget")
        self._clear_target_memory()
        token_array = (llama_token * len(tokens))(*tokens)
        processed = self._decode_prompt_range(
            token_array, processed=0, end=len(tokens), step=self.config.ubatch_size, total=len(tokens),
        )
        if self.cancel_event.is_set() or processed != len(tokens):
            raise RuntimeError("directional steering capture was cancelled")
        return self._directional_steering.captured()

    def _decode_target(self, batch, token_count: int, *, measure_activations: bool = False) -> int:
        steering = self._directional_steering
        assert steering is not None
        steering.begin()
        if measure_activations:
            steering.arm_sample()
        result = self.lib.lib.llama_decode(self._session.ctx_tgt, batch)
        if result == 0:
            try:
                steering.check(token_count)
            except RuntimeError:
                # Never publish logits or retain a checkpoint from a partially edited graph.
                self._session.continuation_ready = False
                self._invalidate_aligned_prefix("directional_steering_failed")
                self._clear_target_memory()
                raise
        return result

    def _model_load_params(self, progress_cb):
        if self.config.low_memory:
            try:
                profile = inspect_native_model_profile(self.lib, self.paths.model)
            except (OSError, RuntimeError, ValueError) as exc:
                raise RuntimeError(
                    f"--low-memory model verification failed: {str(exc).strip() or exc.__class__.__name__}"
                ) from exc
            if not supports_low_memory_mode(profile):
                raise RuntimeError(
                    "--low-memory requires verified native profile "
                    f"{QWEN3_CODER_PROFILE_ID}; detected={profile.profile_id}"
                )
        params = self.lib.lib.llama_model_default_params()
        # Pin the qualified b9551 loading semantics explicitly (use_mmap=true,
        # no mlock/direct-io, no on-demand tensor reads) rather than relying on
        # upstream's AUTO resolution for both new enums.
        params.load_mode = (
            LLAMA_LOAD_MODE_MMAP if self.config.load_mode is None else self.config.load_mode
        )
        params.lazy_mode = (
            LLAMA_LAZY_MODE_OFF if self.config.lazy_mode is None else self.config.lazy_mode
        )
        # b9551 always created a model's NextN (MTP) tensors; 41abbfd skips them
        # unless asked (load_mtp defaults to false). Keep them loaded so the mapped
        # model is the same object as before and an MTP context built on this
        # model (self-MTP probes/shims) cannot hit a missing-tensor assert. A
        # qualified profile may turn them off for a model served without MTP.
        params.load_mtp = True if self.config.load_mtp is None else bool(self.config.load_mtp)
        self._model_load_semantics = {
            "load_mode": int(params.load_mode),
            "lazy_mode": int(params.lazy_mode),
            "load_mtp": bool(params.load_mtp),
        }
        self._cpu_repack_enabled = bool(params.use_extra_bufts)
        if self.config.low_memory:
            params.use_extra_bufts = False
            self._cpu_repack_enabled = False
        elif self.config.use_extra_bufts is not None:
            params.use_extra_bufts = self.config.use_extra_bufts
            self._cpu_repack_enabled = bool(self.config.use_extra_bufts)
        params.progress_callback = progress_cb
        params.progress_callback_user_data = None
        return params

    def _validate_loaded_low_memory_profile(self) -> None:
        if not self.config.low_memory:
            return
        profile = self.model_profile
        if not supports_low_memory_mode(profile):
            detected = profile.profile_id if profile is not None else "uninitialized"
            raise RuntimeError(
                "--low-memory model identity changed during load; "
                f"required={QWEN3_CODER_PROFILE_ID}; detected={detected}"
            )

    def _initialize_model_profile(self) -> None:
        if not self._model:
            raise RuntimeError("native model is not loaded")
        metadata = self._read_model_metadata()
        self._model_metadata_identity = dict(metadata)
        template_ptr = self.lib.lib.llama_model_chat_template(self._model, None)
        template = template_ptr.decode("utf-8", errors="replace") if template_ptr else ""
        profile = detect_native_model_profile(metadata, template)
        admission = getattr(self, "_research_admission", None)
        if admission is not None:
            profile = admission.profile(self.paths.model, template, self._research_attestation)
        self.model_profile = profile
        if not profile.verified and admission is None:
            raise RuntimeError(
                "unsupported or unverified native model compatibility: "
                f"family={profile.family}; reason={profile.failure_reason}"
            )
        if self.config.thinking and not profile.thinking_supported:
            raise RuntimeError(f"thinking is unsupported by model profile {profile.profile_id}")
        if not profile.uses_native_chat_bridge:
            return
        bridge_path = _resolve_chat_bridge_path(self.paths)
        if bridge_path is None:
            raise RuntimeError(
                "the verified Qwen profile requires the co-located Orbit chat compatibility bridge; "
                "run `orbit build-native` for this llama.cpp revision"
            )
        bridge = ChatBridgeLibrary(self.paths.build_bin, bridge_path)
        self._chat_bridge_context = bridge.create(self._model)
        self.chat_bridge = bridge

    def _read_model_metadata(self) -> dict[str, str]:
        if not self._model:
            return {}
        lib = self.lib.lib
        metadata: dict[str, str] = {}
        count = max(0, int(lib.llama_model_meta_count(self._model)))
        for index in range(count):
            key = self._model_metadata_text(lib.llama_model_meta_key_by_index, index)
            if key not in PROFILE_METADATA_KEYS:
                continue
            metadata[key] = self._model_metadata_text(lib.llama_model_meta_val_str_by_index, index)
        return metadata

    def _model_metadata_text(self, function, index: int) -> str:
        if not self._model:
            return ""
        needed = int(function(self._model, index, None, 0))
        if needed < 0:
            return ""
        buffer = create_string_buffer(needed + 1)
        written = int(function(self._model, index, buffer, len(buffer)))
        if written < 0:
            return ""
        return bytes(buffer[:written]).decode("utf-8", errors="replace")

    def _initialize_mtp_probe(self) -> None:
        if not self.config.mtp_probe_enabled:
            self.mtp_probe = MtpProbeResult(enabled=False, initialized=False, error=None)
            return
        profile = getattr(self, "model_profile", None)
        if profile is not None and not profile.mtp_supported:
            self.mtp_probe = MtpProbeResult(enabled=True, initialized=False, error="model_profile_mtp_unsupported")
            return
        self.mtp_probe = run_mtp_probe(llama_root=self.paths.llama_root, paths=self.paths)

    def _initialize_mtp_dry_run(self) -> None:
        if not self.config.mtp_dry_run_enabled:
            self.mtp_dry_run = MtpDryRunResult(enabled=False, success=False, error=None)
            return
        profile = getattr(self, "model_profile", None)
        if profile is not None and not profile.mtp_supported:
            self.mtp_dry_run = MtpDryRunResult(enabled=True, success=False, error="model_profile_mtp_unsupported")
            return
        self.mtp_dry_run = run_mtp_dry_run(llama_root=self.paths.llama_root, paths=self.paths)

    def _initialize_mtp_accept_probe(self) -> None:
        if not self.config.mtp_accept_probe_enabled:
            self.mtp_accept_probe = MtpAcceptProbeResult(enabled=False, success=False, error=None)
            return
        profile = getattr(self, "model_profile", None)
        if profile is not None and not profile.mtp_supported:
            self.mtp_accept_probe = MtpAcceptProbeResult(enabled=True, success=False, error="model_profile_mtp_unsupported")
            return
        self.mtp_accept_probe = run_mtp_accept_probe(llama_root=self.paths.llama_root, paths=self.paths)

    def _initialize_mtp_decode_probe(self) -> None:
        if not self.config.mtp_decode_probe_enabled:
            self.mtp_decode_probe = MtpDecodeProbeResult(enabled=False, success=False, error=None)
            return
        profile = getattr(self, "model_profile", None)
        if profile is not None and not profile.mtp_supported:
            self.mtp_decode_probe = MtpDecodeProbeResult(enabled=True, success=False, error="model_profile_mtp_unsupported")
            return
        self.mtp_decode_probe = run_mtp_decode_probe(llama_root=self.paths.llama_root, paths=self.paths)

    def _self_mtp_eligible(self) -> bool:
        """Is THIS EXACT artifact qualified for single-GGUF self-MTP?

        Only reached when MTP was explicitly requested. Normal startup never
        calls this, so normal startup never hashes the artifact.

        Two stages, cheap first: the verified identity is consulted for whether
        any artifact of this profile declares `self_mtp` at all, and only then
        is the ~46 s digest of a 20 GiB file worth paying. A Gemma or
        external-draft model therefore costs nothing to rule out.
        """
        profile = getattr(self, "model_profile", None)
        if profile is None or not profile.verified:
            return False
        identity = verified_native_model_identity(profile.profile_id)
        if identity is None or not identity.artifact_capabilities:
            return False
        return verified_artifact_supports(
            self.paths.model, SELF_MTP_CAPABILITY, profile
        )

    def _initialize_self_mtp_session(self) -> bool:
        """Attempt the self-MTP session. True when the attempt is TERMINAL.

        The return value is a fall-through guard, not a success signal, and the
        two readings genuinely differ: four of the five `True` sites below
        build no runtime at all. Success is read from the lifecycle state
        (`mtp_enabled` / `mtp_failed`), never from this boolean.

        True
            Self-MTP handled this initialization attempt and the caller must
            NOT try external-draft -- whether it was built (`publish`) or it
            failed closed (`record_failure`). A qualified artifact that fails
            is a malfunction to report, not a reason to silently start the
            other architecture on a model chosen for this one.

        False
            Self-MTP did not handle the request. Returned only when the
            artifact is not qualified, and only WITHOUT touching session state,
            so the caller may evaluate external-draft exactly as it did before
            this path existed.
        """
        try:
            eligible = self._self_mtp_eligible()
        except Exception as exc:
            # A capability resolution failure is not an MTP verdict. Fail
            # closed and say why rather than silently trying another path.
            self._mtp_lifecycle_owner().record_failure(
                f"self-mtp-capability-error: {exc}"
            )
            return True
        if not eligible:
            return False
        if not self._session.ctx_tgt:
            self._mtp_lifecycle_owner().record_failure("target-context-missing")
            return True
        try:
            runtime = create_self_mtp_session(
                llama_root=self.paths.llama_root,
                paths=self.paths,
                model=self._model,
                ctx_tgt=self._session.ctx_tgt,
                context_tokens=self.config.context_tokens,
                batch_size=self.config.batch_size,
                ubatch_size=self.config.ubatch_size,
                threads=self.config.threads,
                threads_batch=self.config.threads_batch,
            )
        except Exception as exc:
            # The borrowed model and target context are untouched by a failed
            # construction; the client still owns and frees them.
            self._mtp_lifecycle_owner().record_failure(str(exc))
            return True
        self._mtp_lifecycle_owner().publish(runtime)
        return True

    def _initialize_persistent_mtp_session(self) -> None:
        self._free_persistent_mtp_session()
        self._mtp_lifecycle_owner().clear_state()
        if not self.config.use_mtp_experimental:
            return
        # Self-MTP first, and only for an artifact whose exact bytes are
        # qualified. It needs no registry `mtp` block and no profile-wide
        # `mtp_supported`, both of which describe the external-draft
        # architecture and would wrongly admit the legacy Ornith build.
        if self._initialize_self_mtp_session():
            return
        profile = getattr(self, "model_profile", None)
        if profile is not None and not profile.mtp_supported:
            # Unavailable, not failed: this profile does not offer the
            # external-draft architecture, which is not a malfunction.
            self._mtp_lifecycle_owner().record_unavailable(
                "model_profile_mtp_unsupported"
            )
            return
        if not self.paths.mtp_available or self.paths.draft_mtp_model is None:
            self._mtp_lifecycle_owner().record_unavailable(
                self.paths.fallback_reason or "draft-mtp-unavailable"
            )
            return
        if not self._session.ctx_tgt:
            self._mtp_lifecycle_owner().record_failure("target-context-missing")
            return
        try:
            runtime = create_persistent_mtp_session(
                llama_root=self.paths.llama_root,
                paths=self.paths,
                ctx_tgt=self._session.ctx_tgt,
                context_tokens=self.config.context_tokens,
                batch_size=self.config.batch_size,
                ubatch_size=self.config.ubatch_size,
                threads=self.config.threads,
                threads_batch=self.config.threads_batch,
            )
        except Exception as exc:
            self._mtp_lifecycle_owner().record_failure(str(exc))
            return
        self._mtp_lifecycle_owner().publish(runtime)

    def reset_session_state(
        self,
        *,
        preserve_qwen3_coder_route_checkpoint: bool = False,
        preserve_ornith_rolling_route_checkpoint: bool = False,
    ) -> None:
        if not self._session.ctx_tgt:
            raise RuntimeError("native client not loaded")
        lib = self.lib.lib
        self.reset_cancel()
        mem = lib.llama_get_memory(self._session.ctx_tgt)
        if mem:
            lib.llama_memory_clear(mem, True)
        self._session.cached_prompt_tokens.clear()
        self._invalidate_committed_sequence()
        # The last request's MTP outcome describes a conversation this reset is
        # destroying. `/props` publishes both, and they mislead in opposite
        # directions: a stale fallback reason reports a healthy session as
        # failed, a stale completion reports success -- and its metrics -- for a
        # session that has run nothing yet. Placed after the memory and
        # committed-sequence invalidation, which stay first, and before every
        # early return below, so a failed or absent runtime reset leaves the
        # status no staler. `enabled` is restored from config rather than
        # copied: a failed request may record `enabled=False` meaning "MTP was
        # unavailable for that request", and carrying that forward would hide
        # the `/props` completion payload for a client that has MTP configured.
        self.mtp_fallback_reason = None
        self.last_mtp_completion = MtpCompletionResult(
            enabled=self.config.use_mtp_experimental, success=False, error=None
        )
        self._session.prompt_cache_mode = None
        self._session.continuation_ready = False
        self._session.last_metrics = None
        self._active_profile_render = None
        self._profile_last_raw_output = ""
        self._profile_last_parsed_content = ""
        self._invalidate_aligned_prefix("session_reset")
        if not preserve_ornith_rolling_route_checkpoint:
            self._reset_generation += 1
            self._invalidate_rolling_route_anchor("session_reset")
        self._invalidate_final_prefix("session_reset")
        self._invalidate_qwen_route_prefix(
            "session_reset", profile_id=QWEN36_PROFILE_ID
        )
        if not preserve_qwen3_coder_route_checkpoint:
            self._invalidate_qwen_route_prefix(
                "session_reset", profile_id=QWEN3_CODER_PROFILE_ID
            )
        # The Ornith prewarm is a checkpoint like the others: a reset that
        # destroys the conversation must not leave it standing.
        self._invalidate_qwen_route_prefix(
            "session_reset", profile_id=ORNITH15_PROFILE_ID
        )
        self._invalidate_qwen_route_prefix(
            "session_reset", profile_id=ORNITH_ANALYSIS_LINEAGE_ID
        )
        self._invalidate_qwen36_shell_tool_prefix("session_reset")
        if self._persistent_mtp_runtime is None:
            return
        try:
            runtime = reset_persistent_mtp_session(
                llama_root=self.paths.llama_root,
                paths=self.paths,
                runtime=self._persistent_mtp_runtime,
                ctx_tgt=self._session.ctx_tgt,
            )
        except Exception as exc:
            self._mtp_lifecycle_owner().discard(str(exc))
            return
        self._mtp_lifecycle_owner().publish(runtime, clear_failure_reason=True)

    def _ensure_prompt_cache_mode(self, mode: str) -> None:
        current = self._session.prompt_cache_mode
        if current is None:
            self._session.prompt_cache_mode = mode
            return
        if current == mode:
            return
        profile = getattr(self, "model_profile", None)
        profile_id = getattr(profile, "profile_id", None)
        qualified_transition = (current, mode) in (
            ("chat:thinking=off", "tools:thinking=off"),
            ("tools:thinking=off", "chat:thinking=off"),
        )
        preserve_qwen3_coder_route_checkpoint = (
            getattr(profile, "verified", False)
            and cache_policy_for_profile(profile_id).preserve_fixed_on_mode_switch
            and qualified_transition
        )
        # The route and final phases of one turn differ only by this internal
        # mode, so the switch is not a lifecycle event and must not discard the
        # route checkpoint. Every genuinely destructive reset still does: this
        # state holds the conversation's own tokens.
        preserve_ornith_rolling_route_checkpoint = (
            getattr(profile, "verified", False)
            and cache_policy_for_profile(profile_id).rolling_route
            and qualified_transition
        )
        self.reset_session_state(
            preserve_qwen3_coder_route_checkpoint=preserve_qwen3_coder_route_checkpoint,
            preserve_ornith_rolling_route_checkpoint=preserve_ornith_rolling_route_checkpoint,
        )
        self._session.prompt_cache_mode = mode

    def _invalidate_coder_route_prefix_after_failed_completion(self, reason: str) -> None:
        # A completion that failed may have left the sequence in a state the
        # checkpoint no longer describes. Both ChatML-family profiles keep a
        # prewarm, so both have to be dropped on their own failures.
        profile = getattr(self, "model_profile", None)
        profile_id = getattr(profile, "profile_id", None)
        if getattr(profile, "verified", False) and cache_policy_for_profile(profile_id).jinja_route_prefill:
            self._invalidate_qwen_route_prefix(reason, profile_id=profile_id)

    def _initialize_multimodal_context(self) -> None:
        self.supports_vision = False
        self.supports_audio = False
        if self._mtmd_ctx:
            assert self.mtmd is not None
            self.mtmd.lib.orbit_mtmd_context_free(self._mtmd_ctx)
            self._mtmd_ctx = None
        profile = getattr(self, "model_profile", None)
        if (
            self.paths.mmproj_model is not None
            and getattr(profile, "profile_id", None) == QWEN3_CODER_PROFILE_ID
        ):
            raise RuntimeError("multimodal input is unsupported by the verified Qwen3-Coder profile")
        if self.paths.mmproj_model is not None and self._model and self.mtmd is None:
            raise RuntimeError(
                "matching Orbit mtmd ABI bridge is required for multimodal inference"
            )
        if self.mtmd is None or self.paths.mmproj_model is None or not self._model:
            return
        ctx = self.mtmd.lib.orbit_mtmd_context_create(
            str(self.paths.mmproj_model).encode(),
            self._model,
            False,
            False,
            self.config.threads,
            self._media_marker.encode(),
        )
        if not ctx:
            detail = self.mtmd.last_error() or "native bridge initialization failed"
            raise RuntimeError(f"failed to load multimodal projector: {detail}")
        self._mtmd_ctx = ctx
        self.supports_vision = bool(self.mtmd.lib.orbit_mtmd_support_vision(ctx))
        self.supports_audio = bool(self.mtmd.lib.orbit_mtmd_support_audio(ctx))

    @property
    def _persistent_mtp_runtime(self):
        """The live MTP runtime, owned by `MtpSessionLifecycle`.

        A property rather than a field so the existing call sites keep working
        while there is exactly one authoritative copy. Clients built via
        `object.__new__` never run `__init__`, so a missing collaborator reads
        as "no MTP session", which is what those call sites already expect.
        """
        lifecycle = getattr(self, "_mtp_lifecycle", None)
        return lifecycle.runtime if lifecycle is not None else None

    @_persistent_mtp_runtime.setter
    def _persistent_mtp_runtime(self, runtime) -> None:
        # Assigning this attribute worked on any client before the extraction,
        # including ones built via `object.__new__` that never ran `__init__`.
        # Dropping the assignment when no collaborator exists would silently
        # lose the runtime, so one is created on demand instead.
        self._mtp_lifecycle_owner()._runtime = runtime

    def _mtp_lifecycle_owner(self) -> MtpSessionLifecycle:
        """The lifecycle owner, created on demand for a bare client."""
        lifecycle = getattr(self, "_mtp_lifecycle", None)
        if lifecycle is None:
            lifecycle = MtpSessionLifecycle(
                lambda: self._session,
                free_runtime=lambda runtime: free_persistent_mtp_session(
                    llama_root=self.paths.llama_root,
                    paths=self.paths,
                    runtime=runtime,
                ),
            )
            self._mtp_lifecycle = lifecycle
        return lifecycle

    def _free_persistent_mtp_session(self) -> None:
        """Delegate: see `MtpSessionLifecycle.free`."""
        self._mtp_lifecycle_owner().free()

    def complete(
        self,
        prompt: str,
        *,
        max_tokens: int = 16,
        on_progress=None,
        on_token=None,
        should_cancel=None,
    ) -> NativeTimings:
        return self.complete_prompt(
            prompt,
            max_tokens=max_tokens,
            on_progress=on_progress,
            on_token=on_token,
            should_cancel=should_cancel,
        )

    def capture_route_prefix_prefill_only(
        self,
        segments: RoutePromptSegments,
        *,
        tools_mode: str = "on",
        should_cancel=None,
    ) -> NativeRoutePrefixPrefillResult:
        profile = getattr(self, "model_profile", None)
        if profile is not None and not profile.gemma_prefix_reuse_supported:
            return _route_prefix_prefill_skipped("model_profile_ineligible")
        if tools_mode != "on":
            return _route_prefix_prefill_skipped("tools_mode_ineligible")
        if not prefix_anchor_enabled():
            return _route_prefix_prefill_skipped("anchor_disabled")
        if not self._session.ctx_tgt or not self._vocab:
            return _route_prefix_prefill_failed("native_client_not_loaded")
        if self._session.in_flight:
            return _route_prefix_prefill_skipped("native_request_in_flight")
        if self._session.continuation_ready or self._session.cached_prompt_tokens:
            return _route_prefix_prefill_skipped("active_context_present")
        if not self._route_prefix_prefill_lock.acquire(blocking=False):
            return _route_prefix_prefill_skipped("prefill_in_flight")
        try:
            if self._session.in_flight:
                return _route_prefix_prefill_skipped("native_request_in_flight")
            if self._session.continuation_ready or self._session.cached_prompt_tokens:
                return _route_prefix_prefill_skipped("active_context_present")
            if not segments.boundary_available:
                return _route_prefix_prefill_failed("route_boundary_unavailable")
            prompt_tokens = self.tokenize(segments.full_prompt_text)
            if not prompt_tokens:
                return _route_prefix_prefill_failed("empty_full_prompt_tokens")
            plan = self._route_anchor_plan(segments.full_prompt_text, prompt_tokens, segments)
            if plan is None:
                return _route_prefix_prefill_failed("route_anchor_plan_unavailable")

            self.reset_cancel()
            self._clear_target_memory()
            token_array = (llama_token * len(plan.prefix_tokens))(*plan.prefix_tokens)
            step = max(1, min(self.config.progress_step, self.config.batch_size))
            processed = 0
            decode_calls = 0
            lib = self.lib.lib
            start_us = int(lib.llama_time_us()) if hasattr(lib, "llama_time_us") else 0
            try:
                while processed < len(plan.prefix_tokens) and not self.cancel_event.is_set():
                    if should_cancel and should_cancel():
                        self.cancel()
                        break
                    end = min(processed + step, len(plan.prefix_tokens))
                    processed = self._decode_prompt_range(
                        token_array,
                        processed=processed,
                        end=end,
                        step=step,
                        total=len(plan.prefix_tokens),
                        on_progress=None,
                        should_cancel=should_cancel,
                    )
                    decode_calls += 1
            except Exception as exc:
                self._clear_target_memory()
                self._route_prefix_anchor_state = PrefixAnchorState()
                return _route_prefix_prefill_failed(
                    f"prefix_decode_failed:{type(exc).__name__}",
                    prefix_hash=plan.prefix_hash,
                    prefix_token_count=len(plan.prefix_tokens),
                    decode_calls=max(1, decode_calls),
                )
            end_us = int(lib.llama_time_us()) if hasattr(lib, "llama_time_us") else start_us
            prefill_ms = max(0.0, (end_us - start_us) / 1000.0)
            if processed != len(plan.prefix_tokens) or self.cancel_event.is_set():
                self._clear_target_memory()
                self._route_prefix_anchor_state = PrefixAnchorState()
                return _route_prefix_prefill_failed(
                    "cancelled",
                    prefix_hash=plan.prefix_hash,
                    prefix_token_count=len(plan.prefix_tokens),
                    prefill_ms=prefill_ms,
                    decode_calls=decode_calls,
                )

            state, capture_meta = capture_prefix_anchor(
                lib=self.lib.lib,
                ctx=self._session.ctx_tgt,
                prefix_hash=plan.prefix_hash,
                token_count=len(plan.prefix_tokens),
                enabled=True,
                **self._route_anchor_state_kwargs(plan),
            )
            if not state.valid:
                reason = str(capture_meta.get("fallback_reason") or state.invalidation_reason or "capture_failed")
                self._clear_target_memory()
                self._route_prefix_anchor_state = PrefixAnchorState()
                return _route_prefix_prefill_failed(
                    reason,
                    prefix_hash=plan.prefix_hash,
                    prefix_token_count=len(plan.prefix_tokens),
                    prefill_ms=prefill_ms,
                    decode_calls=decode_calls,
                )

            self._route_prefix_anchor_state = state
            self._session.cached_prompt_tokens = list(plan.prefix_tokens)
            self._session.continuation_ready = False
            return NativeRoutePrefixPrefillResult(
                attempted=True,
                succeeded=True,
                skipped=False,
                prefix_hash=plan.prefix_hash,
                prefix_token_count=len(plan.prefix_tokens),
                checkpoint_size_bytes=state.checkpoint_size,
                prefill_ms=prefill_ms,
                decode_calls=decode_calls,
                restore_ready=True,
            )
        finally:
            self._route_prefix_prefill_lock.release()

    def capture_qwen3_coder_route_prefix_prefill_only(
        self,
        *,
        system_prompt: str,
        tools_mode: str = "on",
        tools: list[dict] | None = None,
        analysis_lineage: bool = False,
    ) -> NativeRoutePrefixPrefillResult:
        profile = getattr(self, "model_profile", None)
        profile_id = getattr(profile, "profile_id", None)
        # These ChatML-family route-prefix profiles capture identically; only
        # the rendered tokens and the config switch differ.
        if (
            not cache_policy_for_profile(profile_id).jinja_route_prefill
            or not getattr(profile, "verified", False)
            or not getattr(profile, "route_prefix_reuse_supported", False)
        ):
            return _route_prefix_prefill_skipped("model_profile_ineligible")
        if analysis_lineage:
            if not cache_policy_for_profile(profile_id).analysis_prefix:
                return _route_prefix_prefill_skipped("model_profile_ineligible")
            # The capture is bookkept under the lineage it belongs to, so the
            # analysis prefix lands in its own slot rather than the route one.
            profile_id = ORNITH_ANALYSIS_LINEAGE_ID
            reuse_enabled = self.config.ornith_analysis_prefix_reuse_enabled
        else:
            reuse_enabled = (
                self.config.ornith_route_prefix_reuse_enabled
                if profile_id == ORNITH15_PROFILE_ID
                else self.config.qwen_route_prefix_reuse_enabled
                if profile_id == QWEN38_FLASH_NEXT_PROFILE_ID
                else self.config.qwen3_coder_route_prefix_reuse_enabled
            )
        if not reuse_enabled:
            return _route_prefix_prefill_skipped("route_prefix_reuse_disabled")
        if tools_mode != "on":
            return _route_prefix_prefill_skipped("tools_mode_ineligible")
        if self.config.use_mtp_experimental or self._session.mtp_enabled:
            return _route_prefix_prefill_skipped("mtp_ineligible")
        if not self._session.ctx_tgt or not self._vocab:
            return _route_prefix_prefill_failed("native_client_not_loaded")
        if self._session.in_flight:
            return _route_prefix_prefill_skipped("native_request_in_flight")
        if self._session.continuation_ready or self._session.cached_prompt_tokens:
            return _route_prefix_prefill_skipped("active_context_present")
        if self._qwen_route_prefix_state_for_profile(profile_id).valid:
            return _route_prefix_prefill_skipped("checkpoint_already_initialized")
        if not self._route_prefix_prefill_lock.acquire(blocking=False):
            return _route_prefix_prefill_skipped("prefill_in_flight")

        prefix_hash: str | None = None
        prefix_token_count: int | None = None
        started_us = 0
        try:
            if self._session.in_flight:
                return _route_prefix_prefill_skipped("native_request_in_flight")
            if self._session.continuation_ready or self._session.cached_prompt_tokens:
                return _route_prefix_prefill_skipped("active_context_present")
            if self._qwen_route_prefix_state_for_profile(profile_id).valid:
                return _route_prefix_prefill_skipped("checkpoint_already_initialized")

            # This boundary fixture is rendered but its dynamic suffix is never
            # decoded. The shared Qwen planner independently proves that the
            # captured tokens are invariant across distinct user suffixes.
            messages: list[NativeMessage] = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "A-orbit-qwen-route-boundary"},
            ]
            capture_tools = [dict(tool) for tool in (tools or [])] if analysis_lineage else None
            prompt = self.apply_chat_template(messages, tools=capture_tools, thinking=False)
            plan = self._qwen_route_anchor_plan_for_prompt(
                messages,
                tools=capture_tools,
                thinking=False,
                prompt=prompt,
                analysis_lineage=analysis_lineage,
            )
            if plan is None or plan.profile_id != profile_id:
                return _route_prefix_prefill_failed("route_anchor_plan_unavailable")

            prefix_hash = plan.prefix_hash
            prefix_token_count = len(plan.prefix_tokens)
            lib = self.lib.lib
            started_us = int(lib.llama_time_us()) if hasattr(lib, "llama_time_us") else 0
            self.reset_cancel()
            processed, reused = self._prepare_memory_with_qwen_route_anchor(plan)
            ended_us = int(lib.llama_time_us()) if hasattr(lib, "llama_time_us") else started_us
            prefill_ms = max(0.0, (ended_us - started_us) / 1000.0)
            state = self._qwen_route_prefix_state_for_profile(profile_id)
            if processed != prefix_token_count or reused != 0 or not state.valid:
                self._clear_target_memory()
                return _route_prefix_prefill_failed(
                    state.invalidation_reason or "checkpoint_capture_failed",
                    prefix_hash=prefix_hash,
                    prefix_token_count=prefix_token_count,
                    prefill_ms=prefill_ms,
                )

            checkpoint_size = state.checkpoint_size
            step = max(1, min(self.config.progress_step, self.config.batch_size))
            self._clear_target_memory()
            self._session.prompt_cache_mode = None
            return NativeRoutePrefixPrefillResult(
                attempted=True,
                succeeded=True,
                skipped=False,
                prefix_hash=prefix_hash,
                prefix_token_count=prefix_token_count,
                checkpoint_size_bytes=checkpoint_size,
                prefill_ms=prefill_ms,
                decode_calls=(prefix_token_count + step - 1) // step,
                restore_ready=True,
            )
        except Exception as exc:
            if self._session.ctx_tgt:
                self._clear_target_memory()
            self._invalidate_qwen_route_prefix(
                f"startup_prewarm_failed:{type(exc).__name__}",
                profile_id=profile_id,
            )
            ended_us = (
                int(self.lib.lib.llama_time_us())
                if started_us and hasattr(self.lib.lib, "llama_time_us")
                else started_us
            )
            return _route_prefix_prefill_failed(
                f"startup_prewarm_failed:{type(exc).__name__}",
                prefix_hash=prefix_hash,
                prefix_token_count=prefix_token_count,
                prefill_ms=max(0.0, (ended_us - started_us) / 1000.0) if started_us else None,
            )
        finally:
            self._active_profile_render = None
            self._profile_last_raw_output = ""
            self._profile_last_parsed_content = ""
            self._route_prefix_prefill_lock.release()

    def complete_chat(
        self,
        messages: list[NativeMessage],
        *,
        max_tokens: int = 16,
        tool_choice: str = "auto",
        tools: list[dict] | None = None,
        thinking: bool | None = None,
        route_prefix_anchor: bool = False,
        analysis_rolling_anchor: bool = False,
        analysis_step_anchor: bool = False,
        qwen_route_prefix_anchor: bool = False,
        qwen36_shell_tool_prefix_anchor: bool = False,
        allow_mtp_experimental: bool | None = None,
        final_prefix_experiment: bool = False,
        on_progress=None,
        on_token=None,
        should_cancel=None,
    ) -> NativeTimings:
        if tool_choice not in ("auto", "required"):
            raise ValueError("unsupported tool_choice")
        request_timing = _RequestTiming.start()
        self._final_prefix_store().mark_unused()
        thinking = self._thinking_enabled(thinking)
        prepared_multimodal = prepare_multimodal_messages(messages, media_marker=self._media_marker)
        mode = (
            f"multimodal:thinking={'on' if thinking else 'off'}"
            if prepared_multimodal is not None
            else f"{'tools' if tools else 'chat'}:thinking={'on' if thinking else 'off'}"
        )
        self._ensure_prompt_cache_mode(mode)
        if tool_choice != "auto" and (prepared_multimodal is not None or thinking or not tools):
            raise ValueError("required tool decoding needs text tools and thinking off")
        if prepared_multimodal is not None:
            if prepared_multimodal.has_image and not self.supports_vision:
                raise RuntimeError("image input is not supported - hint: if this is unexpected, you may need to provide the mmproj")
            if prepared_multimodal.has_audio and not self.supports_audio:
                raise RuntimeError("audio input is not supported - hint: if this is unexpected, you may need to provide the mmproj")
            prompt = self.apply_chat_template(prepared_multimodal.messages, tools=tools, thinking=thinking)
            self.reset_cancel()
            self._session.in_flight = True
            try:
                timings = self._complete_prompt_multimodal(
                    prompt,
                    media_payloads=prepared_multimodal.media_payloads,
                    max_tokens=max_tokens,
                    thinking=thinking,
                    on_progress=on_progress,
                    on_token=on_token,
                    should_cancel=should_cancel,
                    request_timing=request_timing,
                )
                self._session.last_metrics = timings
                self._session.continuation_ready = _can_continue_from_timings(timings)
                return timings
            finally:
                self._session.in_flight = False
        # The STEP lineage checkpoints before its last user turn, and the
        # head it needs is rendered here, BEFORE the production render: the
        # bridge parser is tied to the most recent render, so the prompt the
        # model answers must be the last thing rendered. Nothing here decides
        # eligibility -- the gates below still do, unchanged -- so a head
        # computed for a call that turns out ineligible is simply never used.
        rolling_boundary_head: str | None = None
        if (
            analysis_step_anchor
            and not route_prefix_anchor
            and self._ornith_rolling_analysis_eligible(
                analysis_rolling_anchor=analysis_rolling_anchor, thinking=thinking
            )
        ):
            rolling_boundary_head = self._step_boundary_head(
                messages, tools=tools, thinking=thinking
            )
        elif (
            analysis_rolling_anchor
            and not route_prefix_anchor
            and self._ornith_rolling_analysis_eligible(
                analysis_rolling_anchor=analysis_rolling_anchor, thinking=thinking
            )
        ):
            # A control turn (PLAN, FINISH, their repairs) checkpoints twice:
            # before its own transient user turn(s), which the NEXT control
            # turn extends, and -- unchanged from Stage A -- before the
            # assistant opener, which its repair extends. The first head is
            # rendered here for the same reason as the STEP's.
            rolling_boundary_head = self._control_history_head(
                messages, tools=tools, thinking=thinking
            )
        try:
            prompt = self.apply_chat_template(
                messages, tools=tools, thinking=thinking,
                **({"tool_choice": tool_choice} if tool_choice != "auto" else {}),
            )
        except Exception:
            self._invalidate_coder_route_prefix_after_failed_completion(
                "completion_error"
            )
            raise
        # The analysis step already declares itself for the rolling anchor;
        # the same signal selects the analysis prefix lineage, so no second
        # flag is introduced and the backend still just reads what it is told.
        qwen_route_anchor_plan = (
            self._qwen_route_anchor_plan_for_prompt(
                messages,
                tools=tools,
                thinking=thinking,
                prompt=prompt,
                analysis_lineage=analysis_rolling_anchor,
                **({"tool_choice": tool_choice} if tool_choice != "auto" else {}),
            )
            if (qwen_route_prefix_anchor or analysis_rolling_anchor)
            else None
        )
        qwen36_shell_tool_anchor_plan = self._qwen36_shell_tool_anchor_plan_for_prompt(
            messages,
            tools=tools,
            thinking=thinking,
            prompt=prompt,
            **({"tool_choice": tool_choice} if tool_choice != "auto" else {}),
        ) if qwen36_shell_tool_prefix_anchor else None
        route_anchor_segments = self._route_anchor_segments_for_prompt(
            messages,
            tools=tools,
            thinking=thinking,
            prompt=prompt,
        ) if route_prefix_anchor else None
        final_prefix_segments = self._final_prefix_segments_for_prompt(
            messages,
            tools=tools,
            thinking=thinking,
            prompt=prompt,
        ) if self._final_prefix_experiment_eligible(final_prefix_experiment) else None
        # Whether MTP may be requested for THIS call is a runtime question:
        # does a usable MTP session actually exist? `profile.mtp_supported`
        # answers a different one -- whether the profile participates in the
        # EXTERNAL-DRAFT architecture -- and is False for a single-GGUF
        # self-MTP artifact such as Ornith. Gating admission on it meant a
        # correctly constructed self-MTP session was never admitted here, so
        # every request decoded normally with drafted/accepted/draft-calls all
        # zero while the session still reported itself enabled.
        #
        # The predicate below is the SAME one the completion gate uses, so
        # admission and execution cannot disagree. It is architecture-neutral:
        # both constructors set the runtime and the flag on success, so
        # external-draft and self-MTP are admitted alike without being
        # conflated. Both are required: a failed reset clears the flag while
        # leaving the runtime referenced, and a stale flag can outlive a
        # freed session.
        allow_mtp = (
            not tools
            and route_anchor_segments is None
            and self._persistent_mtp_runtime is not None
            and self._session.mtp_enabled
        )
        if final_prefix_segments is not None:
            allow_mtp = False
        if allow_mtp_experimental is False:
            allow_mtp = False
        # One strategy, two lineages. Which one this call belongs to is decided
        # by the anchor the caller asked for, and the strategy id it produces is
        # what keeps the two checkpoints from ever standing in for each other.
        rolling_route_eligible = self._ornith_rolling_route_eligible(
            route_prefix_anchor=route_prefix_anchor, tools=tools, thinking=thinking
        )
        rolling_analysis_eligible = (
            not rolling_route_eligible
            and self._ornith_rolling_analysis_eligible(
                analysis_rolling_anchor=analysis_rolling_anchor, thinking=thinking
            )
        )
        if rolling_route_eligible:
            rolling_route_identity = self._rolling_route_identity(tools=tools)
        elif rolling_analysis_eligible:
            # The STEP turn keeps a checkpoint of its own. The controller
            # renders a STEP as history plus one transient user turn, and a
            # FINISH control turn runs between any two STEPs; under one shared
            # slot that FINISH evicted the STEP checkpoint every time. The
            # strategy id is what selects the slot, and identities compare
            # whole, so a STEP checkpoint can never serve a control turn.
            rolling_route_identity = self._rolling_route_identity(
                tools=tools,
                strategy_id=(
                    ROLLING_STEP_STRATEGY_ID
                    if analysis_step_anchor
                    else ROLLING_ANALYSIS_STRATEGY_ID
                ),
            )
        else:
            rolling_route_identity = None
        rolling_route_eligible = rolling_route_eligible or rolling_analysis_eligible
        # The ANALYSIS lineage checkpoints at the turn boundary, which needs
        # the exact text the renderer appended to open the assistant turn.
        # Only the native bridge reports it; a profile rendered any other way
        # passes None and keeps the whole-prompt capture it has today.
        rolling_boundary_suffix = (
            self._generation_prompt_suffix() if rolling_analysis_eligible else None
        )
        sampler = self._create_required_tool_sampler() if tool_choice == "required" else None
        try:
            return self.complete_prompt(
                prompt,
                **({"sampler_override": sampler} if sampler is not None else {}),
                max_tokens=max_tokens,
                allow_mtp_experimental=allow_mtp,
                thinking=thinking,
                rolling_route_eligible=rolling_route_eligible,
                rolling_route_identity=rolling_route_identity,
                rolling_boundary_suffix=rolling_boundary_suffix,
                rolling_boundary_head=rolling_boundary_head,
                rolling_route_messages=(
                    [dict(message) for message in messages]
                    if rolling_route_identity is not None
                    and rolling_route_identity.strategy_id == ROLLING_ROUTE_STRATEGY_ID
                    else None
                ),
                rolling_route_tools=[dict(tool) for tool in (tools or [])],
                route_anchor_segments=route_anchor_segments,
                qwen_route_anchor_plan=qwen_route_anchor_plan,
                qwen36_shell_tool_anchor_plan=qwen36_shell_tool_anchor_plan,
                final_prefix_segments=final_prefix_segments,
                kv_diag_messages=messages,
                on_progress=on_progress,
                on_token=on_token,
                should_cancel=should_cancel,
                request_timing=request_timing,
            )
        finally:
            if sampler is not None:
                self.lib.lib.llama_sampler_free(sampler)
                self._session.continuation_ready = False

    def complete_chat_text(
        self,
        messages: list[NativeMessage],
        *,
        max_tokens: int = 16,
        stop: tuple[str, ...] = (),
        tool_choice: str = "auto",
        tools: list[dict] | None = None,
        thinking: bool | None = None,
        route_prefix_anchor: bool = False,
        analysis_rolling_anchor: bool = False,
        analysis_step_anchor: bool = False,
        qwen_route_prefix_anchor: bool = False,
        qwen36_shell_tool_prefix_anchor: bool = False,
        allow_mtp_experimental: bool | None = None,
        final_prefix_experiment: bool = False,
        on_progress=None,
        on_token=None,
        should_cancel=None,
    ) -> NativeCompletion:
        thinking = self._thinking_enabled(thinking)
        if tool_choice != "auto" and (thinking or stop):
            raise ValueError("required tool decoding needs thinking off and no stop override")
        result = self._complete_chat_text_once(
            messages,
            max_tokens=max_tokens,
            stop=stop,
            tools=tools,
            **({"tool_choice": tool_choice} if tool_choice != "auto" else {}),
            thinking=thinking,
            route_prefix_anchor=route_prefix_anchor,
            analysis_rolling_anchor=analysis_rolling_anchor,
            analysis_step_anchor=analysis_step_anchor,
            qwen_route_prefix_anchor=qwen_route_prefix_anchor,
            qwen36_shell_tool_prefix_anchor=qwen36_shell_tool_prefix_anchor,
            allow_mtp_experimental=allow_mtp_experimental,
            final_prefix_experiment=final_prefix_experiment,
            on_progress=on_progress,
            on_token=on_token,
            should_cancel=should_cancel,
        )
        latest = result
        extra_budget = max(1, min(max_tokens, 64))
        allow_auto_continuation = tool_choice == "auto" and max_tokens >= 128
        continuation_attempts = 0
        while allow_auto_continuation and self._should_continue_thought_after_completion(
            latest,
            max_tokens=max_tokens if continuation_attempts == 0 else extra_budget,
            thinking=thinking,
            content_override=result.content if continuation_attempts > 0 else None,
        ):
            continuation_chunks: list[str] = []
            continuation = self._continue_chat_text_from_current_context(
                max_tokens=extra_budget,
                stop=stop,
                thinking=thinking,
                on_progress=on_progress,
                on_token=continuation_chunks.append,
                should_cancel=should_cancel,
            )
            if thinking and _looks_like_degenerate_thought_continuation(continuation.content):
                break
            if on_token:
                for chunk in continuation_chunks:
                    on_token(chunk)
            result = _merge_completions(result, continuation)
            latest = continuation
            continuation_attempts += 1
            if continuation_attempts >= 1 or not continuation.content:
                break
        if tool_choice != "auto":
            self._session.continuation_ready = False
        return result

    def complete_artifact_text(
        self,
        messages: list[NativeMessage],
        *,
        max_tokens: int,
        stop: tuple[str, ...] = (),
        on_progress=None,
        on_token=None,
        should_cancel=None,
    ) -> NativeCompletion:
        """Generate literal artifact bytes without applying the tool-call parser."""
        profile = getattr(self, "model_profile", None)
        if getattr(profile, "profile_id", None) == QWEN3_CODER_PROFILE_ID:
            return self._complete_qwen3_coder_artifact_text(
                messages,
                max_tokens=max_tokens,
                stop=stop,
                on_progress=on_progress,
                on_token=on_token,
                should_cancel=should_cancel,
            )
        raw_parts: list[str] = []

        def collect(text: str) -> None:
            raw_parts.append(text)
            if on_token is not None:
                on_token(text)

        timings = self.complete_chat(
            messages,
            max_tokens=max_tokens,
            tools=None,
            thinking=False,
            route_prefix_anchor=False,
            qwen_route_prefix_anchor=False,
            allow_mtp_experimental=False,
            final_prefix_experiment=False,
            on_progress=on_progress,
            on_token=collect,
            should_cancel=should_cancel,
        )
        content = _trim_at_stop("".join(raw_parts), stop)
        completion = NativeCompletion(content=content, timings=timings)
        self._session.continuation_ready = False
        return completion

    def _complete_qwen3_coder_artifact_text(
        self,
        messages: list[NativeMessage],
        *,
        max_tokens: int,
        stop: tuple[str, ...],
        on_progress=None,
        on_token=None,
        should_cancel=None,
    ) -> NativeCompletion:
        request_timing = _RequestTiming.start()
        if stop:
            raise RuntimeError("Qwen3-Coder artifact generation does not accept stop sequences")
        framed_messages = qwen3_coder_artifact_messages(messages)
        rendered = self.apply_chat_template(framed_messages, tools=None, thinking=False)
        prompt = qwen3_coder_artifact_prompt(rendered)
        self._final_prefix_store().mark_unused()
        self._ensure_prompt_cache_mode(f"artifact:{QWEN3_CODER_ARTIFACT_PROTOCOL_ID}")
        raw_parts: list[str] = []
        sampler = self._create_qwen3_coder_artifact_sampler()
        try:
            timings = self.complete_prompt(
                prompt,
                max_tokens=max_tokens,
                allow_mtp_experimental=False,
                thinking=False,
                kv_diag_messages=framed_messages,
                on_progress=on_progress,
                on_token=raw_parts.append,
                should_cancel=should_cancel,
                sampler_override=sampler,
                utf8_errors="strict",
                request_timing=request_timing,
            )
        finally:
            self.lib.lib.llama_sampler_free(sampler)
        content = ""
        if not timings.cancelled and timings.output_tokens < max_tokens:
            content = parse_qwen3_coder_artifact_content("".join(raw_parts))
            if content and on_token is not None:
                on_token(content)
        self._session.continuation_ready = False
        return NativeCompletion(content=content, timings=timings)

    def _create_required_tool_sampler(self):
        rendered = self._active_profile_render or {}
        grammar = rendered.get("grammar")
        if (rendered.get("tool_choice") != "required" or rendered.get("grammar_lazy") is not False
                or not isinstance(grammar, str) or not grammar or not self._vocab):
            raise RuntimeError("required tool grammar unavailable for this render")
        if self.chat_bridge is None:
            raise RuntimeError("required tool bridge unavailable")
        return self.chat_bridge.required_sampler(
            self._vocab, grammar, str(rendered.get("generation_prompt", "")),
        )

    def _create_qwen3_coder_artifact_sampler(self) -> c_void_p:
        if not self._vocab:
            raise RuntimeError("Qwen3-Coder artifact generation requires a loaded vocabulary")
        lib = self.lib.lib
        params = lib.llama_sampler_chain_default_params()
        params.no_perf = False
        sampler = lib.llama_sampler_chain_init(params)
        if not sampler:
            raise RuntimeError("failed to create Qwen3-Coder artifact sampler")
        grammar = lib.llama_sampler_init_grammar(
            self._vocab,
            QWEN3_CODER_ARTIFACT_GRAMMAR.encode("utf-8"),
            b"root",
        )
        if not grammar:
            lib.llama_sampler_free(sampler)
            raise RuntimeError("failed to create Qwen3-Coder artifact grammar")
        lib.llama_sampler_chain_add(sampler, grammar)
        greedy = lib.llama_sampler_init_greedy()
        if not greedy:
            lib.llama_sampler_free(sampler)
            raise RuntimeError("failed to create Qwen3-Coder artifact greedy sampler")
        lib.llama_sampler_chain_add(sampler, greedy)
        return c_void_p(sampler)

    def _complete_chat_text_once(
        self,
        messages: list[NativeMessage],
        *,
        max_tokens: int,
        stop: tuple[str, ...],
        tool_choice: str = "auto",
        tools: list[dict] | None,
        thinking: bool,
        route_prefix_anchor: bool = False,
        analysis_rolling_anchor: bool = False,
        analysis_step_anchor: bool = False,
        qwen_route_prefix_anchor: bool = False,
        qwen36_shell_tool_prefix_anchor: bool = False,
        allow_mtp_experimental: bool | None = None,
        final_prefix_experiment: bool = False,
        on_progress=None,
        on_token=None,
        should_cancel=None,
    ) -> NativeCompletion:
        profile = getattr(self, "model_profile", None)
        if profile is not None and profile.uses_native_chat_bridge:
            return self._complete_profile_chat_text_once(
                messages,
                max_tokens=max_tokens,
                stop=stop,
                tools=tools,
                **({"tool_choice": tool_choice} if tool_choice != "auto" else {}),
                thinking=thinking,
                route_prefix_anchor=route_prefix_anchor,
                analysis_rolling_anchor=analysis_rolling_anchor,
                analysis_step_anchor=analysis_step_anchor,
                qwen_route_prefix_anchor=qwen_route_prefix_anchor,
                qwen36_shell_tool_prefix_anchor=qwen36_shell_tool_prefix_anchor,
                allow_mtp_experimental=allow_mtp_experimental,
                final_prefix_experiment=final_prefix_experiment,
                on_progress=on_progress,
                on_token=on_token,
                should_cancel=should_cancel,
            )
        if tool_choice != "auto":
            raise RuntimeError("required tool decoding needs a native chat bridge profile")
        parts: list[str] = []
        channel_filter = None if thinking else _ControlChannelStreamFilter()
        thought_label_filter = None if thinking else _LeadingThoughtLabelFilter()
        stop_filter = _StopSequenceStreamFilter(stop, emit=parts.append) if stop else None

        def collect(text: str) -> None:
            if channel_filter is None:
                visible_chunks = [text]
            else:
                visible_chunks = channel_filter.write(text)
            if thought_label_filter is not None:
                normalized_chunks: list[str] = []
                for visible_text in visible_chunks:
                    normalized_chunks.extend(thought_label_filter.write(visible_text))
                visible_chunks = normalized_chunks
            for visible_text in visible_chunks:
                if stop_filter:
                    for delta in stop_filter.write(visible_text):
                        if on_token:
                            on_token(delta)
                    if stop_filter.stopped:
                        self.cancel()
                    continue
                parts.append(visible_text)
                if on_token:
                    on_token(visible_text)
            if stop_filter and stop_filter.stopped:
                self.cancel()
                return

        def flush_filters() -> None:
            if channel_filter is None:
                visible_chunks = []
            else:
                visible_chunks = channel_filter.finish()
            if thought_label_filter is not None:
                normalized_chunks: list[str] = []
                for visible_text in visible_chunks:
                    normalized_chunks.extend(thought_label_filter.write(visible_text))
                normalized_chunks.extend(thought_label_filter.finish())
                visible_chunks = normalized_chunks
            for visible_text in visible_chunks:
                if stop_filter:
                    for delta in stop_filter.write(visible_text):
                        if on_token:
                            on_token(delta)
                    continue
                parts.append(visible_text)
                if on_token:
                    on_token(visible_text)
            if stop_filter:
                for delta in stop_filter.finish():
                    if on_token:
                        on_token(delta)

        timings = self.complete_chat(
            messages,
            max_tokens=max_tokens,
            tools=tools,
            thinking=thinking,
            route_prefix_anchor=route_prefix_anchor,
            analysis_rolling_anchor=analysis_rolling_anchor,
            analysis_step_anchor=analysis_step_anchor,
            qwen_route_prefix_anchor=qwen_route_prefix_anchor,
            qwen36_shell_tool_prefix_anchor=qwen36_shell_tool_prefix_anchor,
            allow_mtp_experimental=allow_mtp_experimental,
            final_prefix_experiment=final_prefix_experiment,
            on_progress=on_progress,
            on_token=collect,
            should_cancel=should_cancel,
        )
        flush_filters()
        content = _trim_at_stop("".join(parts), stop)
        if not thinking:
            content = _strip_reasoning_preamble(content)
        completion = NativeCompletion(content=content, timings=timings, stopped_by_stop=bool(stop_filter and stop_filter.stopped))
        self._session.continuation_ready = _can_continue_from_completion(completion, thinking=thinking)
        return completion

    def _complete_profile_chat_text_once(
        self,
        messages: list[NativeMessage],
        *,
        max_tokens: int,
        stop: tuple[str, ...],
        tool_choice: str = "auto",
        tools: list[dict] | None,
        thinking: bool,
        route_prefix_anchor: bool,
        qwen_route_prefix_anchor: bool,
        qwen36_shell_tool_prefix_anchor: bool,
        allow_mtp_experimental: bool | None,
        final_prefix_experiment: bool,
        analysis_rolling_anchor: bool = False,
        analysis_step_anchor: bool = False,
        on_progress=None,
        on_token=None,
        should_cancel=None,
    ) -> NativeCompletion:
        raw_parts: list[str] = []
        visible_parts: list[str] = []
        emitted_content = ""
        stop_filter = _StopSequenceStreamFilter(stop, emit=visible_parts.append) if stop else None

        def emit_visible(delta: str) -> None:
            if not delta:
                return
            if stop_filter is not None:
                for emitted in stop_filter.write(delta):
                    if on_token:
                        on_token(emitted)
                if stop_filter.stopped:
                    self.cancel()
                return
            visible_parts.append(delta)
            if on_token:
                on_token(delta)

        def collect(raw: str) -> None:
            nonlocal emitted_content
            raw_parts.append(raw)
            if tools:
                return
            try:
                parsed = self._parse_profile_output("".join(raw_parts), partial=True)
            except RuntimeError:
                return
            if not parsed.content.startswith(emitted_content):
                return
            delta = parsed.content[len(emitted_content) :]
            emitted_content = parsed.content
            emit_visible(delta)

        timings = self.complete_chat(
            messages,
            max_tokens=max_tokens,
            tools=tools,
            **({"tool_choice": tool_choice} if tool_choice != "auto" else {}),
            thinking=thinking,
            route_prefix_anchor=route_prefix_anchor,
            analysis_rolling_anchor=analysis_rolling_anchor,
            analysis_step_anchor=analysis_step_anchor,
            qwen_route_prefix_anchor=qwen_route_prefix_anchor,
            qwen36_shell_tool_prefix_anchor=qwen36_shell_tool_prefix_anchor,
            allow_mtp_experimental=allow_mtp_experimental,
            final_prefix_experiment=final_prefix_experiment,
            on_progress=on_progress,
            on_token=collect,
            should_cancel=should_cancel,
        )
        raw_content = "".join(raw_parts)
        final_parse_error = None
        try:
            parsed = self._parse_profile_output(raw_content, partial=False)
        except RuntimeError as exc:
            if not timings.cancelled and timings.output_tokens < max_tokens:
                # Strict finalization now rejects cases formerly mapped to an
                # empty message. Preserve only the existing lossless FINISH
                # parameter-order recovery below; all other failures propagate.
                final_parse_error = exc
                parsed = _ProfileParsedOutput("", "", ())
            else:
                parsed = self._parse_profile_output(raw_content, partial=True)

        if (
            not timings.cancelled
            and timings.output_tokens < max_tokens
            and not parsed.content
            and not parsed.reasoning_content
            and not parsed.tool_calls
            and getattr(getattr(self, "model_profile", None), "tool_call_protocol", None) == "qwen3.6-xml"
        ):
            reordered = reorder_finish_parameters(raw_content, tools)
            if reordered is not None:
                wire, expected = reordered
                try:
                    candidate = self._parse_profile_output(wire, partial=False)
                except RuntimeError:
                    pass
                else:
                    if (not candidate.content and not candidate.reasoning_content
                            and exact_finish_arguments(candidate.tool_calls, expected)):
                        parsed = candidate
                        final_parse_error = None

        if final_parse_error is not None:
            raise final_parse_error

        if (not tools or not parsed.tool_calls) and parsed.content.startswith(emitted_content):
            emit_visible(parsed.content[len(emitted_content) :])
        if stop_filter is not None:
            for emitted in stop_filter.finish():
                if on_token:
                    on_token(emitted)

        content = _trim_at_stop(parsed.content, stop)
        self._profile_last_raw_output = raw_content
        self._profile_last_parsed_content = content
        completion = NativeCompletion(
            content=content,
            timings=timings,
            stopped_by_stop=bool(stop_filter and stop_filter.stopped),
            reasoning_content=parsed.reasoning_content,
            reasoning_tokens=self._content_token_count(parsed.reasoning_content),
            tool_calls=tuple(parsed.tool_calls),
        )
        self._session.continuation_ready = _can_continue_from_completion(completion, thinking=False)
        return completion

    def _continue_chat_text_from_current_context(
        self,
        *,
        max_tokens: int,
        stop: tuple[str, ...],
        thinking: bool,
        on_progress=None,
        on_token=None,
        should_cancel=None,
    ) -> NativeCompletion:
        profile = getattr(self, "model_profile", None)
        if profile is not None and profile.uses_native_chat_bridge:
            return self._continue_profile_chat_text_from_current_context(
                max_tokens=max_tokens,
                stop=stop,
                on_progress=on_progress,
                on_token=on_token,
                should_cancel=should_cancel,
            )
        parts: list[str] = []
        stop_filter = _StopSequenceStreamFilter(stop, emit=parts.append) if stop else None

        def collect(text: str) -> None:
            visible_text = text
            if stop_filter:
                for delta in stop_filter.write(visible_text):
                    if on_token:
                        on_token(delta)
                if stop_filter.stopped:
                    self.cancel()
                return
            parts.append(visible_text)
            if on_token:
                on_token(visible_text)

        timings = self._continue_generation_from_current_context(
            max_tokens=max_tokens,
            on_progress=on_progress,
            on_token=collect,
            should_cancel=should_cancel,
        )
        if stop_filter:
            for delta in stop_filter.finish():
                if on_token:
                    on_token(delta)
        content = _trim_at_stop("".join(parts), stop)
        if not thinking:
            content = _strip_reasoning_preamble(content)
        return NativeCompletion(content=content, timings=timings, stopped_by_stop=bool(stop_filter and stop_filter.stopped))

    def _continue_profile_chat_text_from_current_context(
        self,
        *,
        max_tokens: int,
        stop: tuple[str, ...],
        on_progress=None,
        on_token=None,
        should_cancel=None,
    ) -> NativeCompletion:
        raw_parts: list[str] = []
        timings = self._continue_generation_from_current_context(
            max_tokens=max_tokens,
            on_progress=on_progress,
            on_token=raw_parts.append,
            should_cancel=should_cancel,
        )
        raw_content = self._profile_last_raw_output + "".join(raw_parts)
        try:
            parsed = self._parse_profile_output(raw_content, partial=False)
        except RuntimeError:
            if not timings.cancelled and timings.output_tokens < max_tokens:
                raise
            parsed = self._parse_profile_output(raw_content, partial=True)
        prior_content = self._profile_last_parsed_content
        if not parsed.content.startswith(prior_content):
            raise RuntimeError("Qwen continuation changed previously parsed visible content")
        content = _trim_at_stop(parsed.content[len(prior_content) :], stop)
        if on_token and content:
            on_token(content)
        self._profile_last_raw_output = raw_content
        self._profile_last_parsed_content = parsed.content
        completion = NativeCompletion(
            content=content,
            timings=timings,
            stopped_by_stop=content != parsed.content[len(prior_content) :],
            reasoning_content=parsed.reasoning_content,
            reasoning_tokens=self._content_token_count(parsed.reasoning_content),
            tool_calls=tuple(parsed.tool_calls),
        )
        self._session.continuation_ready = _can_continue_from_completion(completion, thinking=False)
        return completion

    def continue_chat_text_current_context(
        self,
        *,
        max_tokens: int = 16,
        stop: tuple[str, ...] = (),
        thinking: bool | None = None,
        on_progress=None,
        on_token=None,
        should_cancel=None,
    ) -> NativeCompletion:
        thinking = self._thinking_enabled(thinking)
        return self._continue_chat_text_from_current_context(
            max_tokens=max_tokens,
            stop=stop,
            thinking=thinking,
            on_progress=on_progress,
            on_token=on_token,
            should_cancel=should_cancel,
        )

    def _complete_prompt_multimodal(
        self,
        prompt: str,
        *,
        media_payloads: list[bytes],
        max_tokens: int = 16,
        thinking: bool | None = None,
        on_progress=None,
        on_token=None,
        should_cancel=None,
        request_timing: _RequestTiming | None = None,
    ) -> NativeTimings:
        request_timing = request_timing or _RequestTiming.start()
        thinking = self._thinking_enabled(thinking)
        if not self._session.ctx_tgt or not self._session.sampler or not self._mtmd_ctx or self.mtmd is None:
            raise RuntimeError("native multimodal client not loaded")

        lib = self.lib.lib
        mtmd = self.mtmd.lib
        self._session.cached_prompt_tokens.clear()
        # The multimodal path wipes KV and prefills image chunks, for which no
        # token-id-exact record exists. Identity stays empty for this turn.
        self._invalidate_committed_sequence()
        mem = lib.llama_get_memory(self._session.ctx_tgt)
        if mem:
            lib.llama_memory_clear(mem, True)

        bitmap_buffers: list[object] = []
        bitmaps: list[c_void_p] = []
        for payload in media_payloads:
            buf = (c_ubyte * len(payload)).from_buffer_copy(payload)
            bitmap_buffers.append(buf)
            bitmap = mtmd.orbit_mtmd_bitmap_init_from_buf(self._mtmd_ctx, buf, len(payload), False)
            if not bitmap:
                raise RuntimeError("failed to decode multimodal input")
            bitmaps.append(bitmap)

        chunks = mtmd.orbit_mtmd_chunks_create()
        if not chunks:
            for bitmap in bitmaps:
                mtmd.orbit_mtmd_bitmap_free(bitmap)
            raise RuntimeError("failed to allocate multimodal chunks")

        try:
            prompt_bytes = prompt.encode()
            bitmap_array = (c_void_p * len(bitmaps))(*bitmaps) if bitmaps else None
            rc = mtmd.orbit_mtmd_tokenize(
                self._mtmd_ctx,
                chunks,
                prompt_bytes,
                len(prompt_bytes),
                True,
                True,
                bitmap_array,
                len(bitmaps),
            )
            if rc != 0:
                raise RuntimeError("failed to tokenize multimodal prompt")

            total_tokens = int(mtmd.orbit_mtmd_chunks_token_count(chunks))
            processed_tokens = 0
            n_chunks = int(mtmd.orbit_mtmd_chunks_size(chunks))
            n_past = llama_pos(0)
            pf_start = lib.llama_time_us()
            if on_progress:
                on_progress(
                    _measured_progress(
                        "prefill",
                        0,
                        total_tokens,
                        elapsed_us=0,
                        evaluated_current=0,
                        evaluated_total=total_tokens,
                        cached_tokens=0,
                    )
                )
            for idx in range(n_chunks):
                if should_cancel and should_cancel():
                    self.cancel()
                    break
                chunk = mtmd.orbit_mtmd_chunks_get(chunks, idx)
                new_n_past = llama_pos(0)
                rc = mtmd.orbit_mtmd_eval_chunk(
                    self._mtmd_ctx,
                    self._session.ctx_tgt,
                    chunk,
                    n_past,
                    0,
                    self._multimodal_chunk_batch_size(),
                    idx == (n_chunks - 1),
                    byref(new_n_past),
                )
                if rc != 0:
                    raise RuntimeError(f"multimodal prefill failed: {rc}")
                n_past = new_n_past
                processed_tokens += int(mtmd.orbit_mtmd_chunk_token_count(chunk))
                if on_progress:
                    current = min(processed_tokens, total_tokens)
                    on_progress(
                        _measured_progress(
                            "prefill",
                            current,
                            total_tokens,
                            elapsed_us=lib.llama_time_us() - pf_start,
                            evaluated_current=current,
                            evaluated_total=total_tokens,
                            cached_tokens=0,
                        )
                    )
            pf_ms = (lib.llama_time_us() - pf_start) / 1000.0
            if self.cancel_event.is_set():
                return NativeTimings(
                    prompt_tokens=total_tokens,
                    output_tokens=0,
                    reused_prompt_tokens=0,
                    evaluated_prompt_tokens=total_tokens,
                    prefill_ms=pf_ms,
                    generation_ms=0.0,
                    cancelled=True,
                )

            generated, gen_ms, cancelled = self._generate_from_current_context(
                max_tokens=max_tokens,
                on_progress=on_progress,
                on_token=on_token,
                should_cancel=should_cancel,
                request_timing=request_timing,
            )
            return NativeTimings(
                prompt_tokens=total_tokens,
                output_tokens=generated,
                reused_prompt_tokens=0,
                evaluated_prompt_tokens=total_tokens,
                prefill_ms=pf_ms,
                generation_ms=gen_ms,
                cancelled=cancelled,
                backend_ttft_ms=request_timing.backend_ttft_ms(),
            )
        finally:
            mtmd.orbit_mtmd_chunks_free(chunks)
            for bitmap in bitmaps:
                mtmd.orbit_mtmd_bitmap_free(bitmap)

    def _multimodal_chunk_batch_size(self) -> int:
        return max(1, min(self.config.batch_size, self.config.ubatch_size))

    def _thinking_enabled(self, thinking: bool | None) -> bool:
        enabled = self.config.thinking if thinking is None else thinking
        profile = getattr(self, "model_profile", None)
        if enabled and profile is not None and profile.verified and not profile.thinking_supported:
            raise RuntimeError(f"thinking is unsupported by model profile {profile.profile_id}")
        return enabled

    def _should_continue_thought_after_completion(
        self,
        result: NativeCompletion,
        *,
        max_tokens: int,
        thinking: bool,
        content_override: str | None = None,
    ) -> bool:
        if not thinking or result.stopped_by_stop or result.timings.cancelled:
            return False
        content_to_check = result.content if content_override is None else content_override
        if not _has_open_thought_channel(content_to_check):
            return False
        threshold = self._last_completion_generation_cap if self._last_completion_used_mtp else max_tokens
        if threshold <= 0:
            threshold = max_tokens
        return result.timings.output_tokens >= threshold

    def complete_prompt(
        self,
        prompt: str,
        *,
        max_tokens: int = 16,
        allow_mtp_experimental: bool = True,
        thinking: bool | None = None,
        route_anchor_segments: RoutePromptSegments | None = None,
        qwen_route_anchor_plan: _QwenRouteAnchorRuntimePlan | None = None,
        qwen36_shell_tool_anchor_plan: _Qwen36ShellToolAnchorRuntimePlan | None = None,
        final_prefix_segments: RoutePromptSegments | None = None,
        rolling_route_eligible: bool = False,
        rolling_route_identity: RollingRouteIdentity | None = None,
        rolling_boundary_suffix: str | None = None,
        rolling_boundary_head: str | None = None,
        rolling_route_messages: list[NativeMessage] | None = None,
        rolling_route_tools: list[dict] | None = None,
        kv_diag_messages: list[NativeMessage] | None = None,
        on_progress=None,
        on_token=None,
        should_cancel=None,
        sampler_override=None,
        utf8_errors: str = "replace",
        request_timing: _RequestTiming | None = None,
    ) -> NativeTimings:
        request_timing = request_timing or _RequestTiming.start()
        thinking = self._thinking_enabled(thinking)
        self.reset_cancel()
        self._session.in_flight = True
        try:
            if allow_mtp_experimental and thinking:
                self.mtp_fallback_reason = "thinking-mode"
                self.last_mtp_completion = MtpCompletionResult(
                    enabled=self.config.use_mtp_experimental,
                    success=False,
                    error="thinking-mode",
                )
            if allow_mtp_experimental and not thinking:
                if should_cancel and should_cancel():
                    self.cancel()
                else:
                    mtp_result = self._try_complete_with_mtp_experimental(
                        prompt,
                        max_tokens=max_tokens,
                        thinking=thinking,
                        on_progress=on_progress,
                        on_token=on_token,
                        request_timing=request_timing,
                    )
                    if mtp_result is not None:
                        self._last_completion_used_mtp = True
                        self._session.last_metrics = mtp_result
                        self._session.continuation_ready = False
                        return mtp_result
            self._last_completion_used_mtp = False
            self._last_completion_generation_cap = max_tokens
            auto_prefill = sampler_override is None and self._inkling_auto_prefill_eligible(thinking, kv_diag_messages)
            aligned_reuse = (self._aligned_prefix_eligible(thinking=thinking)
                             or (auto_prefill and aligned_prefix_enabled()))
            if not aligned_reuse:
                self._invalidate_aligned_prefix("ineligible")
            timings = self._complete_prompt_standard(
                prompt,
                max_tokens=max_tokens,
                rolling_route_eligible=rolling_route_eligible,
                rolling_route_identity=rolling_route_identity,
                rolling_boundary_suffix=rolling_boundary_suffix,
                rolling_boundary_head=rolling_boundary_head,
                rolling_route_messages=rolling_route_messages,
                rolling_route_tools=rolling_route_tools,
                route_anchor_segments=route_anchor_segments,
                qwen_route_anchor_plan=qwen_route_anchor_plan,
                qwen36_shell_tool_anchor_plan=qwen36_shell_tool_anchor_plan,
                final_prefix_segments=final_prefix_segments,
                kv_diag_messages=kv_diag_messages,
                on_progress=on_progress,
                on_token=on_token,
                should_cancel=should_cancel,
                sampler_override=sampler_override,
                utf8_errors=utf8_errors,
                request_timing=request_timing,
                **({"aligned_prefix_reuse": True} if aligned_reuse else {}),
                **({"inkling_auto_prefill": True} if auto_prefill and self.paths.accelerator == "cpu" else {}),
            )
            if timings.cancelled:
                self._invalidate_aligned_prefix("cancelled")
            self._session.last_metrics = timings
            self._session.continuation_ready = _can_continue_from_timings(timings)
            if final_prefix_segments is not None and timings.cancelled:
                self._invalidate_final_prefix("cancelled")
            if qwen_route_anchor_plan is not None and timings.cancelled:
                self._invalidate_qwen_route_prefix("cancelled", profile_id=qwen_route_anchor_plan.profile_id)
            if qwen_route_anchor_plan is None and timings.cancelled:
                self._invalidate_coder_route_prefix_after_failed_completion("cancelled")
            return timings
        except Exception:
            self._invalidate_aligned_prefix("completion_error")
            # KV may hold a partially decoded prompt matching neither the
            # previous nor the new sequence: identity is no longer provable.
            self._invalidate_committed_sequence()
            if final_prefix_segments is not None:
                self._invalidate_final_prefix("completion_error")
            if qwen_route_anchor_plan is not None:
                self._invalidate_qwen_route_prefix("completion_error", profile_id=qwen_route_anchor_plan.profile_id)
            else:
                self._invalidate_coder_route_prefix_after_failed_completion(
                    "completion_error"
                )
            if qwen36_shell_tool_anchor_plan is not None:
                self._invalidate_qwen36_shell_tool_prefix("completion_error")
            raise
        finally:
            self._session.in_flight = False

    def _try_complete_with_mtp_experimental(
        self,
        prompt: str,
        *,
        max_tokens: int,
        thinking: bool | None = None,
        on_progress=None,
        on_token=None,
        request_timing: _RequestTiming | None = None,
    ) -> NativeTimings | None:
        # Historically this invalidated committed identity unconditionally,
        # because the shim destroyed target KV on every completion and a recorded
        # identity could not describe resident memory. With the persistent pair
        # that premise no longer always holds: on a trusted resident path the
        # target KV, the draft KV and pending_h all survive.
        #
        # Identity is therefore kept long enough to test the strict prefix, and
        # the decision to publish or drop it is deferred to the exit, where the
        # backend reports whether the pair is physically canonical. Publication
        # is driven by proven physical state, never by the fact that MTP ran.
        committed_at_entry = list(
            getattr(self._session, "committed_sequence_tokens", None) or []
        )
        request_timing = request_timing or _RequestTiming.start()
        thinking = self._thinking_enabled(thinking)
        # Whether MTP decoding may RUN is a property of the constructed
        # session, not of registry metadata. `profile.mtp_supported` and
        # `paths.mtp_available` both describe the EXTERNAL-DRAFT world -- a
        # profile that participates in it, and a declared draft GGUF -- and are
        # both False for a single-GGUF self-MTP artifact.
        #
        # Gating execution on them meant a correctly constructed self-MTP
        # session reported `mtp_enabled=True` while every completion silently
        # decoded normally: drafted 0, accepted 0, on the real artifact. So the
        # metadata gates are skipped once a self-MTP session actually exists,
        # and the runtime check below remains the single source of truth for
        # both architectures.
        runtime = self._persistent_mtp_runtime
        self_mtp_session = runtime is not None and getattr(runtime, "self_mtp", False)
        profile = getattr(self, "model_profile", None)
        if not self_mtp_session and profile is not None and not profile.mtp_supported:
            self.mtp_fallback_reason = "model_profile_mtp_unsupported"
            self.last_mtp_completion = MtpCompletionResult(enabled=False, success=False, error=self.mtp_fallback_reason)
            return None
        if thinking:
            self.mtp_fallback_reason = "thinking-mode"
            self.last_mtp_completion = MtpCompletionResult(enabled=self.config.use_mtp_experimental, success=False, error="thinking-mode")
            return None
        if not self.config.use_mtp_experimental:
            self.last_mtp_completion = MtpCompletionResult(enabled=False, success=False, error=None)
            return None
        # Same reasoning: a declared draft artifact is how an EXTERNAL-DRAFT
        # session gets built, never a statement about whether this client has
        # one. A self-MTP session needs no draft file at all.
        if not self_mtp_session and not self.paths.mtp_available:
            self.mtp_fallback_reason = self.paths.fallback_reason or "draft-mtp-unavailable"
            self.last_mtp_completion = MtpCompletionResult(enabled=True, success=False, error=self.mtp_fallback_reason)
            return None
        if self.cancel_event.is_set():
            self.mtp_fallback_reason = "cancelled"
            self.last_mtp_completion = MtpCompletionResult(enabled=True, success=False, error="cancelled")
            return None
        if self._persistent_mtp_runtime is None or not self._session.mtp_enabled or not self._session.ctx_tgt:
            self.mtp_fallback_reason = self._session.mtp_failure_reason or "persistent-mtp-uninitialized"
            self.last_mtp_completion = MtpCompletionResult(enabled=True, success=False, error=self.mtp_fallback_reason)
            return None

        mtp_prompt = _prepare_mtp_prompt(
            prompt, thinking=thinking, profile=getattr(self, "model_profile", None)
        )
        # Semantic eligibility is decided here, in the runtime, from the token
        # identity the runtime owns. The backend re-proves physical compatibility
        # independently and may still refuse; neither side trusts the other's
        # word. Strict equality only -- no longest-common-prefix, no retokenized
        # approximation -- and a STRICT PROPER prefix, so a fresh target decode
        # always precedes sampling (Defect A).
        resident_prefix_len = self._resident_prefix_len_for_mtp(
            mtp_prompt, committed_at_entry
        )
        # The reset frees the speculative implementation (destroying pending_h),
        # clears draft KV and poisons pair trust. Running it unconditionally would
        # destroy, on every turn, exactly the pair a resident claim depends on --
        # making resident reuse structurally unreachable no matter what the
        # backend does. So it is skipped when this turn carries a claim.
        #
        # This does not weaken anything: skipping the reset only PROPOSES reuse.
        # The backend still re-proves target frontier, draft frontier, pending_h
        # alignment and context identity before admitting the claim, and refuses
        # to a full replay if any term fails. A claim of 0 keeps the old
        # behaviour exactly.
        if resident_prefix_len <= 0:
            try:
                runtime = reset_persistent_mtp_session(
                    llama_root=self.paths.llama_root,
                    paths=self.paths,
                    runtime=self._persistent_mtp_runtime,
                    ctx_tgt=self._session.ctx_tgt,
                )
            except Exception as exc:
                self.mtp_fallback_reason = str(exc) or "persistent-mtp-reset-failed"
                self.last_mtp_completion = MtpCompletionResult(enabled=True, success=False, error=self.mtp_fallback_reason)
                self._mtp_lifecycle_owner().record_failure(
                    self.mtp_fallback_reason, disable=True
                )
                return None
        else:
            runtime = self._persistent_mtp_runtime
        # attach, not publish: readiness is decided by the outcome below, and
        # the runtime may be the one already in use.
        self._mtp_lifecycle_owner().attach(runtime)
        streamed_parts: list[str] = []
        generation_cap = max(1, max_tokens)
        self._last_completion_generation_cap = generation_cap

        def collect_mtp_token(text: str) -> None:
            if request_timing.first_generated_ns is None:
                request_timing.mark_first_generated()
            streamed_parts.append(text)
            if on_token is not None:
                on_token(text)

        result = run_persistent_mtp_completion(
            llama_root=self.paths.llama_root,
            paths=self.paths,
            runtime=self._persistent_mtp_runtime,
            ctx_tgt=self._session.ctx_tgt,
            prompt=mtp_prompt,
            max_tokens=generation_cap,
            resident_prefix_len=resident_prefix_len,
            on_token=collect_mtp_token if on_token is not None else None,
            on_progress=lambda phase, current, total: self._handle_mtp_progress(
                phase,
                current,
                total,
                request_timing=request_timing,
                on_progress=on_progress,
            ),
        )
        if result.success and result.content and not thinking:
            result = replace(result, content=_strip_control_channels(result.content))
        self.last_mtp_completion = result
        # Publication is keyed to the backend's canonical-pair verdict, captured
        # at completion time. A completion that reused resident state but ended
        # poisoned must NOT publish, and a cold completion that ended canonical
        # MUST publish -- otherwise resident reuse could never bootstrap. The two
        # facts are distinct and are never substituted for one another.
        self._publish_mtp_committed_identity(result, mtp_prompt)
        if not result.success:
            if self.cancel_event.is_set():
                self.mtp_fallback_reason = "cancelled"
                self.last_mtp_completion = MtpCompletionResult(enabled=True, success=False, error="cancelled")
                try:
                    runtime = reset_persistent_mtp_session(
                        llama_root=self.paths.llama_root,
                        paths=self.paths,
                        runtime=self._persistent_mtp_runtime,
                        ctx_tgt=self._session.ctx_tgt,
                    )
                except Exception as exc:
                    self._mtp_lifecycle_owner().record_failure(
                        str(exc) or "persistent-mtp-reset-failed-after-cancel",
                        disable=True,
                    )
                    return None
                self._mtp_lifecycle_owner().publish(
                    runtime, clear_failure_reason=True
                )
                return None
            self.mtp_fallback_reason = result.error or "mtp-experimental-failed"
            self._mtp_lifecycle_owner().record_failure(
                self.mtp_fallback_reason, disable=True
            )
            return None
        self.mtp_fallback_reason = None
        self._mtp_lifecycle_owner().mark_ready()
        if result.content and on_token and not streamed_parts:
            on_token(result.content)
        prompt_token_list = self.tokenize(mtp_prompt) if self._vocab else []
        prompt_tokens = len(prompt_token_list)
        reused_prompt_tokens = 0
        max_common = min(len(prompt_token_list), len(self._session.cached_prompt_tokens))
        while reused_prompt_tokens < max_common and prompt_token_list[reused_prompt_tokens] == self._session.cached_prompt_tokens[reused_prompt_tokens]:
            reused_prompt_tokens += 1
        if prompt_token_list:
            reused_prompt_tokens = min(reused_prompt_tokens, len(prompt_token_list) - 1)
        self._session.cached_prompt_tokens = list(prompt_token_list)
        return NativeTimings(
            prompt_tokens=prompt_tokens,
            output_tokens=result.output_tokens,
            reused_prompt_tokens=reused_prompt_tokens,
            evaluated_prompt_tokens=max(0, prompt_tokens - reused_prompt_tokens),
            prefill_ms=0.0,
            generation_ms=result.elapsed_ms or 0.0,
            cancelled=False,
            backend_ttft_ms=request_timing.backend_ttft_ms(),
        )

    @staticmethod
    def _handle_mtp_progress(
        phase: int,
        current: int,
        total: int,
        *,
        request_timing: _RequestTiming,
        on_progress=None,
    ) -> None:
        if phase == 1 and current > 0 and request_timing.first_generated_ns is None:
            request_timing.mark_first_generated()
        if on_progress is not None:
            on_progress(NativeProgress("prefill" if phase == 0 else "generation", current, total))

    def _complete_prompt_standard(
        self,
        prompt: str,
        *,
        max_tokens: int = 16,
        aligned_prefix_reuse: bool = False,
        inkling_auto_prefill: bool = False,
        route_anchor_segments: RoutePromptSegments | None = None,
        qwen_route_anchor_plan: _QwenRouteAnchorRuntimePlan | None = None,
        qwen36_shell_tool_anchor_plan: _Qwen36ShellToolAnchorRuntimePlan | None = None,
        final_prefix_segments: RoutePromptSegments | None = None,
        rolling_route_eligible: bool = False,
        rolling_route_identity: RollingRouteIdentity | None = None,
        rolling_boundary_suffix: str | None = None,
        rolling_boundary_head: str | None = None,
        rolling_route_messages: list[NativeMessage] | None = None,
        rolling_route_tools: list[dict] | None = None,
        kv_diag_messages: list[NativeMessage] | None = None,
        on_progress=None,
        on_token=None,
        should_cancel=None,
        sampler_override=None,
        utf8_errors: str = "replace",
        request_timing: _RequestTiming | None = None,
    ) -> NativeTimings:
        request_timing = request_timing or _RequestTiming.start()
        if not self._session.ctx_tgt or not self._vocab or not self._session.sampler:
            raise RuntimeError("native client not loaded")

        lib = self.lib.lib
        prompt_tokens = self.tokenize(prompt)
        n_prompt = len(prompt_tokens)
        if not prompt_tokens:
            raise RuntimeError("failed to count prompt tokens")
        reasoning_frame = None
        if kv_diag_messages and sampler_override is None and current_reasoning_effort() == "none":
            from .document_reasoning import budget_for_prompt

            reasoning_frame = budget_for_prompt(self, kv_diag_messages, prompt_tokens)

        previous_prompt_tokens = list(self._session.cached_prompt_tokens)
        pf_start = lib.llama_time_us()
        anchor_plan = self._route_anchor_plan(prompt, prompt_tokens, route_anchor_segments)
        if qwen_route_anchor_plan is not None and prompt_tokens[: len(qwen_route_anchor_plan.prefix_tokens)] != qwen_route_anchor_plan.prefix_tokens:
            # The plan knows which lineage it belongs to; without this the
            # counter lands on whichever profile the model happens to be,
            # which is the CHAT lineage even for an analysis call.
            self._record_qwen_route_prefix_fallback(
                "production_prefix_changed", profile_id=qwen_route_anchor_plan.profile_id
            )
            qwen_route_anchor_plan = None
        if (
            qwen36_shell_tool_anchor_plan is not None
            and prompt_tokens[: len(qwen36_shell_tool_anchor_plan.prefix_tokens)]
            != qwen36_shell_tool_anchor_plan.prefix_tokens
        ):
            self._record_qwen36_shell_tool_prefix_fallback("production_prefix_changed")
            qwen36_shell_tool_anchor_plan = None
        final_plan = self._final_prefix_plan(prompt, prompt_tokens, final_prefix_segments)
        aligned_identity = None
        if aligned_prefix_reuse and all(plan is None for plan in (
            final_plan, qwen_route_anchor_plan, qwen36_shell_tool_anchor_plan, anchor_plan,
        )) and not rolling_route_eligible:
            try:
                aligned_identity = self._aligned_prefix_identity()
            except Exception:
                self._invalidate_aligned_prefix("identity_unavailable")
        aligned_prefix_reuse = aligned_identity is not None
        aligned_cache = self._aligned_prefix_store() if aligned_prefix_reuse else None
        anchor_metadata: dict[str, object] | None = None
        processed_start = 0
        if qwen_route_anchor_plan is not None and self._rolling_outranks_route_prefix(
            prompt_tokens,
            rolling_route_eligible=rolling_route_eligible,
            rolling_route_identity=rolling_route_identity,
        ):
            qwen_route_anchor_plan = None

        if final_plan is not None:
            processed_start, reused = self._prepare_memory_with_final_prefix(final_plan, prompt_tokens)
        elif qwen_route_anchor_plan is not None:
            # A queued disconnected request may have had its cancel event
            # cleared at request start. Recheck the caller's latched callback
            # during Qwen38's lazy capture, just as cold prefill does.
            cancel_kwargs = (
                {"should_cancel": should_cancel}
                if qwen_route_anchor_plan.profile_id == QWEN38_FLASH_NEXT_PROFILE_ID else {}
            )
            processed_start, reused = self._prepare_memory_with_qwen_route_anchor(
                qwen_route_anchor_plan, **cancel_kwargs
            )
        elif qwen36_shell_tool_anchor_plan is not None:
            processed_start, reused = self._prepare_memory_with_qwen36_shell_tool_anchor(
                qwen36_shell_tool_anchor_plan
            )
        elif rolling_route_eligible and rolling_route_identity is not None:
            self._rolling_route_identity_cache = rolling_route_identity
            reused = self._prepare_memory_with_ornith_rolling_route_anchor(prompt_tokens)
        elif aligned_prefix_reuse:
            reused = self._prepare_memory_with_aligned_prefix(prompt_tokens, aligned_identity)
        elif anchor_plan is None:
            reused = self._prepare_memory_for_prompt(prompt_tokens)
        else:
            processed_start, reused, anchor_metadata = self._prepare_memory_with_route_anchor(anchor_plan)
            if processed_start < 0:
                reused = self._prepare_memory_for_prompt(prompt_tokens)
                processed_start = reused
        processed = 0
        progress_step = self.config.ubatch_size if inkling_auto_prefill else self.config.progress_step
        step = max(1, min(progress_step, self.config.batch_size))
        processed = (
            processed_start
            if final_plan is not None
            or qwen_route_anchor_plan is not None
            or qwen36_shell_tool_anchor_plan is not None
            or (anchor_plan is not None and anchor_metadata is not None)
            else reused
        )
        if on_progress:
            evaluated_current = max(0, processed - reused)
            on_progress(
                _measured_progress(
                    "prefill",
                    processed,
                    n_prompt,
                    elapsed_us=0,
                    evaluated_current=evaluated_current,
                    evaluated_total=max(0, n_prompt - reused),
                    cached_tokens=reused,
                )
            )
        token_array = (llama_token * n_prompt)(*prompt_tokens)
        if (aligned_cache is not None and processed == 0 and aligned_cache.prefix_tokens < n_prompt
                and not self.cancel_event.is_set()):
            recent = getattr(self, "_inkling_recent_prefix", None)
            if recent is not None:
                recent.clear("base_checkpoint_replaced")
            boundary = aligned_cache.prefix_tokens
            processed = self._decode_prompt_range(
                token_array, processed=processed, end=boundary,
                step=step, total=n_prompt, on_progress=on_progress,
                should_cancel=should_cancel, reused=reused, started_us=pf_start,
            )
            if processed == boundary and not self.cancel_event.is_set():
                aligned_cache.capture(
                    lib, self._session.ctx_tgt, prompt_tokens[:boundary],
                    aligned_identity,
                )
        recent = getattr(self, "_inkling_recent_prefix", None)
        if (aligned_cache is not None and aligned_cache.prefix_tokens == INKLING_AUTO_PREFIX_TOKENS
                and (processed == INKLING_AUTO_PREFIX_TOKENS
                     or (recent is not None and processed == recent.prefix_tokens
                         and recent.matches(prompt_tokens, aligned_identity)))
                and aligned_cache.matches(prompt_tokens, aligned_identity)
                and not self.cancel_event.is_set()):
            # Keep the shared catalog prefix and the latest longer prefix.
            # End at a normal decode boundary and leave at least one token
            # to evaluate for fresh logits after a restore.
            boundary = min(INKLING_AUTO_RECENT_MAX_TOKENS, ((n_prompt - 1) // step) * step)
            if boundary > processed:
                processed = self._decode_prompt_range(
                    token_array, processed=processed, end=boundary,
                    step=step, total=n_prompt, on_progress=on_progress,
                    should_cancel=should_cancel, reused=reused, started_us=pf_start,
                )
                if processed == boundary and not self.cancel_event.is_set():
                    base = aligned_cache.snapshot
                    if base is not None:
                        if recent is not None:
                            recent.clear("replacing_checkpoint")
                        recent = AlignedPrefixCache(prefix_tokens=boundary)
                        recent.capture(
                            lib, self._session.ctx_tgt, prompt_tokens[:boundary], aligned_identity,
                            max_bytes=INKLING_AUTO_CHECKPOINT_BYTES - len(base.data),
                        )
                        self._inkling_recent_prefix = recent
        # Where the ANALYSIS lineage checkpoints: at the turn boundary, before
        # the generation prompt. A checkpoint taken at the end of the prompt
        # carries the assistant-turn opener, and no same-phase successor ever
        # repeats it -- a repair puts a user turn there, a continuation puts
        # the reply -- so such a checkpoint was captured on every step and
        # restored on none. Measured on the retained traces as 96% of a repair
        # prompt sitting behind that opener.
        #
        # Only past what is already resident: a boundary at or before the
        # restored prefix describes state this call did not decode, and a
        # checkpoint must be exactly the tokens the KV holds when it is taken.
        # None on the CHAT lineage and wherever the renderer reported no
        # boundary, which leaves the whole-prompt capture below untouched.
        capture_at: int | None = None
        # The STEP lineage checkpoints earlier still: before the transient user
        # turn that closes every STEP prompt, which the next STEP replaces. Its
        # head was rendered by `complete_chat`; here it is only verified.
        step_lineage = (
            rolling_route_eligible
            and rolling_route_identity is not None
            and rolling_route_identity.strategy_id == ROLLING_STEP_STRATEGY_ID
        )
        control_lineage = (
            rolling_route_eligible
            and rolling_route_identity is not None
            and rolling_route_identity.strategy_id == ROLLING_ANALYSIS_STRATEGY_ID
        )
        if control_lineage:
            boundary = rolling_capture_boundary(
                prompt,
                prompt_tokens,
                generation_prompt=rolling_boundary_suffix,
                tokenize=self.tokenize,
            )
            if boundary is not None and boundary > processed:
                capture_at = boundary
            # The earlier checkpoint of the control lineage: the history before
            # this turn's own user turn(s), which the next control turn
            # extends. Taken first, into its own slot, and only when it lies
            # past what is resident and before the Stage A boundary; then the
            # prefill continues to the Stage A boundary exactly as before.
            history_boundary = rolling_step_boundary(
                prompt,
                prompt_tokens,
                head=rolling_boundary_head,
                tokenize=self.tokenize,
            )
            if (
                history_boundary is not None
                and history_boundary > processed
                and (capture_at is None or history_boundary < capture_at)
            ):
                while processed < history_boundary and not self.cancel_event.is_set():
                    processed = self._decode_prompt_range(
                        token_array,
                        processed=processed,
                        end=history_boundary,
                        step=step,
                        total=n_prompt,
                        on_progress=on_progress,
                        should_cancel=should_cancel,
                        reused=reused,
                        started_us=pf_start,
                    )
                if processed == history_boundary and not self.cancel_event.is_set():
                    history_identity = replace(
                        rolling_route_identity,
                        strategy_id=ROLLING_CONTROL_HISTORY_STRATEGY_ID,
                    )
                    # Newest boundary wins, as for every ANALYSIS slot: a
                    # control turn that does not extend the stored history
                    # means the history moved on.
                    captured, _capture_meta = capture_rolling_route_anchor(
                        lib,
                        self._session.ctx_tgt,
                        prompt_tokens=prompt_tokens[:history_boundary],
                        identity=history_identity,
                    )
                    if captured.valid:
                        self._store_rolling_anchor_state(history_identity, captured)
        elif step_lineage:
            boundary = rolling_step_boundary(
                prompt,
                prompt_tokens,
                head=rolling_boundary_head,
                tokenize=self.tokenize,
            )
            if boundary is not None and boundary > processed:
                capture_at = boundary
        if capture_at is not None:
            # Two stages, the boundary between them being where the snapshot is
            # taken. Splitting the prefill here realigns one decode batch, the
            # same class of numerical variation every restored anchor already
            # introduces; it is not a change in what is decoded. The snapshot
            # is the exact tokens resident at that moment and nothing more.
            while processed < capture_at and not self.cancel_event.is_set():
                processed = self._decode_prompt_range(
                    token_array,
                    processed=processed,
                    end=capture_at,
                    step=step,
                    total=n_prompt,
                    on_progress=on_progress,
                    should_cancel=should_cancel,
                    reused=reused,
                    started_us=pf_start,
                )
            if processed == capture_at and not self.cancel_event.is_set():
                boundary_tokens = prompt_tokens[:capture_at]
                slot_state = self._rolling_anchor_state_for(rolling_route_identity)
                # Both ANALYSIS slots always advance to the boundary just
                # decoded. Keep-older exists for a chain that must survive a
                # stranger (the CHAT final); an analysis turn that does not
                # extend the stored checkpoint means the history moved on --
                # a rewrite before a STEP, a new action before a FINISH -- and
                # from there only the newest boundary can serve the next same-
                # phase turn. Under one shared slot the STEP<->FINISH identity
                # churn happened to reset the control checkpoint every time;
                # with the STEP in its own slot a stale FINISH checkpoint would
                # otherwise block every later FINISH from being captured, and
                # its repair would prefill cold (measured live: 3 of 4 repairs).
                if step_lineage or control_lineage or rolling_route_should_replace(
                    slot_state, boundary_tokens, rolling_route_identity
                ):
                    captured, _capture_meta = capture_rolling_route_anchor(
                        lib,
                        self._session.ctx_tgt,
                        prompt_tokens=boundary_tokens,
                        identity=rolling_route_identity,
                    )
                    # A failed capture must not discard a still-usable checkpoint.
                    if captured.valid:
                        self._store_rolling_anchor_state(rolling_route_identity, captured)
        while processed < n_prompt and not self.cancel_event.is_set():
            processed = self._decode_prompt_range(
                token_array,
                processed=processed,
                end=n_prompt,
                step=step,
                total=n_prompt,
                on_progress=on_progress,
                should_cancel=should_cancel,
                reused=reused,
                started_us=pf_start,
            )
        pf_ms = (lib.llama_time_us() - pf_start) / 1000.0
        if (
            capture_at is None
            and not step_lineage
            and rolling_route_eligible
            and rolling_route_identity is not None
            and processed == n_prompt
            and not self.cancel_event.is_set()
        ):
            # Prefill completed exactly through the prompt and nothing has been
            # generated yet, so the snapshot is the prompt and only the prompt.
            # Skipped when a boundary checkpoint was taken above: the full
            # prompt extends it, so this would replace the reusable checkpoint
            # with the one that cannot be.
            if self._rolling_route_capture_allowed(prompt_tokens, rolling_route_identity):
                self._capture_whole_prompt_checkpoint(
                    prompt_tokens,
                    rolling_route_identity,
                    render_messages=rolling_route_messages,
                    render_tools=rolling_route_tools,
                )
        self.last_committed_generated_tokens = []
        try:
            generated, gen_ms, cancelled = self._generate_from_current_context(
                max_tokens=max_tokens,
                on_progress=on_progress,
                on_token=on_token,
                should_cancel=should_cancel,
                sampler_override=sampler_override,
                utf8_errors=utf8_errors,
                request_timing=request_timing,
                **({"reasoning_frame": reasoning_frame} if reasoning_frame is not None else {}),
            )
        except Exception:
            # A generation that raised (the runtime aborting a route stream it
            # can already tell is not a decision, a dropped connection) has
            # decoded an unknown number of tokens past the prompt. The
            # sequence now resident is not the committed one, and the trace
            # still needs the call: report it as cancelled, then re-raise.
            self._invalidate_committed_sequence()
            emit_prompt_cache_event(
                prompt_tokens=prompt_tokens,
                previous_prompt_tokens=previous_prompt_tokens,
                reused_prompt_tokens=reused,
                output_tokens=len(self.last_committed_generated_tokens),
                cancelled=True,
                slot_id=self._session.session_id,
                generated_tokens=list(self.last_committed_generated_tokens),
            )
            raise
        component_tokens = None
        if kv_diag_enabled() and kv_diag_messages is not None:
            component_tokens = build_prompt_component_tokens(
                messages=[dict(message) for message in kv_diag_messages],
                prompt_tokens_total=n_prompt,
                token_count=self._content_token_count,
            )
        # Record the sequence now resident in KV: the prefilled prompt plus the
        # tokens actually decoded into it. A cancelled generation cannot be
        # proven complete, so identity is dropped and the next call falls back.
        # Commit only when the whole prompt was prefilled AND generation was not
        # cancelled: a partial prefill leaves a tail that is not in KV.
        if cancelled or processed < n_prompt:
            self._invalidate_committed_sequence()
        else:
            self._commit_sequence(prompt_tokens, self.last_committed_generated_tokens)
        emit_prompt_cache_event(
            prompt_tokens=prompt_tokens,
            previous_prompt_tokens=previous_prompt_tokens,
            reused_prompt_tokens=reused,
            output_tokens=generated,
            cancelled=cancelled,
            slot_id=self._session.session_id,
            component_tokens=component_tokens,
            generated_tokens=list(self.last_committed_generated_tokens),
        )
        if anchor_metadata is not None:
            anchor_metadata["cached_tokens"] = reused
            anchor_metadata["evaluated_tokens"] = n_prompt - reused
            anchor_metadata["lcp_tokens"] = anchor_plan.metadata.get("prefix_token_count") if anchor_plan is not None else None
            emit_route_prefix_anchor_event(anchor_metadata)
        return NativeTimings(
            prompt_tokens=n_prompt,
            output_tokens=generated,
            reused_prompt_tokens=reused,
            evaluated_prompt_tokens=n_prompt - reused,
            prefill_ms=pf_ms,
            generation_ms=gen_ms,
            cancelled=cancelled,
            backend_ttft_ms=request_timing.backend_ttft_ms(),
        )

    def _decode_prompt_range(
        self,
        token_array,
        *,
        processed: int,
        end: int,
        step: int,
        total: int,
        on_progress=None,
        should_cancel=None,
        reused: int = 0,
        started_us: int | None = None,
    ) -> int:
        if not self._session.ctx_tgt:
            raise RuntimeError("native client not loaded")
        lib = self.lib.lib
        if self.config.moe_expert_usage_enabled:
            self.lib.set_expert_usage_phase(1)
        while processed < end and not self.cancel_event.is_set():
            if should_cancel and should_cancel():
                self.cancel()
                break
            n = min(step, end - processed)
            self._last_prompt_decode_batch_n_tokens = int(n)
            token_ptr = cast(byref(token_array, processed * sizeof(llama_token)), POINTER(llama_token))
            batch = lib.llama_batch_get_one(token_ptr, n)
            range_start = processed
            if getattr(self, "_directional_steering", None) is not None:
                decode_rc = self._decode_target(batch, n)
            else:
                decode_rc = lib.llama_decode(self._session.ctx_tgt, batch)
            if kv_diag_enabled():
                emit_decode_kv_state(
                    stage="prefill",
                    ctx=self._session.ctx_tgt,
                    lib=lib,
                    ctx_capacity=self.config.context_tokens,
                    batch_tokens=int(n),
                    decode_rc=int(decode_rc),
                    range_start=range_start,
                    range_end=range_start + int(n),
                )
            processed += n
            if on_progress:
                evaluated_current = max(0, processed - reused)
                elapsed_us = max(0, lib.llama_time_us() - started_us) if started_us is not None else 0
                on_progress(
                    _measured_progress(
                        "prefill",
                        processed,
                        total,
                        elapsed_us=elapsed_us,
                        evaluated_current=evaluated_current,
                        evaluated_total=max(0, total - reused),
                        cached_tokens=reused,
                    )
                )
            if decode_rc != 0:
                if decode_rc == 2 and self.cancel_event.is_set():
                    break
                raise RuntimeError(f"llama_decode failed during prefill: {decode_rc}")
        return processed

    def _qwen38_route_prefix_config_eligible(self) -> bool:
        # Native evidence covers this call layout and state configuration only.
        # 960 and 1024 pass; splitting a 64-token call into 32+32 fails even
        # at 1024. Do not generalize this to batch/ubatch or GDN alignment.
        config = self.config
        return (
            (config.context_tokens, config.threads, config.threads_batch,
             config.batch_size, config.ubatch_size, config.progress_step,
             config.gpu_layers) == (4096, 10, 10, 256, 128, 64, 0)
            and config.use_extra_bufts is False
            and not config.low_memory
            and config.load_mode == LLAMA_LOAD_MODE_MMAP
            and config.lazy_mode == LLAMA_LAZY_MODE_ON
            and config.load_mtp is False
            and not config.use_mtp_experimental
            and not self._session.mtp_enabled
        )

    def _qwen_route_anchor_plan_for_prompt(
        self,
        messages: list[NativeMessage],
        *,
        tools: list[dict] | None,
        thinking: bool,
        prompt: str,
        tool_choice: str = "auto",
        analysis_lineage: bool = False,
    ) -> _QwenRouteAnchorRuntimePlan | None:
        profile = getattr(self, "model_profile", None)
        profile_id = getattr(profile, "profile_id", None)
        if analysis_lineage:
            # Same model, different opening: the caller says which chain this
            # prompt belongs to, exactly as it does for the rolling anchors.
            if profile_id != ORNITH15_PROFILE_ID:
                return None
            profile_id = ORNITH_ANALYSIS_LINEAGE_ID
            enabled = self.config.ornith_analysis_prefix_reuse_enabled
            prefix_token_count = ORNITH_ANALYSIS_PREFIX_TOKEN_COUNT
            derive_spec = derive_ornith_analysis_prefix_spec
        elif profile_id == QWEN36_PROFILE_ID:
            enabled = self.config.qwen_route_prefix_reuse_enabled
            prefix_token_count = QWEN_ROUTE_PREFIX_TOKEN_COUNT
            derive_spec = derive_qwen_route_prefix_spec
        elif profile_id == QWEN38_FLASH_NEXT_PROFILE_ID:
            enabled = self.config.qwen_route_prefix_reuse_enabled
            if not self._qwen38_route_prefix_config_eligible():
                self._invalidate_qwen_route_prefix("qwen38_state_config_unqualified", profile_id=profile_id)
                self._record_qwen_route_prefix_fallback("qwen38_state_config_unqualified", profile_id=profile_id)
                return None
            derive_spec = derive_qwen_route_prefix_spec
        elif profile_id == QWEN3_CODER_PROFILE_ID:
            enabled = self.config.qwen3_coder_route_prefix_reuse_enabled
            prefix_token_count = QWEN3_CODER_ROUTE_PREFIX_TOKEN_COUNT
            derive_spec = derive_qwen3_coder_route_prefix_spec
        elif profile_id == ORNITH15_PROFILE_ID:
            enabled = self.config.ornith_route_prefix_reuse_enabled
            prefix_token_count = ORNITH_ROUTE_PREFIX_TOKEN_COUNT
            derive_spec = derive_ornith_route_prefix_spec
        else:
            return None
        if not enabled:
            return None
        if not getattr(profile, "verified", False) or not getattr(profile, "route_prefix_reuse_supported", False):
            self._record_qwen_route_prefix_fallback("model_profile_ineligible", profile_id=profile_id)
            return None
        file_type = "31" if profile_id == QWEN38_FLASH_NEXT_PROFILE_ID else "15"
        if self._model_metadata_identity.get("general.file_type") != file_type:
            self._record_qwen_route_prefix_fallback("qwen_quantization_unverified", profile_id=profile_id)
            return None
        if thinking:
            self._record_qwen_route_prefix_fallback("structured_route_mode_ineligible", profile_id=profile_id)
            return None
        if analysis_lineage:
            # An analysis step always carries exactly one tool, and that schema
            # is part of the prefix being captured, so a different tool surface
            # is a different prefix and must not reuse this one.
            if len(tools or []) != 1:
                # The schema itself is inside the captured prefix, and the
                # derivation re-verifies those tokens against the prompt being
                # served, so a changed schema fails the exact-prefix check
                # rather than needing the backend to recognise it by name.
                self._record_qwen_route_prefix_fallback(
                    "analysis_tool_surface_ineligible", profile_id=profile_id
                )
                return None
        elif tools:
            self._record_qwen_route_prefix_fallback("structured_route_mode_ineligible", profile_id=profile_id)
            return None
        if self.config.use_mtp_experimental or self._session.mtp_enabled:
            self._record_qwen_route_prefix_fallback("mtp_ineligible", profile_id=profile_id)
            return None
        if not messages or messages[0].get("role") != "system" or not isinstance(messages[0].get("content"), str):
            self._record_qwen_route_prefix_fallback("missing_route_system_prompt", profile_id=profile_id)
            return None
        if self.chat_bridge is None or not self._chat_bridge_context:
            self._record_qwen_route_prefix_fallback("chat_bridge_unavailable", profile_id=profile_id)
            return None

        system_prompt = str(messages[0]["content"])
        system_hash = hash_text(system_prompt)
        prompt_tokens = self.tokenize(prompt)
        spec = self._qwen_route_prefix_spec_for_profile(profile_id)
        if spec is None or spec.system_prompt_hash != system_hash:
            if self._qwen_route_prefix_state_for_profile(profile_id).valid:
                self._invalidate_qwen_route_prefix("route_identity_changed", profile_id=profile_id)

            # The analysis prefix contains the tool schema, so the reference
            # and restore renders must carry the same tools the production
            # render did; rendering them bare would produce a different prompt
            # and, for the restore, look like an unrepeatable render.
            probe_tools = (
                copy.deepcopy([dict(tool) for tool in (tools or [])]) if analysis_lineage else []
            )

            def render_reference(user_text: str) -> str:
                rendered = self.chat_bridge.render(
                    self._chat_bridge_context,
                    [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_text}],
                    probe_tools,
                    thinking=False,
                    **({"tool_choice": tool_choice} if tool_choice != "auto" else {}),
                )
                value = prompt_from_render(rendered)
                if not isinstance(value, str) or not value:
                    raise RuntimeError("empty Qwen route reference prompt")
                return value

            reason = None
            try:
                spec, reason = derive_spec(
                    system_prompt=system_prompt,
                    full_prompt=prompt,
                    full_tokens=prompt_tokens,
                    render_reference=render_reference,
                    tokenize=self.tokenize,
                    **({"decode_alignment": min(self.config.progress_step, self.config.batch_size)}
                       if profile_id == QWEN38_FLASH_NEXT_PROFILE_ID else {}),
                )
            except Exception as exc:
                spec = None
                reason = f"route_boundary_probe_failed:{type(exc).__name__}"
            finally:
                # The bridge parser is tied to the most recent render. Restore the
                # exact production render after the two boundary-only fixtures.
                restored = self.chat_bridge.render(
                    self._chat_bridge_context,
                    self._serialize_profile_messages([dict(message) for message in messages]),
                    probe_tools,
                    thinking=False,
                    **({"tool_choice": tool_choice} if tool_choice != "auto" else {}),
                )
                restored_prompt = prompt_from_render(restored)
                if restored_prompt != prompt:
                    spec = None
                    reason = "production_render_not_repeatable"
                else:
                    self._active_profile_render = restored
            if spec is None:
                self._record_qwen_route_prefix_fallback(
                    reason or "route_boundary_unavailable",
                    profile_id=profile_id,
                )
                return None
            self._set_qwen_route_prefix_spec(profile_id, spec)

        prefix_token_count = len(spec.prefix_tokens)
        if len(prompt_tokens) <= prefix_token_count or list(prompt_tokens[:prefix_token_count]) != list(spec.prefix_tokens):
            self._invalidate_qwen_route_prefix("production_prefix_changed", profile_id=profile_id)
            self._record_qwen_route_prefix_fallback("production_prefix_changed", profile_id=profile_id)
            return None

        try:
            state_kwargs = self._qwen_route_prefix_state_kwargs(spec, profile_id=profile_id)
        except (OSError, ValueError):
            self._invalidate_qwen_route_prefix("model_identity_unavailable", profile_id=profile_id)
            self._record_qwen_route_prefix_fallback("model_identity_unavailable", profile_id=profile_id)
            return None
        prefix_hash = compute_prefix_anchor_key(**state_kwargs)
        return _QwenRouteAnchorRuntimePlan(
            prefix_tokens=list(spec.prefix_tokens),
            prefix_hash=prefix_hash,
            state_kwargs=state_kwargs,
            spec=spec,
            metadata={
                "profile": profile_id,
                "prefix_token_count": prefix_token_count,
                "prefix_token_hash": spec.prefix_token_hash,
                "invariant_token_count": spec.invariant_token_count,
                "next_boundary_token": spec.next_boundary_token,
            },
            profile_id=profile_id,
        )

    def _qwen36_shell_tool_anchor_plan_for_prompt(
        self,
        messages: list[NativeMessage],
        *,
        tools: list[dict] | None,
        thinking: bool,
        prompt: str,
        tool_choice: str = "auto",
    ) -> _Qwen36ShellToolAnchorRuntimePlan | None:
        profile = getattr(self, "model_profile", None)
        if getattr(profile, "profile_id", None) != QWEN36_PROFILE_ID:
            if self._qwen36_shell_tool_prefix_anchor_state.valid:
                self._invalidate_qwen36_shell_tool_prefix("model_profile_changed")
            return None
        if not self.config.qwen36_shell_tool_prefix_reuse_enabled:
            return None
        if not getattr(profile, "verified", False):
            self._record_qwen36_shell_tool_prefix_fallback("model_profile_ineligible")
            return None
        if self._model_metadata_identity.get("general.file_type") != "15":
            self._record_qwen36_shell_tool_prefix_fallback("qwen_quantization_unverified")
            return None
        if thinking:
            self._record_qwen36_shell_tool_prefix_fallback("shell_tool_mode_ineligible")
            return None
        if not exact_qwen36_shell_tool_schema(tools):
            if self._qwen36_shell_tool_prefix_anchor_state.valid:
                self._invalidate_qwen36_shell_tool_prefix("shell_tool_schema_changed")
            self._record_qwen36_shell_tool_prefix_fallback("shell_tool_schema_mismatch")
            return None
        if self.config.use_mtp_experimental or self._session.mtp_enabled:
            self._record_qwen36_shell_tool_prefix_fallback("mtp_ineligible")
            return None
        if self.chat_bridge is None or not self._chat_bridge_context:
            self._record_qwen36_shell_tool_prefix_fallback("chat_bridge_unavailable")
            return None

        prompt_tokens = self.tokenize(prompt)
        spec = self._qwen36_shell_tool_prefix_spec
        if spec is None:

            def render_reference(user_text: str) -> str:
                rendered = self.chat_bridge.render(
                    self._chat_bridge_context,
                    [{"role": "user", "content": user_text}],
                    [dict(tool) for tool in tools or []],
                    thinking=False,
                    **({"tool_choice": tool_choice} if tool_choice != "auto" else {}),
                )
                value = prompt_from_render(rendered)
                if not isinstance(value, str) or not value:
                    raise RuntimeError("empty Qwen3.6 shell reference prompt")
                return value

            reason = None
            try:
                spec, reason = derive_qwen36_shell_tool_prefix_spec(
                    tools=tools,
                    full_prompt=prompt,
                    full_tokens=prompt_tokens,
                    render_reference=render_reference,
                    tokenize=self.tokenize,
                )
            except Exception as exc:
                spec = None
                reason = f"shell_boundary_probe_failed:{type(exc).__name__}"
            finally:
                restored = self.chat_bridge.render(
                    self._chat_bridge_context,
                    self._serialize_profile_messages([dict(message) for message in messages]),
                    [dict(tool) for tool in tools or []],
                    thinking=False,
                    **({"tool_choice": tool_choice} if tool_choice != "auto" else {}),
                )
                restored_prompt = prompt_from_render(restored)
                if restored_prompt != prompt:
                    spec = None
                    reason = "production_render_not_repeatable"
                else:
                    self._active_profile_render = restored
            if spec is None:
                self._record_qwen36_shell_tool_prefix_fallback(
                    reason or "shell_boundary_unavailable"
                )
                return None
            self._qwen36_shell_tool_prefix_spec = spec

        if list(prompt_tokens[:QWEN36_SHELL_TOOL_PREFIX_TOKEN_COUNT]) != list(spec.prefix_tokens):
            self._invalidate_qwen36_shell_tool_prefix("production_prefix_changed")
            self._record_qwen36_shell_tool_prefix_fallback("production_prefix_changed")
            return None

        state_kwargs = self._qwen36_shell_tool_prefix_state_kwargs(spec, messages=messages)
        return _Qwen36ShellToolAnchorRuntimePlan(
            prefix_tokens=list(spec.prefix_tokens),
            prefix_hash=compute_prefix_anchor_key(**state_kwargs),
            state_kwargs=state_kwargs,
            spec=spec,
        )

    def _prepare_memory_with_qwen36_shell_tool_anchor(
        self,
        plan: _Qwen36ShellToolAnchorRuntimePlan,
    ) -> tuple[int, int]:
        if not self._session.ctx_tgt:
            raise RuntimeError("native client not loaded")
        with self._qwen36_shell_tool_prefix_lock:
            state = self._qwen36_shell_tool_prefix_anchor_state
            lifecycle_epoch = self._qwen36_shell_tool_prefix_epoch
        status = self._qwen36_shell_tool_prefix_status
        if state.valid:
            self._clear_target_memory()
            ok, restored, metadata = restore_prefix_anchor(
                state,
                lib=self.lib.lib,
                ctx=self._session.ctx_tgt,
                prefix_hash=plan.prefix_hash,
                token_count=len(plan.prefix_tokens),
                enabled=True,
                **plan.state_kwargs,
            )
            if ok:
                with self._qwen36_shell_tool_prefix_lock:
                    if (
                        self.cancel_event.is_set()
                        or self._qwen36_shell_tool_prefix_epoch != lifecycle_epoch
                    ):
                        self._clear_target_memory()
                        return 0, 0
                    self._session.cached_prompt_tokens = list(plan.prefix_tokens)
                    status.initialized = True
                    status.prefix_tokens = len(plan.prefix_tokens)
                    status.restore_count += 1
                    status.failure_reason = None
                    status.last_used = "restore"
                    return len(plan.prefix_tokens), len(plan.prefix_tokens)
            with self._qwen36_shell_tool_prefix_lock:
                if (
                    self.cancel_event.is_set()
                    or self._qwen36_shell_tool_prefix_epoch != lifecycle_epoch
                ):
                    self._clear_target_memory()
                    return 0, 0
                self._qwen36_shell_tool_prefix_anchor_state = restored
                self._clear_target_memory()
                status.invalidation_count += 1
                self._record_qwen36_shell_tool_prefix_fallback(
                    str(metadata.get("fallback_reason") or "restore_failed")
                )
                return 0, 0

        self._clear_target_memory()
        token_array = (llama_token * len(plan.prefix_tokens))(*plan.prefix_tokens)
        step = max(1, min(self.config.progress_step, self.config.batch_size))
        processed = self._decode_prompt_range(
            token_array,
            processed=0,
            end=len(plan.prefix_tokens),
            step=step,
            total=len(plan.prefix_tokens),
            on_progress=None,
            should_cancel=None,
        )
        if processed != len(plan.prefix_tokens) or self.cancel_event.is_set():
            self._clear_target_memory()
            self._invalidate_qwen36_shell_tool_prefix("cancelled")
            return 0, 0
        self._session.cached_prompt_tokens = list(plan.prefix_tokens)
        state, metadata = capture_prefix_anchor(
            lib=self.lib.lib,
            ctx=self._session.ctx_tgt,
            prefix_hash=plan.prefix_hash,
            token_count=len(plan.prefix_tokens),
            enabled=True,
            **plan.state_kwargs,
        )
        with self._qwen36_shell_tool_prefix_lock:
            if (
                self.cancel_event.is_set()
                or self._qwen36_shell_tool_prefix_epoch != lifecycle_epoch
            ):
                self._clear_target_memory()
                return 0, 0
            self._qwen36_shell_tool_prefix_anchor_state = state
            if state.valid:
                status.initialized = True
                status.prefix_tokens = len(plan.prefix_tokens)
                status.capture_count += 1
                status.failure_reason = None
                status.last_used = "capture"
            else:
                self._record_qwen36_shell_tool_prefix_fallback(
                    str(metadata.get("fallback_reason") or "capture_failed")
                )
            return len(plan.prefix_tokens), 0

    def _qwen36_shell_tool_prefix_state_kwargs(
        self,
        spec: Qwen36ShellToolPrefixSpec,
        *,
        messages: list[NativeMessage],
    ) -> dict[str, str | None]:
        profile = self.model_profile
        try:
            stat = self.paths.model.stat()
            model_file_identity = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        except OSError:
            model_file_identity = {"size": None, "mtime_ns": None}
        model_identity = hash_text(
            json.dumps(
                {
                    "profile": getattr(profile, "profile_id", None),
                    "metadata": self._model_metadata_identity,
                    "file": model_file_identity,
                },
                sort_keys=True,
                separators=(",", ":"),
            )
        )
        system_policy_identity = hash_text(
            json.dumps(
                [
                    str(message.get("content", ""))
                    for message in messages
                    if message.get("role") == "system"
                ],
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )
        return {
            "model_id": model_identity,
            "template_id": hash_text(
                f"{QWEN36_SHELL_TOOL_PREFIX_FORMAT_VERSION}:"
                f"{getattr(profile, 'template_sha256', '')}:"
                f"{QWEN36_SHELL_TOOL_TOKENIZER_IDENTITY}:ctx={self.config.context_tokens}"
            ),
            "tool_schema_hash": spec.tool_schema_hash,
            "capability_summary_hash": system_policy_identity,
            "runtime_policy_hash": spec.invariant_text_hash,
            "route_contract_hash": spec.prefix_token_hash,
            "backend_version": self._qwen_backend_build_identity(),
            "native_version": hash_text(
                f"{runtime_library_filename('llama')}:batch={self.config.batch_size}:"
                f"ubatch={self.config.ubatch_size}:step={self.config.progress_step}:"
                f"threads={self.config.threads}:threads_batch={self.config.threads_batch}"
            ),
            "tools_mode": "qwen36-shell-tool-call-tools-on-thinking-off",
        }

    def _record_qwen36_shell_tool_prefix_fallback(self, reason: str) -> None:
        status = self._qwen36_shell_tool_prefix_status
        status.fallback_count += 1
        status.failure_reason = reason
        status.last_used = "fallback"
        if not self._qwen36_shell_tool_prefix_anchor_state.valid:
            status.initialized = False
            status.prefix_tokens = 0

    def _invalidate_qwen36_shell_tool_prefix(self, reason: str) -> None:
        if not hasattr(self, "_qwen36_shell_tool_prefix_anchor_state"):
            return
        lock = getattr(self, "_qwen36_shell_tool_prefix_lock", None)
        if lock is None:
            return
        with lock:
            state = self._qwen36_shell_tool_prefix_anchor_state
            had_state = state.valid or state.checkpoint_size > 0
            self._qwen36_shell_tool_prefix_anchor_state = PrefixAnchorState()
            self._qwen36_shell_tool_prefix_spec = None
            self._qwen36_shell_tool_prefix_epoch += 1
            status = self._qwen36_shell_tool_prefix_status
            if had_state:
                status.invalidation_count += 1
            status.initialized = False
            status.prefix_tokens = 0
            status.failure_reason = reason
            status.last_used = "invalidated"

    def _rolling_outranks_route_prefix(
        self,
        prompt_tokens: list[int],
        *,
        rolling_route_eligible: bool,
        rolling_route_identity: RollingRouteIdentity | None,
    ) -> bool:
        """Whether a rolling checkpoint should be used instead of the prewarm.

        The prewarm is a fixed head of the route prompt; a rolling checkpoint
        holds this conversation's own tokens and is never shorter. So when the
        rolling state can actually serve this prompt -- same identity, exact
        prefix -- it is strictly the better restore and the prewarm stands
        down. When it cannot, the prewarm still runs, which is the cold-start
        case it exists for.
        """
        if not rolling_route_eligible or rolling_route_identity is None:
            return False
        return (
            rolling_route_reuse_start(
                self._rolling_anchor_state_for(rolling_route_identity),
                prompt_tokens,
                rolling_route_identity,
            )
            is not None
        )

    def _qwen_route_prefix_state_for_profile(self, profile_id: str) -> PrefixAnchorState:
        if profile_id == QWEN3_CODER_PROFILE_ID:
            return self._qwen3_coder_route_prefix_anchor_state
        if profile_id == ORNITH15_PROFILE_ID:
            return self._ornith_route_prefix_anchor_state
        if profile_id == ORNITH_ANALYSIS_LINEAGE_ID:
            return getattr(self, "_ornith_analysis_prefix_anchor_state", None) or PrefixAnchorState()
        return self._qwen_route_prefix_anchor_state

    def _set_qwen_route_prefix_state(self, profile_id: str, state: PrefixAnchorState) -> None:
        if profile_id == QWEN3_CODER_PROFILE_ID:
            self._qwen3_coder_route_prefix_anchor_state = state
        elif profile_id == ORNITH15_PROFILE_ID:
            self._ornith_route_prefix_anchor_state = state
        elif profile_id == ORNITH_ANALYSIS_LINEAGE_ID:
            self._ornith_analysis_prefix_anchor_state = state
        else:
            self._qwen_route_prefix_anchor_state = state

    def _qwen_route_prefix_spec_for_profile(self, profile_id: str) -> QwenRoutePrefixSpec | None:
        if profile_id == QWEN3_CODER_PROFILE_ID:
            return self._qwen3_coder_route_prefix_spec
        if profile_id == ORNITH15_PROFILE_ID:
            return self._ornith_route_prefix_spec
        if profile_id == ORNITH_ANALYSIS_LINEAGE_ID:
            return getattr(self, "_ornith_analysis_prefix_spec", None)
        return self._qwen_route_prefix_spec

    def _set_qwen_route_prefix_spec(self, profile_id: str, spec: QwenRoutePrefixSpec | None) -> None:
        if profile_id == QWEN3_CODER_PROFILE_ID:
            self._qwen3_coder_route_prefix_spec = spec
        elif profile_id == ORNITH15_PROFILE_ID:
            self._ornith_route_prefix_spec = spec
        elif profile_id == ORNITH_ANALYSIS_LINEAGE_ID:
            self._ornith_analysis_prefix_spec = spec
        else:
            self._qwen_route_prefix_spec = spec

    def _qwen_route_prefix_status_for_profile(self, profile_id: str) -> QwenRoutePrefixStatus:
        if profile_id == QWEN3_CODER_PROFILE_ID:
            return self._qwen3_coder_route_prefix_status
        if profile_id == ORNITH15_PROFILE_ID:
            return self._ornith_route_prefix_status
        if profile_id == ORNITH_ANALYSIS_LINEAGE_ID:
            return self._ornith_analysis_prefix_status
        return self._qwen_route_prefix_status

    def _prepare_memory_with_qwen_route_anchor(
        self, plan: _QwenRouteAnchorRuntimePlan, *, should_cancel=None,
    ) -> tuple[int, int]:
        if not self._session.ctx_tgt:
            raise RuntimeError("native client not loaded")
        state = self._qwen_route_prefix_state_for_profile(plan.profile_id)
        status = self._qwen_route_prefix_status_for_profile(plan.profile_id)
        if state.valid:
            self._clear_target_memory()
            ok, restored, metadata = restore_prefix_anchor(
                state,
                lib=self.lib.lib,
                ctx=self._session.ctx_tgt,
                prefix_hash=plan.prefix_hash,
                token_count=len(plan.prefix_tokens),
                enabled=True,
                **plan.state_kwargs,
            )
            self._set_qwen_route_prefix_state(plan.profile_id, restored)
            if ok:
                self._session.cached_prompt_tokens = list(plan.prefix_tokens)
                status.initialized = True
                status.prefix_tokens = len(plan.prefix_tokens)
                status.restore_count += 1
                status.failure_reason = None
                status.last_used = "restore"
                return len(plan.prefix_tokens), len(plan.prefix_tokens)
            self._clear_target_memory()
            status.invalidation_count += 1
            self._record_qwen_route_prefix_fallback(
                str(metadata.get("fallback_reason") or "restore_failed"),
                profile_id=plan.profile_id,
            )
            return 0, 0

        self._clear_target_memory()
        token_array = (llama_token * len(plan.prefix_tokens))(*plan.prefix_tokens)
        step = max(1, min(self.config.progress_step, self.config.batch_size))
        processed = self._decode_prompt_range(
            token_array,
            processed=0,
            end=len(plan.prefix_tokens),
            step=step,
            total=len(plan.prefix_tokens),
            on_progress=None,
            should_cancel=should_cancel,
        )
        if processed != len(plan.prefix_tokens) or self.cancel_event.is_set():
            self._clear_target_memory()
            self._set_qwen_route_prefix_state(
                plan.profile_id,
                PrefixAnchorState(invalidation_reason="cancelled"),
            )
            self._record_qwen_route_prefix_fallback("cancelled", profile_id=plan.profile_id)
            return 0, 0
        self._session.cached_prompt_tokens = list(plan.prefix_tokens)
        state, metadata = capture_prefix_anchor(
            lib=self.lib.lib,
            ctx=self._session.ctx_tgt,
            prefix_hash=plan.prefix_hash,
            token_count=len(plan.prefix_tokens),
            enabled=True,
            **plan.state_kwargs,
        )
        self._set_qwen_route_prefix_state(plan.profile_id, state)
        if self.cancel_event.is_set():
            self._clear_target_memory()
            self._set_qwen_route_prefix_state(
                plan.profile_id,
                PrefixAnchorState(invalidation_reason="cancelled"),
            )
            self._record_qwen_route_prefix_fallback("cancelled", profile_id=plan.profile_id)
            return 0, 0
        if state.valid:
            status.initialized = True
            status.prefix_tokens = len(plan.prefix_tokens)
            status.capture_count += 1
            status.failure_reason = None
            status.last_used = "capture"
        else:
            self._record_qwen_route_prefix_fallback(
                str(metadata.get("fallback_reason") or "capture_failed"),
                profile_id=plan.profile_id,
            )
        # Capture is part of the normal first prefill. Even if the read-only
        # capture fails, the decoded prefix remains valid for this completion.
        return len(plan.prefix_tokens), 0

    def _qwen_route_prefix_state_kwargs(
        self,
        spec: QwenRoutePrefixSpec,
        *,
        profile_id: str | None = None,
    ) -> dict[str, str | None]:
        profile = self.model_profile
        profile_id = profile_id or getattr(profile, "profile_id", QWEN36_PROFILE_ID)
        if profile_id == QWEN38_FLASH_NEXT_PROFILE_ID:
            format_version = QWEN38_ROUTE_PREFIX_FORMAT_VERSION
            tokenizer_identity = QWEN_ROUTE_TOKENIZER_IDENTITY
            tools_mode = "qwen38-aligned-route-tools-on-thinking-off"
        elif profile_id == QWEN3_CODER_PROFILE_ID:
            format_version = QWEN3_CODER_ROUTE_PREFIX_FORMAT_VERSION
            tokenizer_identity = QWEN3_CODER_ROUTE_TOKENIZER_IDENTITY
            tools_mode = "qwen3-coder-route-tools-on-thinking-off"
        elif profile_id == ORNITH15_PROFILE_ID:
            # Its own format and tokenizer identity: sharing Qwen3.6's would
            # leave `model_id` as the only thing telling the two apart.
            format_version = ORNITH_ROUTE_PREFIX_FORMAT_VERSION
            tokenizer_identity = ORNITH_ROUTE_TOKENIZER_IDENTITY
            tools_mode = "ornith-route-tools-on-thinking-off"
        elif profile_id == ORNITH_ANALYSIS_LINEAGE_ID:
            # Same model, entirely different opening tokens, so the identity
            # has to say so or a CHAT checkpoint could look valid here.
            format_version = ORNITH_ANALYSIS_PREFIX_FORMAT_VERSION
            tokenizer_identity = ORNITH_ANALYSIS_TOKENIZER_IDENTITY
            tools_mode = "ornith-analysis-tools-on-thinking-off"
        else:
            format_version = QWEN_ROUTE_PREFIX_FORMAT_VERSION
            tokenizer_identity = QWEN_ROUTE_TOKENIZER_IDENTITY
            tools_mode = "qwen-route-tools-on-thinking-off"
        try:
            stat = self.paths.model.stat()
            model_file_identity = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        except OSError:
            model_file_identity = {"size": None, "mtime_ns": None}
        if profile_id == QWEN38_FLASH_NEXT_PROFILE_ID:
            # In-memory, client-owned checkpoints; no persisted or shared model
            # cache. Include all shards using the existing GGUF split resolver.
            shards = []
            for name in split_sibling_names(self.paths.model.name):
                path = self.paths.model.with_name(name).resolve()
                stat = path.stat()  # Missing/changed sets fail closed in the planner.
                shards.append((str(path), stat.st_dev, stat.st_ino, stat.st_size,
                               stat.st_mtime_ns, stat.st_ctime_ns))
            model_file_identity["shards"] = shards
        model_identity = hash_text(
            json.dumps(
                {
                    "profile": getattr(profile, "profile_id", None),
                    "metadata": self._model_metadata_identity,
                    "file": model_file_identity,
                },
                sort_keys=True,
                separators=(",", ":"),
            )
        )
        return {
            "model_id": model_identity,
            "template_id": hash_text(
                f"{format_version}:{getattr(profile, 'template_sha256', '')}:"
                f"{tokenizer_identity}:ctx={self.config.context_tokens}"
            ),
            "tool_schema_hash": spec.system_prompt_hash,
            "capability_summary_hash": spec.system_prompt_hash,
            "runtime_policy_hash": spec.invariant_text_hash,
            "route_contract_hash": spec.prefix_token_hash,
            "backend_version": self._qwen_backend_build_identity(),
            "native_version": hash_text(
                f"{runtime_library_filename('llama')}:batch={self.config.batch_size}:"
                f"ubatch={self.config.ubatch_size}:step={self.config.progress_step}:"
                f"threads={self.config.threads}:threads_batch={self.config.threads_batch}"
                + (f":gpu={self.config.gpu_layers}:repack={self.config.use_extra_bufts}:"
                   f"low_memory={self.config.low_memory}:load={self.config.load_mode}:"
                   f"lazy={self.config.lazy_mode}:load_mtp={self.config.load_mtp}:"
                   f"mtp={self.config.use_mtp_experimental}"
                   if profile_id == QWEN38_FLASH_NEXT_PROFILE_ID else "")
            ),
            "tools_mode": tools_mode,
        }

    def _qwen_backend_build_identity(self) -> str:
        if self._qwen_native_build_identity is None:
            from .capabilities import read_llama_cpp_build_info

            build = read_llama_cpp_build_info(self.paths.build_bin)
            self._qwen_native_build_identity = hash_text(
                json.dumps(
                    {
                        "build_number": build.build_number,
                        "commit": build.commit,
                        "target": build.target,
                        "compiler": build.compiler,
                        "library_hash": build.library_hash,
                        "source": build.source,
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                )
            )
        return self._qwen_native_build_identity

    def _record_qwen_route_prefix_fallback(self, reason: str, *, profile_id: str | None = None) -> None:
        profile_id = profile_id or getattr(getattr(self, "model_profile", None), "profile_id", QWEN36_PROFILE_ID)
        status = self._qwen_route_prefix_status_for_profile(profile_id)
        status.fallback_count += 1
        status.failure_reason = reason
        status.last_used = "fallback"
        if not self._qwen_route_prefix_state_for_profile(profile_id).valid:
            status.initialized = False
            status.prefix_tokens = 0

    def _invalidate_qwen_route_prefix(self, reason: str, *, profile_id: str | None = None) -> None:
        if not hasattr(self, "_qwen_route_prefix_anchor_state"):
            return
        profile_ids = (
            (profile_id,)
            if profile_id is not None
            else (
                QWEN36_PROFILE_ID,
                QWEN3_CODER_PROFILE_ID,
                ORNITH15_PROFILE_ID,
                ORNITH_ANALYSIS_LINEAGE_ID,
            )
        )
        for selected_profile_id in profile_ids:
            state = self._qwen_route_prefix_state_for_profile(selected_profile_id)
            had_state = state.valid or state.checkpoint_size > 0
            self._set_qwen_route_prefix_state(selected_profile_id, PrefixAnchorState())
            self._set_qwen_route_prefix_spec(selected_profile_id, None)
            status = self._qwen_route_prefix_status_for_profile(selected_profile_id)
            if had_state:
                status.invalidation_count += 1
            status.initialized = False
            status.prefix_tokens = 0
            status.failure_reason = reason
            status.last_used = "invalidated"

    def _route_anchor_plan(
        self,
        prompt: str,
        prompt_tokens: list[int],
        segments: RoutePromptSegments | None,
    ) -> _RouteAnchorRuntimePlan | None:
        if segments is None or not prefix_anchor_enabled():
            return None
        metadata = _route_anchor_metadata(
            enabled=True,
            attempted=True,
            prefix_hash=segments.stable_prefix_hash,
            fallback_reason=None,
        )
        if not segments.boundary_available:
            metadata["fallback_reason"] = "route_boundary_unavailable"
            emit_route_prefix_anchor_event(metadata)
            return None
        if segments.full_prompt_text != prompt:
            metadata["fallback_reason"] = "route_prompt_mismatch"
            emit_route_prefix_anchor_event(metadata)
            return None
        prefix_tokens = self.tokenize(segments.stable_prefix_text)
        if not prefix_tokens:
            metadata["fallback_reason"] = "empty_prefix_tokens"
            emit_route_prefix_anchor_event(metadata)
            return None
        if prompt_tokens[: len(prefix_tokens)] != prefix_tokens:
            metadata["fallback_reason"] = "token_boundary_mismatch"
            metadata["prefix_token_count"] = len(prefix_tokens)
            emit_route_prefix_anchor_event(metadata)
            return None
        prefix_hash = self._route_anchor_key(segments)
        metadata["prefix_hash"] = prefix_hash
        metadata["prefix_token_count"] = len(prefix_tokens)
        return _RouteAnchorRuntimePlan(
            segments=segments,
            prefix_tokens=prefix_tokens,
            prefix_hash=prefix_hash,
            metadata=metadata,
        )


    def _ornith_rolling_route_eligible(self, *, route_prefix_anchor: bool, tools: list[dict] | None, thinking: bool) -> bool:
        """Only verified route calls of a qualified profile take the rolling strategy.

        The route signal is the anchor flag the runtime already sets from its
        own phase; the backend never infers phase from the prompt. The
        qualified profiles are the hybrid (attention + recurrent) models whose
        whole sequence state round-trips through `llama_state_seq_get_data` /
        `llama_state_seq_set_data`: Ornith, and since
        QWEN38-PROMPT-CACHE-REUSE-22 Qwen3.8 Flash Next (`qwen4exp`, whose
        `llama_memory_hybrid_idx` serializes the attention KV, the DeltaNet
        recurrent state and the indexer cache together).
        """
        if not route_prefix_anchor:
            return False
        profile = getattr(self, "model_profile", None)
        if not getattr(profile, "verified", False):
            return False
        if not cache_policy_for_profile(getattr(profile, "profile_id", None)).rolling_route:
            return False
        if thinking:
            return False
        if self.config.use_mtp_experimental or self._session.mtp_enabled:
            return False
        return True

    def _generation_prompt_suffix(self) -> str | None:
        """The text the last render appended to open the assistant turn.

        Reported by the native chat bridge beside the prompt it rendered, so it
        is the renderer's own statement of where the turn boundary sits rather
        than a guess made here about the template. Read only for a profile
        that renders through the bridge: `_active_profile_render` is written by
        that path alone, and on any other it would be whatever the previous
        bridge render left behind. None on every other path, which keeps the
        whole-prompt capture exactly as it is.
        """
        profile = getattr(self, "model_profile", None)
        if profile is None or not getattr(profile, "uses_native_chat_bridge", False):
            return None
        rendered = getattr(self, "_active_profile_render", None)
        if not isinstance(rendered, dict):
            return None
        suffix = rendered.get("generation_prompt")
        return suffix if isinstance(suffix, str) and suffix else None

    def _step_boundary_head(
        self,
        messages: list[NativeMessage],
        *,
        tools: list[dict] | None,
        thinking: bool | None,
    ) -> str | None:
        """The rendered prompt up to the last user turn, or None.

        The structured controller renders a STEP as the committed history
        followed by exactly one transient user turn -- the per-question
        guidance -- which the next STEP replaces. What the next STEP repeats
        is everything before it, so that is the head: the messages before the
        last user turn, rendered through the same renderer as the prompt, with
        the generation prompt the renderer appended stripped off again.

        Must run BEFORE the production render of the full prompt -- the
        bridge parser is tied to the most recent render -- and only for a
        profile that renders through the bridge, because only the bridge
        reports its generation prompt. None whenever the head cannot be
        stated exactly: no user turn, nothing before it, a renderer that
        reports no generation prompt, or a render that fails. None means no
        STEP checkpoint on this call, never a wrong one; the token-prefix
        check in `rolling_step_boundary` still has to pass afterwards.
        """
        profile = getattr(self, "model_profile", None)
        if profile is None or not getattr(profile, "uses_native_chat_bridge", False):
            return None
        last_user = None
        for index in range(len(messages) - 1, -1, -1):
            if messages[index].get("role") == "user":
                last_user = index
                break
        if not last_user:
            return None
        try:
            head_prompt = self.apply_chat_template(
                messages[:last_user], tools=tools, thinking=thinking
            )
        except Exception:
            return None
        generation_prompt = self._generation_prompt_suffix()
        if not generation_prompt or not head_prompt.endswith(generation_prompt):
            return None
        head = head_prompt[: len(head_prompt) - len(generation_prompt)]
        return head or None

    def _control_history_head(
        self,
        messages: list[NativeMessage],
        *,
        tools: list[dict] | None,
        thinking: bool | None,
    ) -> str | None:
        """The rendered prompt up to a control turn's own user turn(s), or None.

        A control call is the committed history plus the turn(s) the control
        protocol adds and throws away: the completion (or plan) message, and
        after a parse failure the repair message beneath it. Neither is ever
        repeated -- the next FINISH closes another question with its own
        message -- so the head the next control turn extends is the history
        before that trailing run of user turns. Measured on the normalized
        replay: every later FINISH's tokens were exactly its predecessor's up
        to that point (1581 of 2542, 2337 of 2751) and nothing beyond it.

        The run is taken at the tail only, and only of `user` turns: history
        ends with the action's `tool` result, which is what stops it. A STEP
        prompt is not shaped this way (its analyst turn precedes the guidance
        and IS history), which is why the STEP has its own head helper. Same
        preconditions and same fail-closed answer as `_step_boundary_head`:
        None means no history checkpoint on this call, never a wrong one; the
        token-prefix check in `rolling_step_boundary` still has to pass.
        """
        profile = getattr(self, "model_profile", None)
        if profile is None or not getattr(profile, "uses_native_chat_bridge", False):
            return None
        cut = len(messages)
        while cut > 0 and messages[cut - 1].get("role") == "user":
            cut -= 1
        # Nothing to checkpoint unless real history precedes the run: a head
        # that is only the system turn (PLAN, before any action) cannot be
        # extended by a later FINISH, whose system turn carries another tool
        # schema, so capturing it would cost ~75 MB and a snapshot for nothing.
        if cut == len(messages) or cut <= 1:
            return None
        try:
            head_prompt = self.apply_chat_template(
                messages[:cut], tools=tools, thinking=thinking
            )
        except Exception:
            return None
        generation_prompt = self._generation_prompt_suffix()
        if not generation_prompt or not head_prompt.endswith(generation_prompt):
            return None
        head = head_prompt[: len(head_prompt) - len(generation_prompt)]
        return head or None

    @property
    def _rolling_control_history_anchor_state(self) -> RollingRouteAnchorState:
        """The control lineage's history checkpoint; see `_rolling_route_anchor_state`."""
        return self._rolling_anchor_store().control_history_state

    @property
    def _rolling_step_anchor_state(self) -> RollingRouteAnchorState:
        """The ANALYSIS STEP checkpoint; see `_rolling_route_anchor_state`."""
        return self._rolling_anchor_store().step_state

    def _ornith_rolling_analysis_eligible(self, *, analysis_rolling_anchor: bool, thinking: bool) -> bool:
        """Same gate as the route lineage, asked about an analysis step.

        The prerequisites are identical because the risk is: only a verified
        Ornith profile, never with thinking or MTP, and only when the caller
        declared this call is part of an analysis chain.
        """
        if not analysis_rolling_anchor:
            return False
        profile = getattr(self, "model_profile", None)
        if not getattr(profile, "verified", False):
            return False
        if not cache_policy_for_profile(getattr(profile, "profile_id", None)).rolling_analysis:
            return False
        if thinking:
            return False
        if self.config.use_mtp_experimental or self._session.mtp_enabled:
            return False
        return True

    def _rolling_route_identity(
        self, *, tools: list[dict] | None, strategy_id: str = ROLLING_ROUTE_STRATEGY_ID
    ) -> RollingRouteIdentity:
        profile = getattr(self, "model_profile", None)
        return RollingRouteIdentity(
            strategy_id=strategy_id,
            session_id=str(self._session.session_id),
            profile_id=str(getattr(profile, "profile_id", "")),
            model_id=str(self.paths.model),
            template_id=str(getattr(profile, "template_sha256", "")),
            tool_schema_hash=hash_text(json.dumps(tools or [], sort_keys=True)),
            capability_summary_hash=hash_text(
                json.dumps(sorted(self._model_metadata_identity.items()), sort_keys=True)
            ),
            runtime_policy_hash=hash_text(
                json.dumps(
                    {"ctx": self.config.context_tokens, "thinking": bool(self.config.thinking)},
                    sort_keys=True,
                )
            ),
            native_version=runtime_library_filename("llama"),
            tools_mode="on",
            reset_generation=self._reset_generation,
        )

    @property
    def _rolling_route_anchor_state(self) -> RollingRouteAnchorState:
        """The CHAT-route checkpoint, owned by `RollingAnchorStore`.

        A property rather than a field so the existing readers keep working
        while there is exactly one authoritative copy. Clients built via
        `object.__new__` never run `__init__`, so a missing store reads as an
        empty checkpoint -- which is what "no anchor" already meant.
        """
        return self._rolling_anchor_store().route_state

    @_rolling_route_anchor_state.setter
    def _rolling_route_anchor_state(self, state: RollingRouteAnchorState) -> None:
        self._rolling_anchor_store()._route = state

    @property
    def _rolling_analysis_anchor_state(self) -> RollingRouteAnchorState:
        """The ANALYSIS checkpoint; see `_rolling_route_anchor_state`."""
        return self._rolling_anchor_store().analysis_state

    @_rolling_analysis_anchor_state.setter
    def _rolling_analysis_anchor_state(self, state: RollingRouteAnchorState) -> None:
        self._rolling_anchor_store()._analysis = state

    @_rolling_analysis_anchor_state.deleter
    def _rolling_analysis_anchor_state(self) -> None:
        # Before the extraction this was a plain attribute, so `del` was legal
        # and left the slot absent. The contract that matters is what absence
        # MEANS -- a missing checkpoint falls cold rather than raising -- so
        # deleting empties the slot instead of removing the accessor.
        self._rolling_anchor_store()._analysis = RollingRouteAnchorState()

    def _rolling_anchor_store(self) -> RollingAnchorStore:
        """The checkpoint owner, created on demand for a bare client."""
        store = self.__dict__.get("_rolling_anchors")
        if store is None:
            store = RollingAnchorStore()
            self._rolling_anchors = store
        return store

    def _rolling_anchor_slot(self, identity: RollingRouteIdentity | None) -> str:
        """Delegate: see `RollingAnchorStore.slot_for`."""
        return RollingAnchorStore.slot_for(identity)

    def _rolling_route_capture_allowed(
        self, prompt_tokens: list[int], identity: RollingRouteIdentity
    ) -> bool:
        """Whether this whole-prompt prefill replaces the slot's checkpoint.

        Used at the end-of-prefill capture site (the CHAT route call, and a
        control-lineage turn whose renderer reported no boundary). Applies
        `rolling_route_should_replace` and, when it says keep, records the
        miss and the prompt on the stored state so the next non-extending
        route prompt that builds on this latest miss (a reset or compacted
        conversation on the same session) is allowed to take the slot
        instead of leaving it cold forever. The record is dropped with
        the state it belongs to: a capture stores a fresh state.
        """
        slot_state = self._rolling_anchor_state_for(identity)
        if rolling_route_should_replace(slot_state, prompt_tokens, identity):
            return True
        self._store_rolling_anchor_state(
            identity,
            replace(
                slot_state,
                non_extending_misses=slot_state.non_extending_misses + 1,
                last_miss_tokens=list(prompt_tokens),
            ),
        )
        return False

    def _capture_whole_prompt_checkpoint(
        self,
        prompt_tokens: list[int],
        identity: RollingRouteIdentity,
        *,
        render_messages: list[NativeMessage] | None,
        render_tools: list[dict] | None,
    ) -> RollingRouteAnchorState:
        """The end-of-prefill capture: the prompt, and only the prompt.

        On the route lineage the state also records what the prompt was
        rendered from, which is what the post-final shadow re-renders, and
        the previous shadow is superseded: whether this prompt extended it
        or not, the checkpoint just taken is the one the next shadow builds
        on. A failed capture must not discard a still-usable checkpoint.
        """
        captured, _capture_meta = capture_rolling_route_anchor(
            self.lib.lib,
            self._session.ctx_tgt,
            prompt_tokens=prompt_tokens,
            identity=identity,
        )
        if not captured.valid:
            return captured
        if identity.strategy_id == ROLLING_ROUTE_STRATEGY_ID:
            captured = replace(captured, render_messages=render_messages, render_tools=render_tools)
            self._store_rolling_anchor_state(
                replace(identity, strategy_id=ROLLING_ROUTE_SHADOW_STRATEGY_ID),
                RollingRouteAnchorState(),
            )
        self._store_rolling_anchor_state(identity, captured)
        return captured

    def _rolling_anchor_state_for(self, identity: RollingRouteIdentity | None) -> RollingRouteAnchorState:
        """Delegate: see `RollingAnchorStore.state_for`."""
        return self._rolling_anchor_store().state_for(identity)

    def _store_rolling_anchor_state(
        self, identity: RollingRouteIdentity | None, state: RollingRouteAnchorState
    ) -> None:
        """Delegate: see `RollingAnchorStore.store`."""
        self._rolling_anchor_store().store(identity, state)

    def _invalidate_rolling_route_anchor(self, reason: str) -> None:
        """Delegate: see `RollingAnchorStore.invalidate`."""
        self._rolling_anchor_store().invalidate(reason)

    def _prepare_memory_with_ornith_rolling_route_anchor(self, prompt_tokens: list[int]) -> int:
        """Restore the rolling route checkpoint, then defer to strict append.

        The checkpoint only supplies candidate state and the committed-sequence
        bookkeeping; `_prepare_memory_for_prompt` still decides whether reuse is
        authorized, so PR #210's exact-prefix rule stays the single authority.
        """
        identity = self._rolling_route_identity_cache
        # The slot follows the staged identity, so a route prompt can only ever
        # meet a route checkpoint and an analysis prompt an analysis one. The
        # identity comparison inside `rolling_route_reuse_start` then still has
        # to pass, which is what rejects a stale checkpoint within a lineage.
        state = self._rolling_anchor_state_for(identity)
        reuse_start = rolling_route_reuse_start(state, prompt_tokens, identity)
        if identity is not None and identity.strategy_id == ROLLING_ROUTE_STRATEGY_ID:
            # The route checkpoint advanced past the committed reply, when
            # the post-final shadow took one. Same exact-prefix rule under
            # its own identity; the longer exact match wins, and a shadow
            # this prompt does not extend is simply not chosen -- the route
            # checkpoint it was built from is still here to serve.
            shadow_identity = replace(identity, strategy_id=ROLLING_ROUTE_SHADOW_STRATEGY_ID)
            shadow_state = self._rolling_anchor_state_for(shadow_identity)
            shadow_start = rolling_route_reuse_start(shadow_state, prompt_tokens, shadow_identity)
            if shadow_start is not None and (reuse_start is None or shadow_start > reuse_start):
                identity, state, reuse_start = shadow_identity, shadow_state, shadow_start
        if identity is not None and identity.strategy_id == ROLLING_ANALYSIS_STRATEGY_ID:
            # A control turn may be served by either of its two checkpoints:
            # the Stage A one (which its repair extends) or the history one
            # (which the next FINISH extends). Both are judged by the same
            # exact-prefix rule under their own identity; the longer exact
            # match wins, and a slot that cannot serve this prompt is simply
            # not chosen -- never truncated, never guessed.
            history_identity = replace(
                identity, strategy_id=ROLLING_CONTROL_HISTORY_STRATEGY_ID
            )
            history_state = self._rolling_anchor_state_for(history_identity)
            history_start = rolling_route_reuse_start(
                history_state, prompt_tokens, history_identity
            )
            if history_start is not None and (reuse_start is None or history_start > reuse_start):
                identity, state, reuse_start = history_identity, history_state, history_start
        if reuse_start is None:
            return self._prepare_memory_for_prompt(prompt_tokens)
        if list(self._committed().tokens) == list(state.tokens):
            # The live sequence already IS this checkpoint (a post-final
            # shadow leaves it resident and recorded): nothing to restore.
            self._session.cached_prompt_tokens = list(state.tokens)
            return self._prepare_memory_for_prompt(prompt_tokens)
        ok, restored, _meta = restore_rolling_route_anchor(
            self.lib.lib, self._session.ctx_tgt, state
        )
        self._store_rolling_anchor_state(identity, restored)
        if not ok:
            # A partial restore leaves KV unknown; clear before falling cold.
            self._clear_target_memory()
            self._session.cached_prompt_tokens.clear()
            self._invalidate_committed_sequence()
            return self._prepare_memory_for_prompt(prompt_tokens)
        # Hand strict append the exact tokens now resident so it can authorize.
        self._session.committed_sequence_tokens = list(state.tokens)
        self._session.cached_prompt_tokens = list(state.tokens)
        return self._prepare_memory_for_prompt(prompt_tokens)

    def post_final_route_shadow_eligible(self) -> bool:
        """Whether this profile advances its route checkpoint after a final."""
        profile = getattr(self, "model_profile", None)
        if not getattr(profile, "verified", False):
            return False
        if not cache_policy_for_profile(getattr(profile, "profile_id", None)).post_final_shadow:
            return False
        if self.config.thinking:
            return False
        if self.config.use_mtp_experimental or self._session.mtp_enabled:
            return False
        return True

    def advance_route_checkpoint_after_final(
        self, assistant_content: str, *, should_cancel=None
    ) -> dict[str, object]:
        """Decode the committed reply in ROUTE context, after the final call.

        The next route prompt is the checkpointed route prompt followed by
        the reply the final call just committed, the user's next turn and the
        generation prompt. Only the reply is known now, so only the reply --
        plus whatever the template emits before the user's text -- is decoded:
        the route checkpoint is restored, the delta is prefilled on top of it,
        and the result is captured into the shadow slot. Same work the next
        route call would have done, done while the model is otherwise idle.

        Preemptible: `should_cancel` is polled between prompt batches, and a
        shadow stopped early is captured at the exact boundary it reached --
        the tokens resident are exactly the tokens recorded, so a partial
        shadow is a shorter checkpoint, never a wrong one. Every refusal
        leaves the route checkpoint untouched. The live sequence afterwards is
        the shadow's, so the last completion can no longer be continued from
        the current context; this is called only after a final that stopped
        on its own, which is not the case continuation exists for.
        """
        started = time.monotonic()
        metadata: dict[str, object] = {"status": "skipped", "reason": None}

        def skipped(reason: str) -> dict[str, object]:
            metadata["reason"] = reason
            metadata["elapsed_ms"] = round((time.monotonic() - started) * 1000.0, 3)
            emit_route_shadow_event(metadata)
            return metadata

        if not self._session.ctx_tgt or not self._vocab:
            return skipped("native_client_not_loaded")
        if self._session.in_flight:
            return skipped("native_request_in_flight")
        if not self.post_final_route_shadow_eligible():
            return skipped("model_profile_ineligible")
        state = self._rolling_route_anchor_state
        if not state.valid or state.identity is None:
            return skipped("no_route_checkpoint")
        if state.identity.strategy_id != ROLLING_ROUTE_STRATEGY_ID or state.render_messages is None:
            return skipped("checkpoint_without_render_inputs")
        identity = self._rolling_route_identity(tools=state.render_tools)
        if state.identity != identity:
            # Session, reset generation, template, policy: anything that
            # changed since the capture makes those tokens someone else's.
            return skipped("checkpoint_identity_stale")
        if state.non_extending_misses > 0:
            # This turn's route prompt did not extend the checkpoint (a
            # compacted or reset conversation kept the older one): a reply
            # decoded on top of it could never be restored either.
            return skipped("checkpoint_missed_this_turn")
        if should_cancel is not None and should_cancel():
            # A request is already on its way: not worth a render or a restore.
            return skipped("request_waiting")
        metadata["checkpoint_tokens"] = len(state.tokens)
        head_tokens, reason = rolling_shadow_head(
            state.tokens,
            messages=state.render_messages,
            tools=state.render_tools,
            assistant_content=assistant_content,
            render=lambda messages, tools: self.apply_chat_template(messages, tools=tools, thinking=False),
            tokenize=self.tokenize,
        )
        if head_tokens is None:
            return skipped(reason)
        n_head = len(head_tokens)
        metadata["shadow_tokens"] = n_head
        metadata["delta_tokens"] = n_head - len(state.tokens)
        if n_head > int(self.config.context_tokens):
            # The next route prompt cannot fit either; the context manager
            # will rewrite the history before it is sent.
            return skipped("context_budget")
        lib = self.lib.lib
        self.reset_cancel()
        ok, restored, _meta = restore_rolling_route_anchor(lib, self._session.ctx_tgt, state)
        self._store_rolling_anchor_state(state.identity, restored)
        # Whatever happens below, the last completion's context is gone.
        self._session.continuation_ready = False
        if not ok:
            self._clear_target_memory()
            return skipped("checkpoint_restore_failed")
        token_array = (llama_token * n_head)(*head_tokens)
        step = max(1, min(self.config.progress_step, self.config.batch_size))
        processed = len(state.tokens)
        # One prompt batch at a time, preemption checked in between: a shadow
        # that yields holds exactly `processed` tokens, and yielding never
        # goes through `cancel()` (which would also drop the fixed-head
        # checkpoints of a profile that owns some). A cancel that arrives any
        # other way -- `/cancel` with nothing in flight -- can hit the abort
        # callback inside a running batch, after which the resident sequence
        # is unknown; that case is told apart below and dropped, never captured.
        preempted = False
        try:
            while processed < n_head:
                if (should_cancel is not None and should_cancel()) or self.cancel_event.is_set():
                    # Both are boundary yields: nothing has run since the
                    # last batch completed, so `processed` is exactly resident.
                    preempted = True
                    break
                processed = self._decode_prompt_range(
                    token_array,
                    processed=processed,
                    end=min(n_head, processed + step),
                    step=step,
                    total=n_head,
                    reused=len(state.tokens),
                )
                if self.cancel_event.is_set():
                    # Set DURING the batch: the abort callback may have cut
                    # it short and the range decoder still counted it.
                    self._clear_target_memory()
                    self.reset_cancel()
                    return skipped("cancelled")
        except Exception as exc:
            # The sequence is unknown past the checkpoint: drop it entirely.
            self._clear_target_memory()
            self.reset_cancel()
            metadata["error"] = str(exc)
            return skipped("decode_failed")
        self.reset_cancel()
        metadata["decoded_tokens"] = processed - len(state.tokens)
        metadata["preempted"] = preempted
        if processed <= len(state.tokens):
            # Nothing decoded: the live sequence is the checkpoint itself.
            self._session.cached_prompt_tokens = list(state.tokens)
            self._committed().adopt(state.tokens)
            return skipped("preempted_before_first_batch")
        shadow_tokens = head_tokens[:processed]
        shadow_identity = replace(identity, strategy_id=ROLLING_ROUTE_SHADOW_STRATEGY_ID)
        captured, capture_meta = capture_rolling_route_anchor(
            lib, self._session.ctx_tgt, prompt_tokens=shadow_tokens, identity=shadow_identity
        )
        # The live sequence is exactly `shadow_tokens` either way; record it
        # so the strict-append rule can serve the next route prompt even if
        # the capture below failed.
        self._session.cached_prompt_tokens = list(shadow_tokens)
        self._committed().adopt(shadow_tokens)
        if not captured.valid:
            metadata["capture_fallback_reason"] = capture_meta.get("fallback_reason")
            return skipped("checkpoint_capture_failed")
        self._store_rolling_anchor_state(shadow_identity, captured)
        metadata["status"] = "partial" if processed < n_head else "advanced"
        metadata["checkpoint_size_bytes"] = captured.checkpoint_size
        metadata["elapsed_ms"] = round((time.monotonic() - started) * 1000.0, 3)
        emit_route_shadow_event(metadata)
        return metadata

    def _prepare_memory_with_route_anchor(self, plan: _RouteAnchorRuntimePlan) -> tuple[int, int, dict[str, object]]:
        if not self._session.ctx_tgt:
            raise RuntimeError("native client not loaded")
        metadata = dict(plan.metadata)
        metadata["restore_attempted"] = True
        state_kwargs = self._route_anchor_state_kwargs(plan)
        if self._route_prefix_anchor_state.valid:
            self._clear_target_memory()
            ok, restored_state, restore_meta = restore_prefix_anchor(
                self._route_prefix_anchor_state,
                lib=self.lib.lib,
                ctx=self._session.ctx_tgt,
                prefix_hash=plan.prefix_hash,
                token_count=len(plan.prefix_tokens),
                enabled=True,
                **state_kwargs,
            )
            self._route_prefix_anchor_state = restored_state
            metadata.update(_route_anchor_metadata_from_prefix(restore_meta, prefix_hash=plan.prefix_hash))
            if ok:
                self._session.cached_prompt_tokens = list(plan.prefix_tokens)
                return len(plan.prefix_tokens), len(plan.prefix_tokens), metadata
            return -1, 0, metadata

        self._clear_target_memory()
        token_array = (llama_token * len(plan.prefix_tokens))(*plan.prefix_tokens)
        step = max(1, min(self.config.progress_step, self.config.batch_size))
        self._decode_prompt_range(
            token_array,
            processed=0,
            end=len(plan.prefix_tokens),
            step=step,
            total=len(plan.prefix_tokens),
            on_progress=None,
            should_cancel=None,
        )
        self._session.cached_prompt_tokens = list(plan.prefix_tokens)
        state, capture_meta = capture_prefix_anchor(
            lib=self.lib.lib,
            ctx=self._session.ctx_tgt,
            prefix_hash=plan.prefix_hash,
            token_count=len(plan.prefix_tokens),
            enabled=True,
            **state_kwargs,
        )
        self._route_prefix_anchor_state = state
        metadata.update(_route_anchor_metadata_from_prefix(capture_meta, prefix_hash=plan.prefix_hash))
        metadata["route_anchor_miss"] = True
        if not state.valid:
            metadata["fallback_reason"] = metadata.get("fallback_reason") or state.invalidation_reason or "capture_failed"
            self._clear_target_memory()
            return -1, 0, metadata
        return len(plan.prefix_tokens), 0, metadata

    def _clear_target_memory(self) -> None:
        if not self._session.ctx_tgt:
            raise RuntimeError("native client not loaded")
        mem = self.lib.lib.llama_get_memory(self._session.ctx_tgt)
        if mem:
            self.lib.lib.llama_memory_clear(mem, True)
        self._session.cached_prompt_tokens.clear()

        self._invalidate_committed_sequence()

    def _route_anchor_state_kwargs(self, plan: _RouteAnchorRuntimePlan) -> dict[str, str | None]:
        return {
            "model_id": str(self.paths.model),
            "template_id": "gemma4-route-prefix-v1",
            "tool_schema_hash": plan.segments.stable_prefix_hash,
            "capability_summary_hash": plan.segments.stable_prefix_hash,
            "runtime_policy_hash": plan.segments.stable_prefix_hash,
            "route_contract_hash": plan.segments.stable_prefix_hash,
            "backend_version": "orbit-native",
            "native_version": runtime_library_filename("llama"),
            "tools_mode": "on",
        }

    def _route_anchor_key(self, segments: RoutePromptSegments) -> str:
        return compute_prefix_anchor_key(
            model_id=str(self.paths.model),
            template_id="gemma4-route-prefix-v1",
            tool_schema_hash=segments.stable_prefix_hash,
            capability_summary_hash=segments.stable_prefix_hash,
            runtime_policy_hash=segments.stable_prefix_hash,
            route_contract_hash=segments.stable_prefix_hash,
            backend_version="orbit-native",
            native_version=runtime_library_filename("llama"),
            tools_mode="on",
        )

    def _route_anchor_segments_for_prompt(
        self,
        messages: list[NativeMessage],
        *,
        tools: list[dict] | None,
        thinking: bool,
        prompt: str,
    ) -> RoutePromptSegments | None:
        profile = getattr(self, "model_profile", None)
        if profile is not None and not profile.gemma_prefix_reuse_supported:
            emit_route_prefix_anchor_event(
                _route_anchor_metadata(
                    enabled=False,
                    attempted=False,
                    prefix_hash=None,
                    fallback_reason="model_profile_ineligible",
                )
            )
            return None
        if not prefix_anchor_enabled():
            emit_route_prefix_anchor_event(
                _route_anchor_metadata(
                    enabled=False,
                    attempted=True,
                    prefix_hash=None,
                    fallback_reason="anchor_disabled",
                )
            )
            return None
        if tools or thinking:
            emit_route_prefix_anchor_event(
                _route_anchor_metadata(
                    enabled=True,
                    attempted=True,
                    prefix_hash=None,
                    fallback_reason="route_anchor_ineligible_mode",
                )
            )
            return None
        try:
            segments = render_gemma4_route_prompt_segments([dict(message) for message in messages], thinking=False)
        except Exception:
            emit_route_prefix_anchor_event(
                _route_anchor_metadata(
                    enabled=True,
                    attempted=True,
                    prefix_hash=None,
                    fallback_reason="route_segment_render_failed",
                )
            )
            return None
        if segments.full_prompt_text != prompt:
            emit_route_prefix_anchor_event(
                _route_anchor_metadata(
                    enabled=True,
                    attempted=True,
                    prefix_hash=segments.stable_prefix_hash,
                    fallback_reason="route_prompt_mismatch",
                )
            )
            return None
        return segments

    def _final_prefix_segments_for_prompt(
        self,
        messages: list[NativeMessage],
        *,
        tools: list[dict] | None,
        thinking: bool,
        prompt: str,
    ) -> RoutePromptSegments | None:
        roles = [message.get("role") for message in messages]
        if tools or thinking or roles != ["system", "user", "system"]:
            self._record_final_prefix_fallback("ineligible_prompt_family")
            return None
        try:
            segments = render_gemma4_route_prompt_segments(messages, thinking=False)
        except Exception:
            self._record_final_prefix_fallback("prompt_render_failed")
            return None
        if segments.full_prompt_text != prompt:
            self._record_final_prefix_fallback("prompt_render_mismatch")
            return None
        return segments

    def _final_prefix_experiment_eligible(self, requested: bool) -> bool:
        return (
            requested
            and self.config.final_prefix_experiment_enabled
            and not self.config.use_mtp_experimental
            and (
                getattr(self, "model_profile", None) is None
                or getattr(self, "model_profile").gemma_prefix_reuse_supported
            )
        )

    def _final_prefix_plan(
        self,
        prompt: str,
        prompt_tokens: list[int],
        segments: RoutePromptSegments | None,
    ) -> _RouteAnchorRuntimePlan | None:
        if segments is None:
            return None
        stable_tokens = self.tokenize(segments.stable_prefix_text)
        if (
            len(prompt_tokens) <= FINAL_PREFIX_TOKEN_COUNT
            or len(stable_tokens) != FINAL_PREFIX_TOKEN_COUNT
            or prompt_tokens[:FINAL_PREFIX_TOKEN_COUNT] != stable_tokens
        ):
            self._record_final_prefix_fallback("prefix_token_count_mismatch")
            return None
        prefix_tokens = stable_tokens
        if segments.full_prompt_text != prompt:
            self._record_final_prefix_fallback("prefix_identity_mismatch")
            return None
        token_hash = _stable_tokens_hash_hex(prefix_tokens)
        prefix_hash = compute_prefix_anchor_key(
            **self._final_prefix_state_kwargs(segments, token_hash=token_hash)
        )
        return _RouteAnchorRuntimePlan(
            segments=segments,
            prefix_tokens=prefix_tokens,
            prefix_hash=prefix_hash,
            metadata={"prefix_token_count": len(prefix_tokens), "prefix_token_hash": token_hash},
        )

    def _prepare_memory_with_final_prefix(self, plan: _RouteAnchorRuntimePlan, prompt_tokens: list[int]) -> tuple[int, int]:
        if not self._session.ctx_tgt:
            raise RuntimeError("native client not loaded")
        token_hash = _stable_tokens_hash_hex(plan.prefix_tokens)
        state_kwargs = self._final_prefix_state_kwargs(plan.segments, token_hash=token_hash)
        if self._final_prefix_anchor_state.valid:
            self._clear_target_memory()
            ok, restored, metadata = restore_prefix_anchor(
                self._final_prefix_anchor_state,
                lib=self.lib.lib,
                ctx=self._session.ctx_tgt,
                prefix_hash=plan.prefix_hash,
                token_count=len(plan.prefix_tokens),
                enabled=True,
                **state_kwargs,
            )
            self._final_prefix_anchor_state = restored
            if ok:
                self._session.cached_prompt_tokens = list(plan.prefix_tokens)
                self._final_prefix_store().mark_ready(
                    len(plan.prefix_tokens), restored=True
                )
                return len(plan.prefix_tokens), len(plan.prefix_tokens)
            self._final_prefix_store().mark_not_ready()
            self._record_final_prefix_fallback(str(metadata.get("fallback_reason") or "restore_failed"))
            self._clear_target_memory()
            return 0, self._prepare_memory_for_prompt(prompt_tokens)

        self._clear_target_memory()
        token_array = (llama_token * len(plan.prefix_tokens))(*plan.prefix_tokens)
        try:
            self._decode_prompt_range(
                token_array,
                processed=0,
                end=len(plan.prefix_tokens),
                step=min(self.config.progress_step, self.config.batch_size),
                total=len(plan.prefix_tokens),
            )
            state, metadata = capture_prefix_anchor(
                lib=self.lib.lib,
                ctx=self._session.ctx_tgt,
                prefix_hash=plan.prefix_hash,
                token_count=len(plan.prefix_tokens),
                enabled=True,
                **state_kwargs,
            )
        except Exception:
            self._record_final_prefix_fallback("capture_exception")
            self._clear_target_memory()
            return 0, self._prepare_memory_for_prompt(prompt_tokens)
        self._final_prefix_anchor_state = state
        if not state.valid:
            self._final_prefix_store().mark_not_ready()
            self._record_final_prefix_fallback(str(metadata.get("fallback_reason") or "capture_failed"))
            self._clear_target_memory()
            return 0, self._prepare_memory_for_prompt(prompt_tokens)
        self._session.cached_prompt_tokens = list(plan.prefix_tokens)
        self._final_prefix_store().mark_ready(
            len(plan.prefix_tokens), captured=True
        )
        return len(plan.prefix_tokens), 0

    @property
    def _final_prefix_anchor_state(self) -> PrefixAnchorState:
        """The final-prefix checkpoint, owned by `FinalPrefixStore`."""
        return self._final_prefix_store().anchor

    @_final_prefix_anchor_state.setter
    def _final_prefix_anchor_state(self, state: PrefixAnchorState) -> None:
        self._final_prefix_store().anchor = state

    @property
    def _final_prefix_status(self) -> FinalPrefixExperimentStatus:
        """The experiment counters, owned by `FinalPrefixStore`."""
        return self._final_prefix_store().status

    @_final_prefix_status.setter
    def _final_prefix_status(self, status: FinalPrefixExperimentStatus) -> None:
        # Assigning the whole status object worked before the extraction, and
        # several tests build a client that way. Replacing the owner's status
        # keeps that legal without a second copy.
        self._final_prefix_store()._status = status

    def _final_prefix_store(self) -> FinalPrefixStore:
        """The owner, created on demand for a bare client.

        Clients built via `object.__new__` never run `__init__`, and before the
        extraction those simply had the two attributes missing. Creating on
        demand keeps them working without an eager-init requirement.
        """
        store = self.__dict__.get("_final_prefix")
        if store is None:
            store = FinalPrefixStore()
            self._final_prefix = store
        return store

    def _final_prefix_state_kwargs(self, segments: RoutePromptSegments, *, token_hash: str) -> dict[str, str]:
        config_id = (
            f"ctx={self.config.context_tokens}:batch={self.config.batch_size}:"
            f"ubatch={self.config.ubatch_size}:threads={self.config.threads}:"
            f"threads_batch={self.config.threads_batch}"
        )
        return {
            "model_id": str(self.paths.model),
            "template_id": f"gemma4-final-prefix-v2:{config_id}",
            "tool_schema_hash": "none",
            "capability_summary_hash": "none",
            "runtime_policy_hash": segments.stable_prefix_hash,
            "route_contract_hash": token_hash,
            "backend_version": "orbit-native",
            "native_version": runtime_library_filename("llama"),
            "tools_mode": "final_from_tool:thinking=off",
        }

    def _record_final_prefix_fallback(self, reason: str) -> None:
        """Delegate: see `FinalPrefixStore.record_fallback`."""
        self._final_prefix_store().record_fallback(reason)

    def _invalidate_final_prefix(self, reason: str) -> None:
        """Delegate: see `FinalPrefixStore.invalidate`."""
        self._final_prefix_store().invalidate(reason)

    def _continue_generation_from_current_context(
        self,
        *,
        max_tokens: int,
        on_progress=None,
        on_token=None,
        should_cancel=None,
    ) -> NativeTimings:
        if not self._session.continuation_ready:
            raise RuntimeError("no active continuation state")
        # Continuation decodes further tokens into the SAME sequence, extending
        # KV past the recorded identity. The extension cannot be committed
        # either, because this path may raise after a partial decode, so the
        # only provable state is "identity unknown".
        self._invalidate_committed_sequence()
        self.reset_cancel()
        self._last_completion_used_mtp = False
        self._last_completion_generation_cap = max_tokens
        request_timing = _RequestTiming.start()
        generated, gen_ms, cancelled = self._generate_from_current_context(
            max_tokens=max_tokens,
            on_progress=on_progress,
            on_token=on_token,
            should_cancel=should_cancel,
            request_timing=request_timing,
        )
        timings = NativeTimings(
            prompt_tokens=0,
            output_tokens=generated,
            reused_prompt_tokens=0,
            evaluated_prompt_tokens=0,
            prefill_ms=0.0,
            generation_ms=gen_ms,
            cancelled=cancelled,
            backend_ttft_ms=request_timing.backend_ttft_ms(),
        )
        self._session.last_metrics = timings
        self._session.continuation_ready = _can_continue_from_timings(timings)
        return timings

    def _generate_from_current_context(
        self,
        *,
        max_tokens: int,
        on_progress=None,
        on_token=None,
        should_cancel=None,
        sampler_override=None,
        utf8_errors: str = "replace",
        request_timing: _RequestTiming | None = None,
        reasoning_frame=None,
    ) -> tuple[int, float, bool]:
        if not self._session.ctx_tgt or not self._session.sampler or not self._vocab:
            raise RuntimeError("native client not loaded")
        lib = self.lib.lib
        if self.config.moe_expert_usage_enabled:
            self.lib.set_expert_usage_phase(2)
        sampler = sampler_override or self._session.sampler
        # Overrides are newly owned per request and may already be primed
        # with the template generation prefix. Only the reusable default resets.
        if sampler_override is None:
            lib.llama_sampler_reset(sampler)
        self.last_target_only_token_hashes = []
        # Exact ids decoded into KV during this generation. An EOG token breaks
        # before llama_decode, so it never joins the resident sequence.
        self.last_committed_generated_tokens = []
        self.last_target_only_first_sample_trace = None
        generated = 0
        gen_start = lib.llama_time_us()
        decoder = codecs.getincrementaldecoder("utf-8")(utf8_errors)
        sample_activations = on_progress is not None and sampling_enabled.get()
        while generated < max_tokens and not self.cancel_event.is_set():
            if should_cancel and should_cancel():
                self.cancel()
                break
            first_sample_before = None
            if generated == 0 and _mtp_trace_enabled():
                first_sample_before = self._target_only_first_sample_metadata(path_name="target_only", generated_count=generated)
            forced = None
            if reasoning_frame is not None:
                forced = reasoning_frame.next_forced(
                    utf8_pending=bool(decoder.getstate()[0]), remaining=max_tokens - generated,
                )
            if forced is None:
                token = lib.llama_sampler_sample(sampler, self._session.ctx_tgt, -1)
                if reasoning_frame is not None:
                    reasoning_frame.observe(token)
            else:
                token = forced
            # This vendored llama_sampler_sample() accepts into its sampler chain.
            # Preserve the historical default-sampler call, but do not accept a
            # profile-local grammar twice.
            if sampler_override is None:
                lib.llama_sampler_accept(sampler, token)
            if lib.llama_vocab_is_eog(self._vocab, token):
                break
            if request_timing is not None and request_timing.first_generated_ns is None:
                request_timing.mark_first_generated()
            self.last_target_only_token_hashes.append(_stable_token_hash(int(token)))
            if first_sample_before is not None:
                first_sample_after = self._target_only_first_sample_metadata(path_name="target_only", generated_count=generated + 1)
                self.last_target_only_first_sample_trace = {
                    **first_sample_before,
                    "first_sample_hash": self.last_target_only_token_hashes[-1],
                    "sampler_state_hash_after": None,
                    "ctx_frontier_min_after": first_sample_after.get("ctx_frontier_min"),
                    "ctx_frontier_max_after": first_sample_after.get("ctx_frontier_max"),
                    "ctx_frontier_hash_after": first_sample_after.get("ctx_frontier_hash"),
                    "generated_count_after": generated + 1,
                }
            text = decoder.decode(self._token_to_bytes(token), final=False)
            if text and on_token:
                on_token(text)
            one_token = (llama_token * 1)(token)
            batch = lib.llama_batch_get_one(one_token, 1)
            steering = getattr(self, "_directional_steering", None)
            measure = bool(sample_activations and steering is not None and generated % SAMPLE_INTERVAL == 0)
            if steering is not None:
                decode_rc = (self._decode_target(batch, 1, measure_activations=True) if measure
                             else self._decode_target(batch, 1))
            else:
                decode_rc = lib.llama_decode(self._session.ctx_tgt, batch)
            if kv_diag_enabled():
                # Sampled after the call: on rc=1 llama.cpp restores the memory
                # to its pre-call state, so this reads exactly the frontier that
                # rejected the batch.
                #
                # The guard runs once per generated token. Measured at ~0.9 us
                # against a ~100 ms token on this hardware -- 0.0009% of one
                # token, ~1.8 ms across a full 2048-token generation -- so the
                # disabled path costs an environment read and nothing native.
                emit_decode_kv_state(
                    stage="generation",
                    ctx=self._session.ctx_tgt,
                    lib=lib,
                    ctx_capacity=self.config.context_tokens,
                    batch_tokens=1,
                    decode_rc=int(decode_rc),
                    iteration=generated,
                )
            if decode_rc == 0:
                self.last_committed_generated_tokens.append(int(token))
            generated += 1
            if on_progress:
                progress = _measured_progress("generation", generated, max_tokens, elapsed_us=lib.llama_time_us() - gen_start)
                if measure and decode_rc == 0:
                    progress = replace(progress, lab_activations=steering.sample())
                on_progress(progress)
            if decode_rc != 0:
                if decode_rc == 2 and self.cancel_event.is_set():
                    break
                raise RuntimeError(f"llama_decode failed during generation: {decode_rc}")
        text = decoder.decode(b"", final=True)
        if text and on_token:
            on_token(text)
        gen_ms = (lib.llama_time_us() - gen_start) / 1000.0
        return generated, gen_ms, self.cancel_event.is_set()

    def _target_only_first_sample_metadata(self, *, path_name: str, generated_count: int) -> dict[str, object]:
        if not self._session.ctx_tgt or not self._vocab:
            return {}
        lib = self.lib.lib
        mem = lib.llama_get_memory(self._session.ctx_tgt)
        frontier_min = int(lib.llama_memory_seq_pos_min(mem, 0)) if mem and hasattr(lib, "llama_memory_seq_pos_min") else -1
        frontier_max = int(lib.llama_memory_seq_pos_max(mem, 0)) if mem and hasattr(lib, "llama_memory_seq_pos_max") else -1
        prompt_tokens = list(self._session.cached_prompt_tokens)
        return {
            "path_name": path_name,
            "prompt_hash": _stable_tokens_hash_hex(prompt_tokens),
            "prompt_count": len(prompt_tokens),
            "ctx_n_past": frontier_max + 1 if frontier_max >= 0 else 0,
            "ctx_frontier_min": frontier_min,
            "ctx_frontier_max": frontier_max,
            "ctx_frontier_hash": _stable_frontier_hash_hex(frontier_min, frontier_max),
            "ctx_max_pos": frontier_max,
            "batch_n_tokens": self._last_prompt_decode_batch_n_tokens,
            "logits_row_count": 1,
            "n_outputs": 1,
            "last_logits_hash": self._last_logits_hash(),
            "sampler_config_hash": _canonical_greedy_sampler_hash(),
            "sampler_state_hash": None,
            "sampler_chain_type": "llama_sampler_chain+greedy",
            "seed_hash": None,
            "temperature": 0.0,
            "top_k": 1,
            "top_p": 1.0,
            "min_p": 0.0,
            "repeat_penalty": 1.0,
            "generated_count": generated_count,
        }

    def _last_logits_hash(self) -> int | None:
        if not self._session.ctx_tgt or not self._vocab:
            return None
        lib = self.lib.lib
        ptr = lib.llama_get_logits_ith(self._session.ctx_tgt, -1)
        if not ptr:
            return None
        n_vocab = int(lib.llama_vocab_n_tokens(self._vocab))
        if n_vocab <= 0:
            return None
        payload = ctypes.string_at(ptr, n_vocab * sizeof(c_float))
        hash_value = 1469598103934665603
        for byte in payload:
            hash_value ^= byte
            hash_value = (hash_value * 1099511628211) & 0xFFFFFFFFFFFFFFFF
        return hash_value

    def tokenize(self, prompt: str) -> list[int]:
        if not self._vocab:
            raise RuntimeError("native client not loaded")
        if isinstance(prompt, RenderedChatPrompt):
            result = []
            for index, (text, is_input) in enumerate(prompt.parts):
                result.extend(self._tokenize_text(
                    text, add_special=index == 0 and not prompt.startswith("<bos>"),
                    parse_special=not is_input,
                ))
            return result
        return self._tokenize_text(prompt, add_special=not prompt.startswith("<bos>"))

    def count_text_tokens(self, text: str) -> int:
        if not self._vocab:
            raise RuntimeError("native client not loaded")
        return len(self._tokenize_text(text, add_special=False))

    def count_chat_tokens(
        self,
        messages: list[NativeMessage],
        *,
        tool_choice: str = "auto",
        tools: list[dict] | None = None,
        thinking: bool | None = None,
    ) -> int:
        count, _rendered_hash, _token_hash = self.inspect_chat_tokens(
            messages,
            tools=tools,
            **({"tool_choice": tool_choice} if tool_choice != "auto" else {}),
            thinking=thinking,
        )
        return count

    def inspect_chat_tokens(
        self,
        messages: list[NativeMessage],
        *,
        tool_choice: str = "auto",
        tools: list[dict] | None = None,
        thinking: bool | None = None,
    ) -> tuple[int, str, str]:
        prompt = self.apply_chat_template(
            messages, tools=tools, thinking=thinking,
            **({"tool_choice": tool_choice} if tool_choice != "auto" else {}),
        )
        token_ids = self.tokenize(prompt)
        token_digest = hashlib.sha256()
        for token in token_ids:
            token_digest.update(int(token).to_bytes(4, byteorder="little", signed=True))
        return (
            len(token_ids),
            hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            token_digest.hexdigest(),
        )

    def inspect_artifact_content_tokens(
        self,
        messages: list[NativeMessage],
    ) -> tuple[int, str, str]:
        profile = getattr(self, "model_profile", None)
        if getattr(profile, "profile_id", None) == QWEN3_CODER_PROFILE_ID:
            framed_messages = qwen3_coder_artifact_messages(messages)
            rendered = self.apply_chat_template(framed_messages, tools=None, thinking=False)
            prompt = qwen3_coder_artifact_prompt(rendered)
        else:
            prompt = self.apply_chat_template(messages, tools=None, thinking=False)
        token_ids = self.tokenize(prompt)
        token_digest = hashlib.sha256()
        for token in token_ids:
            token_digest.update(int(token).to_bytes(4, byteorder="little", signed=True))
        return (
            len(token_ids),
            hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            token_digest.hexdigest(),
        )

    def _content_token_count(self, text: str) -> int:
        if not text:
            return 0
        return len(self._tokenize_text(text, add_special=False))

    def _tokenize_text(self, text: str, *, add_special: bool, parse_special: bool = True) -> list[int]:
        lib = self.lib.lib
        prompt_bytes = text.encode()
        n_prompt = -lib.llama_tokenize(self._vocab, prompt_bytes, len(prompt_bytes), None, 0, add_special, parse_special)
        if n_prompt <= 0:
            return []
        token_array = (llama_token * n_prompt)()
        rc = lib.llama_tokenize(self._vocab, prompt_bytes, len(prompt_bytes), token_array, n_prompt, add_special, parse_special)
        if rc < 0:
            raise RuntimeError("failed to tokenize prompt")
        return [int(token_array[i]) for i in range(n_prompt)]

    def _aligned_prefix_store(self) -> AlignedPrefixCache:
        cache = getattr(self, "_aligned_prefix_cache", None)
        if cache is None:
            profile_id = getattr(getattr(self, "model_profile", None), "profile_id", None)
            cache = (AlignedPrefixCache(prefix_tokens=INKLING_AUTO_PREFIX_TOKENS)
                     if profile_id == INKLING2_IQ1S_PROFILE_ID else AlignedPrefixCache())
            self._aligned_prefix_cache = cache
        return cache

    def _invalidate_aligned_prefix(self, reason: str) -> None:
        for name in ("_aligned_prefix_cache", "_inkling_recent_prefix"):
            cache = getattr(self, name, None)
            if cache is not None:
                cache.clear(reason)

    def _aligned_prefix_eligible(self, *, thinking: bool) -> bool:
        profile = getattr(self, "model_profile", None)
        if not getattr(profile, "verified", False):
            return False
        if not cache_policy_for_profile(getattr(profile, "profile_id", None)).aligned_prompt_checkpoint:
            return False
        gpu = getattr(getattr(self, "paths", None), "accelerator", "cpu") == "intel-gpu"
        layout = self._gpu_aligned_prefix_layout() if gpu else (
            aligned_prefix_enabled() and aligned_prefix_config(self.config))
        return (layout and not thinking
                and current_reasoning_effort() in (None, "none")
                and not self._session.mtp_enabled
                and getattr(self, "_persistent_mtp_runtime", None) is None
                and self._session.prompt_cache_mode == "chat:thinking=off")

    def _gpu_aligned_prefix_layout(self) -> bool:
        from .aligned_prefix_cache import gpu_config, gpu_enabled

        status = getattr(self, "_acceleration_status", {})
        return (gpu_enabled() and gpu_config(self.config)
                and getattr(self.paths, "abi_profile", None) == "mainline-b12611"
                and bool(getattr(self, "_gpu_prefix_backend_identity", None))
                and status.get("active") == "intel-gpu"
                and status.get("gpu_weight_bytes", 0) > 0)

    def _inkling_auto_prefill_eligible(self, thinking, messages) -> bool:
        profile = getattr(self, "model_profile", None)
        if (not getattr(profile, "verified", False) or profile.profile_id != INKLING2_IQ1S_PROFILE_ID
                or thinking or not messages or self._session.prompt_cache_mode != "tools:thinking=off"
                or current_reasoning_effort() not in (None, "none")
                or self._session.mtp_enabled or getattr(self, "_persistent_mtp_runtime", None) is not None):
            return False
        from orbit.runtime.native_auto import is_request

        if not is_request(messages):
            return False
        accelerator = getattr(getattr(self, "paths", None), "accelerator", None)
        if accelerator == "intel-gpu":
            return self._gpu_aligned_prefix_layout()
        return accelerator == "cpu" and aligned_prefix_config(self.config)

    def _aligned_prefix_identity(self) -> str:
        identity = {
            "strategy": "aligned-prefill-1024-v1",
            "reasoning_effort": current_reasoning_effort() or "none",
            "context": str(self._session.ctx_tgt),
            "model": str(self.paths.model),
            "profile": self.model_profile.profile_id,
            "template": self.model_profile.template_sha256,
            "metadata": sorted(self._model_metadata_identity.items()),
            "native": self._qwen_backend_build_identity(),
            "config": repr(self.config),
            "session": self._session.session_id,
            "reset": self._reset_generation,
        }
        if self.model_profile.profile_id == INKLING2_IQ1S_PROFILE_ID:
            identity["strategy"] = "inkling-auto-prefill-768-ubatch-v2"
        if getattr(self.paths, "accelerator", "cpu") == "intel-gpu":
            strategy = ("inkling-auto-prefill-768-vulkan-v1"
                        if self.model_profile.profile_id == INKLING2_IQ1S_PROFILE_ID
                        else "aligned-prefill-1024-gpu-v1")
            identity.update(strategy=strategy, vulkan=self._gpu_prefix_backend_identity,
                            device=self._acceleration_status)
        steering = self.directional_steering_status()
        if steering is not None:
            identity["directional_steering"] = steering
        return hash_text(json.dumps(identity, sort_keys=True))

    def _prepare_memory_with_aligned_prefix(self, prompt_tokens: list[int], identity: str) -> int:
        cache = self._aligned_prefix_store()
        recent = getattr(self, "_inkling_recent_prefix", None)
        for checkpoint in (recent, cache):
            if checkpoint is None or not checkpoint.matches(prompt_tokens, identity):
                continue
            resident = getattr(self._session, "committed_sequence_tokens", None)
            if (cache.prefix_tokens == INKLING_AUTO_PREFIX_TOKENS and resident
                    and len(prompt_tokens) > len(resident) > checkpoint.prefix_tokens
                    and prompt_tokens[:len(resident)] == resident):
                return self._prepare_memory_for_prompt(prompt_tokens)
            self._clear_target_memory()
            if checkpoint.restore(self.lib.lib, self._session.ctx_tgt, prompt_tokens, identity):
                prefix = prompt_tokens[:checkpoint.prefix_tokens]
                self._session.committed_sequence_tokens = prefix
                self._session.cached_prompt_tokens = list(prefix)
                return self._prepare_memory_for_prompt(prompt_tokens)
            self._clear_target_memory()
        return self._prepare_memory_for_prompt(prompt_tokens)

    def _prepare_memory_for_prompt(self, prompt_tokens: list[int]) -> int:
        if not self._session.ctx_tgt:
            raise RuntimeError("native client not loaded")
        lib = self.lib.lib
        common = 0
        # Strict append-only continuation. When the resident KV sequence is a
        # token-exact prefix of this prompt, the sequence stays intact and only
        # the new suffix is prefilled. No partial seq_rm is attempted, which is
        # what makes this safe on hybrid/iSWA caches that legitimately refuse
        # to discard an arbitrary prefix. Anything less than exact identity
        # falls through to the existing behaviour.
        committed = getattr(self._session, "committed_sequence_tokens", None)
        if (
            committed
            and not self._qwen3_coder_native_protocol()
            and len(prompt_tokens) > len(committed)
            and prompt_tokens[: len(committed)] == committed
        ):
            self._session.cached_prompt_tokens = list(prompt_tokens)
            return len(committed)
        if not self._qwen3_coder_native_protocol():
            max_common = min(len(prompt_tokens), len(self._session.cached_prompt_tokens))
            while common < max_common and prompt_tokens[common] == self._session.cached_prompt_tokens[common]:
                common += 1
            if prompt_tokens:
                # The final prompt token must be evaluated to produce fresh logits
                # for the next sampled token.
                common = min(common, len(prompt_tokens) - 1)

        mem = lib.llama_get_memory(self._session.ctx_tgt)
        seq_rm_result: object = None
        memory_cleared = False
        if mem:
            if common == 0:
                lib.llama_memory_clear(mem, True)
                memory_cleared = True
            else:
                removed = lib.llama_memory_seq_rm(mem, 0, common, -1)
                seq_rm_result = bool(removed)
                if not removed:
                    # Hybrid/recurrent models may reject partial state removal.
                    # A cold prefill is the only safe fallback for a new prompt.
                    lib.llama_memory_clear(mem, True)
                    memory_cleared = True
                    common = 0
        # Observational only: reaching here means strict append did not apply,
        # and the whole cost of this turn follows from that. Reported after the
        # decision so nothing about it can be influenced by the reporting.
        emit_strict_append_miss(
            committed=list(committed or []),
            prompt=list(prompt_tokens),
            session_id=getattr(self._session, "session_id", None),
            profile_id=getattr(getattr(self, "model_profile", None), "profile_id", None),
            lifecycle="prepare_memory_for_prompt",
            seq_rm_result=seq_rm_result,
            memory_cleared=memory_cleared,
            reused_prompt_tokens=common,
            evaluated_prompt_tokens=max(0, len(prompt_tokens) - common),
        )
        self._session.cached_prompt_tokens = list(prompt_tokens)
        # The fallback path just rewrote KV. Identity is re-established only
        # after a successful generation, so drop it now.
        self._invalidate_committed_sequence()
        return common

    def _committed(self):
        """The owner of committed identity for the current session.

        A session is normally a `NativeSessionState`, which owns one. Several
        call sites build a client with a duck-typed stand-in that only carries
        `committed_sequence_tokens`; before the extraction those worked, because
        identity was reached through that plain attribute. A stand-in gets its
        own owner here, seeded from whatever it holds and written back on every
        mutation, so those callers keep their previous behaviour exactly.
        """
        session = self._session
        owner = getattr(session, "committed_identity", None)
        # `isinstance`, not a truth test: a MagicMock session answers every
        # attribute with a child mock, so a bare `is not None` would accept one
        # and turn all four operations into silent no-ops.
        if isinstance(owner, CommittedIdentity):
            return owner
        return AttributeBackedIdentity(
            session,
            tokenize=lambda text: self.tokenize(text),
            coder_protocol=lambda: self._qwen3_coder_native_protocol(),
            session_id=lambda: getattr(session, "session_id", None),
            profile_id=lambda: getattr(
                getattr(self, "model_profile", None), "profile_id", None
            ),
        )

    def _invalidate_committed_sequence(self) -> None:
        """Delegate: see `CommittedIdentity.invalidate`."""
        self._committed().invalidate()

    def _resident_prefix_len_for_mtp(
        self, mtp_prompt: str, committed: list[int]
    ) -> int:
        """Delegate: see `CommittedIdentity.resident_prefix_len_for_mtp`.

        `committed` is accepted for call-site compatibility and is the same
        sequence the owner holds; the owner is the authority.
        """
        return self._committed().resident_prefix_len_for_mtp(mtp_prompt)

    def _publish_mtp_committed_identity(self, result, mtp_prompt: str) -> None:
        """Delegate: see `CommittedIdentity.publish_from_mtp`."""
        self._committed().publish_from_mtp(result)

    def _commit_sequence(self, prompt_tokens, generated_tokens) -> None:
        """Delegate: see `CommittedIdentity.commit`."""
        self._committed().commit(prompt_tokens, generated_tokens)

    def _qwen3_coder_native_protocol(self) -> bool:
        profile = getattr(self, "model_profile", None)
        return bool(
            getattr(profile, "verified", False)
            and getattr(profile, "profile_id", None) == QWEN3_CODER_PROFILE_ID
        )

    def supported_reasoning_effort_levels(self) -> tuple[str, ...]:
        profile = getattr(self, "model_profile", None)
        bridge = getattr(self, "chat_bridge", None)
        if (getattr(profile, "verified", False)
                and getattr(profile, "profile_id", None) in INKLING2_PROFILE_IDS
                and getattr(bridge, "supports_reasoning_effort", False) is True):
            return REASONING_EFFORT_LEVELS
        return ()

    def validate_reasoning_effort(self, effort: str | None) -> None:
        value = parse_reasoning_effort(effort)
        if value is not None and value not in self.supported_reasoning_effort_levels():
            raise ValueError("reasoning_effort is unsupported by this model or native bridge build")

    def apply_chat_template(
        self,
        messages: list[NativeMessage],
        *,
        tool_choice: str = "auto",
        tools: list[dict] | None = None,
        thinking: bool | None = None,
    ) -> str:
        if tool_choice not in ("auto", "required"):
            raise ValueError("unsupported tool_choice")
        if tool_choice == "required" and (not tools or self._thinking_enabled(thinking)):
            raise ValueError("required tool decoding needs tools and thinking off")
        if not self._model:
            raise RuntimeError("native client not loaded")
        thinking = self._thinking_enabled(thinking)
        effort = current_reasoning_effort()
        self.validate_reasoning_effort(effort)
        rendered_messages = [dict(message) for message in messages]
        profile = getattr(self, "model_profile", None)
        if profile is not None and profile.uses_native_chat_bridge:
            if self.chat_bridge is None or not self._chat_bridge_context:
                raise RuntimeError("Orbit chat compatibility bridge is unavailable")
            rendered = self.chat_bridge.render(
                self._chat_bridge_context,
                self._serialize_profile_messages(rendered_messages),
                [dict(tool) for tool in (tools or [])],
                thinking=thinking,
                **({"reasoning_effort": effort} if effort is not None else {}),
                **({"tool_choice": tool_choice} if tool_choice != "auto" else {}),
            )
            prompt = prompt_from_render(rendered)
            if not isinstance(prompt, str) or not prompt:
                raise RuntimeError("Orbit chat compatibility bridge returned an empty prompt")
            self._active_profile_render = rendered
            self._profile_last_raw_output = ""
            self._profile_last_parsed_content = ""
            return prompt
        if tool_choice != "auto":
            raise RuntimeError("required tool decoding needs a native chat bridge profile")
        if thinking:
            return render_gemma4_chat(rendered_messages, tools=tools, thinking=True)
        if tools or any(message.get("role") == "tool" or message.get("tool_calls") for message in rendered_messages):
            return render_gemma4_chat(rendered_messages, tools=tools, thinking=thinking)
        encoded_messages = [
            (str(message.get("role", "user")).encode(), _message_content(message).encode())
            for message in rendered_messages
        ]
        chat_array = (LlamaChatMessage * len(encoded_messages))(
            *[
                LlamaChatMessage(role, content)
                for role, content in encoded_messages
            ]
        )
        tmpl = self.lib.lib.llama_model_chat_template(self._model, None)
        needed = self.lib.lib.llama_chat_apply_template(tmpl, chat_array, len(chat_array), True, None, 0)
        if needed < 0:
            return render_gemma4_chat(rendered_messages, thinking=thinking)
        buf = create_string_buffer(needed + 1)
        written = self.lib.lib.llama_chat_apply_template(tmpl, chat_array, len(chat_array), True, buf, len(buf))
        if written < 0:
            raise RuntimeError("failed to apply chat template")
        rendered = bytes(buf[:written]).decode(errors="replace")
        if not thinking:
            rendered = _strip_thinking_prompt(rendered)
        return rendered

    def _serialize_profile_messages(self, messages: list[NativeMessage]) -> list[NativeMessage]:
        profile = getattr(self, "model_profile", None)
        if profile is None:
            return messages
        return serialize_profile_messages(
            messages,
            history_serialization=getattr(profile, "history_serialization", None),
        )

    def _parse_profile_output(self, generated_text: str, *, partial: bool) -> _ProfileParsedOutput:
        if self.chat_bridge is None or not self._chat_bridge_context:
            raise RuntimeError("Orbit chat compatibility parser is unavailable")
        value = self.chat_bridge.parse(self._chat_bridge_context, generated_text, partial=partial)
        content = value.get("content")
        reasoning = value.get("reasoning_content")
        raw_calls = value.get("tool_calls")
        if not isinstance(content, str) or not isinstance(reasoning, str) or not isinstance(raw_calls, list):
            raise RuntimeError("Orbit chat compatibility parser returned an invalid result")
        calls: list[dict[str, object]] = []
        for raw_call in raw_calls:
            if not isinstance(raw_call, dict):
                raise RuntimeError("Orbit chat compatibility parser returned an invalid tool call")
            function = raw_call.get("function")
            if not isinstance(function, dict):
                raise RuntimeError("Orbit chat compatibility parser returned an invalid tool function")
            name = function.get("name")
            arguments = function.get("arguments")
            if not isinstance(name, str) or not name or not isinstance(arguments, str):
                raise RuntimeError("Orbit chat compatibility parser returned invalid tool arguments")
            calls.append(
                {
                    "id": raw_call.get("id") if isinstance(raw_call.get("id"), str) else "",
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                }
            )
        return _ProfileParsedOutput(content=content, reasoning_content=reasoning, tool_calls=tuple(calls))

    def _token_to_bytes(self, token: int) -> bytes:
        if not self._vocab:
            return b""
        buf = (c_char * 512)()
        n = self.lib.lib.llama_token_to_piece(self._vocab, token, buf, len(buf), 0, True)
        if n <= 0:
            return b""
        return bytes(buf[:n])


def _trim_at_stop(content: str, stops: tuple[str, ...]) -> str:
    first: int | None = None
    for stop in stops:
        idx = content.find(stop)
        if idx >= 0 and (first is None or idx < first):
            first = idx
    if first is None:
        return content
    return content[:first]


# Longest draft the persistent MTP shim proposes per step
# (`ORBIT_MTP_DRAFT_N_MAX` in vendor/shim/orbit_persistent_mtp.cpp). The shim
# owns the value; this mirror exists because the target context is built here.
MTP_DRAFT_N_MAX = 3

# Architectures whose recurrent state llama.cpp can roll back partially
# (`llm_arch_supports_rs_rollback`, llama-arch.cpp). Requesting a budget on any
# other architecture is silently clamped to 0 by llama.cpp, so this is about not
# paying for state we cannot use rather than about safety.
_RS_ROLLBACK_ARCHITECTURES = frozenset({"qwen35", "qwen35moe"})


def target_rs_budget_for_profile(profile, *, mtp_requested: bool) -> int:
    """Recurrent-rollback snapshots the TARGET context needs, or 0.

    Speculative decoding decodes `id_last` plus the draft into the target and
    then removes whatever was rejected, via
    `llama_memory_seq_rm(mem_tgt, 0, committed_frontier, -1)`. On a hybrid cache
    that removal only succeeds while the distance is within `n_rs_seq`
    (llama-memory-recurrent.cpp).

    The distance is `draft_len - accepted`, never more than `MTP_DRAFT_N_MAX`.
    `id_last` does not contribute: the shim commits it into the frontier before
    removing anything (`committed_prompt_size = base + 1 + accepted`, then
    `p0 = n_past`), so it is always below `p0`. The shim's own capacity check
    agrees -- `n_rollback = draft.size() + 1 - outcome.ids.size()`, which is
    `draft.size() - accepted` -- and so does upstream llama.cpp, whose
    `common_params_speculative::need_n_rs_seq()` returns `draft.n_max` for MTP.

    Each snapshot multiplies the recurrent buffer (`n_rows = mem_size *
    (1 + n_rs_seq)`), so it is granted only when MTP is actually requested and
    only on an architecture that can use it.
    """
    if not mtp_requested:
        return 0
    if profile is None or not getattr(profile, "verified", False):
        return 0
    architecture = str(getattr(profile, "architecture", "") or "").strip().lower()
    if architecture not in _RS_ROLLBACK_ARCHITECTURES:
        return 0
    return MTP_DRAFT_N_MAX


def _prepare_mtp_prompt(
    prompt: str, *, thinking: bool = False, profile: NativeModelProfile | None = None
) -> str:
    """Prepare an ALREADY-RENDERED prompt for the MTP path.

    `complete_prompt` is handed a prompt that `apply_chat_template` has already
    rendered with the profile's own renderer, so MTP must not reinterpret that
    text as chat-message content. MTP is inference behaviour; it does not own
    chat templating.

    Which family's contract applies is decided by the verified profile, never by
    looking for markers in the prompt. Prompt text is data: a user can type
    "<bos>" or "<|turn>" in a message, and a profile whose template lives in the
    GGUF produces neither. Sniffing for them sent every non-Gemma4 prompt into
    `render_gemma4_chat`, which wrapped the whole rendered prompt as the content
    of a fresh user turn -- so the model received a Gemma4 envelope around
    foreign markup and generated scaffolding instead of an answer.

    Only the Orbit-side Gemma4 renderer appends a thought-channel suffix that a
    non-thinking MTP request has to drop, so that strip is gated on that
    renderer owning the prompt. Everything else passes through untouched.
    """
    if getattr(profile, "uses_native_chat_bridge", False):
        # The profile's own template already rendered this prompt. Orbit does
        # not own it and must not re-render it.
        return prompt
    if not _is_gemma4_rendered(prompt):
        # A raw, unrendered prompt -- what the low-level `complete()` API
        # accepts. Only the Gemma4 renderer is Orbit's to apply, and reaching
        # here means no bridge-backed profile claimed this prompt, so the
        # long-standing Gemma4 envelope still applies. In production
        # `model_profile` is always resolved before the MTP session is built
        # (`_initialize_model_profile` precedes
        # `_initialize_persistent_mtp_session` in `load`), so `None` here means
        # an unloaded client, where this preserves prior behaviour.
        return render_gemma4_chat([{"role": "user", "content": prompt}], thinking=thinking)
    if thinking:
        return prompt
    return _strip_thinking_prompt(prompt)


def _is_gemma4_rendered(prompt: str) -> bool:
    """Whether this text already carries the Orbit-side Gemma4 envelope.

    Used ONLY to tell a rendered Gemma4 prompt from a raw one WITHIN the Gemma4
    contract, never to decide which family a prompt belongs to -- that comes
    from the profile. A profile whose template lives in the GGUF returns before
    this is consulted, so a user quoting these markers cannot redirect
    rendering.
    """
    return prompt.lstrip().startswith("<bos>") or "<|turn>" in prompt


def _canonical_greedy_sampler_hash() -> str:
    return hashlib.sha256(b'{"min_p":0.0,"repeat_penalty":1.0,"sampler":"greedy","temperature":0.0,"top_k":1,"top_p":1.0}').hexdigest()[:16]


def _mtp_trace_enabled() -> bool:
    value = os.environ.get("ORBIT_MTP_TRACE")
    return value not in (None, "", "0", "false", "False", "off", "OFF")


def _stable_tokens_hash_hex(tokens: list[int]) -> int:
    hash_value = 1469598103934665603
    for token in tokens:
        value = int(token) & 0xFFFFFFFF
        for shift in range(0, 32, 8):
            hash_value ^= (value >> shift) & 0xFF
            hash_value = (hash_value * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return hash_value


def _stable_frontier_hash_hex(frontier_min: int, frontier_max: int) -> int:
    hash_value = 1469598103934665603
    for pos in (frontier_min, frontier_max):
        value = int(pos) & 0xFFFFFFFF
        for shift in range(0, 32, 8):
            hash_value ^= (value >> shift) & 0xFF
            hash_value = (hash_value * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return hash_value


def _stable_token_hash(token: int) -> int:
    hash_value = 1469598103934665603
    value = token & 0xFFFFFFFF
    for shift in range(0, 32, 8):
        hash_value ^= (value >> shift) & 0xFF
        hash_value = (hash_value * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return hash_value


def _strip_thinking_prompt(prompt: str) -> str:
    suffix = "<|turn>model\n<|channel>thought\n<channel|>"
    if prompt.endswith(suffix):
        return prompt[: -len(suffix)]
    return prompt


def _route_anchor_metadata(
    *,
    enabled: bool,
    attempted: bool,
    prefix_hash: str | None,
    fallback_reason: str | None,
) -> dict[str, object]:
    return {
        "phase": "route",
        "route_anchor_enabled": enabled,
        "route_anchor_attempted": attempted,
        "route_anchor_hit": False,
        "route_anchor_miss": False,
        "capture_attempted": False,
        "restore_attempted": False,
        "restore_used": False,
        "fallback_reason": fallback_reason,
        "prefix_hash": prefix_hash,
        "prefix_token_count": None,
        "checkpoint_size": None,
        "checkpoint_size_bytes": None,
        "checkpoint_age_ms": None,
        "anchor_invalidated": False,
        "invalidation_reason": None,
        "cached_tokens": None,
        "evaluated_tokens": None,
        "lcp_tokens": None,
    }


def _route_anchor_metadata_from_prefix(metadata: dict[str, object], *, prefix_hash: str) -> dict[str, object]:
    return {
        "phase": "route",
        "route_anchor_enabled": bool(metadata.get("anchor_enabled")),
        "route_anchor_attempted": True,
        "route_anchor_hit": bool(metadata.get("anchor_hit")),
        "route_anchor_miss": bool(metadata.get("anchor_miss")),
        "capture_attempted": bool(metadata.get("capture_attempted")),
        "restore_attempted": bool(metadata.get("restore_attempted")),
        "restore_used": bool(metadata.get("restore_used")),
        "fallback_reason": metadata.get("fallback_reason"),
        "prefix_hash": prefix_hash,
        "prefix_token_count": metadata.get("token_count"),
        "checkpoint_size": metadata.get("checkpoint_size"),
        "checkpoint_size_bytes": metadata.get("checkpoint_size_bytes"),
        "checkpoint_age_ms": metadata.get("checkpoint_age_ms"),
        "anchor_invalidated": bool(metadata.get("anchor_invalidated")),
        "invalidation_reason": metadata.get("invalidation_reason"),
    }


def _route_prefix_prefill_skipped(reason: str) -> NativeRoutePrefixPrefillResult:
    return NativeRoutePrefixPrefillResult(
        attempted=False,
        succeeded=False,
        skipped=True,
        skip_reason=reason,
    )


def _route_prefix_prefill_failed(
    reason: str,
    *,
    prefix_hash: str | None = None,
    prefix_token_count: int | None = None,
    checkpoint_size_bytes: int | None = None,
    prefill_ms: float | None = None,
    decode_calls: int | None = None,
) -> NativeRoutePrefixPrefillResult:
    return NativeRoutePrefixPrefillResult(
        attempted=True,
        succeeded=False,
        skipped=False,
        failed_reason=reason,
        prefix_hash=prefix_hash,
        prefix_token_count=prefix_token_count,
        checkpoint_size_bytes=checkpoint_size_bytes,
        prefill_ms=prefill_ms,
        decode_calls=decode_calls,
    )


def _strip_control_channels(content: str) -> str:
    if not content:
        return ""
    channel_filter = _ControlChannelStreamFilter()
    parts = channel_filter.write(content)
    parts.extend(channel_filter.finish())
    return "".join(parts)


def _strip_reasoning_preamble(content: str) -> str:
    text = content.strip()
    if not text:
        return text
    lines = text.splitlines()
    if lines and lines[0].strip().lower() == "thought":
        cleaned = "\n".join(lines[1:]).strip()
        if cleaned:
            return cleaned
    return text


def _has_open_thought_channel(content: str) -> bool:
    start = content.rfind("<|channel>thought")
    if start < 0:
        return False
    end = content.rfind("<channel|>")
    return end < start


def _merge_completions(first: NativeCompletion, second: NativeCompletion) -> NativeCompletion:
    merged_content = first.content + second.content
    return NativeCompletion(
        content=merged_content,
        timings=NativeTimings(
            prompt_tokens=first.timings.prompt_tokens,
            output_tokens=first.timings.output_tokens + second.timings.output_tokens,
            reused_prompt_tokens=first.timings.reused_prompt_tokens,
            evaluated_prompt_tokens=first.timings.evaluated_prompt_tokens,
            prefill_ms=first.timings.prefill_ms,
            generation_ms=first.timings.generation_ms + second.timings.generation_ms,
            cancelled=first.timings.cancelled or second.timings.cancelled,
            backend_ttft_ms=first.timings.backend_ttft_ms,
        ),
        stopped_by_stop=first.stopped_by_stop or second.stopped_by_stop,
        completed_after_thought=_has_closed_thought_with_final(merged_content),
        reasoning_content=first.reasoning_content + second.reasoning_content,
        reasoning_tokens=first.reasoning_tokens + second.reasoning_tokens,
        tool_calls=second.tool_calls or first.tool_calls,
    )


def _has_closed_thought_with_final(content: str) -> bool:
    end = content.rfind("<channel|>")
    if end < 0:
        return False
    tail = content[end + len("<channel|>") :].strip()
    return bool(tail)


def _looks_like_degenerate_thought_continuation(content: str) -> bool:
    stripped = content.strip()
    if not stripped or _has_closed_thought_with_final(content):
        return False
    if any(char.isalnum() for char in stripped):
        return False
    punctuation = "".join(char for char in stripped if not char.isspace())
    return len(punctuation) >= 4 and len(set(punctuation)) <= 3


def _can_continue_from_timings(timings: NativeTimings) -> bool:
    return not timings.cancelled and timings.output_tokens > 0


def _can_continue_from_completion(completion: NativeCompletion, *, thinking: bool) -> bool:
    if completion.timings.cancelled or completion.timings.output_tokens <= 0:
        return False
    if completion.stopped_by_stop:
        return False
    if thinking:
        return _has_open_thought_channel(completion.content) or completion.completed_after_thought
    return True


def _message_content(message: NativeMessage) -> str:
    return flatten_message_content(message)


class _StopSequenceStreamFilter:
    def __init__(self, stops: tuple[str, ...], *, emit) -> None:
        self._stops = stops
        self._emit = emit
        self._buffer = ""
        self.stopped = False
        self._keep = max(0, max(len(stop) for stop in stops) - 1)

    def write(self, text: str) -> list[str]:
        if self.stopped or not text:
            return []
        self._buffer += text
        stop_index = self._first_stop_index()
        if stop_index is not None:
            return self._emit_and_stop(self._buffer[:stop_index])
        if self._keep <= 0 or len(self._buffer) <= self._keep:
            return []
        return self._emit_prefix(len(self._buffer) - self._keep)

    def finish(self) -> list[str]:
        if self.stopped or not self._buffer:
            return []
        return self._emit_prefix(len(self._buffer))

    def _first_stop_index(self) -> int | None:
        first: int | None = None
        for stop in self._stops:
            idx = self._buffer.find(stop)
            if idx >= 0 and (first is None or idx < first):
                first = idx
        return first

    def _emit_and_stop(self, text: str) -> list[str]:
        self.stopped = True
        self._buffer = ""
        if not text:
            return []
        self._emit(text)
        return [text]

    def _emit_prefix(self, length: int) -> list[str]:
        text = self._buffer[:length]
        self._buffer = self._buffer[length:]
        if not text:
            return []
        self._emit(text)
        return [text]


class _ControlChannelStreamFilter:
    _START = "<|channel>"
    _END = "<channel|>"
    _MARKERS = (_START, _END)

    def __init__(self) -> None:
        self._buffer = ""

    def write(self, text: str) -> list[str]:
        if not text:
            return []
        self._buffer += text
        return self._drain(final=False)

    def finish(self) -> list[str]:
        return self._drain(final=True)

    def _drain(self, *, final: bool) -> list[str]:
        emitted: list[str] = []
        while self._buffer:
            start = self._buffer.find(self._START)
            end = self._buffer.find(self._END)
            marker_positions = [idx for idx in (start, end) if idx >= 0]
            if not marker_positions:
                emit_len = len(self._buffer) if final else self._safe_emit_length()
                if emit_len <= 0:
                    break
                emitted.append(self._buffer[:emit_len])
                self._buffer = self._buffer[emit_len:]
                continue
            marker = min(marker_positions)
            if marker > 0:
                emitted.append(self._buffer[:marker])
                self._buffer = self._buffer[marker:]
                continue
            if self._buffer.startswith(self._END):
                self._buffer = self._buffer[len(self._END):]
                continue
            block_end = self._buffer.find(self._END, len(self._START))
            if block_end < 0:
                if final:
                    self._buffer = ""
                break
            self._buffer = self._buffer[block_end + len(self._END):]
        return [text for text in emitted if text]

    def _safe_emit_length(self) -> int:
        keep = 0
        for marker in self._MARKERS:
            max_prefix = min(len(marker) - 1, len(self._buffer))
            for size in range(max_prefix, 0, -1):
                if marker.startswith(self._buffer[-size:]):
                    keep = max(keep, size)
                    break
        return max(0, len(self._buffer) - keep)


class _LeadingThoughtLabelFilter:
    _LABEL = "thought"

    def __init__(self) -> None:
        self._buffer = ""
        self._resolved = False

    def write(self, text: str) -> list[str]:
        if self._resolved or not text:
            return [text] if text else []
        self._buffer += text
        newline_index = self._find_newline(self._buffer)
        if newline_index < 0:
            if not self._could_still_be_plain_thought_label(self._buffer):
                self._resolved = True
                buffered = self._buffer
                self._buffer = ""
                return [buffered]
            return []
        first_line = self._buffer[:newline_index]
        rest = self._buffer[newline_index + 1 :]
        self._resolved = True
        self._buffer = ""
        if first_line.strip().lower() == "thought":
            return [rest] if rest else []
        return [first_line + "\n" + rest] if rest else [first_line + "\n"]

    def finish(self) -> list[str]:
        if self._resolved or not self._buffer:
            return []
        self._resolved = True
        buffered = self._buffer
        self._buffer = ""
        return [buffered]

    @staticmethod
    def _find_newline(text: str) -> int:
        for marker in ("\r\n", "\n", "\r"):
            idx = text.find(marker)
            if idx >= 0:
                return idx if marker == "\n" else idx + (0 if marker == "\r" else 1)
        return -1

    @classmethod
    def _could_still_be_plain_thought_label(cls, text: str) -> bool:
        stripped = text.strip().lower()
        return bool(stripped) and cls._LABEL.startswith(stripped)
