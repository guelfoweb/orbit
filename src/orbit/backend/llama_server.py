from __future__ import annotations

import json
import math
import re
import time
from dataclasses import replace
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .base import (
    ChatResult,
    Message,
    ModelInfo,
    StreamConsumerAbort,
    StreamProgress,
    StreamPromptMetrics,
    TokenCount,
)
from .model_names import resolve_model_display_name
from .payloads import (
    ARTIFACT_CONTENT_PROTOCOL_ID,
    ARTIFACT_CONTENT_PROTOCOL_VERSION,
    ChatPayloadOptions,
    build_chat_payload,
)
from orbit.final_prefix_config import resolve_final_prefix_reuse
from orbit.native_llama.model_profiles import INKLING2_IQ1S_PROFILE_ID
from orbit.native_llama.lab_activations import validated_sample
from orbit.native_llama.qwen_route_prefix import resolve_qwen_route_prefix_reuse
from orbit.native_llama.qwen36_shell_tool_prefix import (
    exact_qwen36_shell_tool_schema,
    resolve_qwen36_shell_tool_prefix_reuse,
)
from orbit.native_llama.ornith_route_prefix import resolve_ornith_route_prefix_reuse
from orbit.native_llama.qwen3_coder_route_prefix import resolve_qwen3_coder_route_prefix_reuse
from orbit.native_llama.prefix_anchor import prefix_anchor_enabled
from orbit.runtime.history_serialization import serialize_profile_messages
from orbit.runtime.native_auto import MIXED_OUTPUT_ERROR, PROTOCOL as NATIVE_AUTO_TOOLS_PROTOCOL
from orbit.runtime.native_auto import is_request as is_native_auto_request
from orbit.runtime.analysis_runtime import (
    ANALYSIS_FINISH_PHASE,
    ANALYSIS_PLAN_PHASE,
    ANALYSIS_STEP_PHASE,
)
from orbit.backend.base import NativeAutoMixedOutputError, RecoverableBackendError, ToolCallParseError
from orbit.runtime.kv_diag import (
    current_phase,
    current_route_history_continuation,
    current_tools_mode,
    enabled as kv_diag_enabled,
)
from orbit.runtime.tool_healing import tool_call_healing_status


class LlamaServerError(RecoverableBackendError):
    def __init__(self, *args: object, diagnostic_code: str | None = None) -> None:
        super().__init__(*args)
        self.diagnostic_code = diagnostic_code


# What the server says when its tool-call grammar rejects the model's output.
# Matched here, once, at the boundary that owns output parsing -- not in the
# runtimes that decide what to do about it. The text comes from `chat.cpp`'s
# parser and is stable; a wording change turns a repairable failure back into
# a fatal one, which is the safe direction to fail.
_TOOL_CALL_PARSE_MARKERS = ("failed to parse input at pos", MIXED_OUTPUT_ERROR.lower())


class LlamaServerToolCallParseError(LlamaServerError, ToolCallParseError):
    """A `LlamaServerError` that is also the narrow output-parse failure.

    Inherits both so existing handlers catching `LlamaServerError` keep
    working unchanged, while a caller that wants only the repairable case can
    name `ToolCallParseError`.
    """


class LlamaServerNativeAutoMixedOutputError(LlamaServerToolCallParseError, NativeAutoMixedOutputError):
    """The native server rejected a mixed response before publishing a call."""


def _stream_error(message: str) -> LlamaServerError:
    """Type one server error event. Output-parse failures get the narrow type."""
    lowered = message.strip().lower()
    if lowered == MIXED_OUTPUT_ERROR.lower():
        return LlamaServerNativeAutoMixedOutputError(message)
    if any(marker in lowered for marker in _TOOL_CALL_PARSE_MARKERS):
        return LlamaServerToolCallParseError(message)
    return LlamaServerError(message)


class LlamaServerBackend:
    def __init__(self, *, base_url: str, timeout: float, model: str | None = None, thinking: bool = False) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.thinking = thinking
        self.reasoning_effort: str | None = None
        self._model_info_cache: ModelInfo | None = None
        self._display_model_name: str | None = None
        self._server_tools_cache: list[dict[str, Any]] | None = None
        self._props_cache: dict[str, Any] | None = None
        self._props_discovery_status: str | None = None
        self._result_observer: Callable[[ChatResult], None] | None = None
        self._failure_observer: Callable[[], None] | None = None
        self._aborted_observer: Callable[[StreamPromptMetrics | None], None] | None = None

    def set_result_observer(self, observer: Callable[[ChatResult], None] | None) -> None:
        self._result_observer = observer

    def set_failure_observer(self, observer: Callable[[], None] | None) -> None:
        self._failure_observer = observer

    def set_aborted_observer(
        self, observer: Callable[[StreamPromptMetrics | None], None] | None
    ) -> None:
        self._aborted_observer = observer

    def chat(
        self,
        messages: list[Message],
        *,
        temperature: float,
        max_tokens: int,
        tools: list[dict[str, Any]] | None = None,
    ) -> ChatResult:
        native_backend = self._is_orbit_native_backend()
        payload = build_chat_payload(
            ChatPayloadOptions(
                model=self.request_model_name(),
                messages=self._serialize_for_profile(messages),
                temperature=temperature,
                max_tokens=max_tokens,
                thinking=self.thinking,
                reasoning_effort=getattr(self, "reasoning_effort", None),
                tools=tools,
                route_prefix_anchor=_route_prefix_anchor_requested(native_backend=native_backend),
                analysis_rolling_anchor=_analysis_rolling_anchor_requested(native_backend=native_backend),
                analysis_step_anchor=_analysis_step_anchor_requested(native_backend=native_backend),
                qwen_route_prefix_anchor=_qwen_route_prefix_anchor_requested(native_backend=native_backend),
                qwen36_shell_tool_prefix_anchor=_qwen36_shell_tool_prefix_anchor_requested(
                    native_backend=native_backend,
                    tools=tools,
                    thinking=self.thinking,
                ),
                allow_mtp_experimental=_allow_mtp_experimental_requested(native_backend=native_backend),
                final_prefix_experiment=_final_prefix_experiment_requested(native_backend=native_backend),
                route_history_continuation=_route_history_continuation_requested(native_backend=native_backend),
            )
        )
        _attach_native_kv_diag_payload(payload, native_backend=native_backend)
        if native_backend:
            return self._observe_call(
                lambda: self._post_native_stream(
                    "/chat/stream",
                    payload,
                    on_delta=lambda _text: None,
                    on_progress=None,
                    **({"allow_text_tool_calls": False} if tools and is_native_auto_request(messages) else {}),
                )
            )
        return self._observe_call(lambda: _parse_chat_result(self._post_json("/v1/chat/completions", payload)))

    def chat_stream(
        self,
        messages: list[Message],
        *,
        temperature: float,
        max_tokens: int,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
        on_delta: Callable[[str], None],
        on_progress: Callable[[StreamProgress], None] | None = None,
    ) -> ChatResult:
        native_backend = self._is_orbit_native_backend()
        if tool_choice != "auto":
            self._require_tool_decoding()
        payload = build_chat_payload(
            ChatPayloadOptions(
                model=self.request_model_name(),
                messages=self._serialize_for_profile(messages),
                temperature=temperature,
                max_tokens=max_tokens,
                thinking=self.thinking,
                reasoning_effort=getattr(self, "reasoning_effort", None),
                tools=tools,
                tool_choice=tool_choice,
                stream=True,
                route_prefix_anchor=_route_prefix_anchor_requested(native_backend=native_backend),
                analysis_rolling_anchor=_analysis_rolling_anchor_requested(native_backend=native_backend),
                analysis_step_anchor=_analysis_step_anchor_requested(native_backend=native_backend),
                qwen_route_prefix_anchor=_qwen_route_prefix_anchor_requested(native_backend=native_backend),
                qwen36_shell_tool_prefix_anchor=_qwen36_shell_tool_prefix_anchor_requested(
                    native_backend=native_backend,
                    tools=tools,
                    thinking=self.thinking,
                ),
                allow_mtp_experimental=_allow_mtp_experimental_requested(native_backend=native_backend),
                final_prefix_experiment=_final_prefix_experiment_requested(native_backend=native_backend),
                route_history_continuation=_route_history_continuation_requested(native_backend=native_backend),
            )
        )
        _attach_native_kv_diag_payload(payload, native_backend=native_backend)
        if native_backend:
            return self._observe_call(
                lambda: self._post_native_stream(
                    "/chat/stream",
                    payload,
                    on_delta=on_delta,
                    on_progress=on_progress,
                    **({"allow_text_tool_calls": False} if tools and is_native_auto_request(messages) else {}),
                )
            )
        return self._observe_call(
            lambda: self._post_stream("/v1/chat/completions", payload, on_delta=on_delta)
        )

    def artifact_content_stream(
        self,
        messages: list[Message],
        *,
        temperature: float,
        max_tokens: int,
        on_delta: Callable[[str], None],
        on_progress: Callable[[StreamProgress], None] | None = None,
    ) -> ChatResult:
        if not self._is_orbit_native_backend():
            raise LlamaServerError("artifact content generation requires the native Orbit backend")
        protocol = self._props_or_empty().get("artifact_content_protocol")
        if not (
            isinstance(protocol, dict)
            and protocol.get("id") == ARTIFACT_CONTENT_PROTOCOL_ID
            and protocol.get("version") == ARTIFACT_CONTENT_PROTOCOL_VERSION
            and protocol.get("literal_stream") is True
        ):
            raise LlamaServerError("native Orbit backend does not support the verified artifact content protocol")
        payload = build_chat_payload(
            ChatPayloadOptions(
                model=self.request_model_name(),
                messages=self._serialize_for_profile(messages),
                temperature=temperature,
                max_tokens=max_tokens,
                thinking=False,
                stream=True,
                artifact_content=True,
            )
        )
        _attach_native_kv_diag_payload(payload, native_backend=True)
        return self._observe_call(
            lambda: self._post_native_stream(
                "/chat/stream",
                payload,
                on_delta=on_delta,
                on_progress=on_progress,
                literal_content=True,
            )
        )

    def continue_current(
        self,
        *,
        max_tokens: int,
        on_delta: Callable[[str], None] | None = None,
        on_progress: Callable[[StreamProgress], None] | None = None,
    ) -> ChatResult:
        if not self._is_orbit_native_backend():
            raise LlamaServerError("native continuation is unavailable for this backend")
        payload = {"max_tokens": max_tokens, "thinking": self.thinking, "stream": True}
        if on_delta is None:
            return self._observe_call(
                lambda: self._post_native_stream(
                    "/chat/continue/stream",
                    payload,
                    on_delta=lambda _text: None,
                    on_progress=None,
                )
            )
        return self._observe_call(
            lambda: self._post_native_stream(
                "/chat/continue/stream",
                payload,
                on_delta=on_delta,
                on_progress=on_progress,
            )
        )

    def health(self) -> bool:
        try:
            data = self._get_json("/health")
        except LlamaServerError:
            return False
        return data.get("status") == "ok"

    def model_info(self) -> ModelInfo | None:
        if self._model_info_cache is not None:
            return self._model_info_cache
        props = self._props_or_empty()
        try:
            data = self._get_json("/v1/models")
        except LlamaServerError:
            self._model_info_cache = _enrich_model_info_with_props(None, props)
            return self._model_info_cache
        self._model_info_cache = _enrich_model_info_with_props(
            _parse_model_info(data, model_path=_str_or_none(props.get("model_path"))),
            props,
        )
        return self._model_info_cache

    def display_model_name(self) -> str | None:
        if self._display_model_name:
            return self._display_model_name
        info = self.model_info()
        if info and info.id:
            self._display_model_name = info.id
            return self._display_model_name
        return None

    def request_model_name(self) -> str:
        if self.model:
            return self.model
        return self.display_model_name() or "local-model"

    def server_tools(self) -> list[dict[str, Any]]:
        if self._server_tools_cache is not None:
            return self._server_tools_cache
        try:
            data = self._get_json("/tools")
        except LlamaServerError:
            self._server_tools_cache = []
            return []
        if not isinstance(data, list):
            self._server_tools_cache = []
            return []
        self._server_tools_cache = [item for item in data if isinstance(item, dict)]
        return self._server_tools_cache

    def backend_props(self) -> dict[str, Any]:
        props = dict(self._props_or_empty())
        if not props:
            return props
        props.update(tool_call_healing_status())
        return props

    def server_build_info(self) -> object:
        """Fresh observability only; do not invalidate inference/profile caches."""
        try:
            props = self._get_json("/props")
        except LlamaServerError:
            return None
        return props.get("orbit_build") if isinstance(props, dict) else None

    def requires_native_reasoning(self) -> bool:
        # Budget information grants no production capability. Explicit research
        # admission can report always-reasoning while remaining unverified.
        props = self._props_or_empty()
        compatibility = props.get("model_compatibility")
        return bool(
            props.get("backend") == "orbit-native"
            and isinstance(compatibility, dict)
            and compatibility.get("reasoning_behavior") == "always"
            and compatibility.get("separated_reasoning") is True
        )

    def supports_compact_document_workflow(self) -> bool:
        props = self._props_or_empty()
        return (props.get("backend") == "orbit-native"
                and props.get("compact_document_workflow") == "inkling-v1")

    def supports_native_auto_tools(self) -> bool:
        props = self._props_or_empty()
        compatibility = props.get("model_compatibility")
        acceleration = props.get("acceleration")
        if not isinstance(acceleration, dict):
            return False
        device = acceleration.get("active")
        layers = acceleration.get("offloaded_layers")
        gpu_bytes = acceleration.get("gpu_weight_bytes")
        vulkan = (
            device == "intel-gpu"
            and acceleration.get("requested") == device
            and type(layers) is int and layers > 0
            and type(gpu_bytes) is int and gpu_bytes > 0
        )
        return (
            props.get("backend") == "orbit-native"
            and props.get("native_auto_tools_protocol") == NATIVE_AUTO_TOOLS_PROTOCOL
            and props.get("mtp_enabled") is False
            and (device == "cpu" or vulkan)
            and isinstance(compatibility, dict)
            and compatibility.get("compatibility_profile") == INKLING2_IQ1S_PROFILE_ID
            and compatibility.get("verified") is True
            and compatibility.get("tool_call_protocol") == "inkling2-native"
            and compatibility.get("chat_bridge_revision_bound") is True
            and compatibility.get("chat_bridge_loaded") is True
        )

    def uses_native_separated_reasoning(self) -> bool:
        compatibility = self._props_or_empty().get("model_compatibility")
        if not isinstance(compatibility, dict) or compatibility.get("verified") is not True:
            return False
        if "separated_reasoning" in compatibility:
            return compatibility["separated_reasoning"] is True
        # Older servers did not publish the capability. Retain their exact
        # previously qualified behavior; an explicit refusal above wins.
        return compatibility.get("reasoning_protocol") == "qwen-think"

    def execute_server_tool(self, name: str, arguments: dict[str, Any]) -> str:
        data = self._post_json("/tools", {"tool": name, "params": arguments})
        if isinstance(data.get("plain_text_response"), str):
            return data["plain_text_response"]
        return json.dumps(data, ensure_ascii=False)

    def _require_tool_decoding(self) -> None:
        if (not self._is_orbit_native_backend()
                or self._props_or_empty().get("required_tool_decoding") is not True):
            raise LlamaServerError(
                "server does not support required tool decoding",
                diagnostic_code="required-tool-decoding-unavailable",
            )

    def count_chat_tokens(
        self,
        messages: list[Message],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
        thinking: bool = False,
    ) -> TokenCount | None:
        if tool_choice != "auto":
            self._require_tool_decoding()
        if not self._is_orbit_native_backend():
            return None
        try:
            data = self._post_json(
                "/tokens/count",
                {
                    "mode": "chat",
                    "messages": messages,
                    "tools": tools or [],
                    "thinking": thinking,
                    **({"reasoning_effort": self.reasoning_effort} if getattr(self, "reasoning_effort", None) is not None else {}),
                    **({"tool_choice": tool_choice} if tool_choice != "auto" else {}),
                },
            )
        except LlamaServerError:
            return None
        return _parse_token_count(data)

    def supports_exact_context_admission(self) -> bool | None:
        """Report whether this endpoint exposes Orbit's attested render/token count."""
        backend = _str_or_none(self._props_or_empty().get("backend"))
        if backend == "orbit-native":
            return True
        if backend is not None or self._props_discovery_status == "confirmed_non_native":
            return False
        return None

    def count_artifact_content_tokens(self, messages: list[Message], *, tools=None, thinking=False) -> TokenCount | None:
        if not self._is_orbit_native_backend() or tools or thinking:
            return None
        try:
            data = self._post_json(
                "/tokens/count",
                {
                    "mode": "artifact_content",
                    "messages": messages,
                    "tools": [],
                    "thinking": False,
                },
            )
        except LlamaServerError:
            return None
        return _parse_token_count(data)

    def count_text_tokens(self, text: str) -> TokenCount | None:
        if not self._is_orbit_native_backend():
            return None
        try:
            data = self._post_json("/tokens/count", {"mode": "text", "text": text})
        except LlamaServerError:
            return None
        return _parse_token_count(data)

    def reset_static_analysis_session(self) -> str | None:
        if not self._is_orbit_native_backend():
            return "error: static analysis requires native session reset support"
        try:
            data = self._post_json("/session/reset", {})
        except LlamaServerError:
            return "error: static analysis native session reset failed"
        if not (
            data.get("status") == "reset"
            and data.get("cached_tokens") == 0
            and data.get("in_flight") is False
        ):
            return "error: static analysis native session reset was not confirmed"
        return None

    def _get_json(self, path: str) -> Any:
        request = Request(f"{self.base_url}{path}", method="GET")
        return self._send(request)

    def _props_or_empty(self) -> dict[str, Any]:
        if self._props_cache is not None:
            return self._props_cache
        try:
            data = self._get_json("/props")
        except LlamaServerError as exc:
            cause = exc.__cause__
            transient = (
                isinstance(cause, TimeoutError)
                or (isinstance(cause, URLError) and not isinstance(cause, HTTPError))
                or (isinstance(cause, HTTPError) and 500 <= cause.code < 600)
            )
            if transient:
                self._props_discovery_status = "unknown"
                return {}
            self._props_discovery_status = (
                "confirmed_non_native"
                if isinstance(cause, HTTPError) and cause.code == 404
                else "unknown"
            )
            self._props_cache = {}
            return self._props_cache
        self._props_cache = data if isinstance(data, dict) else {}
        backend = _str_or_none(self._props_cache.get("backend"))
        self._props_discovery_status = (
            "native"
            if backend == "orbit-native"
            else "confirmed_non_native"
            if backend is not None
            else "unknown"
        )
        return self._props_cache

    def _verified_history_serialization(self) -> str | None:
        """History-serialization contract of the verified profile, if identifiable.

        Orbit-native servers publish `model_compatibility`. A plain upstream
        llama-server does not, but it does publish the exact `chat_template`,
        which verified Orbit profiles already pin by SHA-256. Matching that
        digest identifies the profile cryptographically, with no model-name
        heuristic. Anything unrecognised returns None, so no model-specific
        normalization is applied speculatively.
        """
        props = self._props_or_empty()
        compatibility = props.get("model_compatibility")
        if isinstance(compatibility, dict) and compatibility.get("verified") is True:
            value = compatibility.get("history_serialization")
            return value if isinstance(value, str) else None
        template = props.get("chat_template")
        if not isinstance(template, str) or not template:
            return None
        from orbit.native_llama.model_profiles import history_serialization_for_template

        return history_serialization_for_template(template)

    def _serialize_for_profile(self, messages: list[Message]) -> list[Message]:
        return serialize_profile_messages(
            messages, history_serialization=self._verified_history_serialization()
        )

    def _is_orbit_native_backend(self) -> bool:
        return _str_or_none(self._props_or_empty().get("backend")) == "orbit-native"

    def _with_display_model(self, result: ChatResult) -> ChatResult:
        display = self.display_model_name()
        displayed = replace(result, model=display) if display else result
        if self._result_observer is not None:
            try:
                self._result_observer(displayed)
            except Exception:
                pass
        return displayed

    def _observe_call(self, call: Callable[[], ChatResult]) -> ChatResult:
        try:
            result = call()
        except StreamConsumerAbort as abort:
            # The consumer stopped this stream deliberately, so nothing failed:
            # report an attempt, along with whatever prefill already measured.
            if self._aborted_observer is not None:
                self._aborted_observer(abort.prompt_metrics)
            raise
        except BaseException:
            if self._failure_observer is not None:
                try:
                    self._failure_observer()
                except Exception:
                    pass
            raise
        return self._with_display_model(result)

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        request = Request(
            f"{self.base_url}{path}",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        return self._send(request)

    def _post_stream(self, path: str, payload: dict[str, Any], *, on_delta: Callable[[str], None]) -> ChatResult:
        body = json.dumps(payload).encode("utf-8")
        request = Request(
            f"{self.base_url}{path}",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        request_started_ns = time.monotonic_ns()
        try:
            with urlopen(request, timeout=self.timeout) as response:
                return _parse_chat_stream(
                    response,
                    on_delta=on_delta,
                    request_started_ns=request_started_ns,
                )
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise LlamaServerError(f"backend server HTTP {exc.code}: {detail}") from exc
        except URLError as exc:
            raise LlamaServerError(f"cannot connect to backend server at {self.base_url}: {exc.reason}") from exc
        except TimeoutError as exc:
            raise LlamaServerError(f"backend server request timed out after {self.timeout:.0f}s") from exc

    def _post_native_stream(
        self,
        path: str,
        payload: dict[str, Any],
        *,
        on_delta: Callable[[str], None],
        on_progress: Callable[[StreamProgress], None] | None,
        literal_content: bool = False,
        allow_text_tool_calls: bool = True,
    ) -> ChatResult:
        body = json.dumps(payload).encode("utf-8")
        request = Request(
            f"{self.base_url}{path}",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        request_started_ns = time.monotonic_ns()
        try:
            with urlopen(request, timeout=self.timeout) as response:
                return _parse_native_stream(
                    response,
                    on_delta=on_delta,
                    on_progress=on_progress,
                    literal_content=literal_content,
                    allow_text_tool_calls=allow_text_tool_calls,
                    request_started_ns=request_started_ns,
                )
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise LlamaServerError(f"backend server HTTP {exc.code}: {detail}") from exc
        except URLError as exc:
            raise LlamaServerError(f"cannot connect to backend server at {self.base_url}: {exc.reason}") from exc
        except TimeoutError as exc:
            raise LlamaServerError(f"backend server request timed out after {self.timeout:.0f}s") from exc

    def _send(self, request: Request) -> Any:
        try:
            with urlopen(request, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8")
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise LlamaServerError(f"backend server HTTP {exc.code}: {detail}") from exc
        except URLError as exc:
            raise LlamaServerError(f"cannot connect to backend server at {self.base_url}: {exc.reason}") from exc
        except TimeoutError as exc:
            raise LlamaServerError(f"backend server request timed out after {self.timeout:.0f}s") from exc

        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LlamaServerError(f"backend server returned invalid JSON: {raw[:200]}") from exc
        return data

def _parse_chat_result(data: dict[str, Any]) -> ChatResult:
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LlamaServerError("backend server response has no choices")
    first = choices[0]
    if not isinstance(first, dict):
        raise LlamaServerError("backend server choice is invalid")
    message = first.get("message")
    if not isinstance(message, dict):
        raise LlamaServerError("backend server choice has no message")
    content = message.get("content")
    if not isinstance(content, str):
        content = ""
    tool_calls = message.get("tool_calls")
    if not isinstance(tool_calls, list):
        tool_calls = []
    parsed_raw_tool_calls = _parse_raw_tool_call_content(content)
    if not tool_calls and parsed_raw_tool_calls:
        tool_calls = parsed_raw_tool_calls
        content = ""
    reasoning_content = message.get("reasoning_content")
    if not isinstance(reasoning_content, str):
        reasoning_content = ""

    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    timings = data.get("timings") if isinstance(data.get("timings"), dict) else {}
    details = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), dict) else {}

    return ChatResult(
        content=content,
        model=_str_or_none(data.get("model")),
        finish_reason=_str_or_none(first.get("finish_reason")),
        tool_calls=[tool_call for tool_call in tool_calls if isinstance(tool_call, dict)],
        prompt_tokens=_int_or_none(usage.get("prompt_tokens")),
        completion_tokens=_int_or_none(usage.get("completion_tokens")),
        cached_tokens=_int_or_none(details.get("cached_tokens")),
        prompt_tokens_per_second=_float_or_none(timings.get("prompt_per_second")),
        generation_tokens_per_second=_float_or_none(timings.get("predicted_per_second")),
        reasoning_content=reasoning_content,
        backend_ttft_ms=_finite_nonnegative_float_or_none(timings.get("backend_ttft_ms")),
    )


def _parse_chat_stream(
    response: Any,
    *,
    on_delta: Callable[[str], None],
    request_started_ns: int | None = None,
) -> ChatResult:
    content_parts: list[str] = []
    tool_calls_by_index: dict[int, dict[str, Any]] = {}
    content_filter = _ContentStreamFilter(on_delta)
    model: str | None = None
    finish_reason: str | None = None
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    reasoning_parts: list[str] = []
    first_output_ns: int | None = None

    for raw_line in response:
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line or not line.startswith("data:"):
            continue
        data_text = line.removeprefix("data:").strip()
        if data_text == "[DONE]":
            break
        try:
            data = json.loads(data_text)
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict):
            continue
        model = _str_or_none(data.get("model")) or model
        if isinstance(data.get("usage"), dict):
            usage = data["usage"]
        if isinstance(data.get("timings"), dict):
            timings = data["timings"]
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            continue
        first = choices[0]
        if not isinstance(first, dict):
            continue
        finish_reason = _str_or_none(first.get("finish_reason")) or finish_reason
        delta = first.get("delta")
        if not isinstance(delta, dict):
            continue
        has_output = any(
            (
                isinstance(delta.get(key), str) and bool(delta.get(key))
                if key != "tool_calls"
                else isinstance(delta.get(key), list) and bool(delta.get(key))
            )
            for key in ("content", "reasoning_content", "tool_calls")
        )
        if has_output and first_output_ns is None:
            first_output_ns = time.monotonic_ns()
        text = delta.get("content")
        if isinstance(text, str) and text:
            content_parts.append(text)
            content_filter.write(text)
        reasoning = delta.get("reasoning_content")
        if isinstance(reasoning, str) and reasoning:
            reasoning_parts.append(reasoning)
        _merge_stream_tool_calls(tool_calls_by_index, delta.get("tool_calls"))

    content_filter.finish()
    content = "".join(content_parts)
    tool_calls = [tool_calls_by_index[index] for index in sorted(tool_calls_by_index)]
    parsed_raw_tool_calls = _parse_raw_tool_call_content(content)
    if not tool_calls and parsed_raw_tool_calls:
        tool_calls = parsed_raw_tool_calls
        content = ""

    details = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), dict) else {}
    return ChatResult(
        content=content,
        model=model,
        finish_reason=finish_reason,
        tool_calls=tool_calls,
        prompt_tokens=_int_or_none(usage.get("prompt_tokens")),
        completion_tokens=_int_or_none(usage.get("completion_tokens")),
        cached_tokens=_int_or_none(details.get("cached_tokens")),
        prompt_tokens_per_second=_float_or_none(timings.get("prompt_per_second")),
        generation_tokens_per_second=_float_or_none(timings.get("predicted_per_second")),
        reasoning_content="".join(reasoning_parts),
        backend_ttft_ms=_finite_nonnegative_float_or_none(timings.get("backend_ttft_ms")),
        stream_ttft_ms=_elapsed_ms(request_started_ns, first_output_ns),
    )


def _parse_native_stream(
    response: Any,
    *,
    on_delta: Callable[[str], None],
    on_progress: Callable[[StreamProgress], None] | None,
    literal_content: bool = False,
    allow_text_tool_calls: bool = True,
    request_started_ns: int | None = None,
) -> ChatResult:
    content_parts: list[str] = []
    tool_calls_by_index: dict[int, dict[str, Any]] = {}
    content_filter = None if literal_content else _ContentStreamFilter(on_delta)
    _prefill_holder: list[StreamPromptMetrics | None] = [None]
    model: str | None = None
    finish_reason: str | None = None
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    reasoning_parts: list[str] = []
    current_event: str | None = None
    current_data_lines: list[str] = []
    stream_done = False
    first_output_ns: int | None = None

    def flush_event() -> None:
        nonlocal current_event, current_data_lines, model, finish_reason, usage, timings, stream_done, first_output_ns
        if not current_event:
            current_data_lines = []
            return
        data_text = "\n".join(current_data_lines).strip()
        current_data_lines = []
        if not data_text:
            current_event = None
            return
        try:
            data = json.loads(data_text)
        except json.JSONDecodeError:
            current_event = None
            return
        if not isinstance(data, dict):
            current_event = None
            return
        if current_event == "delta":
            text = data.get("text")
            if isinstance(text, str) and text:
                if first_output_ns is None:
                    first_output_ns = time.monotonic_ns()
                content_parts.append(text)
                if content_filter is None:
                    on_delta(text)
                else:
                    content_filter.write(text)
        elif current_event == "reasoning":
            text = data.get("text")
            if isinstance(text, str) and text:
                if first_output_ns is None:
                    first_output_ns = time.monotonic_ns()
                reasoning_parts.append(text)
        elif current_event.startswith("progress."):
            phase = current_event.split(".", maxsplit=1)[1]
            progress = StreamProgress(
                phase=phase,
                current=_int_or_none(data.get("current")) or 0,
                total=_int_or_none(data.get("total")) or 0,
                percent=_int_or_none(data.get("percent")) or 0,
                evaluated_current=_nonnegative_int_or_none(data.get("evaluated_current")),
                evaluated_total=_nonnegative_int_or_none(data.get("evaluated_total")),
                cached_tokens=_nonnegative_int_or_none(data.get("cached_tokens")),
                elapsed_seconds=_finite_nonnegative_float_or_none(data.get("elapsed_seconds")),
                tokens_per_second=_finite_nonnegative_float_or_none(data.get("tokens_per_second")),
                lab_activations=validated_sample(data.get("lab_activations")) if phase == "generation" else None,
            )
            if phase == "prefill":
                # Prefill totals are final before the first token, so keep the
                # newest snapshot: it is all that survives an aborted stream.
                nonlocal_prefill = StreamPromptMetrics(
                    prompt_tokens=progress.total or None,
                    evaluated_tokens=progress.evaluated_total,
                    cached_tokens=progress.cached_tokens,
                )
                _prefill_holder[0] = nonlocal_prefill
            if on_progress:
                on_progress(progress)
        elif current_event == "tool_calls":
            if isinstance(data.get("tool_calls"), list) and data["tool_calls"] and first_output_ns is None:
                first_output_ns = time.monotonic_ns()
            _merge_stream_tool_calls(tool_calls_by_index, data.get("tool_calls"))
        elif current_event == "metrics":
            if isinstance(data.get("usage"), dict):
                usage = data["usage"]
            if isinstance(data.get("timings"), dict):
                timings = data["timings"]
        elif current_event == "done":
            finish_reason = _str_or_none(data.get("finish_reason")) or finish_reason
            stream_done = True
        elif current_event == "error":
            message = _str_or_none(data.get("message")) or "native stream error"
            raise _stream_error(message)
        model = _str_or_none(data.get("model")) or model
        current_event = None

    try:
        for raw_line in response:
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if not line:
                flush_event()
                if stream_done:
                    break
                continue
            if line.startswith("event:"):
                current_event = line.removeprefix("event:").strip()
                continue
            if line.startswith("data:"):
                current_data_lines.append(line.removeprefix("data:").strip())
    except StreamConsumerAbort as abort:
        # The consumer stopped reading on purpose. Prefill had already finished
        # and its counts are final, so hand them out rather than lose them.
        if abort.prompt_metrics is None:
            abort.prompt_metrics = _prefill_holder[0]
        raise

    if not stream_done:
        flush_event()
    if content_filter is not None:
        content_filter.finish()
    content = "".join(content_parts)
    tool_calls = [tool_calls_by_index[index] for index in sorted(tool_calls_by_index)]
    if not literal_content and allow_text_tool_calls:
        parsed_raw_tool_calls = _parse_raw_tool_call_content(content)
        if not tool_calls and parsed_raw_tool_calls:
            tool_calls = parsed_raw_tool_calls
            content = ""
    details = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), dict) else {}
    return ChatResult(
        content=content,
        model=model,
        finish_reason=finish_reason,
        tool_calls=tool_calls,
        prompt_tokens=_int_or_none(usage.get("prompt_tokens")),
        completion_tokens=_int_or_none(usage.get("completion_tokens")),
        cached_tokens=_int_or_none(details.get("cached_tokens")),
        prompt_tokens_per_second=_float_or_none(timings.get("prompt_per_second")),
        generation_tokens_per_second=_float_or_none(timings.get("predicted_per_second")),
        reasoning_content="".join(reasoning_parts),
        backend_ttft_ms=_finite_nonnegative_float_or_none(timings.get("backend_ttft_ms")),
        stream_ttft_ms=_elapsed_ms(request_started_ns, first_output_ns),
    )


def _elapsed_ms(started_ns: int | None, ended_ns: int | None) -> float | None:
    if started_ns is None or ended_ns is None:
        return None
    return max(0.0, (ended_ns - started_ns) / 1_000_000.0)


def _merge_stream_tool_calls(tool_calls_by_index: dict[int, dict[str, Any]], raw_tool_calls: object) -> None:
    if not isinstance(raw_tool_calls, list):
        return
    for raw in raw_tool_calls:
        if not isinstance(raw, dict):
            continue
        index = raw.get("index")
        if not isinstance(index, int):
            index = len(tool_calls_by_index)
        current = tool_calls_by_index.setdefault(index, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
        if isinstance(raw.get("id"), str):
            current["id"] = raw["id"]
        if isinstance(raw.get("type"), str):
            current["type"] = raw["type"]
        function = raw.get("function")
        if not isinstance(function, dict):
            continue
        current_function = current.setdefault("function", {"name": "", "arguments": ""})
        if not isinstance(current_function, dict):
            current_function = {"name": "", "arguments": ""}
            current["function"] = current_function
        if isinstance(function.get("name"), str):
            current_function["name"] = str(current_function.get("name", "")) + function["name"]
        if isinstance(function.get("arguments"), str):
            current_function["arguments"] = str(current_function.get("arguments", "")) + function["arguments"]


class _ContentStreamFilter:
    def __init__(self, on_delta: Callable[[str], None]) -> None:
        self._on_delta = on_delta
        self._buffer = ""
        self._suppressing_raw_tool_call = False

    def write(self, text: str) -> None:
        self._buffer += text
        self._flush(complete=False)

    def finish(self) -> None:
        self._flush(complete=True)

    def _flush(self, *, complete: bool) -> None:
        while self._buffer:
            if self._suppressing_raw_tool_call:
                end = self._buffer.find("<tool_call|>")
                if end < 0:
                    if complete:
                        self._buffer = ""
                    return
                self._buffer = self._buffer[end + len("<tool_call|>") :]
                self._suppressing_raw_tool_call = False
                continue

            start = self._buffer.find("<|tool_call>")
            if start == 0:
                end = self._buffer.find("<tool_call|>")
                if end < 0:
                    if complete:
                        self._buffer = ""
                    else:
                        self._suppressing_raw_tool_call = True
                    return
                self._buffer = self._buffer[end + len("<tool_call|>") :]
                continue
            if start > 0:
                self._on_delta(self._buffer[:start])
                self._buffer = self._buffer[start:]
                continue

            keep = 0 if complete else _raw_tool_call_prefix_suffix_len(self._buffer)
            emit_len = len(self._buffer) - keep
            if emit_len > 0:
                self._on_delta(self._buffer[:emit_len])
                self._buffer = self._buffer[emit_len:]
            return


def _is_partial_prefix(text: str, prefix: str) -> bool:
    return len(text) < len(prefix) and prefix.startswith(text)


def _raw_tool_call_prefix_suffix_len(text: str) -> int:
    marker = "<|tool_call>"
    max_len = min(len(text), len(marker) - 1)
    for length in range(max_len, 0, -1):
        if marker.startswith(text[-length:]):
            return length
    return 0


def _parse_raw_tool_call_content(content: str) -> list[dict[str, Any]]:
    text = content.strip()
    if not text.startswith("<|tool_call>") or "<tool_call|>" not in text:
        return []
    inner = text.removeprefix("<|tool_call>").split("<tool_call|>", maxsplit=1)[0].strip()
    if inner.startswith("call:"):
        inner = inner.removeprefix("call:").strip()
    match = re.match(r"(?:[A-Za-z0-9_]+\.)?(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*(?P<args>\{.*\})\s*$", inner, re.DOTALL)
    if not match:
        return []
    name = match.group("name")
    args = _normalize_raw_tool_arguments(match.group("args"))
    if args is None:
        return []
    return [
        {
            "id": "raw-tool-call-1",
            "type": "function",
            "function": {
                "name": name,
                "arguments": args,
            },
        }
    ]


def _normalize_raw_tool_arguments(arguments: str) -> str | None:
    raw_string_args = _normalize_raw_tool_string_argument(arguments)
    if raw_string_args is not None:
        return raw_string_args
    normalized = arguments.replace('<|"|>', '"')
    normalized = re.sub(r'([,{]\s*)([A-Za-z_][A-Za-z0-9_]*)\s*:', r'\1"\2":', normalized)
    try:
        parsed = json.loads(normalized)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    return json.dumps(parsed, ensure_ascii=False)


def _normalize_raw_tool_string_argument(arguments: str) -> str | None:
    match = re.match(
        r'^\{\s*(?P<key>[A-Za-z_][A-Za-z0-9_]*)\s*:\s*<\|"\|>(?P<value>.*)<\|"\|>\s*\}\s*$',
        arguments,
        re.DOTALL,
    )
    if not match:
        return None
    return json.dumps({match.group("key"): match.group("value")}, ensure_ascii=False)


def _parse_model_info(data: dict[str, Any], *, model_path: str | None = None) -> ModelInfo | None:
    model_items = data.get("models")
    openai_items = data.get("data")
    model_item = model_items[0] if isinstance(model_items, list) and model_items else {}
    openai_item = openai_items[0] if isinstance(openai_items, list) and openai_items else {}
    if not isinstance(model_item, dict):
        model_item = {}
    if not isinstance(openai_item, dict):
        openai_item = {}

    meta = openai_item.get("meta") if isinstance(openai_item.get("meta"), dict) else {}
    capabilities = model_item.get("capabilities")
    if not isinstance(capabilities, list):
        capabilities = []

    raw_model_id = _str_or_none(openai_item.get("id")) or _str_or_none(model_item.get("model")) or _str_or_none(model_item.get("name"))
    model_id = resolve_model_display_name(raw_model_id, model_path=model_path)
    if not model_id and not capabilities and not meta:
        return None

    return ModelInfo(
        id=model_id,
        capabilities=tuple(value for value in capabilities if isinstance(value, str) and value),
        context_length=_int_or_none(meta.get("n_ctx")),
        parameter_count=_int_or_none(meta.get("n_params")),
        size_bytes=_int_or_none(meta.get("size")),
    )


def _enrich_model_info_with_props(info: ModelInfo | None, props: dict[str, Any]) -> ModelInfo | None:
    capabilities = list(info.capabilities if info else ())
    backend = _str_or_none(props.get("backend"))
    if backend == "orbit-native" and "completion" not in capabilities:
        capabilities.append("completion")
    if bool(props.get("supports_vision")) and "vision" not in capabilities:
        capabilities.append("vision")
    if bool(props.get("supports_audio")) and "audio" not in capabilities:
        capabilities.append("audio")
    if bool(props.get("multimodal_available")) and "multimodal" not in capabilities:
        capabilities.append("multimodal")
    context_length = _int_or_none(props.get("ctx_size"))
    if info is None:
        model_id = resolve_model_display_name(_str_or_none(props.get("model_id")), model_path=_str_or_none(props.get("model_path")))
        if not model_id and not capabilities and context_length is None:
            return None
        return ModelInfo(
            id=model_id,
            capabilities=tuple(capabilities),
            context_length=context_length,
            parameter_count=None,
            size_bytes=None,
        )
    return ModelInfo(
        id=info.id,
        capabilities=tuple(capabilities) or info.capabilities,
        context_length=info.context_length if info.context_length is not None else context_length,
        parameter_count=info.parameter_count,
        size_bytes=info.size_bytes,
    )


def _parse_token_count(data: object) -> TokenCount | None:
    if not isinstance(data, dict):
        return None
    tokens = _int_or_none(data.get("tokens"))
    context_tokens = _int_or_none(data.get("context_tokens"))
    if tokens is None or tokens < 0:
        return None
    rendered_hash = _sha256_or_none(data.get("rendered_hash"))
    token_hash = _sha256_or_none(data.get("token_hash"))
    return TokenCount(
        tokens=tokens,
        context_tokens=context_tokens,
        rendered_hash=rendered_hash,
        token_hash=token_hash,
    )


def _sha256_or_none(value: object) -> str | None:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        return None
    return value


def _str_or_none(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _int_or_none(value: object) -> int | None:
    return value if isinstance(value, int) else None


def _float_or_none(value: object) -> float | None:
    return float(value) if isinstance(value, int | float) else None


def _nonnegative_int_or_none(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _finite_nonnegative_float_or_none(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    parsed = _float_or_none(value)
    return parsed if parsed is not None and math.isfinite(parsed) and parsed >= 0 else None


def _route_prefix_anchor_requested(*, native_backend: bool) -> bool:
    if not native_backend:
        return False
    if not prefix_anchor_enabled():
        return False
    return current_phase() == "route" and current_tools_mode() == "on"


def _route_history_continuation_requested(*, native_backend: bool) -> bool:
    """Whether this call's reply will extend the route history (see chat.py).

    Only within the region the runtime declared, and only for the final
    family of phases: the route call itself, and anything else that happens
    to run inside that region, never carries it.
    """
    if not native_backend:
        return False
    if not prefix_anchor_enabled():
        return False
    if not current_route_history_continuation():
        return False
    phase = current_phase()
    return isinstance(phase, str) and phase.startswith("chat_final")


#: The analysis phases that join the rolling ANALYSIS lineage.
#:
#: Written when `analysis_step` was the only analysis model call; the
#: structured controller then added PLAN and FINISH -- the control turns --
#: and an equality test against the step phase silently excluded them. That
#: is where the measured loss sat: a control turn whose reply cannot be parsed
#: is retried once with the same messages plus one user turn, so the retry
#: shares ~96% of its prompt with the call it repairs, and none of it was
#: being reused. A FINISH phase carries the active question as a suffix
#: (`analysis_finish:Q2`), so membership is by prefix, not equality.
#:
#: REPORT stays out by construction: it builds a fresh context and must not
#: replace the checkpoint a later `continue` depends on. COVER stays out
#: because it runs with tools off and is never followed by a same-shape turn.
#:
#: Joining the lineage is not reuse. It only makes the call ELIGIBLE; whether
#: anything is restored is decided by the identity -- which includes the tool
#: schema, so a PLAN checkpoint can never serve a STEP -- and by the strict
#: exact-prefix rule the backend applies to every candidate.
_ROLLING_ANALYSIS_PHASES = (ANALYSIS_STEP_PHASE, ANALYSIS_PLAN_PHASE, ANALYSIS_FINISH_PHASE)


def _analysis_rolling_anchor_requested(*, native_backend: bool) -> bool:
    """Whether this call is an analysis turn eligible for rolling reuse.

    Read from the phase the runtime already declares for its own call, the
    same way the route anchor is: the backend is told, never infers.
    """
    if not native_backend:
        return False
    if not prefix_anchor_enabled():
        return False
    phase = current_phase()
    if not isinstance(phase, str):
        return False
    return any(
        phase == member or phase.startswith(f"{member}:")
        for member in _ROLLING_ANALYSIS_PHASES
    )


def _analysis_step_anchor_requested(*, native_backend: bool) -> bool:
    """Whether this call is the analysis STEP turn of that lineage.

    A STEP prompt ends with the controller's transient per-question guidance,
    which the next STEP replaces, and a FINISH runs between any two STEPs. The
    STEP therefore checkpoints before that last user turn and in a slot of its
    own; the control turns keep theirs. Never true unless the rolling gate
    above already admitted the call, so this can only refine the lineage,
    never widen it.
    """
    if not _analysis_rolling_anchor_requested(native_backend=native_backend):
        return False
    phase = current_phase()
    return phase == ANALYSIS_STEP_PHASE or phase.startswith(f"{ANALYSIS_STEP_PHASE}:")


def _qwen_route_prefix_anchor_requested(*, native_backend: bool) -> bool:
    if not native_backend:
        return False
    if not (
        resolve_qwen_route_prefix_reuse().enabled
        or resolve_qwen3_coder_route_prefix_reuse().enabled
        or resolve_ornith_route_prefix_reuse().enabled
    ):
        return False
    return current_phase() == "route" and current_tools_mode() == "on"


def _qwen36_shell_tool_prefix_anchor_requested(
    *,
    native_backend: bool,
    tools: list[dict[str, Any]] | None,
    thinking: bool,
) -> bool:
    if not native_backend or thinking or not resolve_qwen36_shell_tool_prefix_reuse().enabled:
        return False
    if current_phase() != "tool_call" or current_tools_mode() != "on":
        return False
    return exact_qwen36_shell_tool_schema(tools)


def _allow_mtp_experimental_requested(*, native_backend: bool) -> bool | None:
    if not native_backend:
        return None
    if current_tools_mode() != "on":
        return None
    phase = current_phase()
    if phase == "chat_final_retry" or phase.startswith("final_from_tool"):
        return False
    return None


def _final_prefix_experiment_requested(*, native_backend: bool) -> bool:
    if not native_backend or not resolve_final_prefix_reuse().enabled:
        return False
    phase = current_phase()
    return current_tools_mode() == "on" and phase is not None and phase.startswith("final_from_tool")


def _attach_native_kv_diag_payload(payload: dict[str, Any], *, native_backend: bool) -> None:
    if not native_backend or not kv_diag_enabled():
        return
    phase = current_phase()
    tools_mode = current_tools_mode()
    if phase is not None:
        payload["_orbit_kv_phase"] = phase
    if tools_mode is not None:
        payload["_orbit_kv_tools_mode"] = tools_mode
