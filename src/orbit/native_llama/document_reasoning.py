"""Bound the internal Inkling reasoning frame on compact document calls."""

from orbit.reasoning import current_reasoning_effort
from orbit.runtime.document_workflow import (
    ANSWER_PROMPT, CONTEXT_PLAN_PROMPT, FOLLOWUP_PROMPT, OBSERVATION_HEADER, PLAN_PROMPT,
)

from .model_profiles import INKLING2_PROFILE_IDS


VERSION = "inkling-v1"
_LIMIT = 64
_MARKERS = ("<|message_model|>", "<|content_thinking|>", "<|end_message|>", "<|content_text|>")


def supported(client):
    profile = getattr(client, "model_profile", None)
    return (getattr(profile, "verified", None) is True
            and getattr(profile, "profile_id", None) in INKLING2_PROFILE_IDS
            and "none" in client.supported_reasoning_effort_levels())


def budget_for_prompt(client, messages, prompt_tokens):
    if (not messages or current_reasoning_effort() != "none"
            or client._session.prompt_cache_mode != "chat:thinking=off"
            or client._session.mtp_enabled or not supported(client)):
        return None
    roles = tuple(message.get("role") for message in messages)
    header = messages[0].get("content")
    if roles == ("system", "user"):
        if header != PLAN_PROMPT:
            return None
    elif roles == ("system", "user", "system"):
        data = messages[-1].get("content", "")
        if (header not in (CONTEXT_PLAN_PROMPT, FOLLOWUP_PROMPT)
                and (header != ANSWER_PROMPT or not isinstance(data, str) or not data.startswith(OBSERVATION_HEADER))):
            return None
    else:
        return None
    markers = []
    for marker in _MARKERS:
        tokens = client._tokenize_text(marker, add_special=False)
        if (len(tokens) != 1 or client._token_to_bytes(tokens[0]) != marker.encode()
                or client.lib.lib.llama_vocab_is_eog(client._vocab, tokens[0])):
            return None
        markers.append(tokens[0])
    if len(set(markers)) != len(_MARKERS):
        return None
    return ReasoningFrame(markers, prompt_tokens)


class ReasoningFrame:
    def __init__(self, markers, prompt_tokens):
        model, thinking, end, text = markers
        self._controls = frozenset(markers)
        self._opening = (model, thinking)
        self._close = iter((end, model, text))
        self._active = tuple(prompt_tokens[-2:]) == self._opening
        if self._active:
            self._opening = ()
        elif prompt_tokens and prompt_tokens[-1] == model:
            self._opening = (thinking,)
        self.sampled = 0
        self._closing = False

    def observe(self, token):
        if self._opening:
            if token == self._opening[0]:
                self._opening = self._opening[1:]
                self._active = not self._opening
            else:
                self._opening = ()
        elif self._active:
            if token in self._controls:
                self._active = False
            else:
                self.sampled += 1

    def next_forced(self, *, utf8_pending, remaining):
        if self._active and self.sampled >= _LIMIT and remaining >= 3:
            if not utf8_pending or self.sampled >= _LIMIT + 3:
                self._active = False
                self._closing = True
        return next(self._close, None) if self._closing else None
