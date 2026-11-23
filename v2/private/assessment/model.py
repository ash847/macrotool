"""PRIVATE. The model seam for specialist assessment.

``AssessmentModel.generate`` takes a system prompt, messages and a JSON schema
and returns the model's JSON text. ``AnthropicAssessmentModel`` calls Claude
with structured outputs; ``FakeAssessmentModel`` replays scripted replies for
tests (no API cost).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Protocol

DEFAULT_MODEL = "claude-opus-5-5"


@dataclass(frozen=True)
class ModelReply:
    text: str
    model_id: str
    stop_reason: str


class ModelRefused(Exception):
    """The model declined (stop_reason 'refusal') and no fallback answered."""


class AssessmentModel(Protocol):
    model_id: str

    def generate(self, system: str, messages: list[dict], schema: dict) -> ModelReply: ...


class AnthropicAssessmentModel:
    """Claude via the Anthropic SDK, JSON constrained by ``output_config.format``.

    * The system prompt is static per release, so it is marked for prompt caching.
    * Adaptive thinking: the model decides how much to reason before answering. The
      JSON answer is the text block; thinking blocks are not used or returned.
    * Effort ``high``: assessment is the judgment-heavy step (Opus 5.5 defaults to medium).
    * ``fallbacks="default"`` (server-side refusal fallback, beta) is on by default so a
      safety-classifier decline is retried on a fallback model inside the same call;
      pass ``fallbacks=False`` to turn it off.
    """

    def __init__(self, model_id: str | None = None, *, client=None, effort: str = "high",
                 fallbacks: bool = True, max_tokens: int = 16000):
        import anthropic

        self.model_id = model_id or os.environ.get("MACROTOOL_V2_ASSESSMENT_MODEL", DEFAULT_MODEL)
        self._client = client or anthropic.Anthropic()
        self._effort, self._fallbacks, self._max_tokens = effort, fallbacks, max_tokens

    def generate(self, system: str, messages: list[dict], schema: dict) -> ModelReply:
        extra = {}
        if self._fallbacks:
            extra = dict(extra_headers={"anthropic-beta": "server-side-fallback-2026-07-01"},
                         extra_body={"fallbacks": "default"})
        response = self._client.messages.create(
            model=self.model_id,
            max_tokens=self._max_tokens,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=messages,
            thinking={"type": "adaptive"},
            output_config={"effort": self._effort, "format": {"type": "json_schema", "schema": schema}},
            **extra,
        )
        if response.stop_reason == "refusal":
            raise ModelRefused(getattr(getattr(response, "stop_details", None), "category", None) or "refusal")
        text = next((b.text for b in response.content if b.type == "text"), "")
        self.last_usage = getattr(response, "usage", None)
        return ModelReply(text=text, model_id=response.model, stop_reason=response.stop_reason)


@dataclass
class FakeAssessmentModel:
    """Replays scripted replies in order; records what it was sent.

    Each reply is a JSON string, a callable ``(system, messages) -> str`` (to build
    a reply from the brief, e.g. to cite real evidence IDs), or an exception to raise.
    """

    replies: list
    model_id: str = "fake-assessor"
    calls: list[dict] = field(default_factory=list)

    def generate(self, system: str, messages: list[dict], schema: dict) -> ModelReply:
        self.calls.append({"system": system, "messages": messages, "schema": schema})
        if not self.replies:
            raise RuntimeError("FakeAssessmentModel has no reply left")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        text = reply(system, messages) if callable(reply) else reply
        return ModelReply(text=text, model_id=self.model_id, stop_reason="end_turn")
