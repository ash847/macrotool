"""Elicitation questions and answers.

Two models on purpose:

* ``Question`` is the private, server-side record. It carries the internal
  decision consequence — what the answer could change. That is part of the
  proprietary method and never leaves the service.
* ``HostQuestion`` is what the host receives. It is built only through
  ``Question.for_host()``, so the private field cannot be serialised by accident.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from v2.contracts.common import Frozen

QuestionState = Literal["open", "answered", "defaulted", "withdrawn"]


class HostQuestion(Frozen):
    question_id: str
    wording: str = Field(description="Suggested wording. The host may adapt it but must keep its meaning.")
    priority: int = Field(ge=1, description="1 = ask first.")
    reason: str = Field(description="Short reason the PM can be told: why answering helps.")
    blocking: bool = Field(description="True = dependent analysis cannot run until this is answered.")
    default_if_unanswered: str | None = Field(
        default=None, description="What will be assumed if the PM skips it. None for blocking questions."
    )


class Question(Frozen):
    """Server-side question record. Never returned to the host directly."""

    question_id: str
    issue: str = Field(description="The unresolved issue this addresses, e.g. 'tail_side', 'expected_path'.")
    wording: str
    priority: int = Field(ge=1)
    reason: str
    blocking: bool
    default_if_unanswered: str | None = None
    decision_consequence: str = Field(description="PRIVATE. What the answer could change in the analysis.")
    state: QuestionState = "open"

    def for_host(self) -> HostQuestion:
        return HostQuestion(
            question_id=self.question_id,
            wording=self.wording,
            priority=self.priority,
            reason=self.reason,
            blocking=self.blocking,
            default_if_unanswered=self.default_if_unanswered,
        )


class Answer(Frozen):
    """The PM's answer, as relayed by the host."""

    question_id: str
    answer_text: str = Field(description="The PM's answer in their words (host may lightly normalise).")
