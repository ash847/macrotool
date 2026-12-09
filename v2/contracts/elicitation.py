"""Elicitation questions and answers.

Two question models on purpose:

* ``Question`` is the private, server-side record. It carries the internal
  decision consequence — what the answer could change. That is part of the
  proprietary method and never leaves the service.
* ``HostQuestion`` is what the host receives. It is built only through
  ``Question.for_host()``, so the private field cannot be serialised by accident.

Private question records live in ``ElicitationState``, stored beside the
analysis context — never inside it — so dumping a context (logs, usage records,
a future "show context" tool) cannot leak them.

Answers are typed where the question allows it. A question offers either fixed
options (the PM picks one), a typed context field (the value is validated like
any other context update), or free text (the only case that needs a model to
interpret it).
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from v2.contracts.common import Frozen

QuestionState = Literal["open", "answered", "defaulted", "withdrawn"]
AnswerKind = Literal["choice", "context_field", "free_text"]


class AnswerOption(Frozen):
    option_id: str
    label: str = Field(description="What the PM would say, e.g. 'Only if USDBRL falls'.")


class HostQuestion(Frozen):
    question_id: str
    wording: str = Field(description="Suggested wording. The host may adapt it but must keep its meaning.")
    priority: int = Field(ge=1, description="1 = ask first.")
    reason: str = Field(description="Short reason the PM can be told: why answering helps.")
    blocking: bool = Field(description="True = dependent analysis cannot run until this is answered.")
    ask_before_results: bool = Field(
        default=False,
        description="Non-blocking, but ask the PM before running compare_structures or price_structure, "
                    "unless the PM has already answered it in the conversation. Results would otherwise "
                    "rest on the default.",
    )
    default_if_unanswered: str | None = Field(
        default=None, description="What will be assumed if the PM skips it. None for blocking questions."
    )
    answer_kind: AnswerKind = "free_text"
    options: tuple[AnswerOption, ...] = Field(default=(), description="For 'choice' questions.")
    context_field: str | None = Field(
        default=None,
        description="For 'context_field' questions: the update field to send the answer in, e.g. 'risk.loss_budget'.",
    )

    @model_validator(mode="after")
    def _shape(self):
        _check_answer_shape(self.answer_kind, self.options, self.context_field)
        if self.blocking and self.default_if_unanswered is not None:
            raise ValueError("a blocking question has no default")
        return self


class Question(Frozen):
    """Server-side question record. Never returned to the host directly."""

    question_id: str
    issue: str = Field(description="PRIVATE. The unresolved issue, e.g. 'tail_side', 'expected_path'.")
    wording: str
    priority: int = Field(ge=1)
    reason: str
    blocking: bool
    ask_before_results: bool = False
    default_if_unanswered: str | None = None
    answer_kind: AnswerKind = "free_text"
    options: tuple[AnswerOption, ...] = ()
    context_field: str | None = None
    decision_consequence: str = Field(description="PRIVATE. What the answer could change in the analysis.")
    material: bool = Field(
        default=True,
        description="PRIVATE. True = the answer can change prices or eligibility, so it invalidates evidence.",
    )
    state: QuestionState = "open"

    @model_validator(mode="after")
    def _shape(self):
        _check_answer_shape(self.answer_kind, self.options, self.context_field)
        return self

    def for_host(self) -> HostQuestion:
        return HostQuestion(
            question_id=self.question_id,
            wording=self.wording,
            priority=self.priority,
            reason=self.reason,
            blocking=self.blocking,
            ask_before_results=self.ask_before_results,
            default_if_unanswered=self.default_if_unanswered,
            answer_kind=self.answer_kind,
            options=self.options,
            context_field=self.context_field,
        )


class ElicitationState(Frozen):
    """PRIVATE. The question records for one context version. Stored beside the context."""

    context_id: str
    version: int = Field(ge=1)
    questions: tuple[Question, ...] = ()


class Answer(Frozen):
    """The PM's answer, as relayed by the host.

    For a 'choice' question send ``option_id``. For a 'context_field' question send
    the value in the request's typed update (``risk``, ``objectives``, ``view_change``)
    and reference it here with no text. For 'free_text' send ``answer_text``.
    """

    question_id: str = Field(description="The question_id MacroTool gave with the question.")
    option_id: str | None = Field(default=None, description=(
        "For a choice question: the option_id of the PM's pick, from the question's options. The PM's choice goes "
        "here (there is no 'answer' or 'value' field)."))
    answer_text: str | None = Field(default=None, description="The PM's words (host may lightly normalise).")
    declined: bool = Field(default=False, description="The PM chose not to answer; the stated default applies.")

    @model_validator(mode="after")
    def _one(self):
        given = sum(x is not None for x in (self.option_id, self.answer_text)) + int(self.declined)
        if given > 1:
            raise ValueError("an answer is an option, free text, or declined — only one")
        return self


def _check_answer_shape(kind, options, context_field):
    if (kind == "choice") != bool(options):
        raise ValueError("'choice' questions need options; other kinds take none")
    if (kind == "context_field") != (context_field is not None):
        raise ValueError("'context_field' questions name the update field; other kinds do not")
    if len({o.option_id for o in options}) != len(options):
        raise ValueError("option IDs must be unique")
