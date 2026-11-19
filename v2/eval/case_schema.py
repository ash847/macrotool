"""Evaluation case format (plan §6).

A case is a PM brief plus everything needed to run it under all four
configurations and judge the result. Holdout cases live outside the repo's
service code paths and must never be loadable by the service (see
``assert_not_holdout`` in the service, Stage 3).

Two tracks:
* fixed_information — ``complete_assumptions`` is given to every configuration
  up front; elicitation is not scored.
* interactive — the configuration may ask questions; a simulated PM answers
  only from ``pm_profile``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from v2.contracts.common import Frozen

CaseUse = Literal["service_example", "holdout"]  # never both


class PmProfile(Frozen):
    """What the simulated PM knows. It must not invent preferences to reward a configuration."""

    known_facts: dict[str, str] = Field(description="Answerable facts, keyed by topic, e.g. {'tail_side': 'lower spot only'}.")
    acceptable_clarifications: tuple[str, ...] = Field(
        default=(), description="Topics the PM is happy to be asked about."
    )
    unknown_to_pm: tuple[str, ...] = Field(
        default=(), description="Topics the PM genuinely does not know; the answer is 'don't know'."
    )
    fallback_answer: str = "I don't have a view on that."


class ExpectedQuestion(Frozen):
    topic: str
    why_it_matters: str
    must_ask: bool = Field(description="True = failing to ask is a scored miss.")


class Case(Frozen):
    case_id: str
    use: CaseUse
    provenance: str = Field(description="Who wrote it, from what material, and permitted usage.")
    tags: tuple[str, ...] = ()
    track: Literal["fixed_information", "interactive"]
    should_invoke_macrotool: bool = Field(
        description="False for ordinary conversations where MacroTool should stay unused."
    )
    snapshot_id: str
    brief: str = Field(description="The PM's opening message, verbatim.")
    complete_assumptions: dict[str, str] | None = Field(
        default=None, description="Fixed-information track only: the full assumption set given up front."
    )
    pm_profile: PmProfile | None = Field(default=None, description="Interactive track only.")
    expected_questions: tuple[ExpectedQuestion, ...] = ()
    expected_considerations: tuple[str, ...] = Field(
        default=(), description="Economic points a strong answer covers (expert-authored)."
    )
    common_failure: str | None = Field(default=None, description="The typical wrong answer to watch for.")
    critical_failure_checks: tuple[str, ...] = Field(
        default=(), description="IDs from the critical-failure list that this case exercises (e.g. 'CF1')."
    )
    expert_rationale: str = ""
