"""Evaluation case format (plan §6).

A case is a PM brief plus everything needed to run it under all four
configurations and judge the result. Holdout cases live outside the repo's
service code paths and must never be loadable by the service (see
``assert_not_holdout`` in the service, Stage 3).

Two tracks:
* fixed_information — ``complete_inputs`` is given to every configuration up
  front, as the same typed ``AnalysisInputs`` the service accepts inline (config A
  gets it rendered as text). Elicitation dimensions are not scored; the rubric
  re-weights the rest (see 02_evaluation_rubric.md).
* interactive — the configuration may ask questions; a simulated PM answers
  only from ``pm_profile``. ``truth_inputs`` is what a perfect elicitation would
  arrive at, so deterministic checks (direction, tails, Kelly) still have a key.

Either track may include scripted follow-ups. Each one says how the trade should
change, so follow-up consistency and stale-evidence reuse (CF6) are checkable.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from v2.contracts.common import Frozen
from v2.contracts.context import AnalysisInputs, ObjectivesUpdate, RiskUpdate, ViewUpdate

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


class FollowUp(Frozen):
    """A scripted later PM message and the trade it should lead to."""

    message: str = Field(description="The PM's follow-up, verbatim.")
    view_change: ViewUpdate | None = None
    objectives_change: ObjectivesUpdate | None = None
    risk_change: RiskUpdate | None = None
    expect_new_idea: bool = Field(default=False, description="True when pair or direction changes.")
    expect_evidence_reuse: bool = Field(
        default=False, description="True when earlier prices remain valid (e.g. returning to an earlier view)."
    )


class Case(Frozen):
    case_id: str
    use: CaseUse
    provenance: str = Field(description="Who wrote it, from what material, and permitted usage.")
    dummy: bool = Field(
        default=False,
        description="Engineering-written stand-in for testing the harness. Runs only as a labelled dry run.",
    )
    tags: tuple[str, ...] = ()
    track: Literal["fixed_information", "interactive"]
    should_invoke_macrotool: bool = Field(
        description="False for ordinary conversations where MacroTool should stay unused."
    )
    snapshot_id: str
    brief: str = Field(description="The PM's opening message, verbatim.")
    complete_inputs: AnalysisInputs | None = Field(
        default=None, description="Fixed-information track: the full inputs given to every configuration."
    )
    truth_inputs: AnalysisInputs | None = Field(
        default=None, description="Interactive track: the inputs a perfect elicitation reaches. Key for CF2/CF4/CF5."
    )
    pm_profile: PmProfile | None = Field(default=None, description="Interactive track only.")
    follow_ups: tuple[FollowUp, ...] = ()
    expected_questions: tuple[ExpectedQuestion, ...] = ()
    expected_considerations: tuple[str, ...] = Field(
        default=(), description="Economic points a strong answer covers (expert-authored)."
    )
    common_failure: str | None = Field(default=None, description="The typical wrong answer to watch for.")
    critical_failure_checks: tuple[str, ...] = Field(
        default=(), description="IDs from the critical-failure list that this case exercises (e.g. 'CF1')."
    )
    expert_rationale: str = ""

    @model_validator(mode="after")
    def _track_shape(self):
        if not self.should_invoke_macrotool:
            return self
        if self.track == "fixed_information":
            if self.complete_inputs is None or self.pm_profile is not None or self.expected_questions:
                raise ValueError("fixed-information cases give complete_inputs and no PM profile or questions")
        else:
            if self.pm_profile is None or self.truth_inputs is None or self.complete_inputs is not None:
                raise ValueError("interactive cases give a pm_profile and truth_inputs, not complete_inputs")
        return self
