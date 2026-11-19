"""Request / result models for the four V2 tools (plan §5).

The MCP adapter builds each tool's input schema from the request model's
``model_json_schema()``. The direct-call path uses the same models, so both
produce the same analytical outputs.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import Field, model_validator

from v2.contracts.common import Assumption, ContextRef, Frozen, ResultEnvelope
from v2.contracts.context import ExpectedPath, Objectives, Target
from v2.contracts.elicitation import Answer, HostQuestion
from v2.contracts.structures import StructureEvidence, StructureSpec

MAX_QUESTIONS_PER_ROUND = 3


class ViewRestatement(Frozen):
    """What the host believes the trade is, in its own words.

    Hosts sometimes lose or paraphrase IDs. When a request carries both a
    ``ContextRef`` and a restatement that disagree, the service reports the
    mismatch (notice ``CONTEXT_MISMATCH``) instead of trusting either.
    """

    pair: str | None = Field(default=None, pattern=r"^[A-Z]{6}$")
    expiry: date | None = None
    horizon_days: int | None = Field(default=None, gt=0, description="Alternative to expiry; resolved to a date.")
    target: Target | None = None
    expected_path: ExpectedPath | None = None


# --- prepare_analysis --------------------------------------------------------


class PrepareAnalysisRequest(Frozen):
    context: ContextRef | None = Field(default=None, description="Omit to start a new analysis.")
    brief: str | None = Field(default=None, description="The PM's request in their words.")
    view: ViewRestatement | None = None
    objectives: Objectives | None = None
    answers: tuple[Answer, ...] = ()

    @model_validator(mode="after")
    def _something(self):
        if self.context is None and not (self.brief or self.view):
            raise ValueError("a new analysis needs a brief or a view")
        return self


class PrepareAnalysisResult(ResultEnvelope):
    readiness: Literal["blocked", "ready_with_defaults", "ready"]
    questions: tuple[HostQuestion, ...] = Field(default=(), max_length=MAX_QUESTIONS_PER_ROUND)
    safe_defaults: tuple[Assumption, ...] = ()
    unresolved: tuple[str, ...] = Field(default=(), description="Open issues, in plain words.")
    context_summary: str = Field(description="One-paragraph restatement of the trade the host can confirm.")

    @model_validator(mode="after")
    def _consistent(self):
        blocking = any(q.blocking for q in self.questions)
        if blocking and self.readiness != "blocked":
            raise ValueError("a blocking question means readiness must be 'blocked'")
        if self.readiness == "blocked" and not blocking:
            raise ValueError("'blocked' needs at least one blocking question")
        return self


# --- price_structure ---------------------------------------------------------


class PriceStructureRequest(Frozen):
    context: ContextRef
    structure: StructureSpec
    view: ViewRestatement | None = None


class PriceStructureResult(ResultEnvelope):
    evidence: StructureEvidence | None = None


# --- compare_structures ------------------------------------------------------


class ScenarioCell(Frozen):
    cell_id: str
    label: str = Field(description="e.g. 'Target hit · 50%T', 'No move · Expiry'.")
    spot: float
    time_label: str


class ScenarioSet(Frozen):
    evidence_id: str
    cells: tuple[ScenarioCell, ...]


class CandidateResult(Frozen):
    structure: StructureEvidence
    pnl_by_cell_pct: dict[str, float] = Field(description="Scenario P&L, % of trade notional, keyed by cell_id.")
    rank: int | None = Field(default=None, description="Only when a scoring model was requested.")
    origin: Literal["requested", "vanilla_reference", "engine_alternative"]


class Exclusion(Frozen):
    family: str
    reason_code: str
    reason: str


class CompareStructuresRequest(Frozen):
    context: ContextRef
    candidates: tuple[StructureSpec, ...] = Field(default=(), max_length=8)
    include_vanilla: bool = True
    engine_alternatives: int = Field(default=0, ge=0, le=5, description="How many supported alternatives to add.")
    scoring_model: str | None = Field(default=None, description="Named scoring model; omit for no ranking.")
    view: ViewRestatement | None = None


class CompareStructuresResult(ResultEnvelope):
    scenarios: ScenarioSet | None = None
    candidates: tuple[CandidateResult, ...] = ()
    exclusions: tuple[Exclusion, ...] = ()
    scoring_model: str | None = None


# --- assess_trade ------------------------------------------------------------


class AssessmentPoint(Frozen):
    kind: Literal["objection", "favours_alternative", "unresolved_assumption", "supporting"]
    statement: str
    basis: Literal["fact", "assumption", "judgment"]
    evidence_refs: tuple[str, ...] = Field(default=(), description="Evidence IDs backing any number or fact.")
    alternative_ref: str | None = Field(default=None, description="Evidence ID of the alternative, if any.")

    @model_validator(mode="after")
    def _facts_cite_evidence(self):
        # Iron rule, enforced structurally: a factual claim must point at engine evidence.
        if self.basis == "fact" and not self.evidence_refs:
            raise ValueError("a 'fact' point must cite at least one evidence ID")
        if self.kind == "favours_alternative" and not self.alternative_ref:
            raise ValueError("'favours_alternative' must name the alternative's evidence ID")
        return self


class Budget(Frozen):
    model_calls: int = Field(ge=0)
    engine_calls: int = Field(ge=0)
    model_call_limit: int = Field(ge=0)
    engine_call_limit: int = Field(ge=0)


class AssessTradeRequest(Frozen):
    context: ContextRef
    subject: str | StructureSpec | None = Field(
        default=None, description="An evidence ID, a structure, or omit to assess the view itself."
    )
    focus: str | None = Field(default=None, description="Optional question to focus on, in the PM's words.")
    view: ViewRestatement | None = None


class AssessTradeResult(ResultEnvelope):
    points: tuple[AssessmentPoint, ...] = ()
    disagrees_with_scoring: bool = Field(
        default=False, description="True when the assessment departs from the scoring model's order."
    )
    budget: Budget
