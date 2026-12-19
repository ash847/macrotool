"""Request / result models for the four V2 tools (plan §5).

The MCP adapter builds each tool's input schema from the request model's
``model_json_schema()``. The direct-call path uses the same models, so both
produce the same analytical outputs.

How a read tool (price / compare / assess) finds its trade:

* ``context`` only — analyse that stored version.
* ``inputs`` only — analyse the inline trade without storing or eliciting
  anything. This is how the numerical tools run without the private layer
  (evaluation configuration C), and how a host that lost the ID carries on.
* both — the inline inputs are checked against the stored version; any
  disagreement comes back as ``mismatches`` and nothing is analysed.
* ``restatement`` — a lighter check (pair, expiry, target, direction) beside a
  ``context``. Never a change: changes go through ``prepare_analysis``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from v2.contracts.common import (
    Assumption,
    ContextRef,
    FigureRef,
    Frozen,
    Money,
    Notice,
    ResultEnvelope,
    check_figure_text,
)
from v2.contracts.context import (
    AnalysisInputs,
    ObjectivesUpdate,
    RiskUpdate,
    ViewRestatement,
    ViewUpdate,
)
from v2.contracts.elicitation import Answer, HostQuestion
from v2.contracts.structures import (
    EvidenceStamp,
    MarketEvidence,
    ResolvedView,
    StructureEvidence,
    StructureSpec,
)

MAX_QUESTIONS_PER_ROUND = 3


class _TradeSelector(Frozen):
    context: ContextRef | None = Field(default=None, description="A stored context version.")
    inputs: AnalysisInputs | None = Field(default=None, description="The trade inline, when there is no context.")
    restatement: ViewRestatement | None = Field(default=None, description="A check against `context`; never a change.")

    @model_validator(mode="after")
    def _has_trade(self):
        if self.context is None and self.inputs is None:
            raise ValueError("give a context, the inputs inline, or both")
        if self.inputs is not None and self.inputs.view is None:
            raise ValueError("inline inputs need a view")
        if self.restatement is not None and self.context is None:
            raise ValueError("a restatement is checked against a context; send `inputs` instead")
        return self


class SizingBasis(Frozen):
    """The capital and budget every amount in this result is sized on. State it whenever you quote an amount."""

    capital: Money = Field(description="Linear-equivalent size (capital), in the result's currency (converted at "
                                       "spot when that is not the base): each structure risks what a forward of this "
                                       "size would lose at the stop.")
    report_currency: str | None = Field(default=None, description=(
        "The currency every amount in this result is in: the PM's choice, or the pair's default."))
    currency_note: str | None = Field(default=None, description=(
        "Set when amounts are not in the base currency: how they were converted. Say it once to the PM."))
    capital_source: Literal["stated", "default"] = Field(
        description="'default' = MacroTool's 100m: tell the PM in your first reply with results, and that they can "
                    "give their own.")
    capital_as_given: Money | None = Field(
        default=None, description="The PM's capital in the currency they gave it, when that is not the result's currency.")
    method: Literal["fixed_loss", "kelly"] = Field(description="The sizing method actually applied.")
    loss_budget: Money | None = Field(
        default=None, description="Fixed-loss budget each structure is sized to. None under Kelly or with no target.")
    reward_to_risk: float | None = Field(
        default=None, description="The sizing ratio (3 = 3-to-1): a forward's gain on the move to the target over "
                                  "its loss at the stop. Not a structure's rr_at_target. None under Kelly or with "
                                  "no target. Tell the PM this ratio in the first reply that shows results.")
    stop_level: float | None = Field(
        default=None, description="Spot level of the modelled stop the loss budget is measured to. None under Kelly "
                                  "or with no target.")
    reward_to_risk_source: Literal["default", "stated", "loss_budget"] | None = Field(
        default=None, description="'default' = MacroTool's 3-to-1, which the PM can change by asking; 'stated' = "
                                  "the PM asked for this ratio; 'loss_budget' = set by the loss amount the PM gave.")
    statement: str = Field(description="One line for the PM, e.g. 'Sized on a linear-equivalent size of "
                                       "100,000,000 USD (MacroTool's default…)…'.")


class _AnalysisResult(ResultEnvelope):
    resolved_view: ResolvedView | None = None
    market: MarketEvidence | None = None
    sizing_basis: SizingBasis | None = Field(
        default=None, description="The capital (stated or default) and budget behind every amount in this result.")


# --- prepare_analysis --------------------------------------------------------


ResettableField = Literal[
    "objectives.participate_beyond_target", "objectives.pay_at_target", "objectives.keep_gains_past_target",
    "objectives.tail_constraint", "objectives.structure_constraint",
]


class PrepareAnalysisRequest(Frozen):
    context: ContextRef | None = Field(default=None, description="Omit to start a new analysis.")
    brief: str | None = Field(default=None, description="The PM's request in their words.")
    view_change: ViewUpdate | None = Field(default=None, description="Only the fields that change.")
    objectives: ObjectivesUpdate | None = Field(default=None, description="Only the fields that change.")
    risk: RiskUpdate | None = Field(default=None, description="Only the fields that change.")
    answers: tuple[Answer, ...] = ()
    reset: tuple[ResettableField, ...] = Field(default=(), description=(
        "Fields back to MacroTool's default, as if never stated, when the PM withdraws an answer ('caps are fine "
        "after all'). Don't send false instead."))

    @model_validator(mode="after")
    def _something(self):
        if self.context is None and not (self.brief or self.view_change):
            raise ValueError("a new analysis needs a brief or a view")
        if self.context is None and self.answers:
            raise ValueError("answers refer to questions of an existing context")
        return self


Readiness = Literal["blocked", "ready_with_defaults", "ready", "unsupported", "mismatch"]


class PrepareAnalysisResult(_AnalysisResult):
    readiness: Readiness
    questions: tuple[HostQuestion, ...] = Field(default=(), max_length=MAX_QUESTIONS_PER_ROUND)
    safe_defaults: tuple[Assumption, ...] = ()
    unresolved: tuple[str, ...] = Field(default=(), description="Open issues, in plain words.")
    context_summary: str | None = Field(
        default=None, description="One-paragraph restatement of the trade the host can confirm."
    )
    new_context: bool = Field(
        default=False, description="True when a pair/direction change started a new context (see derived_from)."
    )
    derived_from: ContextRef | None = None
    supported_pairs: tuple[str, ...] = Field(default=(), description="Pairs this service can analyse.")

    @model_validator(mode="after")
    def _consistent(self):
        blocking = any(q.blocking for q in self.questions)
        if blocking != (self.readiness == "blocked"):
            raise ValueError("readiness is 'blocked' exactly when a blocking question is returned")
        if bool(self.mismatches) != (self.readiness == "mismatch"):
            raise ValueError("readiness is 'mismatch' exactly when mismatches are returned")
        if self.readiness == "unsupported" and not any(n.severity == "error" for n in self.notices):
            raise ValueError("'unsupported' needs an error notice saying why")
        if self.readiness in ("ready", "ready_with_defaults") and not self.context_summary:
            raise ValueError("a ready context needs a context_summary for the host to confirm")
        if self.new_context != (self.derived_from is not None):
            raise ValueError("new_context and derived_from go together")
        if len({q.priority for q in self.questions}) != len(self.questions):
            raise ValueError("question priorities must be distinct")
        return self


# --- price_structure ---------------------------------------------------------


class PriceStructureRequest(_TradeSelector):
    structure: StructureSpec


class PriceStructureResult(_AnalysisResult):
    evidence: StructureEvidence | None = None
    definitions: dict[str, str] = Field(
        default_factory=dict,
        description="Plain definitions of the terms this result uses (R:R, target distance, stop, "
                    "vanilla baseline, tails...). Relay them when the PM asks what something means.")


# --- compare_structures ------------------------------------------------------


class ScenarioCell(Frozen):
    cell_id: str
    row: str = Field(description="Time checkpoint, e.g. '2w', '25%T', '50%T', 'Expiry'.")
    column: str = Field(description="Spot/vol rule, e.g. 'S', 'K', 'K−½σ', '−1σ', 'Δvol'.")
    label: str = Field(description="e.g. 'Target hit · 50%T', 'No move · Expiry'.")
    time_fraction: float = Field(ge=0, le=1)
    spot: float
    forward: float = Field(description="Scenario forward used for mark-to-market.")
    vol_shocks_pct: tuple[float, ...] = Field(
        default=(), description="Vol shocks tried in this cell (the worse result is kept), in vol points (e.g. -0.5, 0.5). Empty = vol unchanged."
    )


class ScenarioSet(EvidenceStamp):
    cells: tuple[ScenarioCell, ...]
    row_meanings: dict[str, str] = Field(
        default_factory=dict, description="What each row (time checkpoint) means, in plain words.")
    column_meanings: dict[str, str] = Field(
        default_factory=dict, description="What each column (spot/vol path) means, in plain words.")
    sigma_note: str | None = Field(default=None, description="What 'a standard deviation' means in the columns.")


class CellPnl(Frozen):
    pct: float = Field(description="P&L as % of this candidate's notional (as shown, in the result's currency).")
    amount: Money | None = Field(description="P&L at this candidate's notional; None when unsized.")


class ContributionShare(Frozen):
    """One scenario that holds the structure up (contributors) or drags it down (detractors), most influential
    first. Describe it in words; MacroTool gives no shares or weights (founder, 2026-12-17)."""

    scenario: str
    cell_id: str | None = Field(default=None, description="The ScenarioCell this is; see the row and column meanings.")


class CandidateResult(Frozen):
    """One compared structure. Every comparison is ranked (D11): the PM's own trade
    takes its place in the same order as the vanilla and the engine's alternatives."""

    structure: StructureEvidence
    pnl_by_cell: dict[str, CellPnl] = Field(description="Keyed by ScenarioCell.cell_id.")
    origin: Literal["requested", "vanilla_reference", "engine_alternative"]
    rank: int = Field(ge=1, description="1 = best by scenario-weighted P&L.")
    contributors: tuple[ContributionShare, ...] = ()
    detractors: tuple[ContributionShare, ...] = ()
    standing: str | None = Field(
        default=None, description="Where this structure stands against #1, in words (e.g. 'Close behind #1.').")
    drivers: dict[str, str] = Field(
        default_factory=dict,
        description="Which kinds of scenario hold this structure up or drag it down, in words "
                    "(e.g. {'the move': 'main support', 'time': 'drags'}). See ScenarioLens.driver_meanings.",
    )
    equal_risk_rank: int | None = Field(
        default=None, description="Where it would rank if every candidate were sized to lose the same amount in its "
                                  "worst scenario. Explains size effects; never re-rank on it. None when unsized.")
    worst_loss_vs_budget_pct: float | None = Field(
        default=None, description="Worst scenario loss at this notional, as % of the loss budget. Fixed-loss sizing only.")
    quietest_rank: int | None = Field(
        default=None, description="Where it ranks by expected daily P&L vol at its notional (structure.daily_pnl_vol), "
                                  "1 = quietest. For a PM's daily vol budget; never re-rank on it. None when the "
                                  "candidate is unsized or has no daily P&L vol.")
    sizing_flag: str | None = Field(
        default=None, description="Set when size distorts the comparison (capped at 10× capital, or worst scenario "
                                  "loss well above the budget), in words with the equal-risk rank. Relay it.")


class ScenarioLens(Frozen):
    """How MacroTool weighs the scenarios for this view: the weighting context that fired, its
    description, and the market state behind it. For explaining a ranking when asked; it never
    overrides the ranking. The weights themselves are not shown."""

    name: str
    adjusted_for: tuple[str, ...] = Field(
        default=(), description="Further adjustments to the weighting from the PM's stated preferences.")
    market_behavior: str | None = None
    trade_guidance: str | None = None
    market_state: tuple[str, ...] = ()
    driver_meanings: dict[str, str] = Field(default_factory=dict)
    note: str


# Public exclusion vocabulary. Engine-internal gate names never reach the host.
ExclusionCode = Literal[
    "pm_tail_constraint",
    "pm_overshoot_participation",
    "pm_keep_gains",
    "pm_target_precision",
    "pm_structure_constraint",
    "target_required",
    "target_too_close",
    "target_too_far",
    "smile_arbitrage",
    "family_disabled",
    "pricing_failed",
    "not_applicable_to_view",
]


class Exclusion(Frozen):
    family: str
    family_name: str | None = Field(default=None, description="Short desk name; use it when naming the family.")
    reason_code: ExclusionCode
    reason: str = Field(description="Plain words; no internal labels or scores.")


class CompareStructuresRequest(_TradeSelector):
    candidates: tuple[StructureSpec, ...] = Field(default=(), max_length=8)
    include_vanilla: bool = True
    engine_alternatives: int = Field(
        default=0, ge=0, le=10,
        description=(
            "How many supported alternatives to add, chosen by the engine's selector (up to 10). "
            "`alternatives_basis` says how. More are usually available than you asked for: say so."
        ),
    )
    per_family: int = Field(
        default=1, ge=1, le=5,
        description="How many constructions of each family to show, best first. 1 = best of each family only.",
    )
    families: tuple[str, ...] = Field(
        default=(), max_length=11,
        description="Restrict alternatives to these family ids (e.g. ['1x2_spread'] or ['erko'] for 'show me all the "
                    "1x2s', with per_family raised). Empty = every family.",
    )


class AnswerEffect(Frozen):
    option_id: str
    label: str = Field(description="The answer, in MacroTool's wording, filled for this trade.")
    changes_top_three: bool = Field(description="True if this answer changes which structures make the engine's "
                                                "top three (a reorder inside it does not count).")
    top_three: tuple[str, ...] = Field(description="The engine's top three under this answer, in rank order. "
                                                   "Empty = nothing left to recommend.")


class WouldChange(Frozen):
    """An open question whose answer would change this recommendation. MacroTool tests every answer on the
    engine before listing it; questions whose answers change nothing are left out."""

    question_id: str = Field(description="Send the PM's answer to prepare_analysis as answers "
                                         "[{question_id, option_id}] with this context.")
    wording: str = Field(description="MacroTool's question. Put it in your own words if it reads better.")
    reason: str
    default_if_unanswered: str | None = Field(default=None, description="What the current result assumes.")
    top_three_now: tuple[str, ...] = Field(description=(
        "The top three of MacroTool's own list (vanillas and its alternatives) as things stand, in rank order. "
        "Structures the PM named are not in it, so one of theirs that ranks higher is not reflected here: say so."))
    effects: tuple[AnswerEffect, ...]


class CompareStructuresResult(_AnalysisResult):
    scenarios: ScenarioSet | None = None
    scenario_lens: ScenarioLens | None = None
    candidates: tuple[CandidateResult, ...] = Field(default=(), description="In rank order.")
    exclusions: tuple[Exclusion, ...] = ()
    alternatives_basis: str | None = Field(
        default=None, description="Plain statement of how engine alternatives were chosen. Set when any were added."
    )
    selection_rule: str | None = Field(
        default=None,
        description="How MacroTool chose which structures to show (how many vanillas, how many of each other "
                    "type). Tell the PM once per trade, with the first results, so they know other strikes and "
                    "more constructions are available.")
    definitions: dict[str, str] = Field(
        default_factory=dict,
        description="Plain definitions of the terms this result uses (R:R, target distance, stop, "
                    "vanilla baseline, tails...). Relay them when the PM asks what something means.")
    would_change: tuple[WouldChange, ...] = Field(
        default=(),
        description="Open questions whose answer would change the engine's top three for this trade, each with "
                    "what every answer does. After showing the results, offer the PM the ones worth asking. "
                    "Only on a stored context.")

    @model_validator(mode="after")
    def _ranked(self):
        if [c.rank for c in self.candidates] != list(range(1, len(self.candidates) + 1)):
            raise ValueError("candidates are listed in rank order, ranked 1..n with no gaps or ties")
        if any(c.origin == "engine_alternative" for c in self.candidates) and not self.alternatives_basis:
            raise ValueError("engine alternatives need an alternatives_basis")
        if self.scenarios is not None:
            ids = {c.cell_id for c in self.scenarios.cells}
            for c in self.candidates:
                if set(c.pnl_by_cell) != ids:
                    raise ValueError("every candidate has P&L for exactly the scenario cells")
        return self


# --- assess_trade ------------------------------------------------------------


class AssessmentPoint(Frozen):
    """One point of a specialist assessment.

    ``statement`` never writes a figure: numbers appear as ``{fig:0}``, ``{fig:1}``…
    placeholders, each resolved by the service from a ``FigureRef`` into engine
    evidence. That makes the no-invented-numbers rule (CF1) checkable field by field.
    """

    kind: Literal["objection", "favours_alternative", "unresolved_assumption", "supporting"]
    statement: str
    basis: Literal["fact", "assumption", "judgment"]
    figures: tuple[FigureRef, ...] = ()
    evidence_refs: tuple[str, ...] = Field(default=(), description="Evidence backing a non-numeric fact.")
    alternative_ref: str | None = Field(default=None, description="Evidence ID of the alternative, if any.")
    rendered: str | None = Field(
        default=None,
        description="The statement with each {fig:n} filled in by the service from the cited evidence field. "
                    "Never written by a model.",
    )

    @model_validator(mode="after")
    def _facts_cite_evidence(self):
        check_figure_text(self.statement, self.figures)
        if self.basis == "fact" and not (self.evidence_refs or self.figures):
            raise ValueError("a 'fact' point must cite evidence")
        if self.kind == "favours_alternative" and not self.alternative_ref:
            raise ValueError("'favours_alternative' must name the alternative's evidence ID")
        return self


class Budget(Frozen):
    model_calls: int = Field(ge=0)
    engine_calls: int = Field(ge=0)
    model_call_limit: int = Field(ge=0)
    engine_call_limit: int = Field(ge=0)


class AssessTradeRequest(_TradeSelector):
    subject_evidence_id: str | None = Field(default=None, description="Assess a structure already priced.")
    subject_structure: StructureSpec | None = Field(default=None, description="Assess a structure not yet priced.")
    focus: str | None = Field(default=None, description="Optional question to focus on, in the PM's words.")

    @model_validator(mode="after")
    def _one_subject(self):
        if self.subject_evidence_id is not None and self.subject_structure is not None:
            raise ValueError("assess one subject: an evidence ID or a structure (or neither, for the view)")
        return self


class AssessTradeResult(_AnalysisResult):
    assessment_id: str
    assessment_key: str = Field(description="AnalysisContext.assessment_key() of the inputs used.")
    points: tuple[AssessmentPoint, ...] = ()
    evidence: tuple[StructureEvidence, ...] = Field(
        default=(), description="Evidence computed during the assessment and cited by its points."
    )
    disagrees_with_ranking: bool = Field(
        default=False, description="True when the assessment departs from the engine's ranking."
    )
    budget: Budget


__all__ = [
    "AssessTradeRequest", "AssessTradeResult", "AssessmentPoint", "Budget", "CandidateResult", "CellPnl",
    "CompareStructuresRequest", "CompareStructuresResult", "ContributionShare", "Exclusion", "ExclusionCode",
    "MAX_QUESTIONS_PER_ROUND", "Notice", "PrepareAnalysisRequest", "PrepareAnalysisResult",
    "PriceStructureRequest", "PriceStructureResult", "Readiness", "ScenarioCell", "ScenarioSet",
]
