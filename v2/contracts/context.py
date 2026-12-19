"""The versioned analysis context (plan §4).

Three layers, kept apart on purpose:

* ``AnalysisInputs`` — the PM's trade and assumptions (view, objectives, risk).
  This is everything the engine needs. A host can send it inline, so the numerical
  tools work without ever calling the private elicitation layer (configuration C).
* ``AnalysisContext`` — one stored, owned, immutable version of those inputs, plus
  the answers that produced it. No private material lives here.
* Evidence and assessments are stored *beside* the context, keyed by
  ``(context_id, version)`` and stamped with the inputs fingerprint they were
  computed under. They are never fields of the context, so recording a price does
  not require a new version.

Versions form a tree, not a chain: a revision may branch from any earlier version
("what if May?" → v2, "back to February" → v3 from v1). Evidence is reusable in a
later version exactly when its fingerprint matches that version's, so returning
to February reuses February's prices, and a change that does not affect pricing
(e.g. expected path) keeps the prices but invalidates assessments.

Identity rule (carried over from ``workspace/``): a context is one idea = pair +
direction. Changing the pair or the stated direction starts a NEW context with
``derived_from`` pointing at the old one; it is not a revision.

The view stores an absolute expiry date and an absolute target, never horizon
days, so a saved view means the same trade as time passes. Three dates stay apart
(``v2.engine.dates``): today is the clock (tenors and time to expiry count from it),
the expiry is stored, and the market data date only says how old the data is.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date, datetime
from typing import Annotated, Literal, Union

from pydantic import Field, field_validator, model_validator

from v2.contracts.common import ContextRef, Frozen, Money, Source
from v2.contracts.elicitation import Answer

Direction = Literal["base_higher", "base_lower"]  # relative to the base currency (ccy1)
# What the host may send as a stated direction: a direction, or "with_carry" when the PM asks for a carry trade
# without saying which way. MacroTool reads the side from spot and the forward and stores a Direction.
StatedDirection = Literal["base_higher", "base_lower", "with_carry"]

# --- Targets ---------------------------------------------------------------


class TargetLevel(Frozen):
    """A target level: {"kind": "level", "level": 1.25}."""

    kind: Literal["level"] = "level"
    level: float = Field(gt=0, description="Absolute spot level, e.g. 1.25. Direction is inferred from the forward.")


class TargetMove(Frozen):
    """A percentage move: {"kind": "move", "pct": 6, "direction": "base_lower"}."""

    kind: Literal["move"] = "move"
    pct: float = Field(gt=0, description="Size of the move in percent, e.g. 6.0.")
    direction: Direction = Field(description="Relative to the base currency (first in the pair).")
    reference: Literal["spot", "forward"] = Field(default="spot", description="Measured from spot unless the PM says "
                                                                              "'from the forward'.")


class TargetRange(Frozen):
    """Kept in the schema; the engine has no range support yet → UNSUPPORTED_TARGET_RANGE (D7)."""

    kind: Literal["range"] = "range"
    low: float = Field(gt=0)
    high: float = Field(gt=0)

    @model_validator(mode="after")
    def _ordered(self):
        if self.low >= self.high:
            raise ValueError("range low must be below high")
        return self


class DirectionOnly(Frozen):
    """No target: {"kind": "direction", "direction": "base_higher"}. Pricing works; comparison needs a target."""

    kind: Literal["direction"] = "direction"
    direction: Direction = Field(description="Relative to the base currency (first in the pair).")


Target = Annotated[Union[TargetLevel, TargetMove, TargetRange, DirectionOnly], Field(discriminator="kind")]

# How the PM expects spot to travel. Proposed vocabulary — founder to confirm (D6).
ExpectedPath = Literal["unspecified", "early_move", "steady", "late_move", "choppy"]

PrimaryObjective = Literal["Balanced", "Keep cost low", "Hold up if the path is slow/noisy", "Keep risk clean"]
StructureConstraint = Literal[
    "No restriction", "Avoid capped structures", "Avoid complex structures", "Avoid tail-risky structures"
]
TradeManagement = Literal["Standard hold", "May monetise early", "Need defendable mark-to-market"]
TailConstraint = Literal["none", "lower_spot", "higher_spot", "both", "against_view", "with_view"]
SizingMethod = Literal["fixed_loss", "kelly"]

# --- Context sections ------------------------------------------------------


class SnapshotRef(Frozen):
    snapshot_id: str
    as_of: date = Field(description=(
        "The date the market data is from. Not the clock: tenors and time to expiry count from today."))
    source: str = Field(description="e.g. 'synthetic', 'authorised:<vendor>'.")
    illustrative: bool = Field(description="True = synthetic or stale; results must say so.")


class PmView(Frozen):
    pair: str = Field(pattern=r"^[A-Z]{6}$")
    expiry: date
    target: Target
    stated_direction: Direction | None = Field(
        default=None,
        description=(
            "Direction the PM said in words ('BRL weakens'), kept even when the target is a level. "
            "If the level contradicts it against SPOT, the service asks rather than picking one "
            "(DIRECTION_CONFLICT). A level between spot and the forward is not a conflict: it is "
            "priced forward-relative and flagged (TARGET_BETWEEN_SPOT_AND_FORWARD)."
        ),
    )
    expected_path: ExpectedPath = "unspecified"
    conviction: Literal["low", "medium", "high"] | None = None

    @model_validator(mode="after")
    def _direction_agrees(self):
        own = getattr(self.target, "direction", None)
        if own is not None and self.stated_direction is not None and own != self.stated_direction:
            raise ValueError("target direction and stated_direction disagree")
        return self


# Field descriptions shared by Objectives and ObjectivesUpdate (the host only ever sends the update), with the
# PM's usual words for each value, so a host can map "no tail either way" without guessing a field name.
_PRIMARY_OBJECTIVE = (
    "What the PM optimises for. 'cheap', 'low premium' = Keep cost low; 'slow or choppy path', 'time decay hurts' = "
    "Hold up if the path is slow/noisy; 'clean risk', 'defined loss' = Keep risk clean. Default Balanced.")
_STRUCTURE_CONSTRAINT = (
    "Structure types to steer away from. 'keep it simple', 'no exotics' = Avoid complex structures; 'nothing "
    "tail-risky', 'defined loss only' = Avoid tail-risky structures. For 'no caps' or 'don't cap my upside' send "
    "participate_beyond_target true instead (same result). For open-ended loss on a given side ('no tail either "
    "way'), use tail_constraint.")
_TRADE_MANAGEMENT = (
    "How the PM will run the trade. 'may take profit early' = May monetise early; 'needs a clean mark', "
    "'mark-to-market matters' = Need defendable mark-to-market. Default Standard hold.")
_TAIL_CONSTRAINT = (
    "Open-ended loss the PM will not accept. A tail = net short options beyond the last strike, so the loss keeps "
    "growing as spot runs that way. none: no restriction; lower_spot: none if spot falls far; higher_spot: none if "
    "spot rises far; both: none whichever way spot goes; against_view: none if spot moves far against the view; "
    "with_view: none if spot runs far past the view. PM words: 'no tail either way', 'no naked tails', 'no open "
    "risk' = both; 'no tail if I'm wrong' = against_view; 'no downside tail' = lower_spot; 'no topside tail' = "
    "higher_spot. Seagulls, 1x2s and risk reversals have tails; this excludes them on that side.")
_PARTICIPATE = (
    "True = the PM expects spot may run well past the target and wants to participate: only structures whose expiry "
    "payoff keeps rising past the target are recommended (plain options). PM words: 'keep making money past the "
    "target', 'no caps'. Not structure_constraint 'Avoid capped structures'. 'Don't give back gains' is "
    "keep_gains_past_target; a loose 'it could overshoot' is ambiguous: ask. False = the move stops at the target; "
    "to withdraw, use reset.")
_KEEP_GAINS = (
    "True = drop structures whose payoff falls back if spot runs past the target (1x2, 1x1.5, butterfly, ERKO). "
    "Payoffs that cap flat stay. PM words: 'don't give back what I've made', 'no knock-outs', 'capped is fine'.")
_PAY_AT_TARGET = (
    "True = the PM needs to make money if spot finishes exactly at the target: only structures with a positive net "
    "P&L at the target at expiry (premium included) are recommended. PM words: 'it has to pay at the target', "
    "'must work if it lands there'.")


class Objectives(Frozen):
    # Vocabularies match the existing engine's PM preferences.
    primary_objective: PrimaryObjective = Field(default="Balanced", description=_PRIMARY_OBJECTIVE)
    structure_constraint: StructureConstraint = Field(default="No restriction", description=_STRUCTURE_CONSTRAINT)
    trade_management: TradeManagement = Field(default="Standard hold", description=_TRADE_MANAGEMENT)
    tail_constraint: TailConstraint = Field(default="none", description=_TAIL_CONSTRAINT)
    participate_beyond_target: bool = Field(default=False, description=_PARTICIPATE)
    pay_at_target: bool = Field(default=False, description=_PAY_AT_TARGET)
    keep_gains_past_target: bool = Field(default=False, description=_KEEP_GAINS)


class StatedDistribution(Frozen):
    """A distribution the PM explicitly stated for THIS trade (pair + expiry of the view).

    Kelly rule: Kelly sizing is only ever applied against one of these. There is
    no synthesised or view-implied substitute. The distribution names its trade,
    and the inputs refuse to hold one whose pair/expiry differ from the view.
    """

    pair: str = Field(pattern=r"^[A-Z]{6}$")
    expiry: date
    levels: tuple[float, ...] = Field(
        min_length=2, description="Spot levels at expiry, ascending. Each carries the probability at the same index."
    )
    probs: tuple[float, ...] = Field(min_length=2, description="Probability mass at each level (the engine's format).")

    @model_validator(mode="after")
    def _shape(self):
        if len(self.probs) != len(self.levels):
            raise ValueError("need one probability per level")
        if any(l <= 0 for l in self.levels) or any(b <= a for a, b in zip(self.levels, self.levels[1:])):
            raise ValueError("levels must be positive and strictly ascending")
        if any(p < 0 for p in self.probs) or abs(sum(self.probs) - 1.0) > 1e-6:
            raise ValueError("probabilities must be non-negative and sum to 1")
        return self


_SIZING_METHOD = "fixed_loss (default): each structure sized to the loss budget; kelly: needs the PM's own distribution."
_LOSS_BUDGET = (
    "What the PM is prepared to lose at the stop on each structure ('risk 1m on this'), in either currency of the "
    "pair. Sets the stop exactly. Not a premium cap: MacroTool has no premium-budget input.")
_TARGET_RR = ("Reward:risk that sets the stop when no loss budget is given: the stop is 1/target_rr of the "
              "forward-to-target distance, beyond the forward. Default 3 (3-to-1). Send it only when the PM "
              "explicitly asks for a different ratio; never infer it from words like 'tight stop' or 'give it room'.")
_KELLY_LAMBDA = "Fraction of full Kelly: 0.5 = half Kelly (default)."
_DISTRIBUTION = "The PM's own probabilities for this pair and expiry. Kelly sizing only."
_REPORT_CURRENCY = ("Currency for amounts, either of the pair (e.g. USD on EURUSD); default the pair's. Send only "
                    "when the PM asks. Display only: never re-ranks.")


class RiskAssumptions(Frozen):
    sizing_method: SizingMethod = Field(default="fixed_loss", description=_SIZING_METHOD)
    capital: Money | None = Field(default=None, description=(
        "The PM's linear-equivalent size, or capital (bankroll W). Sizes every structure under both methods: the "
        "fixed-loss budget is what a forward of this size loses at the stop (capital × stop distance), and Kelly "
        "sizes on it. Set it once; it stays with the context (and any "
        "context derived from it) until changed. Either currency of the pair, or one the snapshot can "
        "convert. None = the default, 100,000,000 of the base currency."))
    loss_budget: Money | None = Field(default=None, description=_LOSS_BUDGET)
    target_rr: float = Field(default=3.0, gt=0, description=_TARGET_RR)
    kelly_lambda: float = Field(default=0.5, gt=0, le=1, description=_KELLY_LAMBDA)
    distribution: StatedDistribution | None = Field(default=None, description=_DISTRIBUTION)
    report_currency: str | None = Field(default=None, pattern=r"^[A-Z]{3}$", description=_REPORT_CURRENCY)


class AnalysisInputs(Frozen):
    """Everything the engine needs for one trade. Public: the host may send it inline."""

    view: PmView | None = Field(default=None, description="None until the brief establishes pair and expiry.")
    objectives: Objectives = Objectives()
    risk: RiskAssumptions = RiskAssumptions()

    @model_validator(mode="after")
    def _distribution_matches_trade(self):
        dist = self.risk.distribution
        if dist is None:
            return self
        if self.view is None or (dist.pair, dist.expiry) != (self.view.pair, self.view.expiry):
            raise ValueError(
                "stated distribution is for a different trade than the view "
                "(Kelly rule: a distribution applies only to its own pair + expiry)"
            )
        return self


# --- Partial updates (prepare_analysis writes) -------------------------------
#
# Every field is optional and means "unchanged" when omitted, so a follow-up that
# only changes the objective cannot reset the tail constraint to its default.


class ViewUpdate(Frozen):
    """A change to the view the PM asked for. Only ``prepare_analysis`` accepts this. Send only what changes."""

    pair: str | None = Field(default=None, pattern=r"^[A-Z]{6}$", description=(
        "Six letters, base currency first, e.g. EURUSD, USDBRL. A new pair starts a new context; capital and "
        "objectives carry over."))
    expiry: date | None = Field(default=None, description=(
        "Expiry date, YYYY-MM-DD, when the PM gives a date or an event you have turned into one. For a tenor "
        "('3m', '6 months', '1y') send tenor instead and let MacroTool count it from today."))
    tenor: str | None = Field(default=None, description=(
        "A tenor in the PM's terms: '2w', '3m', '6m', '1y' (also '6 months', '45d'). MacroTool counts it from TODAY "
        "in calendar months (6m from 9 Dec 2026 = 9 Jun 2027; a weekend rolls to Monday), never from the market "
        "data date. Give expiry or tenor, not both."))
    target: Target | None = Field(default=None, description=(
        "An object with a kind: {\"kind\": \"level\", \"level\": 1.25} for a level; {\"kind\": \"move\", \"pct\": 6, "
        "\"direction\": \"base_lower\"} for a % move (from spot); {\"kind\": \"direction\", \"direction\": "
        "\"base_higher\"} when there is no target. A bare number is not accepted."))
    stated_direction: StatedDirection | None = Field(default=None, description=(
        "The direction in the PM's words, relative to the base currency (first in the pair): base_higher = the base "
        "strengthens ('USDBRL higher', 'BRL weakens'); base_lower = it weakens. The field is stated_direction, not "
        "direction. Optional with a target level. with_carry = 'a carry trade', no direction given: MacroTool picks "
        "the side that earns the carry and says which (CARRY_DIRECTION)."))
    expected_path: ExpectedPath | None = Field(default=None, description=(
        "How the PM expects spot to get there: early_move, steady, late_move, choppy."))
    conviction: Literal["low", "medium", "high"] | None = None

    @model_validator(mode="after")
    def _one_expiry(self):
        if self.expiry is not None and self.tenor is not None:
            raise ValueError("give expiry or tenor, not both")
        return self

    @field_validator("tenor")
    @classmethod
    def _tenor(cls, v):
        from v2.engine.dates import normalise_tenor
        return None if v is None else normalise_tenor(v)


class ObjectivesUpdate(Frozen):
    """The PM's preferences. Send only what changes; an omitted field keeps its value."""

    primary_objective: PrimaryObjective | None = Field(default=None, description=_PRIMARY_OBJECTIVE)
    structure_constraint: StructureConstraint | None = Field(default=None, description=_STRUCTURE_CONSTRAINT)
    trade_management: TradeManagement | None = Field(default=None, description=_TRADE_MANAGEMENT)
    tail_constraint: TailConstraint | None = Field(default=None, description=_TAIL_CONSTRAINT)
    participate_beyond_target: bool | None = Field(default=None, description=_PARTICIPATE)
    pay_at_target: bool | None = Field(default=None, description=_PAY_AT_TARGET)
    keep_gains_past_target: bool | None = Field(default=None, description=_KEEP_GAINS)


class RiskUpdate(Frozen):
    """Sizing inputs. Send only what changes. Tail and structure preferences are in objectives, not here."""

    sizing_method: SizingMethod | None = Field(default=None, description=_SIZING_METHOD)
    capital: Money | None = Field(default=None, description=(
        "The PM's linear-equivalent size or capital ('on 50m', '100m linear equivalent', fund size, bankroll), e.g. "
        "{\"amount\": 50000000, \"currency\": \"USD\"}. Sizes every structure; stays with the context until changed. "
        "Default 100,000,000 of the base currency. Send it only when the PM gives one."))
    loss_budget: Money | None = Field(default=None, description=_LOSS_BUDGET)
    target_rr: float | None = Field(default=None, gt=0, description=_TARGET_RR)
    kelly_lambda: float | None = Field(default=None, gt=0, le=1, description=_KELLY_LAMBDA)
    distribution: StatedDistribution | None = Field(default=None, description=_DISTRIBUTION)
    clear_distribution: bool = Field(default=False, description="Drop the stated distribution.")
    report_currency: str | None = Field(default=None, pattern=r"^[A-Z]{3}$", description=_REPORT_CURRENCY)

    @model_validator(mode="after")
    def _clear_or_set(self):
        if self.clear_distribution and self.distribution is not None:
            raise ValueError("set a distribution or clear it, not both")
        return self


class ViewRestatement(Frozen):
    """What the host believes the trade is. A CHECK, never a change.

    Read tools (price / compare / assess) accept this beside a ``ContextRef``. Any
    disagreement with the referenced version is returned as ``ContextMismatch``
    entries and nothing is analysed. To change the view, call ``prepare_analysis``.
    """

    pair: str | None = Field(default=None, pattern=r"^[A-Z]{6}$")
    expiry: date | None = None
    target: Target | None = None
    stated_direction: Direction | None = None


class Owner(Frozen):
    """Who may read this context. Enforced at the service boundary (plan §4, §5)."""

    tenant_id: str
    user_id: str
    conversation_id: str | None = Field(
        default=None, description="Host conversation, when the host supplies one. Narrows access further."
    )


# --- The context -----------------------------------------------------------


class AnalysisContext(Frozen):
    context_id: str
    version: int = Field(ge=1)
    parent_version: int | None = Field(default=None, description="Any earlier version: versions form a tree.")
    derived_from: ContextRef | None = Field(
        default=None, description="Previous context when the pair or direction changed (new idea)."
    )
    owner: Owner
    created_at: datetime
    snapshot: SnapshotRef
    inputs: AnalysisInputs = AnalysisInputs()
    field_sources: dict[str, Source] = Field(
        default_factory=dict,
        description="Where each set input came from, keyed by path, e.g. {'view.target': 'pm_stated_in_brief'}.",
    )
    answers: tuple[Answer, ...] = ()
    draft_view: ViewUpdate | None = Field(default=None, description=(
        "The view fields given so far while the view is incomplete (e.g. pair and expiry, no target yet), kept for "
        "the next call. None once the view is complete."))

    @model_validator(mode="after")
    def _parent(self):
        if self.version == 1 and self.parent_version is not None:
            raise ValueError("version 1 has no parent")
        if self.version > 1 and (self.parent_version is None or not 1 <= self.parent_version < self.version):
            raise ValueError("parent_version must be an earlier version")
        return self

    # Fingerprints decide whether stored evidence still applies to this version.
    def pricing_key(self, today: date) -> str:
        """Inputs that change prices, scenarios, eligibility or sizing, on the day they are priced."""
        return pricing_key_for(self.snapshot.snapshot_id, self.inputs, today)

    def assessment_key(self, today: date) -> str:
        """Everything an assessment may depend on, including path, conviction and answers."""
        return assessment_key_for(self.snapshot.snapshot_id, self.inputs, today, self.answers)

    def revise(self, *, new_version: int, created_at: datetime, inputs: AnalysisInputs,
               answers: tuple[Answer, ...] | None = None,
               field_sources: dict[str, Source] | None = None,
               draft_view: ViewUpdate | None = None) -> "AnalysisContext":
        """Return a new version branched from THIS one. ``new_version`` comes from the store.

        A pair or direction change is a new idea, not a revision: start a new
        context with ``derived_from`` instead.
        """
        old, new = self.inputs.view, inputs.view
        if old is not None and new is not None:
            if old.pair != new.pair:
                raise ValueError("a pair change starts a new context (derived_from), not a revision")
            if old.stated_direction and new.stated_direction and old.stated_direction != new.stated_direction:
                raise ValueError("a direction change starts a new context (derived_from), not a revision")
        if new_version <= self.version:
            raise ValueError("new_version must be later than the version being revised")
        # Re-validate the whole record (Kelly rule, version tree) rather than model_copy,
        # which would skip validators.
        return AnalysisContext.model_validate({
            **self.model_dump(),
            "version": new_version,
            "parent_version": self.version,
            "created_at": created_at,
            "inputs": inputs.model_dump(),
            "draft_view": draft_view.model_dump() if draft_view is not None else None,
            "answers": [a.model_dump() for a in (self.answers if answers is None else answers)],
            "field_sources": self.field_sources if field_sources is None else field_sources,
        })


def pricing_key_for(snapshot_id: str, inputs: AnalysisInputs, today: date) -> str:
    """The pricing fingerprint of inputs on a snapshot, priced on ``today`` — the same for a stored
    context and for the same inputs sent inline, so their evidence is interchangeable. Today is in
    it because time to expiry counts from today: yesterday's prices are not today's."""
    view = inputs.view
    return _digest({
        "snapshot": snapshot_id,
        "today": today.isoformat(),
        "view": None if view is None else view.model_dump(mode="json", exclude={"expected_path", "conviction"}),
        "objectives": inputs.objectives.model_dump(mode="json"),
        "risk": inputs.risk.model_dump(mode="json"),
    })


def assessment_key_for(snapshot_id: str, inputs: AnalysisInputs, today: date, answers=()) -> str:
    return _digest({
        "pricing": pricing_key_for(snapshot_id, inputs, today),
        "inputs": inputs.model_dump(mode="json"),
        "answers": [a.model_dump(mode="json") for a in answers],
    })


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]
