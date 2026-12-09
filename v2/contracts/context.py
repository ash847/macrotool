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
days, so a saved view means the same trade as time passes; the clock is the
snapshot date, not wall-clock time.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date, datetime
from typing import Annotated, Literal, Union

from pydantic import Field, model_validator

from v2.contracts.common import ContextRef, Frozen, Money, Source
from v2.contracts.elicitation import Answer

Direction = Literal["base_higher", "base_lower"]  # relative to the base currency (ccy1)

# --- Targets ---------------------------------------------------------------


class TargetLevel(Frozen):
    kind: Literal["level"] = "level"
    level: float = Field(gt=0, description="Absolute spot level. Direction is inferred from the forward.")


class TargetMove(Frozen):
    kind: Literal["move"] = "move"
    pct: float = Field(gt=0, description="Size of the move in percent, e.g. 6.0.")
    direction: Direction
    reference: Literal["spot", "forward"] = "spot"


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
    """No target. Pricing works; scenario comparison needs a target → TARGET_REQUIRED."""

    kind: Literal["direction"] = "direction"
    direction: Direction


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
    as_of: date = Field(description="The analysis clock. Horizons are measured from here.")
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


class Objectives(Frozen):
    # Vocabularies match the existing engine's PM preferences.
    primary_objective: PrimaryObjective = "Balanced"
    structure_constraint: StructureConstraint = "No restriction"
    trade_management: TradeManagement = "Standard hold"
    tail_constraint: TailConstraint = Field(
        default="none",
        description="Open-ended loss the PM will not accept. A tail = net short options beyond the last strike, so the "
                    "loss keeps growing as spot runs that way. none: no restriction; lower_spot: none if spot falls far; "
                    "higher_spot: none if spot rises far; both: none whichever way spot goes; against_view: none if spot "
                    "moves far against the view; with_view: none if spot runs far past the view. Seagulls, 1x2s and "
                    "risk reversals have tails.")
    participate_beyond_target: bool = Field(
        default=False,
        description="True = the PM expects spot may run well past the target and wants to participate: "
                    "only structures whose expiry payoff keeps rising past the target are recommended.",
    )
    pay_at_target: bool = Field(
        default=False,
        description="True = the PM needs to make money if spot finishes exactly at the target: only structures "
                    "with a positive net P&L at the target at expiry (premium included) are recommended.",
    )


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


class RiskAssumptions(Frozen):
    sizing_method: SizingMethod = "fixed_loss"
    capital: Money | None = Field(default=None, description=(
        "The PM's capital (bankroll W). Sizes every structure under both methods: the fixed-loss budget is "
        "capital × stop distance, and Kelly sizes on it. Set it once; it stays with the context (and any "
        "context derived from it) until changed. Either currency of the pair, or one the snapshot can "
        "convert. None = the default, 100,000,000 of the base currency."))
    loss_budget: Money | None = Field(default=None, description="Fixed-loss budget, when the PM gives one.")
    target_rr: float = Field(default=3.0, gt=0, description="Reward:risk used to derive the reference budget.")
    kelly_lambda: float = Field(default=0.5, gt=0, le=1)
    distribution: StatedDistribution | None = None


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
    """A change to the view the PM asked for. Only ``prepare_analysis`` accepts this."""

    pair: str | None = Field(default=None, pattern=r"^[A-Z]{6}$", description="A new pair starts a new context.")
    expiry: date | None = None
    horizon_days: int | None = Field(default=None, gt=0, description="Alternative to expiry; resolved to a date.")
    target: Target | None = None
    stated_direction: Direction | None = None
    expected_path: ExpectedPath | None = None
    conviction: Literal["low", "medium", "high"] | None = None

    @model_validator(mode="after")
    def _one_expiry(self):
        if self.expiry is not None and self.horizon_days is not None:
            raise ValueError("give expiry or horizon_days, not both")
        return self


class ObjectivesUpdate(Frozen):
    primary_objective: PrimaryObjective | None = None
    structure_constraint: StructureConstraint | None = None
    trade_management: TradeManagement | None = None
    tail_constraint: TailConstraint | None = None
    participate_beyond_target: bool | None = None
    pay_at_target: bool | None = None


class RiskUpdate(Frozen):
    sizing_method: SizingMethod | None = None
    capital: Money | None = Field(default=None, description="The PM's capital; see RiskAssumptions.capital.")
    loss_budget: Money | None = None
    target_rr: float | None = Field(default=None, gt=0)
    kelly_lambda: float | None = Field(default=None, gt=0, le=1)
    distribution: StatedDistribution | None = None
    clear_distribution: bool = Field(default=False, description="Drop the stated distribution.")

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

    @model_validator(mode="after")
    def _parent(self):
        if self.version == 1 and self.parent_version is not None:
            raise ValueError("version 1 has no parent")
        if self.version > 1 and (self.parent_version is None or not 1 <= self.parent_version < self.version):
            raise ValueError("parent_version must be an earlier version")
        return self

    # Fingerprints decide whether stored evidence still applies to this version.
    def pricing_key(self) -> str:
        """Inputs that change prices, scenarios, eligibility or sizing."""
        return pricing_key_for(self.snapshot.snapshot_id, self.inputs)

    def assessment_key(self) -> str:
        """Everything an assessment may depend on, including path, conviction and answers."""
        return assessment_key_for(self.snapshot.snapshot_id, self.inputs, self.answers)

    def revise(self, *, new_version: int, created_at: datetime, inputs: AnalysisInputs,
               answers: tuple[Answer, ...] | None = None,
               field_sources: dict[str, Source] | None = None) -> "AnalysisContext":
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
            "answers": [a.model_dump() for a in (self.answers if answers is None else answers)],
            "field_sources": self.field_sources if field_sources is None else field_sources,
        })


def pricing_key_for(snapshot_id: str, inputs: AnalysisInputs) -> str:
    """The pricing fingerprint of inputs on a snapshot — the same for a stored context
    and for the same inputs sent inline, so their evidence is interchangeable."""
    view = inputs.view
    return _digest({
        "snapshot": snapshot_id,
        "view": None if view is None else view.model_dump(mode="json", exclude={"expected_path", "conviction"}),
        "objectives": inputs.objectives.model_dump(mode="json"),
        "risk": inputs.risk.model_dump(mode="json"),
    })


def assessment_key_for(snapshot_id: str, inputs: AnalysisInputs, answers=()) -> str:
    return _digest({
        "pricing": pricing_key_for(snapshot_id, inputs),
        "inputs": inputs.model_dump(mode="json"),
        "answers": [a.model_dump(mode="json") for a in answers],
    })


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]
