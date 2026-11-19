"""The versioned analysis context (plan §4).

A context is immutable. Any change — a new answer, a changed target, a new
snapshot — produces a new version via ``AnalysisContext.revise``. Every result
names the version it used, so a follow-up can never silently reuse a price or
ranking computed under different assumptions.

Lessons carried over from ``workspace/`` (without importing it): the view stores
an absolute expiry date and an absolute target, never horizon days or a
percentage, so a saved view means the same trade as time passes; the clock is
the snapshot date, not wall-clock time.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Annotated, Literal, Union

from pydantic import Field, model_validator

from v2.contracts.common import Frozen, Money, Source
from v2.contracts.elicitation import Answer, Question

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
    kind: Literal["range"] = "range"
    low: float = Field(gt=0)
    high: float = Field(gt=0)

    @model_validator(mode="after")
    def _ordered(self):
        if self.low >= self.high:
            raise ValueError("range low must be below high")
        return self


class DirectionOnly(Frozen):
    kind: Literal["direction"] = "direction"
    direction: Direction


Target = Annotated[Union[TargetLevel, TargetMove, TargetRange, DirectionOnly], Field(discriminator="kind")]

# How the PM expects spot to travel. Proposed vocabulary — founder to confirm (D6).
ExpectedPath = Literal["unspecified", "early_move", "steady", "late_move", "choppy"]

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
    expected_path: ExpectedPath = "unspecified"
    conviction: Literal["low", "medium", "high"] | None = None


class Objectives(Frozen):
    # Vocabularies match the existing engine's PM preferences.
    primary_objective: Literal[
        "Balanced", "Keep cost low", "Hold up if the path is slow/noisy", "Keep risk clean"
    ] = "Balanced"
    structure_constraint: Literal[
        "No restriction", "Avoid capped structures", "Avoid complex structures", "Avoid tail-risky structures"
    ] = "No restriction"
    trade_management: Literal["Standard hold", "May monetise early", "Need defendable mark-to-market"] = (
        "Standard hold"
    )
    tail_constraint: Literal["none", "lower_spot", "higher_spot", "both", "against_view", "with_view"] = "none"


class StatedDistribution(Frozen):
    """A distribution the PM explicitly stated for THIS trade (pair + expiry of the view).

    Kelly rule: Kelly sizing is only ever applied against one of these. There is
    no synthesised or view-implied substitute. The distribution names its trade,
    and the context refuses to hold one whose pair/expiry differ from the view.
    """

    pair: str = Field(pattern=r"^[A-Z]{6}$")
    expiry: date
    bins: tuple[float, ...] = Field(min_length=2, description="Spot bin edges at expiry, ascending.")
    probs: tuple[float, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _shape(self):
        if len(self.probs) != len(self.bins) - 1:
            raise ValueError("need one probability per bin (len(probs) == len(bins) - 1)")
        if any(b2 <= b1 for b1, b2 in zip(self.bins, self.bins[1:])):
            raise ValueError("bin edges must be strictly ascending")
        if any(p < 0 for p in self.probs) or abs(sum(self.probs) - 1.0) > 1e-6:
            raise ValueError("probabilities must be non-negative and sum to 1")
        return self


class RiskAssumptions(Frozen):
    sizing_method: Literal["fixed_loss", "kelly"] = "fixed_loss"
    capital: Money | None = Field(default=None, description="Bankroll W for Kelly.")
    loss_budget: Money | None = Field(default=None, description="Fixed-loss budget, when the PM gives one.")
    target_rr: float = Field(default=3.0, gt=0, description="Reward:risk used to derive the reference budget.")
    kelly_lambda: float = Field(default=0.5, gt=0, le=1)
    distribution: StatedDistribution | None = None


class Owner(Frozen):
    """Who may read this context. Enforced at the service boundary (plan §4, §5)."""

    tenant_id: str
    user_id: str


# --- The context -----------------------------------------------------------


class AnalysisContext(Frozen):
    context_id: str
    version: int = Field(ge=1)
    parent_version: int | None = None
    owner: Owner
    created_at: datetime
    snapshot: SnapshotRef
    view: PmView | None = Field(default=None, description="None until the brief establishes pair and expiry.")
    objectives: Objectives = Objectives()
    risk: RiskAssumptions = RiskAssumptions()
    field_sources: dict[str, Source] = Field(
        default_factory=dict,
        description="Where each set field came from, keyed by path, e.g. {'view.target': 'pm_stated_in_brief'}.",
    )
    questions: tuple[Question, ...] = Field(default=(), description="PRIVATE. Server-side question records.")
    answers: tuple[Answer, ...] = ()
    evidence_ids: tuple[str, ...] = Field(default=(), description="Calculations made under this version.")
    assessment_ids: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _parent(self):
        if self.version == 1 and self.parent_version is not None:
            raise ValueError("version 1 has no parent")
        if self.version > 1 and self.parent_version != self.version - 1:
            raise ValueError("parent_version must be the previous version")
        return self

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

    def revise(self, *, created_at: datetime, **changes) -> "AnalysisContext":
        """Return the next version with ``changes`` applied.

        Evidence and assessments are NOT carried forward: they were computed under
        the old assumptions. Results under the new version must be recalculated.
        """
        forbidden = {"context_id", "version", "parent_version", "owner"} & changes.keys()
        if forbidden:
            raise ValueError(f"cannot revise identity fields: {sorted(forbidden)}")
        data = self.model_dump()
        data.update(
            {k: (v.model_dump() if isinstance(v, Frozen) else v) for k, v in changes.items()}
        )
        data.update(
            version=self.version + 1,
            parent_version=self.version,
            created_at=created_at,
            evidence_ids=changes.get("evidence_ids", ()),
            assessment_ids=changes.get("assessment_ids", ()),
        )
        return AnalysisContext.model_validate(data)
