"""Explicitly specified structures, and the evidence the engine returns.

**Typed form = family + slots, not free legs.** The engine prices family
templates: sides come from the family, call/put from the view (forward-relative),
the seagull wing ratio is solved, the 1x2x1 wing strike is derived (K3 = 2·K2 − K1),
and an ERKO's second input is a barrier, not an option. So a structure is a
family plus its slots, each slot a named role with an anchor:

    vanilla            strike
    1x1_spread         long, short
    1x1.5_spread       long, short
    1x2_spread         long, short
    1x2x1_spread       long, short            (wing derived)
    ratio_spread       long, short            + short_ratio (any 1xN, N > 1, e.g. 1x3)
    seagull            long, short, wing      (wing ratio solved)
    european_rko       strike, barrier
    european_digital   strike                 (premium anchor: strike solved; or a strike anchor)

The service validates family, roles and anchor kinds against the engine's single
family registry and returns ``read_as`` per slot so the host can confirm. It is a
plain string here so the contract never drifts from what the engine can price.

Structures the engine cannot express as a template (arbitrary sides, mixed
call/put, more legs) are rejected as UNSUPPORTED_STRUCTURE — never approximated.

A grammar string (e.g. '34Δ vs 25Δ 1x1.5') is still accepted as a convenience;
the service parses it with the engine grammar and returns the typed reading.
"""

from __future__ import annotations

from datetime import date
from typing import Annotated, Literal, Union

from pydantic import Field, model_validator

from v2.contracts.common import Frozen, Money

# --- Anchors ----------------------------------------------------------------


class StrikeAnchor(Frozen):
    kind: Literal["strike"] = "strike"
    level: float = Field(gt=0)


class DeltaAnchor(Frozen):
    kind: Literal["delta"] = "delta"
    delta: float = Field(ge=10, le=50, description="In delta points as a PM says it: 25 means 25Δ.")


class AtmfAnchor(Frozen):
    kind: Literal["atmf"] = "atmf"


class SigmaAnchor(Frozen):
    kind: Literal["sigma"] = "sigma"
    multiple: float = Field(description="Signed σ√T distance from the forward. Engine supports ±0.5 today.")


class TargetAnchor(Frozen):
    kind: Literal["target"] = "target"


class PremiumAnchor(Frozen):
    kind: Literal["premium"] = "premium"
    pct: float = Field(gt=0, lt=100, description="For digitals: strike solved so premium is this % of payout.")


Anchor = Annotated[
    Union[StrikeAnchor, DeltaAnchor, AtmfAnchor, SigmaAnchor, TargetAnchor, PremiumAnchor],
    Field(discriminator="kind"),
]

SlotRole = Literal["strike", "long", "short", "wing", "barrier"]


class SlotSpec(Frozen):
    role: SlotRole
    anchor: Anchor


class StructureSpec(Frozen):
    """Exactly one of ``slots`` (with ``family``) or ``grammar``."""

    family: str | None = None
    slots: tuple[SlotSpec, ...] | None = None
    short_ratio: float | None = Field(
        default=None, gt=1, description="ratio_spread only: units sold per unit bought, e.g. 3 for a 1x3."
    )
    grammar: str | None = Field(default=None, description="e.g. '34Δ vs 25Δ 1x1.5', '1x1 5.00 / 4.80'.")
    label: str | None = Field(default=None, description="Caller's name for it, echoed back.")
    notional: Money | None = Field(
        default=None, description="Fixed notional (e.g. a dealer ticket). Omit to size from the context's risk."
    )
    quoted_premium_pct: float | None = Field(
        default=None, description="A dealer's quoted net premium, % of base notional, to compare with the engine."
    )

    @model_validator(mode="after")
    def _one_form(self):
        typed = self.slots is not None
        if typed == (self.grammar is not None):
            raise ValueError("give either family + slots, or grammar — not both, not neither")
        if typed and (not self.family or not self.slots):
            raise ValueError("typed form needs a family and at least one slot")
        if typed and len({s.role for s in self.slots}) != len(self.slots):
            raise ValueError("each slot role appears once")
        if self.short_ratio is not None and self.family not in (None, "ratio_spread"):
            raise ValueError("short_ratio applies to ratio_spread only")
        if self.family == "ratio_spread" and self.short_ratio is None:
            raise ValueError("ratio_spread needs short_ratio, e.g. 3 for a 1x3")
        return self


# --- Evidence ---------------------------------------------------------------
#
# Every evidence record carries the context version and the inputs fingerprint
# (``pricing_key``) it was computed under. It is current for a later context
# version exactly when the fingerprints match. Assessments cite individual
# numeric fields with FigureRef(evidence_id, field_path).


class EvidenceStamp(Frozen):
    evidence_id: str
    context_id: str | None = Field(description="None for an inline (unstored) analysis.")
    context_version: int | None = Field(ge=1)
    pricing_key: str = Field(description="AnalysisContext.pricing_key() of the inputs used.")


class ResolvedView(Frozen):
    """How the service read the view, so the host can confirm direction and target."""

    pair: str
    direction: Literal["base_higher", "base_lower"]
    direction_basis: Literal["target_vs_forward", "stated", "target_move"]
    target_level: float | None = Field(description="None for a direction-only view.")
    target_basis: str = Field(description="e.g. 'level as given', '6% from spot'.")
    expiry: date
    horizon_days: int = Field(description="Expiry minus snapshot as_of.")
    option_side: Literal["call", "put"] = Field(description="Forward-relative.")


class MarketEvidence(EvidenceStamp):
    as_of: date
    spot: float
    forward: float
    atm_vol_pct: float = Field(description="ATM implied vol at the view's expiry, in vol points (9.35 = 9.35%).")
    target_distance_sigma: float | None = Field(description="Target vs spot in σ√T (the basis the engine scores on). Not a probability.")
    carry_alignment: Literal["with", "counter", "none"] = Field(description="Of the view against carry.")
    illustrative: bool


class PricedLeg(Frozen):
    role: SlotRole | Literal["derived_wing"]
    side: Literal["long", "short"]
    ratio: float
    option_type: Literal["call", "put", "digital_call", "digital_put"]
    strike: float | None
    vol_pct: float | None = Field(description="Leg vol used (smile), in vol points (9.35 = 9.35%).")
    delta: float | None = Field(description=(
        "Inception delta of one unit of the leg, in delta points as a desk quotes it (25 = 25Δ, unsigned): "
        "forward delta at the leg's smile vol, no premium adjustment. None for digital and ERKO legs."))
    premium_pct: float | None = Field(default=None, description=(
        "This leg's share of the net premium, % of the structure's base-currency notional, ratio included. "
        "Positive = the PM pays, negative = the PM receives. The legs add up to premium_pct. "
        "None for an ERKO, which is priced as one package."))
    premium: Money | None = Field(default=None, description="The leg's premium at the structure's notional; "
                                                            "same sign as premium_pct. None when unsized.")
    read_as: str = Field(description="How the input anchor was read, e.g. '5.60 read as a strike'.")


class StructureEvidence(EvidenceStamp):
    """Priced facts for one structure under one context version."""

    family: str = Field(description="Engine family id, for requests. Show the PM family_name, not this.")
    family_name: str | None = Field(default=None, description="Short desk name (ERKO, Digital, 1x2 spread...). "
                                    "Use it when naming the structure. An ERKO is never an 'RKO'.")
    label: str
    legs: tuple[PricedLeg, ...]
    barrier: float | None = None
    premium: Money | None = Field(description="Net premium at the notional; positive = PM pays. None when unsized.")
    premium_pct: float = Field(description="Net premium as % of base-currency notional.")
    quoted_premium_pct: float | None = Field(default=None, description="Echo of a dealer quote, if one was given.")
    is_zero_cost: bool
    notional: Money | None = Field(description="None when the trade cannot be sized (no target → no loss budget).")
    notional_basis: Literal["fixed_loss", "kelly", "fixed_by_request", "capped", "unsized"]
    sizing_note: str = Field(description="How the notional was set, including any fallback.")
    kelly_f_star: float | None = Field(default=None, description="Full-Kelly notional multiple x*. Kelly only.")
    kelly_risk_pct: float | None = Field(default=None, description="f*·max_loss_pct, share of W. Kelly only.")
    payoff_summary: str = Field(description="Engine-authored geometry: value region, peak, tails, settlement.")
    breakevens: tuple[float, ...] = ()
    payoff_at_target_pct: float | None = None
    target_pnl: Money | None = None
    rr_at_target: float | None = Field(default=None, description=(
        "Reward:risk at the target, net of premium: (payoff − premium) / premium. "
        "−1 = pays nothing at the target. None for zero-cost or credit structures."))
    max_loss: Money | None = Field(description="Contractual maximum loss; None when unbounded or unknown.")
    max_loss_basis: Literal["contractual", "unbounded", "unknown"]
    can_lose_beyond_premium: bool | None
    lower_spot_tail: bool | None
    higher_spot_tail: bool | None
