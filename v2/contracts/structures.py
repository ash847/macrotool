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
    erko               strike, barrier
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
    """A strike (or an ERKO barrier) at a level: {"kind": "strike", "level": 1.30}."""

    kind: Literal["strike"] = "strike"
    level: float = Field(gt=0, description="The strike or barrier level, e.g. 1.30.")


class DeltaAnchor(Frozen):
    """A delta strike: {"kind": "delta", "delta": 25}."""

    kind: Literal["delta"] = "delta"
    delta: float = Field(ge=10, le=50, description="In delta points as a PM says it: 25 means 25Δ.")


class AtmfAnchor(Frozen):
    """At the money forward: {"kind": "atmf"}."""

    kind: Literal["atmf"] = "atmf"


class SigmaAnchor(Frozen):
    kind: Literal["sigma"] = "sigma"
    multiple: float = Field(description="Signed σ√T distance from the forward. Engine supports ±0.5 today.")


class TargetAnchor(Frozen):
    """At the PM's target level: {"kind": "target"}."""

    kind: Literal["target"] = "target"


class PremiumAnchor(Frozen):
    """Digitals only: {"kind": "premium", "pct": 10} = strike solved so the premium is 10% of the payout."""

    kind: Literal["premium"] = "premium"
    pct: float = Field(gt=0, lt=100, description="For digitals: strike solved so premium is this % of payout.")


Anchor = Annotated[
    Union[StrikeAnchor, DeltaAnchor, AtmfAnchor, SigmaAnchor, TargetAnchor, PremiumAnchor],
    Field(discriminator="kind"),
]

SlotRole = Literal["strike", "long", "short", "wing", "barrier"]


class SlotSpec(Frozen):
    """One leg of a typed structure, e.g. {"role": "long", "anchor": {"kind": "delta", "delta": 25}}."""

    role: SlotRole = Field(description=(
        "Which input of the family this is. vanilla: strike; 1x1_spread, 1x1.5_spread, 1x2_spread, 1x2x1_spread, "
        "ratio_spread: long, short; seagull: long, short, wing; erko: strike, barrier; european_digital: "
        "strike."))
    anchor: Anchor = Field(description=(
        "Where the leg sits, an object with a kind: {\"kind\": \"strike\", \"level\": 1.30}, {\"kind\": \"delta\", "
        "\"delta\": 25}, {\"kind\": \"atmf\"}, {\"kind\": \"sigma\", \"multiple\": 0.5}, {\"kind\": \"target\"}, or "
        "{\"kind\": \"premium\", \"pct\": 10} (digital only). An ERKO barrier is a strike anchor."))


class StructureSpec(Frozen):
    """Exactly one of ``slots`` (with ``family``) or ``grammar``."""

    family: str | None = Field(default=None, description=(
        "Typed form: the engine family id. vanilla, 1x1_spread, 1x1.5_spread, 1x2_spread, 1x2x1_spread, ratio_spread, "
        "seagull, erko, european_digital. Goes with slots."))
    slots: tuple[SlotSpec, ...] | None = Field(default=None, description=(
        "Typed form: one slot per role, e.g. [{\"role\": \"strike\", \"anchor\": {\"kind\": \"strike\", \"level\": 1.20}}, "
        "{\"role\": \"barrier\", \"anchor\": {\"kind\": \"strike\", \"level\": 1.30}}] for an ERKO 1.20 / 1.30. "
        "Strikes and barriers go here, never as fields of the structure itself."))
    short_ratio: float | None = Field(
        default=None, gt=1, description="ratio_spread only: units sold per unit bought, e.g. 3 for a 1x3."
    )
    grammar: str | None = Field(default=None, description=(
        "The simple form: the structure in words instead of family + slots. Deltas are marked (25d), bare numbers are "
        "strikes. e.g. 'vanilla 1.22', '25d vs 15d 1x2', '1x1 1.20 / 1.25', 'seagull 25d/15d/25d', "
        "'erko 1.20 / 1.30' (strike / barrier), 'digital 1.1950', 'digital 10%'."))
    label: str | None = Field(default=None, description="Caller's name for it, echoed back.")
    notional: Money | None = Field(default=None, description=(
        "Fixed notional (e.g. a dealer ticket), either currency of the pair; in the quote currency it is the 1x "
        "leg's, converted at its strike. Omit to size from the context's risk."))
    payout_currency: str | None = Field(default=None, pattern=r"^[A-Z]{3}$", description=(
        "Digitals only: the currency paid (default base). Paying the quote currency is a different product."))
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
        if self.payout_currency is not None and self.family not in (None, "european_digital"):
            raise ValueError("payout_currency applies to european_digital only")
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
    horizon_days: int = Field(description="Days from today to expiry: the option's time to expiry. Not counted from "
                                          "the market data date.")
    option_side: Literal["call", "put"] = Field(description="Forward-relative.")
    direction_in_words: str = Field(default="", description=(
        "The direction in both currencies, e.g. 'USDBRL lower: BRL stronger, USD weaker'. Read it back to the PM "
        "whenever they named one currency rather than the pair."))
    settlement: Literal["ndf", "deliverable", "cash_settled"] = Field(default="deliverable", description=(
        "ndf = a non-deliverable pair: 'the NDF' is the outright forward, settled in cash. deliverable = settled "
        "by delivery: 'NDF' from the PM may mean the outright forward or something else, so ask. cash_settled = "
        "crypto: options pay their value in USD, no coin changes hands."))


class MarketEvidence(EvidenceStamp):
    today: date = Field(description="Today, the trade date; time to expiry counts from here.")
    market_data_date: date = Field(description="The date the spot, forwards and vols are from (used as today's market).")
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
    notional: Money | None = Field(default=None, description=(
        "This leg's notional, ratio included, in the result's currency. In the quote currency each leg converts "
        "at its own strike, so legs held on equal base notionals show different quote notionals. None when unsized."))
    premium_pct: float | None = Field(default=None, description=(
        "This leg's share of the net premium, % of the structure's notional (as shown), ratio included. "
        "Positive = the PM pays, negative = the PM receives. The legs add up to premium_pct. "
        "None for an ERKO, which is priced as one package."))
    premium: Money | None = Field(default=None, description="The leg's premium at the structure's notional; "
                                                            "same sign as premium_pct. None when unsized.")
    read_as: str = Field(description="How the input anchor was read, e.g. '5.60 read as a strike'.")


class DailyPnlVol(Frozen):
    """How much the structure's mark is expected to move from one business day to the next, held to expiry.
    For a PM with a daily P&L vol budget: the lower figure is the quieter way to hold the view."""

    pct: float = Field(description=(
        "Expected daily P&L vol, % of notional: one standard deviation of a day's mark-to-market P&L, "
        "averaged over every business day to expiry."))
    amount: Money | None = Field(description="The same at the structure's notional. None when unsized.")
    peak_pct: float = Field(description="The noisiest single day's expected vol, % of notional.")
    peak: Money | None = Field(description="The same at the structure's notional. None when unsized.")
    peak_business_days_to_expiry: int = Field(ge=1, description=(
        "When the noisiest day comes, in business days before expiry (1 = the last day)."))
    business_days: int = Field(ge=1, description="Business days from today to expiry.")
    basis: str = Field(description="What the figure assumes (held to expiry, no stop, spot at today's implied vol).")


class StructureEvidence(EvidenceStamp):
    """Priced facts for one structure under one context version."""

    family: str = Field(description="Engine family id, for requests. Show the PM family_name, not this.")
    family_name: str | None = Field(default=None, description="Short desk name (ERKO, Digital, 1x2 spread...). "
                                    "Use it when naming the structure. An ERKO is never an 'RKO'.")
    label: str
    legs: tuple[PricedLeg, ...]
    barrier: float | None = None
    premium: Money | None = Field(description="Net premium at the notional; positive = PM pays. None when unsized.")
    premium_pct: float = Field(description="Net premium as % of the structure's notional, in the result's currency "
                                           "(e.g. % of the USD notional when amounts are in USD).")
    quoted_premium_pct: float | None = Field(default=None, description="Echo of a dealer quote, if one was given.")
    is_zero_cost: bool
    notional: Money | None = Field(description=(
        "None when the trade cannot be sized (no target → no loss budget). In the quote currency it is the 1x "
        "leg's notional at its strike; see currency_note."))
    currency_note: str | None = Field(default=None, description=(
        "Set when amounts are not in the base currency: how this structure's figures were converted (notional at "
        "the strike, premium at spot, payoffs at the level they are paid). Tell the PM when you first quote them."))
    payout_currency: str | None = Field(default=None, description="Digitals: the currency the digital pays.")
    notional_basis: Literal["fixed_loss", "kelly", "fixed_by_request", "capped", "unsized"]
    sizing_note: str = Field(description="How the notional was set, including any fallback.")
    kelly_f_star: float | None = Field(default=None, description="Full-Kelly notional multiple x*. Kelly only.")
    kelly_risk_pct: float | None = Field(default=None, description="f*·max_loss_pct, share of W. Kelly only.")
    payoff_summary: str = Field(description="Engine-authored geometry: value region, peak, tails, settlement.")
    breakevens: tuple[float, ...] = ()
    payoff_at_target_pct: float | None = Field(default=None, description=(
        "Gross expiry payoff at the target, % of the notional as shown, valued in the result's currency."))
    target_pnl: Money | None = None
    rr_at_target: float | None = Field(default=None, description=(
        "Reward:risk at the target, net of premium: (payoff − premium) / premium. "
        "−1 = pays nothing at the target. None for zero-cost or credit structures. Not the sizing ratio."))
    max_loss: Money | None = Field(description="Contractual maximum loss; None when unbounded or unknown.")
    max_loss_basis: Literal["contractual", "unbounded", "unknown"]
    can_lose_beyond_premium: bool | None
    lower_spot_tail: bool | None
    higher_spot_tail: bool | None
    daily_pnl_vol: DailyPnlVol | None = Field(default=None, description=(
        "Expected day-to-day P&L vol of this structure held to expiry. None when MacroTool does not compute it "
        "for this structure."))
