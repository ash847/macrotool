"""Explicitly specified structures, and the evidence the engine returns for them.

A leg's anchor is a typed field, so "is 5.60 a strike or a delta?" is answered by
the request's shape rather than by a sentence in a prompt. A grammar string
(e.g. '34Δ vs 25Δ 1x1.5') is still accepted as a convenience; the service parses
it with the existing engine grammar and returns the typed reading so the host can
confirm it with the PM.

``family`` is a plain string, validated by the service against the engine's
supported families at request time — not a hard-coded enum here, so the contract
never drifts from what the engine can actually price.
"""

from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import Field, model_validator

from v2.contracts.common import Frozen, Money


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
    multiple: float = Field(description="Signed σ√T distance from the forward.")


class TargetAnchor(Frozen):
    kind: Literal["target"] = "target"


class PremiumAnchor(Frozen):
    kind: Literal["premium"] = "premium"
    pct: float = Field(gt=0, lt=100, description="For digitals: strike solved so premium is this % of payout.")


Anchor = Annotated[
    Union[StrikeAnchor, DeltaAnchor, AtmfAnchor, SigmaAnchor, TargetAnchor, PremiumAnchor],
    Field(discriminator="kind"),
]


class LegSpec(Frozen):
    side: Literal["long", "short"]
    ratio: float = Field(default=1.0, gt=0, description="Relative notional, e.g. 1.5 on the short leg of a 1x1.5.")
    anchor: Anchor
    option_type: Literal["call", "put"] | None = Field(
        default=None, description="Omit to let the engine set call/put from the view (forward-relative)."
    )


class StructureSpec(Frozen):
    """Exactly one of ``legs`` (with ``family``) or ``grammar``."""

    family: str | None = None
    legs: tuple[LegSpec, ...] | None = None
    grammar: str | None = Field(default=None, description="e.g. '34Δ vs 25Δ 1x1.5', '1x1 5.00 / 4.80'.")
    label: str | None = Field(default=None, description="Caller's name for it, echoed back.")

    @model_validator(mode="after")
    def _one_form(self):
        typed = self.legs is not None
        if typed == (self.grammar is not None):
            raise ValueError("give either family + legs, or grammar — not both, not neither")
        if typed and (not self.family or not self.legs):
            raise ValueError("typed form needs a family and at least one leg")
        return self


# --- Evidence ---------------------------------------------------------------


class PricedLeg(Frozen):
    side: Literal["long", "short"]
    ratio: float
    option_type: Literal["call", "put", "digital_call", "digital_put", "forward"]
    strike: float | None
    vol: float | None = Field(description="Leg vol used (smile), annualised decimal.")
    delta: float | None = Field(description="Inception delta of the leg, in delta points.")
    read_as: str = Field(description="How the input anchor was read, e.g. '5.60 read as a strike'.")


class StructureEvidence(Frozen):
    """Priced facts for one structure under one context version. Cite by ``evidence_id``."""

    evidence_id: str
    context_version: int = Field(ge=1)
    family: str
    label: str
    legs: tuple[PricedLeg, ...]
    premium: Money = Field(description="Net premium; positive = PM pays (net debit).")
    premium_pct: float = Field(description="Net premium as % of base-currency notional.")
    notional: Money
    payoff_summary: str = Field(description="Engine-authored geometry: value region, peak, tails, settlement.")
    max_loss: Money | None = Field(description="Contractual maximum loss; None when unbounded or unknown.")
    max_loss_basis: Literal["contractual", "unbounded", "unknown"]
    lower_spot_tail: bool | None
    higher_spot_tail: bool | None
    target_pnl: Money | None = None
    sizing_method: Literal["fixed_loss", "kelly"]
    sizing_note: str = Field(description="How the notional was set, including any fallback.")
