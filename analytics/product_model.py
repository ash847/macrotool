"""Product model — `Leg` / `Structure` / `PricedStructure`.

Phase A of the product-model refactor (see PRODUCT_MODEL_PLAN.md). The package is a
first-class object: a `Structure` is a market-independent *definition* (legs, each with
a signed notional and a strike anchor); `price(structure, ms)` produces a
`PricedStructure` (resolved strikes/vols + linearly-aggregated package metrics).

Signed notional: + long / − short; magnitude is the weight. A package value/risk is then
a literal weighted sum `Σ signed_notionalᵢ × unitᵢ` — this subsumes the seagull wing ratio
and the ratio-spread weights (they are just leg notionals).

`PricedStructure` exposes back-compat properties (`strikes`, `variant_label`, …) so it can
stand in for the legacy flat `PricedVariant` during the consumer migration.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math


class Instrument(str, Enum):
    VANILLA = "vanilla"
    DIGITAL = "digital"          # binary; strike solved for a premium target


class Right(str, Enum):
    CALL = "call"
    PUT = "put"


class AnchorKind(str, Enum):
    DELTA = "delta"              # value = call/put delta (0,1)
    ATMF = "atmf"                # strike = forward
    HALF_SIGMA = "half_sigma"    # strike = F·e^{±0.5σ√T} toward the view
    TARGET = "target"            # strike = the target spot
    STRIKE = "strike"            # value = absolute strike
    PREMIUM = "premium"          # value = target premium %, strike solved (digital)


@dataclass(frozen=True)
class Anchor:
    kind: AnchorKind
    value: float | None = None


@dataclass(frozen=True)
class Leg:
    """One instrument in a package, market-independent. Strike is resolved at price time."""
    instrument: Instrument
    right: Right
    signed_notional: float       # + long / − short; magnitude = weight
    anchor: Anchor


@dataclass(frozen=True)
class Structure:
    """A package definition. Market-independent, serializable, immutable."""
    family: str                  # e.g. "1x1.5_spread" — display/provenance/dispatch
    legs: tuple[Leg, ...]
    label: str = ""              # variant label, e.g. "25Δ / 15Δ"
    barrier_anchor: Anchor | None = None   # RKO family (definitional)


@dataclass(frozen=True)
class ResolvedLeg:
    """An executed vanilla leg: no delta/target anchor to re-solve on a bump."""
    right: Right
    strike: float
    signed_notional: float

    def __post_init__(self):
        if not isinstance(self.right, Right):
            raise ValueError("Resolved leg requires an explicit option right")
        if not math.isfinite(self.strike) or self.strike <= 0:
            raise ValueError("Resolved strike must be finite and positive")
        if not math.isfinite(self.signed_notional):
            raise ValueError("Resolved quantity must be finite")


@dataclass(frozen=True)
class ResolvedContract:
    """Immutable vanilla-leg contract, per unit base notional, before sizing.

    Expiry is represented by the original tenor in this date-free engine.
    Valuation receives remaining maturity separately; it never reconstructs legs.
    Binary/barrier contracts deliberately do not use this representation yet.
    """
    family: str
    label: str
    legs: tuple[ResolvedLeg, ...]
    tenor_years: float

    def __post_init__(self):
        if not isinstance(self.legs, tuple) or not self.legs:
            raise ValueError("Resolved contract requires an immutable nonempty leg tuple")
        if not all(isinstance(leg, ResolvedLeg) for leg in self.legs):
            raise ValueError("Resolved contract requires resolved vanilla legs")
        if not math.isfinite(self.tenor_years) or self.tenor_years <= 0:
            raise ValueError("Contract tenor must be finite and positive")

    @property
    def expiry_terms(self):
        return [(leg.signed_notional, leg.strike, leg.right == Right.CALL)
                for leg in self.legs]


@dataclass
class PricedLeg:
    leg: Leg
    strike: float
    vol: float
    unit_premium: float          # Black-76 absolute premium of 1 unit (quote-ccy, discounted)
    effective_notional: float | None = None   # solved notional (e.g. seagull wing); else leg's

    @property
    def notional(self) -> float:
        return self.effective_notional if self.effective_notional is not None else self.leg.signed_notional


def net_rr_at_target(payoff_pct: float | None, prem_pct: float, is_zero_cost: bool = False) -> float | None:
    """Reward:risk at the target, NET of premium: (payoff − premium) / premium.

    None when there is no target payoff, the structure is zero-cost, or the premium
    is not a debit (a ratio on a non-positive premium is meaningless). A structure
    that pays nothing at the target returns −1.0 (the whole premium lost).
    """
    if payoff_pct is None or is_zero_cost or prem_pct <= 1e-8:
        return None
    return (payoff_pct - prem_pct) / prem_pct


@dataclass
class PricedStructure:
    """Valuation/risk output of price(structure, ms). Metrics in base-ccy %, common basis."""
    structure: Structure
    priced_legs: list[PricedLeg]
    net_premium_pct: float
    payoff_at_target_pct: float | None
    rr_at_target: float | None
    max_loss_pct: float
    breakeven: float | None
    is_zero_cost: bool
    breakevens: list[float] | None = field(default=None, kw_only=True)
    breakeven_has_zero_region: bool = field(default=False, kw_only=True)
    barrier: float | None = None
    wing_ratio: float | None = None      # derived (|wing leg notional|) for display/back-compat
    warnings: list[str] = field(default_factory=list)
    strikes_override: list[float] | None = None   # binary/barrier families priced via wrapper
    resolved_contract: ResolvedContract | None = field(default=None, kw_only=True)

    # --- back-compat shim (lets PricedStructure stand in for PricedVariant) ---
    @property
    def strikes(self) -> list[float]:
        if self.strikes_override is not None:
            return self.strikes_override
        return [pl.strike for pl in self.priced_legs]

    @property
    def variant_label(self) -> str:
        return self.structure.label
