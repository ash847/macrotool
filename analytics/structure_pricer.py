"""
Structure variant pricer.

Prices the concrete instances defined in structure_variants.json.
Premiums (inception cashflows) are expressed as a fraction of entry spot.
Payoff-at-target is base-ccy and converted at the PREVAILING spot at that scenario
— i.e. divided by `target` (spot equals target in that scenario), matching the
scenario grid's prevailing-spot convention. The European digital is recommended
as a base-ccy cash-or-nothing trade (fixed 1-unit-of-base payout), so its premium
is a base-ccy % and its payoff at target is exactly 100% — see `_digital`.

Smile vols
----------
By default every leg is priced at the ATM vol (ms.vol) — the flat-smile
approximation. When a VolSurface is passed to price_variants(smile=...), the
leg-based structures (vanilla, 1x1 / 1x1.5 / 1x2 spreads, seagull) instead price
each leg at its own interpolated smile vol (delta-defined legs at their
delta-pillar vol; strike-defined legs at vol_at_strike). The max-loss helper
``_today_package_value_pct`` likewise reprices its vanilla legs under a
sticky-delta smile when a surface is supplied.

The European package (european_digital and european_rko) is also smile-aware at
*entry*: each is threaded a strike→vol seam (``vol_fn``) so the digital prices at
the skew-consistent value ``DF·N(d2(σ(K))) − vega·σ′(K)`` and the ERKO's two
vanilla legs price at their own strike vol. A flat/None surface collapses the
seam to the scalar ATM vol, reproducing the legacy price byte-for-byte.

Still flat by design: the path-dependent RKO and digital+RKO pricers, and *all*
scenario-MtM legs for the digital / RKO / european-RKO family (barrier/binary
scenario skew is out of scope) — see analytics/scenario_pricer.py.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

from analytics.market_state import MarketState
from analytics.product_model import PricedStructure as ProductPrice, ResolvedContract, net_rr_at_target
from analytics.construction_risk import declared_additional_loss, leg_risk, passes_no_tails, reconcile
from analytics.expiry_breakeven import variant_terms
from analytics.trade_economics import TradeEconomics, compute_trade_economics
from analytics.sizing_trace import SizingTrace, distribution_fingerprint
from analytics.strike_resolver import otm_call_strike, otm_put_strike, strike_from_delta
from pricing.black_scholes import black76_call, black76_put, call_mtm, call_value, put_mtm, put_value
from pricing.digital import SmileArbitrageError, digital_call, digital_put
from pricing.digital_rko import digital_rko_call, digital_rko_put
from pricing.european_rko import european_rko_call, european_rko_put

if TYPE_CHECKING:
    from analytics.sizing import SizingSpec
    from analytics.vol_surface import SmileInterpolator


class _VolModel:
    """Resolves a per-leg implied vol.

    Flat (``smile is None``) returns the ATM vol for every strike/delta, which
    reproduces the legacy flat-smile behaviour byte-for-byte. With a smile, it
    delegates to the interpolator: delta-defined legs use ``vol_at_delta`` (the
    delta is the smile pillar coordinate), strike-defined legs use
    ``vol_at_strike``.
    """

    def __init__(self, flat_vol, smile=None, F=None, horizon_days=None, premium_adjusted=None):
        self._flat = flat_vol
        self._smile = smile
        self._F = F
        self._h = horizon_days
        # The pair's delta convention travels with its surface (the broker quotes are in it).
        self.premium_adjusted = (bool(getattr(smile, "premium_adjusted", False))
                                 if premium_adjusted is None else premium_adjusted)

    @property
    def surface(self):
        """The underlying VolSurface, or None for the flat model."""
        return self._smile

    def at_strike(self, K: float) -> float:
        if self._smile is None:
            return self._flat
        return self._smile.vol_at_strike(K, self._F, self._h)

    def at_delta(self, delta: float, is_call: bool) -> float:
        if self._smile is None:
            return self._flat
        # vol_at_delta takes a call delta (positive) or put delta (negative).
        return self._smile.vol_at_delta(delta if is_call else -delta, self._h)

    def resolve_leg(self, delta: float, is_call: bool, T: float, *, atmf=False):
        if atmf:
            return self._F, self.at_strike(self._F)
        vol = self.at_delta(delta, is_call)
        return strike_from_delta(self._F, vol, T, delta, is_call, premium_adjusted=self.premium_adjusted), vol

_VARIANTS_PATH = Path(__file__).parent.parent / "knowledge" / "defaults" / "structure_variants.json"


def _load_variants() -> dict:
    with open(_VARIANTS_PATH) as f:
        raw = json.load(f)
    return {k: v for k, v in raw.items() if not k.startswith("_")}


@dataclass
class PricedVariant:
    variant_label: str
    strikes: list[float]          # main strikes in leg order (long first)
    barrier: float | None         # for RKO structures
    net_premium_pct: float        # fraction of spot; 0.0 for zero-cost
    breakeven: float | None       # spot at expiry where P&L = 0 (None for digital / zero-cost)
    payoff_at_target_pct: float | None  # gross payoff at target as fraction of spot
    rr_at_target: float | None    # net: (payoff − premium) / premium; None if zero-cost, credit or no target
    max_loss_pct: float           # fraction of spot
    wing_ratio: float | None      # seagull only: units of wing sold per unit of spread
    is_zero_cost: bool
    breakevens: list[float] | None = field(default=None, kw_only=True)
    breakeven_has_zero_region: bool = field(default=False, kw_only=True)
    economics: TradeEconomics | None = field(default=None, kw_only=True)
    can_lose_beyond_premium: bool | None = field(default=None, kw_only=True)
    lower_spot_tail: bool | None = field(default=None, kw_only=True)
    higher_spot_tail: bool | None = field(default=None, kw_only=True)
    sizing_trace: SizingTrace | None = field(default=None, kw_only=True)
    resolved_contract: ResolvedContract | None = field(default=None, kw_only=True)
    product_price: ProductPrice | None = field(default=None, kw_only=True, repr=False)
    # Sizing — populated when loss_budget passed to price_variants(), else None.
    # All amounts in BASE currency units (e.g. USD for USDBRL, EUR for EURPLN).
    structure_notional: float | None = None    # base ccy notional sized so max loss = loss_budget
    net_premium_ccy: float | None = None       # premium in base ccy
    payoff_at_target_ccy: float | None = None  # gross payoff at target in base ccy
    max_loss_ccy: float | None = None          # max loss in base ccy (= loss_budget by construction)
    capped: bool = False                       # True when the 10× linear-notional cap (not the
                                               # loss budget / Kelly x*) determined the notional —
                                               # on such rows max_loss_ccy < loss_budget
    kelly_fraction: float | None = None        # full-Kelly fraction x* = notional/W (per structure);
                                               # populated only under Kelly sizing. Notional = λ·x*·W.
    payout_ccy: str = field(default="base", kw_only=True)  # european_digital: "base" pays 1 base unit
                                               # per unit notional; "quote" pays K quote units (N·K quote)


def price_variants(
    ms: MarketState,
    structure_id: str,
    target: float | None = None,
    is_call: bool = True,
    stop_price: float | None = None,
    loss_budget: float | None = None,
    linear_notional: float = 100.0,
    sizing_spec: "SizingSpec | None" = None,
    smile: "SmileInterpolator | None" = None,
    warnings: list[str] | None = None,
    variants_override: list[dict] | None = None,
    evaluation_days: int | None = None,
    exclude_loss_beyond_premium: bool = False,
    structure_constraint: str = "No restriction",
) -> list[PricedVariant]:
    """
    Price all defined variants for a structure. Returns [] if no variants defined.

    If loss_budget is provided (in base ccy units), sizing uses the legacy loss
    proxy subject to caps, not a contractual maximum loss. The fields on PricedVariant
    (structure_notional, net_premium_ccy, payoff_at_target_ccy, max_loss_ccy) are
    populated. If loss_budget is None, those fields remain None.

    If a ``smile`` (SmileInterpolator) is supplied, the leg-based structures price
    each leg at its interpolated smile vol; otherwise every leg uses ms.vol (flat
    smile). See module docstring for the Phase 1 scope.

    Digital-bearing variants (``european_digital``, ``european_rko``) whose smile
    price triggers a ``SmileArbitrageError`` are dropped from the result rather
    than emitted with an unreliable mark. If a ``warnings`` list is supplied, a
    human-readable note is appended for each dropped variant.

    ``variants_override`` lets a caller price a *specific* synthetic variant (or
    variants) instead of the curated ``structure_variants.json`` menu — used by the
    agentic ``price_structure`` tool, which builds the variant dict from a parsed
    PM request. Each override dict must carry the same keys the curated menu uses
    for that ``structure_id``. When None (default), the curated menu is loaded, so
    every existing caller is unchanged.

    A catalog entry marked ``"ranked": false`` is kept out of that curated menu but
    stays in the catalog, because the catalog is also what *classifies* a PM-named
    construction. Deleting an entry to shorten the menu therefore makes that
    construction unknown rather than unavailable, and unknown is refused under a
    no-tails constraint — which is how a 25Δ vanilla came to be unpriceable. The
    flag is read here and nowhere else: every lookup that matches a construction
    against the catalog must still see the full list.
    """
    if variants_override is not None:
        variants = variants_override
    else:
        cfg = _load_variants()
        if structure_id not in cfg:
            return []
        variants = [v for v in cfg[structure_id] if v.get("ranked", True)]
    if exclude_loss_beyond_premium:
        variants = [variant for variant in variants if passes_no_tails(variant)]
    if not variants:
        return []
    declarations = {}
    for construction in variants:
        label = construction["label"]
        risk = declared_additional_loss(construction)
        if label in declarations and declarations[label] is not risk:
            raise ValueError(f"Conflicting construction risk declarations for {label}")
        declarations[label] = risk
    F, vol, T, r_d, r_f, spot = ms.fwd, ms.vol, ms.T, ms.r_d, ms.r_f, ms.spot
    DF = math.exp(-r_d * T)
    vol_sqrtT = vol * math.sqrt(T)
    vm = _VolModel(vol, smile=smile, F=F, horizon_days=round(T * 365))

    from analytics.product_pricer import RESOLVED_FAMILIES
    if structure_id in RESOLVED_FAMILIES:
        result = _product_variants(ms, structure_id, variants, target, is_call, smile,
                                   stop_price=stop_price)
    elif structure_id == "european_rko":
        result = _european_rko(variants, F, vol, T, DF, r_d, r_f, spot, vol_sqrtT, is_call, target, vm, warnings)
    elif structure_id == "european_digital":
        result = _digital(variants, F, vol, T, DF, r_d, r_f, spot, vol_sqrtT, is_call, target, vm, warnings)
    elif structure_id == "european_digital_rko":
        result = _digital_rko(variants, F, vol, T, DF, r_d, r_f, spot, vol_sqrtT, is_call, target)
    else:
        return []

    # Sizing seam. Kelly mode (sizing_spec.method == "kelly") sizes each variant to its
    # growth-optimal bet under the PM's distribution; otherwise the fixed-loss path (today's
    # behaviour) sizes to the loss budget. Default sizing_spec=None ⇒ fixed-loss, so every
    # existing caller is byte-for-byte unchanged.
    from analytics.expiry_breakeven import expiry_breakevens, variant_terms

    quote_basis = getattr(ms, "pnl_basis", "base") == "quote"
    for variant in result:
        if variant.product_price is not None:
            # Migrated entry metrics are authoritative (and already on ms.pnl_basis); do not calculate twice.
            continue
        if quote_basis and target is not None and variant.payoff_at_target_pct is not None:
            # P&L counted in the quote ccy: the expiry payoff at the target is counted at target/spot
            # (analytics/pnl_currency.py); the premium, paid at spot, is unchanged.
            from analytics.pnl_currency import convert_value
            variant.payoff_at_target_pct = convert_value(variant.payoff_at_target_pct, target, spot, "base", "quote")
            variant.rr_at_target = net_rr_at_target(variant.payoff_at_target_pct, variant.net_premium_pct,
                                                    variant.is_zero_cost)
        terms = (variant.resolved_contract.expiry_terms if variant.resolved_contract is not None
                 else variant_terms(structure_id, variant.strikes, is_call, variant.wing_ratio))
        variant.breakevens, variant.breakeven_has_zero_region = expiry_breakevens(
            terms, variant.net_premium_pct,
            barrier=variant.barrier if structure_id == "european_rko" else None,
            is_call=is_call, digital=structure_id == "european_digital",
            digital_payout=variant.payout_ccy, quote_spot=spot if quote_basis else None,
        )
        roots = variant.breakevens
        variant.breakeven = roots[0] if roots is not None and len(roots) == 1 and not variant.breakeven_has_zero_region else None

    if sizing_spec is not None and sizing_spec.method == "kelly" and sizing_spec.has_distribution():
        _size_variants_kelly(result, structure_id, is_call, spot, r_f, T, sizing_spec, linear_notional,
                             r_d=r_d, pnl_basis=getattr(ms, "pnl_basis", "base"))
    elif loss_budget is not None and loss_budget > 0:
        for pv in result:
            _size_variant(pv, loss_budget, linear_notional)

    for variant in result:
        if variant.sizing_trace is None:
            variant.sizing_trace = SizingTrace(
                status="unavailable", effective_method=None,
                reason="No positive sizing budget or usable Kelly distribution supplied",
                reference_capital=linear_notional, notional_cap=10.0 * linear_notional,
                requested_method=sizing_spec.method if sizing_spec is not None else "fixed_loss",
                loss_budget=loss_budget,
            )
        if sizing_spec is not None and sizing_spec.method == "kelly" and not sizing_spec.has_distribution():
            variant.sizing_trace = replace(
                variant.sizing_trace, requested_method="kelly",
                fallback_reason="No stated Kelly distribution supplied",
            )
        variant.can_lose_beyond_premium = _construction_loss(
            structure_id, variant, is_call, declarations.get(variant.variant_label), warnings)
        variant.economics = compute_trade_economics(
            variant, structure_id, ms, target=target, is_call=is_call,
            loss_budget=loss_budget, stop_price=stop_price, surface=smile,
            evaluation_days=evaluation_days,
        )
    from knowledge_engine.preference_policy import preference_exclusion_reason

    eligible = []
    for variant in result:
        reason = preference_exclusion_reason(structure_id, variant, structure_constraint)
        if reason is None:
            eligible.append(variant)
        elif warnings is not None:
            warnings.append(f"{variant.variant_label}: {reason}")
    return eligible


def _product_variants(ms, family, definitions, target, is_call, smile, *, stop_price=None):
    """Compatibility envelope around the one authoritative product entry price."""
    from analytics.product_pricer import InvalidButterflyWing, build_structure, price

    result = []
    for definition in definitions:
        if family in ("1x1.5_spread", "1x2_spread", "1x2x1_spread", "ratio_spread") and not (
            ("long_delta" in definition or "long_strike" in definition)
            and ("short_delta" in definition or "short_strike" in definition)
        ):
            if target is None:
                continue
            vol_sqrt_t = ms.vol * math.sqrt(ms.T)
            target_z = abs(math.log(target / ms.fwd) / vol_sqrt_t) if vol_sqrt_t > 0 else 0.0
            if target_z < definition.get("min_target_z", 0.0):
                continue
        structure = build_structure(family, definition, is_call)
        if structure is None:
            raise ValueError(f"Unsupported construction for migrated family {family}")
        try:
            product = price(structure, ms, target=target, smile=smile, stop_price=stop_price)
        except InvalidButterflyWing:
            # Preserve the catalogue's existing invalid-wing exclusion.
            continue
        result.append(PricedVariant(
            variant_label=product.variant_label, strikes=product.strikes,
            barrier=product.barrier, net_premium_pct=product.net_premium_pct,
            breakeven=product.breakeven, payoff_at_target_pct=product.payoff_at_target_pct,
            rr_at_target=product.rr_at_target, max_loss_pct=product.max_loss_pct,
            wing_ratio=product.wing_ratio, is_zero_cost=product.is_zero_cost,
            breakevens=product.breakevens, breakeven_has_zero_region=product.breakeven_has_zero_region,
            resolved_contract=product.resolved_contract, product_price=product,
        ))
    return result


def _construction_loss(structure_id, variant, is_call, declared, warnings) -> bool | None:
    """Can this construction lose beyond its premium? Derived from its actual legs (so a
    strike-specified request is classified like a menu one); the catalog declaration, where
    one matches, is a cross-check — a disagreement is unknown and noted, never resolved."""
    terms = (variant.resolved_contract.expiry_terms if variant.resolved_contract is not None
             else variant_terms(structure_id, list(variant.strikes or []), is_call, variant.wing_ratio))
    derived = leg_risk(terms) if terms else None
    if structure_id == "seagull" and variant.wing_ratio is not None and variant.wing_ratio <= 0:
        declared = None   # no wing sold: the catalog's generic seagull flag does not apply
    result = reconcile(declared, derived.can_lose_beyond_premium if derived else None)
    if result is None and declared is not None and derived is not None and warnings is not None:
        warnings.append(
            f"variant '{variant.variant_label}': catalog says can lose beyond premium = "
            f"{declared}, its legs say {derived.can_lose_beyond_premium} — treated as unknown")
    return result


def _apply_notional(pv: PricedVariant, notional: float) -> None:
    """Populate the base-ccy dollar fields linearly from a sized notional."""
    pv.structure_notional = notional
    pv.net_premium_ccy = pv.net_premium_pct * notional
    pv.max_loss_ccy = pv.max_loss_pct * notional if pv.max_loss_pct is not None else None
    if pv.payoff_at_target_pct is not None:
        pv.payoff_at_target_ccy = pv.payoff_at_target_pct * notional


def _size_variants_kelly(
    result: list[PricedVariant],
    structure_id: str,
    is_call: bool,
    spot: float,
    r_f: float,
    T: float,
    sizing_spec: "SizingSpec",
    linear_notional: float,
    *,
    r_d: float | None = None,
    pnl_basis: str = "base",
) -> None:
    """Kelly sizing: N = min(λ · x* · W, cap) per variant, x* from the PM distribution.

    Per-notional P&L `π(S) = DF_f·payoff(S) − net_premium` is integrated against the
    distribution; the payoff comes from the engine-layer bridge. Unsupported families
    (bridge raises) are left unsized rather than crashing the run.

    With P&L counted in the quote ccy (``pnl_basis="quote"``) the growth is measured in quote
    currency: `π(S) = DF_d·payoff(S)·S/spot − net_premium` (the base payoff is worth S quote units per
    base unit at expiry, discounted at the quote rate), so W and the log-utility are in quote terms."""
    import numpy as np
    from analytics.payoffs import base_ccy_payoff_for_trade_rec
    from analytics.sizing import kelly_fraction_per_notional, per_notional_pnl

    probs = np.asarray(sizing_spec.kelly_probs, dtype=float)
    bins = np.asarray(sizing_spec.kelly_bins, dtype=float)
    quote_basis = pnl_basis == "quote"
    if quote_basis and r_d is None:
        raise ValueError("quote-ccy Kelly needs the quote rate r_d")
    df = math.exp(-(r_d if quote_basis else r_f) * T)
    to_basis = (bins / spot) if quote_basis else 1.0
    cap = 10.0 * linear_notional
    for pv in result:
        try:
            payoff = base_ccy_payoff_for_trade_rec(
                structure_id, strikes=pv.strikes, barrier=pv.barrier,
                is_call=is_call, entry_spot=spot, wing_ratio=pv.wing_ratio,
                resolved_contract=pv.resolved_contract, payout_ccy=pv.payout_ccy,
            )
            pnl = per_notional_pnl(payoff(bins) * to_basis, pv.net_premium_pct, discount_factor=df)
            x_star = kelly_fraction_per_notional(probs, pnl)
            pv.kelly_fraction = x_star
            n = min(sizing_spec.kelly_lambda * x_star * sizing_spec.bankroll, cap)
            pv.capped = n >= cap * (1.0 - 1e-12)
            _apply_notional(pv, n)
            valid_distribution = probs.size > 0 and probs.size == bins.size
            reason = "Fractional Kelly applied to the full-Kelly notional fraction"
            if n == 0:
                reason = "Kelly returned zero allocation; no positive allocation under the supplied inputs"
            if not valid_distribution:
                reason = "Empty or mismatched Kelly distribution; legacy calculation returned zero"
            pv.sizing_trace = SizingTrace(
                status=("unavailable" if not valid_distribution else "zero" if n == 0 else "sized"),
                effective_method="kelly", requested_method="kelly", reason=reason,
                reference_capital=linear_notional, notional_cap=cap, final_notional=n,
                bankroll=sizing_spec.bankroll, kelly_lambda=sizing_spec.kelly_lambda,
                full_kelly_fraction=x_star,
                full_kelly_proxy_exposure=x_star * (pv.max_loss_pct or 0.0),
                uncapped_notional=sizing_spec.kelly_lambda * x_star * sizing_spec.bankroll,
                binding_constraint="notional_cap" if pv.capped else "fractional_kelly",
                distribution_id=distribution_fingerprint(probs, bins),
                distribution_points=int(probs.size),
            )
        except (ValueError, ZeroDivisionError) as error:
            pv.sizing_trace = SizingTrace(
                status="error", effective_method="kelly", requested_method="kelly",
                reason=f"Kelly sizing unavailable ({type(error).__name__}); no fixed-loss fallback applied for this pricing error",
                reference_capital=linear_notional, notional_cap=cap,
                bankroll=sizing_spec.bankroll, kelly_lambda=sizing_spec.kelly_lambda,
            )
            continue  # unsupported family / degenerate — leave unsized


def _size_variant(pv: PricedVariant, loss_budget: float, linear_notional: float = 100.0) -> None:
    """Populate dollar-equivalent fields on a PricedVariant given a loss budget.

    Sizing rule (premium-aware), with the structure's 1x-leg notional
    (``structure_notional``) capped/floored relative to the linear notional:

    - **Net credit** (``net_premium_pct < 0``): premium can't bound the loss, so
      loss-budget division is meaningless. Fix the 1x-leg notional at
      ``10 × linear_notional``.
    - **Net debit / zero-cost** (``net_premium_pct >= 0``): size so max loss
      equals the loss budget (``loss_budget / max_loss_pct``), but **cap** the
      notional at ``10 × linear_notional``. A ~zero max loss (the denominator
      would blow up) lands directly on the cap.

    All other dollar amounts are derived linearly from the resulting notional.
    """
    cap = 10.0 * linear_notional
    wanted = None
    if pv.net_premium_pct < 0:
        notional = cap
        pv.capped = True
        reason = "Net-credit policy fixes notional at 10 times reference capital; budget division is not used"
        constraint = "net_credit_policy"
    elif pv.max_loss_pct is None or pv.max_loss_pct < 1e-9:
        notional = cap
        pv.capped = True
        reason = "Missing or near-zero sizing denominator uses the legacy 10-times-capital cap; not a claim of no risk"
        constraint = "missing_or_near_zero_proxy"
    else:
        wanted = loss_budget / pv.max_loss_pct
        notional = min(wanted, cap)
        pv.capped = wanted > cap
        reason = "Loss budget divided by per-unit sizing loss proxy, subject to the notional cap"
        constraint = "notional_cap" if pv.capped else "loss_budget"
    _apply_notional(pv, notional)
    pv.sizing_trace = SizingTrace(
        status="zero" if notional == 0 else "sized", effective_method="fixed_loss",
        requested_method="fixed_loss", reason=reason, reference_capital=linear_notional,
        notional_cap=cap, final_notional=notional, loss_budget=loss_budget,
        per_unit_loss_proxy=pv.max_loss_pct, uncapped_notional=wanted,
        binding_constraint=constraint,
    )


def _spot_for_forward_today(fwd_today: float, T: float, r_d: float, r_f: float) -> float:
    return fwd_today * math.exp(-(r_d - r_f) * T)


def _spread_strikes_from_deltas(
    F: float,
    vol: float,
    T: float,
    is_call: bool,
    long_delta: float,
    short_delta: float,
) -> tuple[float, float]:
    if is_call:
        return (
            otm_call_strike(F, vol, T, long_delta),
            otm_call_strike(F, vol, T, short_delta),
        )
    return (
        otm_put_strike(F, vol, T, long_delta),
        otm_put_strike(F, vol, T, short_delta),
    )


def _delta_spread_legs(
    F: float,
    T: float,
    is_call: bool,
    long_delta: float,
    short_delta: float,
    vm: _VolModel,
    atmf_legs=(),
) -> tuple[float, float, float, float]:
    """Resolve (K_long, K_short, vol_long, vol_short) for a delta-pair spread.

    Each leg's strike is resolved with that leg's own (delta-pillar) vol, and the
    same vol is returned for pricing — so under a flat vol model the result is
    identical to the legacy ATM-vol path.
    """
    k_long, v_long = vm.resolve_leg(long_delta, is_call, T, atmf=0 in atmf_legs)
    k_short, v_short = vm.resolve_leg(short_delta, is_call, T, atmf=1 in atmf_legs)
    return k_long, k_short, v_long, v_short


def _variant_leg(
    v: dict, delta_key: str, strike_key: str, F: float, T: float, is_call: bool, vm: _VolModel,
) -> tuple[float, float]:
    """(strike, vol) for one variant leg: an absolute strike under ``strike_key`` (a
    PM-named strike) priced at its own strike vol, else a delta under ``delta_key``
    placed on the smile at its delta-pillar vol (the curated-menu path, unchanged)."""
    if strike_key in v:
        K = v[strike_key]
        return K, vm.at_strike(K)
    index = {"delta": 0, "long_delta": 0, "short_delta": 1,
             "spread_long": 0, "spread_short": 1, "wing_delta": 2, "barrier": 1}[delta_key]
    return vm.resolve_leg(v[delta_key], is_call, T, atmf=index in v.get("atmf_legs", ()))


def _resolve_ratio_spread_strikes(
    variant: dict,
    *,
    F: float,
    vol: float,
    T: float,
    vol_sqrtT: float,
    is_call: bool,
    target: float | None,
    vm: _VolModel,
) -> tuple[float, float, float, float] | None:
    """Resolve (K1, K2, vol1, vol2) for a ratio-spread variant.

    Supports target-anchored variants (`long_type`) and delta-pair variants
    (`long_delta` / `short_delta`) that mirror the 1x1 spread family. Strike-
    defined legs (ATMF / half-sigma / target) take vol_at_strike; delta-defined
    legs take their delta-pillar vol.
    """
    if ("long_delta" in variant or "long_strike" in variant) and (
        "short_delta" in variant or "short_strike" in variant
    ):
        K1, v1 = _variant_leg(variant, "long_delta", "long_strike", F, T, is_call, vm)
        K2, v2 = _variant_leg(variant, "short_delta", "short_strike", F, T, is_call, vm)
        return K1, K2, v1, v2

    if target is None:
        return None

    target_z = abs(math.log(target / F) / vol_sqrtT) if vol_sqrtT > 0 else 0.0
    if target_z < variant.get("min_target_z", 0.0):
        return None

    if variant["long_type"] == "atmf":
        K1 = F
    else:  # half_sigma toward target
        K1 = F * math.exp(0.5 * vol_sqrtT) if is_call else F * math.exp(-0.5 * vol_sqrtT)

    return K1, target, vm.at_strike(K1), vm.at_strike(target)


def _today_package_value_pct(
    *,
    structure_id: str,
    strikes: list[float],
    fwd_today: float,
    T: float,
    vol: float,
    r_d: float,
    r_f: float,
    spot: float,
    is_call: bool,
    wing_ratio: float | None = None,
    surface: object | None = None,
) -> float:
    scenario_spot = _spot_for_forward_today(fwd_today, T, r_d, r_f)

    # Sticky-delta per-leg vol: the package is valued at the stressed forward
    # (fwd_today), so each fixed strike is re-deltaed there and picks up the
    # surface's skew. Flat/None surface → every leg uses `vol` (byte-identical).
    if surface is not None:
        from analytics.vol_surface import smile_skew_spread
        h_days = max(round(T * 365), 1)

        def lv(strike: float) -> float:
            return max(vol + smile_skew_spread(surface, strike, fwd_today, h_days), 0.01)
    else:
        def lv(strike: float) -> float:
            return vol

    if structure_id == "1x1.5_spread":
        if is_call:
            raw = call_mtm(scenario_spot, strikes[0], T, lv(strikes[0]), r_d, r_f) - 1.5 * call_mtm(scenario_spot, strikes[1], T, lv(strikes[1]), r_d, r_f)
        else:
            raw = put_mtm(scenario_spot, strikes[0], T, lv(strikes[0]), r_d, r_f) - 1.5 * put_mtm(scenario_spot, strikes[1], T, lv(strikes[1]), r_d, r_f)
    elif structure_id == "1x2_spread":
        if is_call:
            raw = call_mtm(scenario_spot, strikes[0], T, lv(strikes[0]), r_d, r_f) - 2.0 * call_mtm(scenario_spot, strikes[1], T, lv(strikes[1]), r_d, r_f)
        else:
            raw = put_mtm(scenario_spot, strikes[0], T, lv(strikes[0]), r_d, r_f) - 2.0 * put_mtm(scenario_spot, strikes[1], T, lv(strikes[1]), r_d, r_f)
    elif structure_id == "seagull":
        ratio = wing_ratio or 0.0
        if is_call:
            spread = call_mtm(scenario_spot, strikes[0], T, lv(strikes[0]), r_d, r_f) - call_mtm(scenario_spot, strikes[1], T, lv(strikes[1]), r_d, r_f)
            wing = put_mtm(scenario_spot, strikes[2], T, lv(strikes[2]), r_d, r_f)
        else:
            spread = put_mtm(scenario_spot, strikes[0], T, lv(strikes[0]), r_d, r_f) - put_mtm(scenario_spot, strikes[1], T, lv(strikes[1]), r_d, r_f)
            wing = call_mtm(scenario_spot, strikes[2], T, lv(strikes[2]), r_d, r_f)
        raw = spread - ratio * wing
    else:
        raise ValueError(f"Unsupported structure for today-value helper: {structure_id}")
    return abs(raw) / spot


# ---------------------------------------------------------------------------
# Vanilla
# ---------------------------------------------------------------------------

def _vanilla(
    variants, F, vol, T, DF, r_d, r_f, spot, vol_sqrtT, is_call, target, vm
) -> list[PricedVariant]:
    result = []
    for v in variants:
        K, leg_vol = _variant_leg(v, "delta", "strike", F, T, is_call, vm)
        if is_call:
            prem = black76_call(F, K, T, leg_vol, DF)
        else:
            prem = black76_put(F, K, T, leg_vol, DF)

        prem_pct = prem / spot
        payoff_pct, rr = None, None
        if target is not None:
            raw = max(target - K, 0.0) if is_call else max(K - target, 0.0)
            payoff_pct = raw / target
            rr = net_rr_at_target(payoff_pct, prem_pct)

        result.append(PricedVariant(
            variant_label=v["label"],
            strikes=[K],
            barrier=None,
            net_premium_pct=prem_pct,
            breakeven=None,
            payoff_at_target_pct=payoff_pct,
            rr_at_target=rr,
            max_loss_pct=prem_pct,
            wing_ratio=None,
            is_zero_cost=False,
        ))
    return result


# ---------------------------------------------------------------------------
# 1x1 Spread
# ---------------------------------------------------------------------------

def _spread(
    variants, F, vol, T, DF, r_d, r_f, spot, vol_sqrtT, is_call, target, vm
) -> list[PricedVariant]:
    result = []
    for v in variants:
        K_long, v_long = _variant_leg(v, "long_delta", "long_strike", F, T, is_call, vm)
        K_short, v_short = _variant_leg(v, "short_delta", "short_strike", F, T, is_call, vm)
        if is_call:
            prem_long  = black76_call(F, K_long,  T, v_long,  DF)
            prem_short = black76_call(F, K_short, T, v_short, DF)
        else:
            prem_long  = black76_put(F, K_long,  T, v_long,  DF)
            prem_short = black76_put(F, K_short, T, v_short, DF)

        net_prem = prem_long - prem_short
        prem_pct = net_prem / spot

        if is_call:
            max_payoff = K_short - K_long   # capped upside
        else:
            max_payoff = K_long - K_short

        payoff_pct, rr = None, None
        if target is not None:
            if is_call:
                raw = min(max(target - K_long, 0.0), max_payoff)
            else:
                raw = min(max(K_long - target, 0.0), max_payoff)
            payoff_pct = raw / target
            rr = net_rr_at_target(payoff_pct, prem_pct)

        result.append(PricedVariant(
            variant_label=v["label"],
            strikes=[K_long, K_short],
            barrier=None,
            net_premium_pct=prem_pct,
            breakeven=None,
            payoff_at_target_pct=payoff_pct,
            rr_at_target=rr,
            max_loss_pct=prem_pct,
            wing_ratio=None,
            is_zero_cost=False,
        ))
    return result


# ---------------------------------------------------------------------------
# 1x1.5 Spread  (long 1 × long leg, short 1.5 × short leg)
# ---------------------------------------------------------------------------

def _1x1p5(
    variants, F, vol, T, DF, r_d, r_f, spot, vol_sqrtT, is_call, target, vm
) -> list[PricedVariant]:
    """Price 1x1.5 ratio spreads from target-based or delta-pair variants."""
    result = []
    for v in variants:
        resolved = _resolve_ratio_spread_strikes(
            v, F=F, vol=vol, T=T, vol_sqrtT=vol_sqrtT, is_call=is_call, target=target, vm=vm
        )
        if resolved is None:
            continue
        K1, K2, v1, v2 = resolved

        if is_call:
            prem1 = black76_call(F, K1, T, v1, DF)
            prem2 = black76_call(F, K2, T, v2, DF)
        else:
            prem1 = black76_put(F, K1, T, v1, DF)
            prem2 = black76_put(F, K2, T, v2, DF)

        net_prem = prem1 - 1.5 * prem2
        prem_pct = net_prem / spot
        is_zero_cost = abs(net_prem) < 0.0001 * spot

        payoff_pct = None
        if target is not None:
            gross_at_target = ((max(target - K1, 0.0) - 1.5 * max(target - K2, 0.0)) if is_call
                               else (max(K1 - target, 0.0) - 1.5 * max(K2 - target, 0.0)))
            payoff_pct = gross_at_target / target
        rr = net_rr_at_target(payoff_pct, prem_pct, is_zero_cost)

        # Max loss = net premium paid (the open tail beyond the short strike is not
        # capitalised into the sizing max-loss). Drives the notional via _size_variant.
        max_loss_pct = abs(prem_pct)

        result.append(PricedVariant(
            variant_label=v["label"],
            strikes=[K1, K2],
            barrier=None,
            net_premium_pct=prem_pct,
            breakeven=None,
            payoff_at_target_pct=payoff_pct,
            rr_at_target=rr,
            max_loss_pct=max_loss_pct,
            wing_ratio=None,
            is_zero_cost=is_zero_cost,
        ))
    return result


# 1x2 Spread  (long 1 × long leg, short 2 × short leg)
# ---------------------------------------------------------------------------

def _1x2(
    variants, F, vol, T, DF, r_d, r_f, spot, vol_sqrtT, is_call, target, vm
) -> list[PricedVariant]:
    result = []
    for v in variants:
        resolved = _resolve_ratio_spread_strikes(
            v, F=F, vol=vol, T=T, vol_sqrtT=vol_sqrtT, is_call=is_call, target=target, vm=vm
        )
        if resolved is None:
            continue
        K1, K2, v1, v2 = resolved

        if is_call:
            prem1 = black76_call(F, K1, T, v1, DF)
            prem2 = black76_call(F, K2, T, v2, DF)
        else:
            prem1 = black76_put(F, K1, T, v1, DF)
            prem2 = black76_put(F, K2, T, v2, DF)

        net_prem = prem1 - 2.0 * prem2
        prem_pct = net_prem / spot
        is_zero_cost = abs(net_prem) < 0.0001 * spot

        payoff_pct = None
        if target is not None:
            gross_at_target = ((max(target - K1, 0.0) - 2.0 * max(target - K2, 0.0)) if is_call
                               else (max(K1 - target, 0.0) - 2.0 * max(K2 - target, 0.0)))
            payoff_pct = gross_at_target / target
        rr = net_rr_at_target(payoff_pct, prem_pct, is_zero_cost)

        # Max loss = net premium paid (open tail beyond the short strike not capitalised).
        max_loss_pct = abs(prem_pct)

        result.append(PricedVariant(
            variant_label=v["label"],
            strikes=[K1, K2],
            barrier=None,
            net_premium_pct=prem_pct,
            breakeven=None,
            payoff_at_target_pct=payoff_pct,
            rr_at_target=rr,
            max_loss_pct=max_loss_pct,
            wing_ratio=None,
            is_zero_cost=is_zero_cost,
        ))
    return result


# ---------------------------------------------------------------------------
# 1x2x1  (butterfly: the 1x2 with a long wing that caps the open tail)
# ---------------------------------------------------------------------------

def _1x2x1(
    variants, F, vol, T, DF, r_d, r_f, spot, vol_sqrtT, is_call, target, vm
) -> list[PricedVariant]:
    """Butterfly built from the 1x2's two strikes plus an equidistant long wing.

    Strikes: long 1× K1, short 2× K2, long 1× K3 with K3 = 2·K2 − K1 (so the
    strike spacing is symmetric: K3−K2 = K2−K1). The third long leg caps the
    1x2's open tail beyond K2, so max loss = net premium paid (a long butterfly's
    expiry payoff is non-negative). K1/K2 come from the same resolver the 1x2
    uses, so every 1x2 variant has a matching 1x2x1.
    """
    result = []
    for v in variants:
        resolved = _resolve_ratio_spread_strikes(
            v, F=F, vol=vol, T=T, vol_sqrtT=vol_sqrtT, is_call=is_call, target=target, vm=vm
        )
        if resolved is None:
            continue
        K1, K2, v1, v2 = resolved
        K3 = 2.0 * K2 - K1          # equidistant long wing
        if K3 <= 0:
            continue
        v3 = vm.at_strike(K3)

        if is_call:
            prem1 = black76_call(F, K1, T, v1, DF)
            prem2 = black76_call(F, K2, T, v2, DF)
            prem3 = black76_call(F, K3, T, v3, DF)
        else:
            prem1 = black76_put(F, K1, T, v1, DF)
            prem2 = black76_put(F, K2, T, v2, DF)
            prem3 = black76_put(F, K3, T, v3, DF)

        net_prem = prem1 - 2.0 * prem2 + prem3
        prem_pct = net_prem / spot
        is_zero_cost = abs(net_prem) < 0.0001 * spot

        payoff_pct = None
        if target is not None:
            if is_call:
                gross = (max(target - K1, 0.0) - 2.0 * max(target - K2, 0.0)
                         + max(target - K3, 0.0))
            else:
                gross = (max(K1 - target, 0.0) - 2.0 * max(K2 - target, 0.0)
                         + max(K3 - target, 0.0))
            payoff_pct = gross / target
        rr = net_rr_at_target(payoff_pct, prem_pct, is_zero_cost)

        # Long butterfly: expiry payoff is non-negative, so max loss = net premium
        # paid (the wing caps the 1x2's open tail). Clamp at 0 for a (rare) credit.
        max_loss_pct = max(prem_pct, 0.0)

        result.append(PricedVariant(
            variant_label=v["label"],
            strikes=[K1, K2, K3],
            barrier=None,
            net_premium_pct=prem_pct,
            breakeven=None,
            payoff_at_target_pct=payoff_pct,
            rr_at_target=rr,
            max_loss_pct=max_loss_pct,
            wing_ratio=None,
            is_zero_cost=is_zero_cost,
        ))
    return result


# ---------------------------------------------------------------------------
# Seagull  (spread + zero-cost OTM wing on opposite side)
# ---------------------------------------------------------------------------

def _seagull(
    variants, F, vol, T, DF, r_d, r_f, spot, vol_sqrtT, is_call, target, stop_price, vm
) -> list[PricedVariant]:
    result = []
    for v in variants:
        # Spread legs in the view direction; wing on the opposite side.
        K1, v1 = _variant_leg(v, "spread_long", "spread_long_strike", F, T, is_call, vm)
        K2, v2 = _variant_leg(v, "spread_short", "spread_short_strike", F, T, is_call, vm)
        K3, v3 = _variant_leg(v, "wing_delta", "wing_strike", F, T, not is_call, vm)

        if is_call:
            prem1 = black76_call(F, K1, T, v1, DF)   # long call (lower K)
            prem2 = black76_call(F, K2, T, v2, DF)   # short call (higher K)
            prem3 = black76_put(F, K3, T, v3, DF)    # wing: OTM put (opposite direction)
        else:
            prem1 = black76_put(F, K1, T, v1, DF)    # long put (higher K)
            prem2 = black76_put(F, K2, T, v2, DF)    # short put (lower K)
            prem3 = black76_call(F, K3, T, v3, DF)   # wing: OTM call (opposite direction)

        spread_cost = prem1 - prem2
        wing_ratio = (spread_cost / prem3) if prem3 > 1e-8 else 0.0

        if stop_price is not None:
            max_loss = _today_package_value_pct(
                structure_id="seagull",
                strikes=[K1, K2, K3],
                fwd_today=stop_price,
                T=T,
                vol=vol,
                r_d=r_d,
                r_f=r_f,
                spot=spot,
                is_call=is_call,
                wing_ratio=wing_ratio,
                surface=vm.surface,
            )
        else:
            max_loss = 0.0

        payoff_pct = None
        if target is not None:
            if is_call:
                # Spread payoff
                sp_payoff = min(max(target - K1, 0.0), K2 - K1)
                # Wing payoff: short put expires worthless if target > K3 (bull view, K3 < fwd)
                wing_payoff = -max(K3 - target, 0.0) * wing_ratio if target < K3 else 0.0
            else:
                sp_payoff = min(max(K1 - target, 0.0), K1 - K2)
                wing_payoff = -max(target - K3, 0.0) * wing_ratio if target > K3 else 0.0
            payoff_pct = (sp_payoff + wing_payoff) / target

        result.append(PricedVariant(
            variant_label=v["label"],
            strikes=[K1, K2, K3],
            barrier=None,
            net_premium_pct=0.0,
            breakeven=None,
            payoff_at_target_pct=payoff_pct,
            rr_at_target=None,
            max_loss_pct=max_loss,
            wing_ratio=wing_ratio,
            is_zero_cost=True,
        ))
    return result


# ---------------------------------------------------------------------------
# European digital — recommended as a BASE-CCY (e.g. USD) cash-or-nothing trade
# ---------------------------------------------------------------------------

def _digital(
    variants, F, vol, T, DF, r_d, r_f, spot, vol_sqrtT, is_call, target, vm, warnings=None
) -> list[PricedVariant]:
    """European digital as a base-ccy cash-or-nothing structure.

    As a recommended trade the digital pays a FIXED 1 unit of base ccy (e.g. USD)
    if it finishes in the money, so the premium is a base-ccy % and the payoff at
    target is exactly **100%** — not spot/target. (The pricing module's quote-cash
    `digital_call/put` are unchanged; only this structure-level treatment differs.)

    Built from the asset-or-nothing identity, so it reprices in base-ccy terms and
    inherits the smile + SmileArbitrageError guard from the quote-cash digital leg:
        AON_call = call(K) + K·digital_call(payout=1 quote)   → /spot = USD digital call
        AON_put  = K·digital_put(payout=1 quote) − put(K)     → /spot = USD digital put
    Flat surface → vol_fn is None and every leg collapses to the scalar `vol`.
    """
    result = []
    vol_fn = vm.at_strike if vm.surface is not None else None

    def premium_quote_payout(K: float) -> float:
        """Quote-ccy cash-or-nothing: premium per unit of QUOTE payout (the quote-cash digital itself)."""
        if is_call:
            return digital_call(spot, K, T, vol, r_d, r_f, payout=1.0, vol_fn=vol_fn)
        return digital_put(spot, K, T, vol, r_d, r_f, payout=1.0, vol_fn=vol_fn)

    def premium_usd(K: float) -> float:
        """Base-ccy (USD) cash-or-nothing premium as a fraction of base notional."""
        sig = vol_fn(K) if vol_fn is not None else vol
        if is_call:
            aon = (call_value(spot, K, T, sig, r_d, r_f)
                   + K * digital_call(spot, K, T, vol, r_d, r_f, payout=1.0, vol_fn=vol_fn))
        else:
            aon = (K * digital_put(spot, K, T, vol, r_d, r_f, payout=1.0, vol_fn=vol_fn)
                   - put_value(spot, K, T, sig, r_d, r_f))
        return aon / spot

    for v in variants:
        # A digital paying the QUOTE ccy is a different product: K quote units per unit base notional
        # (a quote payout of N·K). Its premium, as a fraction of base notional, is K·digital(K)/spot.
        quote_pays = v.get("payout_ccy", "base") == "quote"
        if "strike" in v:
            # A strike the PM named: price it as given (no solve).
            K = float(v["strike"])
            try:
                prem_pct = K * premium_quote_payout(K) / spot if quote_pays else premium_usd(K)
            except SmileArbitrageError as e:
                if warnings is not None:
                    warnings.append(f"variant '{v['label']}' not priced — {e}")
                continue
            result.append(_digital_variant(v["label"], K, prem_pct, target, is_call,
                                           payout_ccy="quote" if quote_pays else "base"))
            continue

        tgt_pct = v["target_prem_pct"]  # target premium, a fraction of the payout (in its own currency)

        # Bisect for K so the base-ccy premium ≈ tgt_pct. Bracket symmetrically
        # around the FORWARD (the digital's risk-neutral centre), not spot: on a
        # high-carry pair the forward sits far from spot, so a 10–30% strike can
        # land between spot and the forward (downside *to the forward*). Spot-
        # anchored bounds would clip those strikes and rail every variant to the
        # boundary. The span covers premium ≈ 0 → ≈ DF on either side, and the
        # (monotonic) bisection finds the strike. Symmetric for calls and puts.
        span = math.exp(4.0 * vol_sqrtT)
        K_lo, K_hi = F / span, F * span

        # Smile arbitrage anywhere across the strike search makes the digital
        # unreliable — drop the variant rather than emit a bogus mark.
        try:
            if quote_pays:
                K = _bisect_digital_usd(premium_quote_payout, K_lo, K_hi, tgt_pct, is_call)
                prem_pct = K * premium_quote_payout(K) / spot
            else:
                K = _bisect_digital_usd(premium_usd, K_lo, K_hi, tgt_pct, is_call)
                prem_pct = premium_usd(K)
        except SmileArbitrageError as e:
            if warnings is not None:
                warnings.append(f"variant '{v['label']}' not priced — {e}")
            continue

        result.append(_digital_variant(v["label"], K, prem_pct, target, is_call,
                                       payout_ccy="quote" if quote_pays else "base"))
    return result


def _digital_variant(label, K, prem_pct, target, is_call, payout_ccy="base") -> PricedVariant:
    payoff_pct, rr = None, None
    if target is not None:
        itm = (target > K) if is_call else (target < K)
        # Fixed base-ccy payout → payoff at target is exactly 100% in the money, else 0. A quote-ccy
        # payout of K per unit notional is worth K/target base units at the target.
        if payout_ccy == "quote":
            payoff_pct = K / target if itm else 0.0
        else:
            payoff_pct = 1.0 if itm else 0.0
        rr = net_rr_at_target(payoff_pct, prem_pct)
    return PricedVariant(
        variant_label=label,
        strikes=[K],
        barrier=None,
        net_premium_pct=prem_pct,
        breakeven=None,
        payoff_at_target_pct=payoff_pct,
        rr_at_target=rr,
        max_loss_pct=prem_pct,
        wing_ratio=None,
        is_zero_cost=False,
        payout_ccy=payout_ccy,
    )


# ---------------------------------------------------------------------------
# Digital + RKO  (barrier at barrier_sigmas × σ√T from forward)
# ---------------------------------------------------------------------------

def _digital_rko(
    variants, F, vol, T, DF, r_d, r_f, spot, vol_sqrtT, is_call, target
) -> list[PricedVariant]:
    result = []
    fn_price = digital_rko_call if is_call else digital_rko_put

    for v in variants:
        tgt_pct = v["target_prem_pct"]
        b_sigmas = v.get("barrier_sigmas", 2.0)
        target_prem = tgt_pct * spot

        if is_call:
            barrier = F * math.exp(b_sigmas * vol_sqrtT)
            K_lo = spot * 1.001
            K_hi = barrier * 0.9999
        else:
            barrier = F * math.exp(-b_sigmas * vol_sqrtT)
            K_lo = barrier * 1.0001
            K_hi = spot * 0.999

        K = _bisect_strike_rko(fn_price, spot, K_lo, K_hi, barrier, T, vol, r_d, r_f, target_prem, is_call)

        prem = fn_price(spot, K, barrier, T, vol, r_d, r_f, payout=spot)
        prem_pct = prem / spot

        payoff_pct, rr = None, None
        if target is not None:
            itm = (target > K) if is_call else (target < K)
            not_ko = (target < barrier) if is_call else (target > barrier)
            if itm and not_ko:
                # Fixed quote-ccy payout of entry spot → base ccy = spot/target.
                payoff_pct = spot / target
                rr = net_rr_at_target(payoff_pct, prem_pct)
            else:
                payoff_pct = 0.0
                rr = net_rr_at_target(payoff_pct, prem_pct)

        result.append(PricedVariant(
            variant_label=v["label"],
            strikes=[K],
            barrier=barrier,
            net_premium_pct=prem_pct,
            breakeven=None,
            payoff_at_target_pct=payoff_pct,
            rr_at_target=rr,
            max_loss_pct=prem_pct,
            wing_ratio=None,
            is_zero_cost=False,
        ))
    return result


# ---------------------------------------------------------------------------
# European reverse knock-out  (expiry-only KO at delta-defined barrier)
# ---------------------------------------------------------------------------

def _european_rko(
    variants, F, vol, T, DF, r_d, r_f, spot, vol_sqrtT, is_call, target, vm, warnings=None
) -> list[PricedVariant]:
    if target is None:
        return []

    fn_price = european_rko_call if is_call else european_rko_put
    # Smile seam: price each leg at its own strike vol. Flat surface → vol_fn is
    # None and every leg collapses to the scalar `vol`, reproducing the legacy
    # flat price byte-for-byte.
    vol_fn = vm.at_strike if vm.surface is not None else None
    result = []

    for v in variants:
        # Both legs are delta-defined: the long strike at long_delta and the KO
        # barrier at the (further-OTM) barrier delta. Each strike is placed at
        # its own delta-pillar vol (matching the spread family); flat surface →
        # at_delta returns the scalar vol so placement is unchanged.
        K, _ = _variant_leg(v, "long_delta", "long_strike", F, T, is_call, vm)
        barrier, _ = _variant_leg(v, "barrier", "barrier_strike", F, T, is_call, vm)

        # The digital strip can hit a smile arbitrage → drop the variant.
        try:
            prem = fn_price(spot, K, barrier, T, vol, r_d, r_f, vol_fn=vol_fn)
        except SmileArbitrageError as e:
            if warnings is not None:
                warnings.append(f"variant '{v['label']}' not priced — {e}")
            continue
        prem_pct = prem / spot

        payoff_pct, rr = None, None
        raw = max(target - K, 0.0) if is_call else max(K - target, 0.0)
        not_ko = (target < barrier) if is_call else (target > barrier)
        if raw > 0.0 and not_ko:
            payoff_pct = raw / target
            rr = net_rr_at_target(payoff_pct, prem_pct)
        else:
            payoff_pct = 0.0
            rr = net_rr_at_target(payoff_pct, prem_pct)

        result.append(PricedVariant(
            variant_label=v["label"],
            strikes=[K, barrier],
            barrier=barrier,
            net_premium_pct=prem_pct,
            breakeven=None,
            payoff_at_target_pct=payoff_pct,
            rr_at_target=rr,
            max_loss_pct=prem_pct,
            wing_ratio=None,
            is_zero_cost=False,
        ))
    return result


# ---------------------------------------------------------------------------
# Bisection helpers
# ---------------------------------------------------------------------------

def _bisect_digital_usd(premium_fn, K_lo, K_hi, tgt_pct, is_call, tol=1e-6) -> float:
    """Solve for the strike whose base-ccy digital premium ≈ tgt_pct.

    `premium_fn(K)` returns the base-ccy premium (fraction of notional). For a
    call it decreases as K rises; for a put it increases as K rises toward spot.
    May raise SmileArbitrageError (propagated to the caller to drop the variant).
    """
    for _ in range(60):
        K_mid = 0.5 * (K_lo + K_hi)
        val = premium_fn(K_mid)
        if abs(val - tgt_pct) < tol:
            return K_mid
        if is_call:
            if val > tgt_pct:
                K_lo = K_mid   # premium too high → push strike further OTM (higher)
            else:
                K_hi = K_mid
        else:
            if val > tgt_pct:
                K_hi = K_mid   # put premium too high → push strike further OTM (lower)
            else:
                K_lo = K_mid
    return 0.5 * (K_lo + K_hi)


def _bisect_strike(fn, spot, K_lo, K_hi, T, vol, r_d, r_f, target_prem, is_call, tol=1e-6, vol_fn=None) -> float:
    for _ in range(60):
        K_mid = 0.5 * (K_lo + K_hi)
        val = fn(spot, K_mid, T, vol, r_d, r_f, payout=spot, vol_fn=vol_fn)
        if abs(val - target_prem) < tol * spot:
            return K_mid
        # For calls: price decreases as K increases; for puts: price increases as K decreases
        if is_call:
            if val > target_prem:
                K_lo = K_mid   # need higher K
            else:
                K_hi = K_mid
        else:
            if val > target_prem:
                K_hi = K_mid   # for puts, price increases as K decreases
            else:
                K_lo = K_mid
    return 0.5 * (K_lo + K_hi)


def _bisect_strike_rko(fn, spot, K_lo, K_hi, barrier, T, vol, r_d, r_f, target_prem, is_call, tol=1e-6) -> float:
    for _ in range(60):
        K_mid = 0.5 * (K_lo + K_hi)
        val = fn(spot, K_mid, barrier, T, vol, r_d, r_f, payout=spot)
        if abs(val - target_prem) < tol * spot:
            return K_mid
        if is_call:
            if val > target_prem:
                K_lo = K_mid
            else:
                K_hi = K_mid
        else:
            if val > target_prem:
                K_hi = K_mid
            else:
                K_lo = K_mid
    return 0.5 * (K_lo + K_hi)
