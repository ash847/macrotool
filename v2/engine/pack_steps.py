"""The slices of the agent's pack chain V2 needs, without building a ranked pack.

Each function repeats, step for step, what ``agentic/standard_pack.py`` (and
``price_structure.py``, ``comparator.build_comparator_inputs``) does inline,
calling the same engine functions. Those files are not edited (the Streamlit
app runs them); instead ``v2/tests/test_engine_parity.py`` checks that V2's
numbers equal the agent's for the same view, so any drift shows up as a failure.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from analytics.market_state import MarketState
from knowledge_engine.models import TradeView

from agentic.family_registry import FAMILIES, POLICY_DISABLED
from agentic.price_structure import (
    _UNSET,
    PricedStructure,
    PricingUnavailable,
    _implausible_strike,
    _reversed_spread,
    _unavailable_detail,
)
from agentic.standard_pack import target_from_reference
from agentic.structure_request import (
    FAMILY_DISABLED,
    UNKNOWN_FAMILY,
    WRONG_LEG_COUNT,
    StructureRequest,
    StructureRequestError,
    _ratio_variant,
    to_variant_dict,
)

# The 1x2x1 butterfly is priced by the engine (same legs as a 1x2, wing derived as
# K3 = 2·K2 − K1) but is not in the agent's grammar registry. V2 accepts it in typed form.
BUTTERFLY = "1x2x1_spread"


@dataclass(frozen=True)
class MarketSetup:
    market_state: MarketState
    surface: object | None
    target: float | None
    is_call: bool


def market_setup(view: TradeView, ccy) -> MarketSetup:
    """build_pack steps 1–3: forward, ATM vol, vol surface, MarketState."""
    from analytics.distributions import interpolate_atm_vol
    from analytics.market_state import compute_market_state
    from analytics.pnl_currency import pnl_basis_for_pair
    from knowledge_engine.loader import load_affinity_scores
    from pricing.forwards import rate_context_for_snapshot

    T = view.horizon_years
    rate_ctx = rate_context_for_snapshot(ccy, T)
    atm_vol = interpolate_atm_vol(ccy, view.horizon_days)
    target = target_from_reference(rate_ctx.forward, view.direction, view.magnitude_pct)
    carry_regime_cuts = load_affinity_scores()["thresholds"]["carry_regime"]
    surface = None
    try:
        from analytics.vol_surface import build_vol_surface
        surface = build_vol_surface(ccy)
    except Exception:
        surface = None
    ms = compute_market_state(
        spot=rate_ctx.spot, fwd=rate_ctx.forward, vol=atm_vol, T=T, r_d=rate_ctx.r_d, r_f=rate_ctx.r_f,
        target=target, direction=view.direction, carry_regime_cuts=carry_regime_cuts, surface=surface,
        pnl_basis=pnl_basis_for_pair(ccy.pair),
    )
    return MarketSetup(ms, surface, target, view.direction == "base_higher")


@dataclass(frozen=True)
class LossBudget:
    stop_pct: float
    stop_price: float
    loss_budget: float


def fixed_loss_budget(ms: MarketState, target: float, is_call: bool, target_rr: float,
                      linear_notional: float) -> LossBudget:
    """As _recommend_ranked: stop% = move/R:R from the forward; budget = capital × stop%."""
    fwd = ms.fwd
    move_pct = abs(target - fwd) / fwd if fwd else 0.0
    if move_pct <= 0:
        raise ValueError("no usable move for comparator")
    stop_pct = move_pct / max(target_rr, 1e-6)
    stop_price = fwd * (1 - stop_pct) if is_call else fwd * (1 + stop_pct)
    return LossBudget(stop_pct, stop_price, linear_notional * stop_pct)


def kelly_sizing_spec(sizing_method, target_rr, kelly_lambda, linear_notional, kelly_probs, kelly_bins):
    """As build_pack: (SizingSpec | None, kelly_fallback). Kelly only on a stated distribution."""
    if sizing_method != "kelly":
        return None, False
    if not (kelly_probs and kelly_bins):
        return None, True
    from analytics.sizing import SizingSpec
    return SizingSpec(method="kelly", target_rr=target_rr, kelly_lambda=kelly_lambda, bankroll=linear_notional,
                      kelly_probs=tuple(kelly_probs), kelly_bins=tuple(kelly_bins)), False


@dataclass(frozen=True)
class ScenarioFrame:
    trade_inputs: dict
    scenarios: list[dict]
    weighter: object


def scenario_frame(ms: MarketState, target: float, preferences) -> ScenarioFrame:
    """As build_comparator_inputs: the scenario grid and the weights (global profile)."""
    from analytics.scenario_generator import generate_scenarios
    from knowledge_engine.scenario_weighter import compute_family_weights

    trade_inputs = {"spot": ms.spot, "forward": ms.fwd, "implied_vol": ms.vol, "tenor_years": ms.T,
                    "target": target, "r_d": ms.r_d, "r_f": ms.r_f, "pnl_basis": ms.pnl_basis}
    weighter = compute_family_weights(ms, primary_objective=preferences.primary_objective,
                                      trade_management=preferences.trade_management, user_email=None)
    return ScenarioFrame(trade_inputs, generate_scenarios(trade_inputs), weighter)


# A gate this far out can never pass: the affinity file uses it to switch a family off ("_dormant", e.g. the
# risk reversal's target_z_abs_min 999). Reported as "not offered", never as "target too close".
_UNREACHABLE_SIGMA = 50.0


def _switched_off(cfg: dict) -> bool:
    return bool(cfg.get("_dormant")) or cfg.get("gates", {}).get("target_z_abs_min", 0.0) >= _UNREACHABLE_SIGMA


def gate_failures(ms: MarketState, structure_constraint: str) -> dict[str, str]:
    """Families the selector gates out, with a public reason code (mirrors structure_scorer._passes_gates)."""
    from knowledge_engine.loader import load_affinity_scores, load_structure_profiles
    from knowledge_engine.structure_scorer import _CONSTRAINT_GATED_STRUCTURES

    profiles, scores = load_structure_profiles(), load_affinity_scores()
    out = {}
    for sid, cfg in scores["structures"].items():
        profile = profiles.get(sid)
        if profile is None or not profile.get("enabled", True):
            continue
        gates = cfg.get("gates", {})
        reason = None
        if _switched_off(cfg):
            reason = "family_disabled"
        elif structure_constraint == "Avoid capped structures" and sid != "vanilla":
            reason = "pm_structure_constraint"
        elif sid in _CONSTRAINT_GATED_STRUCTURES.get(structure_constraint, set()):
            reason = "pm_structure_constraint"
        elif profile.get("requires_target") and ms.target_z is None:
            reason = "target_required"
        elif "target_z_abs_min" in gates and (ms.target_z_spot is None or abs(ms.target_z_spot) < gates["target_z_abs_min"]):
            reason = "target_required" if ms.target_z_spot is None else "target_too_close"
        elif "target_z_abs_max" in gates and (ms.target_z_spot is None or abs(ms.target_z_spot) > gates["target_z_abs_max"]):
            reason = "target_required" if ms.target_z_spot is None else "target_too_far"
        if reason:
            out[sid] = reason
    return out


def _render_leg(leg) -> str:
    """A leg as written in a label. Strikes keep at least two decimals (5.6 → 5.60, 145 → 145.00); the agent's
    own ``render`` (shared with the app) prints them with ``:g``."""
    if leg.kind == "strike":
        text = f"{leg.value:.4f}".rstrip("0")
        whole, _, frac = text.partition(".")
        return f"{whole}.{frac.ljust(2, '0')}"
    return leg.render()


def build_request(family: str, legs, short_ratio: float | None = None) -> StructureRequest:
    """The parser's validation (family policy, leg count, leg kinds) for typed legs."""
    legs = tuple(legs)
    if family == BUTTERFLY:
        arity = (2,)
    else:
        spec = FAMILIES.get(family)
        if spec is None:
            raise StructureRequestError(UNKNOWN_FAMILY, f"unknown family '{family}'")
        if spec.policy == POLICY_DISABLED:
            raise StructureRequestError(FAMILY_DISABLED, f"family '{family}' is disabled")
        arity = spec.arity
    if len(legs) not in arity:
        raise StructureRequestError(
            WRONG_LEG_COUNT, f"family '{family}' expects {' or '.join(map(str, arity))} leg(s), got {len(legs)}")
    name = f"1x{short_ratio:g} spread" if family == "ratio_spread" else family
    request = StructureRequest(family=family, legs=legs, canonical=f"{name} " + "/".join(_render_leg(l) for l in legs),
                               short_ratio=short_ratio if family == "ratio_spread" else None)
    variant_dict(request)  # raises on leg kinds the family does not take
    return request


def variant_dict(request: StructureRequest) -> dict:
    if request.family != BUTTERFLY:
        return to_variant_dict(request)
    v = {"label": request.canonical, **_ratio_variant(request.legs, request.family)}
    atmf = [i for i, leg in enumerate(request.legs) if leg.kind == "atmf"]
    if atmf and "long_type" not in v:
        v["atmf_legs"] = atmf
    return v


def price_request(parsed: StructureRequest, ms: MarketState, *, is_call: bool, target=None, stop_price=None,
                  loss_budget=None, linear_notional: float = 100.0, smile=_UNSET, sizing_spec=None,
                  structure_constraint: str = "No restriction", payout_ccy: str | None = None):
    """agentic.price_structure.price_structure after parsing, step for step.

    ``payout_ccy="quote"`` (V2 only, digitals): price a digital paying the quote currency."""
    from analytics.structure_pricer import price_variants
    from knowledge_engine.construction_policy import configured_additional_loss

    vd = variant_dict(parsed)
    if payout_ccy == "quote":
        vd["payout_ccy"] = "quote"
    vd["can_lose_beyond_premium"] = configured_additional_loss(parsed.family, vd)
    if structure_constraint == "Avoid capped structures" and parsed.family != "vanilla":
        return PricingUnavailable(request=parsed, detail="Excluded by the active vanilla-only preference.")
    implausible = _implausible_strike(parsed, ms)
    if implausible is not None:
        return PricingUnavailable(request=parsed, detail=implausible)
    surface = getattr(ms, "surface", None) if smile is _UNSET else smile
    warnings: list[str] = []
    priced = price_variants(ms, parsed.family, target=target, is_call=is_call, stop_price=stop_price,
                            loss_budget=loss_budget, linear_notional=linear_notional, smile=surface,
                            warnings=warnings, variants_override=[vd], sizing_spec=sizing_spec,
                            structure_constraint=structure_constraint)
    if not priced:
        return PricingUnavailable(request=parsed, detail=_unavailable_detail(parsed.family, target, warnings),
                                  warnings=tuple(warnings))
    check_family = "1x2_spread" if parsed.family == BUTTERFLY else parsed.family
    reversed_legs = _reversed_spread(check_family, priced[0].strikes, is_call)
    if reversed_legs is not None:
        return PricingUnavailable(request=parsed, detail=reversed_legs)
    legs_struct = getattr(priced[0], "product_price", None)
    try:
        if legs_struct is None and payout_ccy != "quote":   # the product model has no quote-paying digital
            from analytics.product_pricer import build_structure, price as price_product
            st = build_structure(parsed.family, vd, is_call)
            if st is not None:
                legs_struct = price_product(st, ms, target=target, smile=surface)
    except Exception:
        legs_struct = None
    return PricedStructure(request=parsed, variant=priced[0], warnings=tuple(warnings),
                           priced_structure=legs_struct, inception_market_state=ms)
