"""Expected daily P&L vol over the life of a structure (v2/engine/pnl_vol.py).

Three guards:
  1. **Parity** — the vectorised valuation matches the engine's scalar scenario
     repricer (`scenario_pricer._value_variant`) for every supported family, from a
     resolved contract and from the family's own legs, flat and smile.
  2. **Convergence** — doubling every grid dimension moves the answer < 1%.
  3. **Monte Carlo** — a fixed-seed path simulation of the same daily P&L agrees
     with the grid within its sampling error.
Plus the array smile solve, which must agree with the engine's scalar strike vol.
"""
from __future__ import annotations

import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import ndtr

from analytics.distributions import interpolate_atm_vol
from analytics.market_state import compute_market_state
from analytics.product_model import ResolvedContract, ResolvedLeg, Right
from analytics.scenario_pricer import _value_variant
from analytics.structure_pricer import price_variants
from analytics.vol_surface import build_vol_surface
from pricing.forwards import rate_context_for_snapshot
from v2.engine.market import MarketData
from v2.engine.pnl_vol import (
    GridSpec,
    Package,
    _date_nodes,
    business_days,
    expected_daily_pnl_vol,
    package_for,
    package_value_base,
    strike_vols,
)

_FAMILIES = ["1x1.5_spread", "1x1_spread", "1x2_spread", "1x2x1_spread",
             "european_digital", "european_rko", "seagull", "vanilla"]


_SNAP = MarketData.load().snapshot      # the snapshot the V2 service prices against


def _setup(pair: str, direction: str, smile: bool, horizon_days: int = 182):
    """Market state for a 6% move off the forward, with or without the smile."""
    ccy = _SNAP.get(pair)
    surface = build_vol_surface(ccy) if smile else None
    T = horizon_days / 365.0
    rc = rate_context_for_snapshot(ccy, T)
    target = rc.forward * (1.06 if direction == "base_higher" else 1 / 1.06)
    ms = compute_market_state(spot=rc.spot, fwd=rc.forward, vol=interpolate_atm_vol(ccy, horizon_days), T=T,
                              r_d=rc.r_d, r_f=rc.r_f, target=target, direction=direction, surface=surface)
    return ms, target, surface, direction == "base_higher"


def _variants(ms, target, surface, is_call, family):
    return price_variants(ms, family, target=target, is_call=is_call, smile=surface)


def _vol(ms, family, v, is_call, surface, spec=GridSpec()):
    return expected_daily_pnl_vol(family, v, is_call=is_call, spot=ms.spot, vol=ms.vol, T=ms.T,
                                  r_d=ms.r_d, r_f=ms.r_f, surface=surface, spec=spec)


def _both_routes(variant):
    """The variant as priced, and the same variant with no resolved contract (family legs)."""
    out = [variant]
    if getattr(variant, "resolved_contract", None) is not None:
        out.append(dataclasses.replace(variant, resolved_contract=None))
    return out


# ---------------------------------------------------------------------------
# 1. Parity with the scalar scenario repricer
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("family", _FAMILIES)
@pytest.mark.parametrize("pair,direction", [("USDTRY", "base_higher"), ("GBPUSD", "base_lower")])
def test_flat_valuation_matches_scenario_repricer(family, pair, direction):
    ms, target, _, is_call = _setup(pair, direction, smile=False)
    variants = _variants(ms, target, None, is_call, family)
    assert variants, f"no {family} variants priced"
    spots = ms.spot * np.array([0.8, 0.95, 1.0, 1.07, 1.2])
    for priced in variants:
        for v in _both_routes(priced):
            pkg = package_for(family, v, is_call)
            for tau in (ms.T, ms.T / 3, 2 / 365, 0.0):
                got = package_value_base(pkg, spots, tau, ms.vol, ms.r_d, ms.r_f, None)
                want = [_value_variant(family, v, s, ms.vol, tau, ms.r_d, ms.r_f, ms.spot, is_call) / s
                        for s in spots]
                np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-13,
                                           err_msg=f"{family} {v.variant_label} tau={tau}")


@pytest.mark.parametrize("family", _FAMILIES)
@pytest.mark.parametrize("pair", ["EURUSD", "USDTRY"])
def test_smile_valuation_matches_scenario_repricer(family, pair):
    """Whole-day horizons, where the grid's fractional horizon equals the repricer's rounded one."""
    ms, target, surface, is_call = _setup(pair, "base_higher", smile=True)
    spots = ms.spot * np.array([0.93, 0.98, 1.0, 1.03, 1.08])
    for priced in _variants(ms, target, surface, is_call, family):
        for v in _both_routes(priced):
            pkg = package_for(family, v, is_call)
            for days in (182, 60, 7):
                tau = days / 365.0
                got = package_value_base(pkg, spots, tau, ms.vol, ms.r_d, ms.r_f, surface)
                want = [_value_variant(family, v, s, ms.vol, tau, ms.r_d, ms.r_f, ms.spot, is_call, surface) / s
                        for s in spots]
                np.testing.assert_allclose(got, want, rtol=1e-7, atol=1e-9,
                                           err_msg=f"{family} {v.variant_label} {days}d")


def test_any_ratio_spread_from_its_resolved_contract():
    """V2's any-ratio spreads (e.g. 1x3) reach the grid only as a resolved contract."""
    ms, _, surface, _ = _setup("USDBRL", "base_higher", smile=True)
    k1, k2 = ms.fwd * 1.01, ms.fwd * 1.06
    contract = ResolvedContract(family="ratio_spread", label="1x3", tenor_years=ms.T, legs=(
        ResolvedLeg(Right.CALL, k1, 1.0), ResolvedLeg(Right.CALL, k2, -3.0)))
    v = SimpleNamespace(resolved_contract=contract, strikes=[k1, k2], barrier=None, wing_ratio=None,
                        variant_label="1x3")
    pkg = package_for("ratio_spread", v, True)
    assert pkg == Package(legs=((True, k1, 1.0), (True, k2, -3.0)))
    spots = ms.spot * np.array([0.95, 1.0, 1.05])
    got = package_value_base(pkg, spots, 60 / 365, ms.vol, ms.r_d, ms.r_f, surface)
    want = [_value_variant("ratio_spread", v, s, ms.vol, 60 / 365, ms.r_d, ms.r_f, ms.spot, True, surface) / s
            for s in spots]
    np.testing.assert_allclose(got, want, rtol=1e-7, atol=1e-9)
    assert _vol(ms, "ratio_spread", v, True, surface).daily_vol_pct > 0


@pytest.mark.parametrize("family", ["vanilla", "1x2_spread", "seagull"])
def test_smile_table_does_not_move_daily_vol(family):
    """Large spot arrays read strike vols off an interpolated table. Linear
    interpolation shaves the corner where the smile's delta clip (10Δ/90Δ) kinks
    the vol; the daily vol must stay within 0.1% of evaluating every strike vol
    exactly (USDTRY, steepest wings)."""
    import v2.engine.pnl_vol as pv
    ms, target, surface, is_call = _setup("USDTRY", "base_higher", smile=True)
    for v in _variants(ms, target, surface, is_call, family):
        tabled = _vol(ms, family, v, is_call, surface).daily_vol_pct
        old = pv._SMILE_TABLE_POINTS
        try:
            pv._SMILE_TABLE_POINTS = 10**9
            exact = _vol(ms, family, v, is_call, surface).daily_vol_pct
        finally:
            pv._SMILE_TABLE_POINTS = old
        assert tabled == pytest.approx(exact, rel=1e-3), v.variant_label


# ---------------------------------------------------------------------------
# Array smile solve
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("pair", ["USDTRY", "EURUSD", "USDJPY", "USDBRL"])
def test_strike_vols_match_the_engine(pair):
    """Same fixed point as the engine's scalar strike vol — including the USDTRY
    topside wing, where plain iteration oscillates and the engine falls back to a
    root solve — and a residual at solver precision."""
    ms, _, surface, _ = _setup(pair, "base_higher", smile=True)
    K = ms.fwd * np.exp(np.linspace(-0.5, 0.6, 23))[:, None]
    F = ms.fwd * np.exp(np.linspace(-0.2, 0.2, 9))[None, :]
    sig = strike_vols(surface, K, F, 182.0)
    d1 = (np.log(F / K) + 0.5 * sig * sig * ms.T) / (sig * math.sqrt(ms.T))
    cd = np.clip(ndtr(d1), surface._delta_lo, surface._delta_hi)
    resid = sig - np.array([[surface._interp_total_variance(float(c), ms.T) for c in row] for row in cd])
    assert np.max(np.abs(resid)) < 1e-9
    scalar = np.array([[surface.vol_at_strike(float(k), float(f), 182) for f in F[0]] for k in K[:, 0]])
    np.testing.assert_allclose(sig, scalar, atol=1e-7)


# ---------------------------------------------------------------------------
# Grid mechanics
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n_days,n_nodes", [(130, 20), (65, 20), (12, 20), (260, 40)])
def test_date_weights_cover_every_business_day(n_days, n_nodes):
    days, w = _date_nodes(n_days, n_nodes, 5)
    assert days[0] == 0 and days[-1] == n_days - 1
    assert w.sum() == pytest.approx(n_days)
    if n_days > n_nodes:
        assert list(days[-5:]) == list(range(n_days - 5, n_days))   # last days one by one


def test_business_days():
    assert business_days(182 / 365) == 130
    assert business_days(1 / 365) == 1


def test_deterministic_and_unsupported():
    ms, target, surface, is_call = _setup("USDTRY", "base_higher", smile=True)
    v = _variants(ms, target, surface, is_call, "1x2_spread")[0]
    assert _vol(ms, "1x2_spread", v, is_call, surface) == _vol(ms, "1x2_spread", v, is_call, surface)
    rko = SimpleNamespace(resolved_contract=None, strikes=[1.0], barrier=1.1, wing_ratio=None)
    assert expected_daily_pnl_vol("rko", rko, is_call=True, spot=1.0, vol=0.1, T=0.5, r_d=0.0, r_f=0.0) is None


def test_spread_is_a_lower_vol_expression_than_the_vanilla():
    """Same notional, same long strike: capping the upside cuts daily vol."""
    ms, target, surface, is_call = _setup("USDBRL", "base_higher", smile=True)
    van = _variants(ms, target, surface, is_call, "vanilla")[0]           # ATMF
    spr = _variants(ms, target, surface, is_call, "1x1_spread")[0]        # ATMF / 25Δ
    assert van.strikes[0] == pytest.approx(spr.strikes[0])
    assert _vol(ms, "1x1_spread", spr, is_call, surface).daily_vol_pct < \
        _vol(ms, "vanilla", van, is_call, surface).daily_vol_pct


# ---------------------------------------------------------------------------
# 2. Convergence
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("family", _FAMILIES)
@pytest.mark.parametrize("pair,direction,smile", [
    ("USDTRY", "base_higher", True),     # steepest smile, deep carry
    ("EURUSD", "base_lower", True),
    ("GBPUSD", "base_higher", False),
])
def test_grid_converges(family, pair, direction, smile):
    """Doubling every grid dimension (dates, points per interval, intervals, extra
    splits around strikes) moves daily vol by < 1%. Every variant on USDTRY (the
    hardest case: steepest wings, deepest carry); first and last elsewhere."""
    ms, target, surface, is_call = _setup(pair, direction, smile)
    variants = _variants(ms, target, surface, is_call, family)
    if pair != "USDTRY":
        variants = [variants[0], variants[-1]]
    for v in variants:
        base = _vol(ms, family, v, is_call, surface).daily_vol_pct
        fine = _vol(ms, family, v, is_call, surface, GridSpec().refined()).daily_vol_pct
        assert fine == pytest.approx(base, rel=0.01), f"{family} {v.variant_label}"


# ---------------------------------------------------------------------------
# 3. Monte Carlo reference
# ---------------------------------------------------------------------------

def _mc_daily_var(family, v, is_call, ms, surface, n_paths, seed):
    """Pooled variance of every daily P&L over every simulated path, plus its
    standard error (paths are independent; days within a path are not)."""
    pkg = package_for(family, v, is_call)
    N = business_days(ms.T)
    dt = ms.T / N
    sig = ms.vol
    drift = (ms.r_d - ms.r_f - 0.5 * sig * sig) * dt
    rng = np.random.default_rng(seed)
    S = np.full(n_paths, ms.spot)
    V = package_value_base(pkg, S, ms.T, sig, ms.r_d, ms.r_f, surface)
    m1 = np.zeros(n_paths)
    m2 = np.zeros(n_paths)
    for k in range(N):
        S = S * np.exp(drift + sig * math.sqrt(dt) * rng.standard_normal(n_paths))
        tau = max(ms.T - (k + 1) * dt, 0.0) if k < N - 1 else 0.0
        V1 = package_value_base(pkg, S, tau, sig, ms.r_d, ms.r_f, surface)
        d = V1 - V
        m1 += d
        m2 += d * d
        V = V1
    m1 /= N
    m2 /= N
    var = m2.mean() - m1.mean() ** 2
    se = m2.std(ddof=1) / math.sqrt(n_paths)
    return var, se


@pytest.mark.parametrize("family", _FAMILIES)
@pytest.mark.parametrize("pair,direction,smile", [
    ("USDTRY", "base_higher", True),
    ("EURUSD", "base_lower", False),
])
def test_grid_matches_monte_carlo(family, pair, direction, smile):
    """The grid's daily variance sits within 4 standard errors of a 20,000-path,
    fixed-seed simulation of the same daily P&L (first variant of each family)."""
    ms, target, surface, is_call = _setup(pair, direction, smile)
    v = _variants(ms, target, surface, is_call, family)[0]
    grid = _vol(ms, family, v, is_call, surface).daily_vol_pct ** 2
    mc, se = _mc_daily_var(family, v, is_call, ms, surface, n_paths=20_000, seed=20261214)
    assert abs(grid - mc) < 4 * se, (
        f"{family} {v.variant_label}: grid {math.sqrt(grid)*1e4:.3f}bp vs MC {math.sqrt(mc)*1e4:.3f}bp")


# ---------------------------------------------------------------------------
# In results: price_structure and compare_structures (contracts 0.6.0)
# ---------------------------------------------------------------------------

from datetime import date as _date

from v2.contracts.common import ContextRef
from v2.contracts.context import Owner, TargetLevel, ViewUpdate
from v2.contracts.structures import StructureSpec
from v2.contracts.tools import CompareStructuresRequest, PrepareAnalysisRequest, PriceStructureRequest
from v2.engine import explain
from v2.engine.config import LocalConfigProvider
from v2.engine.facade import _DAILY_VOL_CACHE, DAILY_VOL_BASIS
from v2.service import MacroToolService

_ME = Owner(tenant_id="fund-a", user_id="pm-1")


@pytest.fixture(scope="module")
def brl():
    svc = MacroToolService(MarketData.load(), LocalConfigProvider(),
                           elicitation_rules={"max_questions_per_round": 3, "rules": []})
    r = svc.prepare_analysis(PrepareAnalysisRequest(view_change=ViewUpdate(
        pair="USDBRL", expiry=_date(2027, 2, 19), target=TargetLevel(level=5.60))), _ME)
    ref = ContextRef(context_id=r.context_id, version=r.context_version)
    out = svc.compare_structures(CompareStructuresRequest(context=ref, engine_alternatives=5), _ME)
    return svc, ref, out


def test_compare_carries_daily_vol_at_notional(brl):
    _, _, out = brl
    covered = [c for c in out.candidates if c.structure.daily_pnl_vol is not None]
    assert len(covered) == len(out.candidates) >= 4          # every family the engine offers here is covered
    for c in covered:
        e, d = c.structure, c.structure.daily_pnl_vol
        assert d.pct > 0 and d.peak_pct >= d.pct
        assert d.amount.currency == e.notional.currency == "USD"
        # amount = pct × notional, to the rounding of each (pct is sent to 3 dp)
        assert d.amount.amount == pytest.approx(d.pct / 100 * e.notional.amount, rel=5e-3)
        assert 1 <= d.peak_business_days_to_expiry <= d.business_days
        assert d.basis == DAILY_VOL_BASIS


def test_quietest_rank_orders_by_amount_and_never_reranks(brl):
    _, _, out = brl
    ranked = sorted((c for c in out.candidates if c.quietest_rank is not None), key=lambda c: c.quietest_rank)
    assert [c.quietest_rank for c in ranked] == list(range(1, len(ranked) + 1))
    amounts = [c.structure.daily_pnl_vol.amount.amount for c in ranked]
    assert amounts == sorted(amounts)
    assert [c.rank for c in out.candidates] == list(range(1, len(out.candidates) + 1))   # order still by P&L


def test_definitions_explain_both_terms(brl):
    _, _, out = brl
    assert "daily_pnl_vol" in out.definitions and "quietest_rank" in out.definitions
    assert "held to expiry" in out.definitions["daily_pnl_vol"]


def test_price_structure_carries_it_and_matches_the_engine(brl):
    svc, ref, _ = brl
    p = svc.price_structure(PriceStructureRequest(context=ref, structure=StructureSpec(grammar="1x2 40d/20d")), _ME)
    d = p.evidence.daily_pnl_vol
    assert d is not None and "daily_pnl_vol" in p.definitions
    # Same figure as the grid called directly on the priced legs.
    lo, hi = sorted(l.strike for l in p.evidence.legs)
    is_call = p.resolved_view.option_side == "call"
    near, far = (lo, hi) if is_call else (hi, lo)
    ccy = _SNAP.get("USDBRL")
    surface = build_vol_surface(ccy)
    T = p.resolved_view.horizon_days / 365.0
    rc = rate_context_for_snapshot(ccy, T)
    from v2.engine.pnl_vol import Package, package_daily_pnl_vol
    direct = package_daily_pnl_vol(Package(legs=((is_call, near, 1.0), (is_call, far, -2.0))),
                                   spot=rc.spot, vol=interpolate_atm_vol(ccy, p.resolved_view.horizon_days),
                                   T=T, r_d=rc.r_d, r_f=rc.r_f, surface=surface)
    # Strikes come back at quoting precision, so allow the rounding of the strikes.
    assert d.pct == pytest.approx(direct.daily_vol_pct * 100, rel=2e-3)


def test_reruns_reuse_the_cache(brl):
    svc, ref, _ = brl
    before = len(_DAILY_VOL_CACHE)
    svc.compare_structures(CompareStructuresRequest(context=ref, engine_alternatives=5), _ME)
    assert len(_DAILY_VOL_CACHE) == before


def test_quietest_ranks_helper():
    assert explain.quietest_ranks([3.0, None, 1.0, 3.0]) == [2, None, 1, 3]
    assert explain.quietest_ranks([]) == []
