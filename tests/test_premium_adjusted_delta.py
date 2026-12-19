"""Premium-adjusted forward delta: pairs whose option premium is paid in the base currency quote their deltas
with the premium included (USD/EM, USDJPY, EURPLN, EURHUF); EURUSD, GBPUSD and USD-paid crypto do not.

The checks are the desk identities: the premium-adjusted delta is the plain delta less the premium in base
units, every broker pillar reprices to its own quote, and a "25Δ" leg is a 25-delta leg in the pair's
convention."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from analytics.strike_resolver import (
    delta_at_strike,
    max_premium_adjusted_call_delta,
    premium_adjusted_for_pair,
    strike_from_delta,
)
from analytics.vol_surface import _TENOR_DAYS, SmileInterpolator, build_vol_surface
from data.snapshot_loader import load_snapshot
from pricing.black_scholes import black76_call, black76_put

F, VOL, T = 5.90, 0.18, 0.25
FACTS = Path(__file__).resolve().parent.parent / "knowledge" / "facts"


@pytest.mark.parametrize("is_call", [True, False])
@pytest.mark.parametrize("delta", [0.10, 0.25, 0.40])
def test_adjusted_delta_is_the_plain_delta_less_the_premium(is_call, delta):
    K = strike_from_delta(F, VOL, T, delta, is_call, premium_adjusted=True)
    assert delta_at_strike(K, F, T, VOL, is_call, premium_adjusted=True) == pytest.approx(delta, abs=1e-12)
    plain = delta_at_strike(K, F, T, VOL, is_call)
    premium_base = (black76_call if is_call else black76_put)(F, K, T, VOL, 1.0) / F   # forward premium / F
    # Call: Δpa = N(d1) − C/F.  Put: |Δpa| = N(−d1) + P/F.
    assert delta == pytest.approx(plain - premium_base if is_call else plain + premium_base, abs=1e-12)


def test_adjusted_strikes_sit_where_the_desk_expects():
    for d in (0.10, 0.25):
        assert strike_from_delta(F, VOL, T, d, True, premium_adjusted=True) < strike_from_delta(F, VOL, T, d, True)
        assert strike_from_delta(F, VOL, T, d, False, premium_adjusted=True) < strike_from_delta(F, VOL, T, d, False)
    assert strike_from_delta(F, VOL, T, 0.25, True) == pytest.approx(
        F * math.exp(0.5 * VOL**2 * T + 0.6744897501960817 * VOL * math.sqrt(T)), rel=1e-12)  # unchanged formula


def test_a_call_delta_has_two_strikes_and_the_out_of_the_money_one_is_taken():
    # e.g. 70% vol for a year: the adjusted call delta peaks near 39%
    assert max_premium_adjusted_call_delta(0.7, 1.0) == pytest.approx(0.3944, abs=1e-3)
    K = strike_from_delta(100.0, 0.7, 1.0, 0.25, True, premium_adjusted=True)
    # Both strikes K and K' have 25Δ; the chosen one is above the peak strike, i.e. the higher of the two.
    peak_k = max((100.0 * math.exp(-x / 100) for x in range(-200, 200)),
                 key=lambda k: delta_at_strike(k, 100.0, 1.0, 0.7, True, premium_adjusted=True))
    assert K > peak_k and delta_at_strike(K, 100.0, 1.0, 0.7, True, premium_adjusted=True) == pytest.approx(0.25)
    with pytest.raises(ValueError, match="most any call has"):
        strike_from_delta(100.0, 0.7, 1.0, 0.40, True, premium_adjusted=True)


def test_the_convention_follows_the_premium_currency():
    for path in sorted(FACTS.glob("*.json")):
        facts = json.loads(path.read_text())
        pair, opts = path.stem, facts["options"]
        assert opts["premium_included_in_delta"] == (opts["premium_currency"] == pair[:3]), pair
        assert premium_adjusted_for_pair(pair) == opts["premium_included_in_delta"]
    assert premium_adjusted_for_pair("USDBRL") and not premium_adjusted_for_pair("EURUSD")


def test_every_pillar_reprices_to_its_quote():
    snap = load_snapshot()
    for pair in snap.currencies:
        ccy = snap.get(pair)
        surface = build_vol_surface(ccy)
        assert surface.premium_adjusted == premium_adjusted_for_pair(pair)
        for label, days in _TENOR_DAYS.items():
            if ccy.get_vol(label, "ATM") is None:
                continue
            for d, pillar in ((0.10, "10DC"), (0.25, "25DC"), (-0.25, "25DP"), (-0.10, "10DP")):
                assert surface.vol_at_delta(d, days) == pytest.approx(ccy.get_vol(label, pillar), abs=1e-12)
            assert surface.atm_vol(days) == pytest.approx(ccy.get_vol(label, "ATM"), abs=1e-12)


def test_adjusted_atm_is_the_delta_neutral_straddle():
    ccy = load_snapshot().get("USDBRL")
    surface = SmileInterpolator(ccy)
    three_m = next(t for t in surface._tenors if t.tenor_days == 91)
    s = ccy.get_vol("3M", "ATM") * math.sqrt(91 / 365)
    # K = F·e^(−σ²T/2): the call's and put's adjusted deltas offset exactly.
    K = F * math.exp(-0.5 * s * s)
    T3 = 91 / 365
    vol = ccy.get_vol("3M", "ATM")
    assert delta_at_strike(K, F, T3, vol, True, premium_adjusted=True) == pytest.approx(
        delta_at_strike(K, F, T3, vol, False, premium_adjusted=True), abs=1e-12)
    from scipy.stats import norm
    assert three_m.x_atm == pytest.approx(norm.cdf(s), abs=1e-12)


def test_unadjusted_pairs_are_unchanged():
    ccy = load_snapshot().get("EURUSD")
    surface = SmileInterpolator(ccy)
    assert not surface.premium_adjusted
    assert all(list(t.spline.x) == [0.10, 0.25, 0.50, 0.75, 0.90] for t in surface._tenors)
    forced = SmileInterpolator(load_snapshot().get("USDBRL"), premium_adjusted=False)
    assert all(list(t.spline.x) == [0.10, 0.25, 0.50, 0.75, 0.90] for t in forced._tenors)
    assert forced.vol_at_delta(0.5, 91) == forced.atm_vol(91)


@pytest.mark.parametrize("pair", ["USDBRL", "USDJPY", "EURPLN", "EURUSD"])
def test_a_delta_leg_has_that_delta_in_the_pairs_convention(pair):
    """End to end through the structure pricer: a 25Δ / 10Δ spread's legs carry 25 and 10 delta as the
    pair quotes them, at the vols they are priced at."""
    from analytics.market_state import compute_market_state
    from analytics.structure_pricer import price_variants
    from pricing.forwards import rate_context_for_snapshot

    ccy = load_snapshot().get(pair)
    surface = build_vol_surface(ccy)
    rc = rate_context_for_snapshot(ccy, 91 / 365)
    vol = surface.atm_vol(91)
    for is_call, mult in ((True, 1.05), (False, 0.95)):
        ms = compute_market_state(rc.spot, rc.forward, vol, 91 / 365, rc.r_d, rc.r_f,
                                  target=rc.forward * mult, direction="base_higher" if is_call else "base_lower",
                                  surface=surface)
        v = price_variants(ms, "1x1_spread", target=rc.forward * mult, is_call=is_call, smile=surface,
                           variants_override=[{"label": "25/10", "long_delta": 0.25, "short_delta": 0.10}])[0]
        for K, want in zip(v.strikes, (0.25, 0.10)):
            leg_vol = surface.vol_at_strike(K, rc.forward, 91)
            got = delta_at_strike(K, rc.forward, ms.T, leg_vol, is_call, premium_adjusted=surface.premium_adjusted)
            assert got == pytest.approx(want, abs=1e-6), (pair, is_call, K)
