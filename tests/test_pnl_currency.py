"""P&L currency: counting a trade's P&L in the quote currency (analytics/pnl_currency.py), the quote-paying
digital, and the crypto pairs that rank in USD.

The checks are identities a desk would use: a quote-ccy notional is the base notional × strike, the premium
converts at spot, a payoff at the level where it is paid, and under the market's own (quote-measure)
distribution a fairly priced option has zero expected quote-ccy P&L.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from analytics.expiry_breakeven import expiry_breakevens, variant_terms
from analytics.market_state import compute_market_state
from analytics.payoffs import base_ccy_payoff_for_trade_rec
from analytics.pnl_currency import (
    basis_of,
    convert_pnl,
    convert_value,
    notional_unit,
    pnl_basis_for_pair,
    unit_amount,
)
from analytics.scenario_generator import generate_scenarios
from analytics.scenario_pricer import price_scenarios
from analytics.sizing import SizingSpec, market_distribution
from analytics.structure_pricer import price_variants
from data.schema import CurrencySnapshot
from data.snapshot_loader import load_snapshot
from pricing.black_scholes import black76_call, call_value
from pricing.digital import digital_call
from pricing.forwards import interpolate_df_rate, rate_context_for_snapshot
from tests.crypto_fixture import crypto_currency


def _ms(pair="EURUSD", days=91, target_mult=1.03, basis="base", direction="base_higher"):
    ccy = pair if isinstance(pair, CurrencySnapshot) else load_snapshot().get(pair)
    rc = rate_context_for_snapshot(ccy, days / 365)
    from analytics.distributions import interpolate_atm_vol
    vol = interpolate_atm_vol(ccy, days)
    target = rc.forward * target_mult
    ms = compute_market_state(rc.spot, rc.forward, vol, days / 365, rc.r_d, rc.r_f, target=target,
                              direction=direction, pnl_basis=basis)
    return ms, target


def _trade_inputs(ms, target):
    return {"spot": ms.spot, "forward": ms.fwd, "implied_vol": ms.vol, "tenor_years": ms.T,
            "target": target, "r_d": ms.r_d, "r_f": ms.r_f, "pnl_basis": ms.pnl_basis}


# --- the conversion maths ----------------------------------------------------------------------------


def test_conversions_round_trip_and_leave_the_premium_alone():
    spot, level, prem = 1.1465, 1.20, 0.012
    v = convert_value(0.05, level, spot, "base", "quote")
    assert v == pytest.approx(0.05 * level / spot)
    assert convert_value(v, level, spot, "quote", "base") == pytest.approx(0.05)
    # A P&L moves only by its value part: the premium is paid at spot in both currencies.
    pnl = 0.05 - prem
    q = convert_pnl(pnl, prem, level, spot, "base", "quote")
    assert q == pytest.approx(0.05 * level / spot - prem)
    assert convert_pnl(q, prem, level, spot, "quote", "base") == pytest.approx(pnl)
    assert convert_pnl(-prem, prem, level, spot, "base", "quote") == pytest.approx(-prem)  # expires worthless
    # Amounts: a quote fraction is quote/S0, so × S0 gives the quote amount; notionals convert at the strike.
    assert unit_amount(0.01, spot, "quote") == pytest.approx(0.01 * spot)
    assert notional_unit(1.15, "quote") == 1.15 and notional_unit(1.15, "base") == 1.0


def test_pair_bases_come_from_the_facts_files():
    assert pnl_basis_for_pair("EURUSD") == pnl_basis_for_pair("USDJPY") == "base"
    assert pnl_basis_for_pair("BTCUSD") == pnl_basis_for_pair("ETHUSD") == "quote"
    assert basis_of("USD", "EURUSD") == "quote" and basis_of("EUR", "EURUSD") == "base"
    with pytest.raises(ValueError):
        basis_of("GBP", "EURUSD")


# --- quote-basis engine figures ----------------------------------------------------------------------


def test_scenario_marks_in_quote_are_the_base_marks_at_the_cell_spot():
    ms_b, target = _ms(basis="base")
    ms_q, _ = _ms(basis="quote")
    vb = price_variants(ms_b, "vanilla", target=target, is_call=True)[0]
    vq = price_variants(ms_q, "vanilla", target=target, is_call=True)[0]
    assert vq.net_premium_pct == vb.net_premium_pct and vq.strikes == vb.strikes  # pricing is unchanged
    scen = generate_scenarios(_trade_inputs(ms_b, target))
    rb = price_scenarios(vb, "vanilla", scen, _trade_inputs(ms_b, target), True)
    rq = price_scenarios(vq, "vanilla", scen, _trade_inputs(ms_q, target), True)
    for b, q in zip(rb, rq):
        lvl = b["scenario_spot"]
        assert q["price_pct"] == pytest.approx(b["price_pct"] * lvl / ms_b.spot, rel=1e-12)
        assert q["pnl_pct"] == pytest.approx(convert_pnl(b["pnl_pct"], vb.net_premium_pct, lvl, ms_b.spot,
                                                         "base", "quote"), rel=1e-9, abs=1e-15)


def test_target_payoff_and_breakeven_in_quote_match_the_desk_arithmetic():
    ms, target = _ms(basis="quote")
    v = price_variants(ms, "vanilla", target=target, is_call=True)[0]
    K, prem = v.strikes[0], v.net_premium_pct
    # USD payoff at the target is (T − K) per EUR, counted at today's spot.
    assert v.payoff_at_target_pct == pytest.approx((target - K) / ms.spot)
    assert v.rr_at_target == pytest.approx((v.payoff_at_target_pct - prem) / prem)
    # USD breakeven: the USD payoff S − K equals the USD premium prem·S0.
    assert v.breakevens == [pytest.approx(K + prem * ms.spot)]
    # The base (EUR) breakeven is where (S − K)/S = prem: a different level.
    base_be, _ = expiry_breakevens(variant_terms("vanilla", [K], True), prem)
    assert base_be[0] == pytest.approx(K / (1 - prem))
    assert base_be[0] != pytest.approx(v.breakevens[0], rel=1e-6)


def test_quote_kelly_is_fair_under_the_market_distribution():
    """Under the market's own lognormal at the forward, E[quote P&L] of an option priced at that vol is ~0,
    so the quote-basis Kelly payoff (DF_d · payoff_base · S/S0 − premium) is the right growth measure."""
    ms, target = _ms(basis="quote", target_mult=1.0)
    # Risk-neutral lognormal in the quote measure: mean exactly the forward (ln-centre ln F − σ²T/2).
    sig = ms.vol * math.sqrt(ms.T)
    centre = math.log(ms.fwd) - 0.5 * sig * sig
    bins = np.exp(np.linspace(centre - 8 * sig, centre + 8 * sig, 20001))
    z = (np.log(bins) - centre) / sig
    probs = np.exp(-0.5 * z * z) / bins * np.gradient(bins)
    probs /= probs.sum()
    assert float(np.dot(probs, bins)) == pytest.approx(ms.fwd, rel=1e-6)
    K = ms.fwd
    prem = black76_call(ms.fwd, K, ms.T, ms.vol, math.exp(-ms.r_d * ms.T)) / ms.spot
    payoff = base_ccy_payoff_for_trade_rec("vanilla", strikes=[K], barrier=None, is_call=True, entry_spot=ms.spot)
    pnl_q = math.exp(-ms.r_d * ms.T) * payoff(bins) * bins / ms.spot - prem
    assert float(np.dot(probs, pnl_q)) == pytest.approx(0.0, abs=1e-6)


def test_kelly_sizes_differently_by_currency_and_is_unchanged_for_fx_by_default():
    ms_b, target = _ms(basis="base", target_mult=1.04)
    ms_q, _ = _ms(basis="quote", target_mult=1.04)
    probs, bins = market_distribution(ms_b.spot, target, ms_b.vol, ms_b.T)
    spec = SizingSpec(method="kelly", bankroll=100.0, kelly_probs=probs, kelly_bins=bins)
    vb = price_variants(ms_b, "vanilla", target=target, is_call=True, sizing_spec=spec)
    vq = price_variants(ms_q, "vanilla", target=target, is_call=True, sizing_spec=spec)
    assert all(b.kelly_fraction > 0 and q.kelly_fraction > 0 for b, q in zip(vb, vq))
    # A call pays more in USD than in EUR when it pays (S > K), so USD log-growth backs a larger bet.
    assert all(q.kelly_fraction > b.kelly_fraction for b, q in zip(vb, vq))


# --- the quote-paying digital ------------------------------------------------------------------------


def test_quote_paying_digital_is_k_times_the_quote_cash_digital():
    ms, target = _ms(basis="base")
    K = ms.fwd * 1.01
    base_pay = price_variants(ms, "european_digital", target=target, is_call=True,
                              variants_override=[{"label": "d", "strike": K}])[0]
    quote_pay = price_variants(ms, "european_digital", target=target, is_call=True,
                               variants_override=[{"label": "d", "strike": K, "payout_ccy": "quote"}])[0]
    assert quote_pay.payout_ccy == "quote" and base_pay.payout_ccy == "base"
    assert quote_pay.net_premium_pct == pytest.approx(
        K * digital_call(ms.spot, K, ms.T, ms.vol, ms.r_d, ms.r_f, payout=1.0) / ms.spot)
    assert quote_pay.net_premium_pct != pytest.approx(base_pay.net_premium_pct, rel=1e-4)  # different product
    # At a target in the money it pays K quote, i.e. K/target base.
    assert quote_pay.payoff_at_target_pct == pytest.approx(K / target)
    assert base_pay.payoff_at_target_pct == 1.0
    # At expiry it is worth K/S in base wherever it pays.
    pay = base_ccy_payoff_for_trade_rec("european_digital", strikes=[K], barrier=None, is_call=True,
                                        entry_spot=ms.spot, payout_ccy="quote")
    assert pay(np.array([K * 0.99, K * 1.1])).tolist() == pytest.approx([0.0, 1 / 1.1])


def test_quote_paying_digital_marks_and_solves_on_its_own_premium():
    ms, target = _ms(basis="quote")
    v = price_variants(ms, "european_digital", target=target, is_call=True,
                       variants_override=[{"label": "20%", "target_prem_pct": 0.20, "payout_ccy": "quote"}])[0]
    K = v.strikes[0]
    # "20%" is 20% of the USD payout.
    assert digital_call(ms.spot, K, ms.T, ms.vol, ms.r_d, ms.r_f, payout=1.0) == pytest.approx(0.20, abs=1e-5)
    # In USD the payoff at the target is the fixed USD amount K, counted at spot.
    assert v.payoff_at_target_pct == pytest.approx(K / ms.spot)
    scen = generate_scenarios(_trade_inputs(ms, target))
    rows = price_scenarios(v, "european_digital", scen, _trade_inputs(ms, target), True)
    for row in rows:
        if row["remaining_time"] == 0 and row["scenario_spot"] > K:
            assert row["price_pct"] == pytest.approx(K / ms.spot)   # pays K USD whatever the level


# --- crypto ------------------------------------------------------------------------------------------


def test_crypto_rates_anchor_on_the_usd_curve_and_imply_the_coin_rate():
    btc = crypto_currency("BTCUSD")
    for days in (30, 91, 365):
        rc = rate_context_for_snapshot(btc, days / 365)
        assert rc.r_d == pytest.approx(interpolate_df_rate(btc.usd_df_curve, days / 365))
        assert rc.forward == pytest.approx(rc.spot * math.exp((rc.r_d - rc.r_f) * days / 365))
        assert rc.r_f < rc.r_d          # contango: the implied BTC rate sits below USD


def test_crypto_needs_a_usd_curve():
    btc = crypto_currency("BTCUSD").model_dump()
    btc["usd_df_curve"] = []
    with pytest.raises(ValueError, match="usd_df_curve"):
        CurrencySnapshot.model_validate(btc)


@pytest.mark.parametrize("pair", ["BTCUSD", "ETHUSD"])
@pytest.mark.parametrize("direction", ["base_higher", "base_lower"])
def test_crypto_pack_ranks_in_usd(pair, direction):
    from agentic.standard_pack import build_pack
    from config.loader import load_config
    from knowledge_engine.models import TradeView

    ccy = crypto_currency(pair)
    view = TradeView(pair=pair, direction=direction, direction_conviction="high", horizon_days=91,
                     magnitude_pct=15)
    pack = build_pack(view, ccy, load_config(), linear_notional=1_000, target_rr=3)
    assert pack.market_state.pnl_basis == "quote"
    assert pack.recommended
    scores = [r.score_ccy for r in pack.recommended]
    assert scores == sorted(scores, reverse=True) and all(math.isfinite(x) for x in scores)
    for rec in pack.recommended:
        assert all(k > 0 for k in rec.variant.strikes)


def test_crypto_ranking_counts_usd_not_coin_pnl():
    """Same structure, same scenarios: the USD score is the weighted USD P&L, which differs from the BTC one."""
    btc = crypto_currency("BTCUSD")
    ms_q, target = _ms(btc, basis="quote", target_mult=1.15)
    ms_b, _ = _ms(btc, basis="base", target_mult=1.15)
    v = price_variants(ms_q, "vanilla", target=target, is_call=True)[0]
    scen = generate_scenarios(_trade_inputs(ms_q, target))
    rq = price_scenarios(v, "vanilla", scen, _trade_inputs(ms_q, target), True)
    rb = price_scenarios(v, "vanilla", scen, _trade_inputs(ms_b, target), True)
    up = [(q, b) for q, b in zip(rq, rb) if q["scenario_spot"] > ms_q.spot * 1.05]
    assert up and all(q["pnl_pct"] > b["pnl_pct"] for q, b in up)   # USD gains exceed BTC-counted gains


def test_crypto_facts_and_conventions():
    from knowledge_engine.conventions import format_for_context, resolve

    text = format_for_context(resolve("BTCUSD"))
    assert "Cash-settled" in text and "cash-settled in USD" in text
    assert resolve("ETHUSD").premium_currency == "USD"


# --- the real crypto snapshot (Deribit, 16 Dec 2026) -------------------------------------------------


@pytest.mark.parametrize("pair", ["BTCUSD", "ETHUSD"])
def test_crypto_snapshot_atm_sits_at_the_forward(pair):
    """Deribit quotes ATM at the forward: the surface's ATM vol is the vol at K = F, and the broker's
    25/10-delta pillars (ATM + FLY ± RR/2) reprice to their quotes."""
    from analytics.vol_surface import build_vol_surface
    from data.snapshot_loader import load_snapshot

    ccy = load_snapshot().get(pair)
    surface = build_vol_surface(ccy)
    assert surface.atm_at_forward and not surface.premium_adjusted
    for tenor, days in (("1W", 7), ("1M", 30), ("3M", 91), ("6M", 182), ("9M", 273)):
        fwd = rate_context_for_snapshot(ccy, days / 365).forward
        assert surface.vol_at_strike(fwd, fwd, days) == pytest.approx(ccy.get_vol(tenor, "ATM"), abs=1e-9)
        for d, pillar in ((0.25, "25DC"), (-0.25, "25DP"), (0.10, "10DC"), (-0.10, "10DP")):
            assert surface.vol_at_delta(d, days) == pytest.approx(ccy.get_vol(tenor, pillar), abs=1e-12)
        # Put skew after the sell-off: 25-delta risk reversal negative.
        assert ccy.get_vol(tenor, "25DC") < ccy.get_vol(tenor, "25DP")
