"""Amounts in either currency of the pair, quote-currency notionals, digitals paying the quote currency,
and the crypto pairs (synthetic market data until the founder's snapshot arrives)."""

from __future__ import annotations

import itertools
from datetime import date, datetime, timezone

import pytest

PCT = 2e-4      # results round premium % to 4 dp
AMT = 2.0       # and amounts to whole units; amounts derived from rounded figures carry a few units

from v2.contracts.common import ContextRef, Money
from v2.contracts.context import Owner, RiskUpdate, TargetLevel, ViewUpdate
from v2.contracts.structures import StructureSpec
from v2.contracts.tools import CompareStructuresRequest, PrepareAnalysisRequest, PriceStructureRequest
from v2.engine.config import LocalConfigProvider
from v2.engine.market import MarketData
from v2.service import MacroToolService

ME = Owner(tenant_id="fund-a", user_id="pm-1")
FEB = date(2027, 2, 19)


def _svc(market):
    counter = itertools.count(1)
    return MacroToolService(market, LocalConfigProvider(), clock=lambda: datetime(2026, 9, 16, tzinfo=timezone.utc),
                            new_id=lambda prefix: f"{prefix}-{next(counter)}",
                            elicitation_rules={"max_questions_per_round": 3, "rules": []})


@pytest.fixture(scope="module")
def svc():
    return _svc(MarketData.load())


@pytest.fixture(scope="module")
def crypto_svc(tmp_path_factory):
    from tests.crypto_fixture import write_snapshot_with_crypto
    return _svc(MarketData.load(write_snapshot_with_crypto(tmp_path_factory.mktemp("snap") / "snap.json")))


def _ref(r):
    return ContextRef(context_id=r.context_id, version=r.context_version)


def _eurusd(svc, level=1.20, **risk):
    return svc.prepare_analysis(PrepareAnalysisRequest(
        view_change=ViewUpdate(pair="EURUSD", expiry=FEB, target=TargetLevel(level=level)),
        risk=RiskUpdate(**risk) if risk else None), ME)


def _price(svc, ctx, **spec):
    r = svc.price_structure(PriceStructureRequest(context=_ref(ctx), structure=StructureSpec(**spec)), ME)
    assert r.status == "complete", r.notices
    return r


def test_same_trade_in_usd_converts_notional_at_strike_and_premium_at_spot(svc):
    eur = _price(svc, _eurusd(svc), grammar="vanilla 1.18")
    usd = _price(svc, _eurusd(svc, report_currency="USD"), grammar="vanilla 1.18")
    e, u = eur.evidence, usd.evidence
    spot, K = eur.market.spot, e.legs[0].strike
    assert (e.notional.currency, u.notional.currency) == ("EUR", "USD")
    assert u.notional.amount == pytest.approx(e.notional.amount * K, abs=AMT)             # notional at the strike
    assert u.premium.amount == pytest.approx(e.premium.amount * spot, abs=AMT)            # premium at spot
    assert u.premium_pct == pytest.approx(e.premium_pct * spot / K, abs=PCT)              # % of USD notional = P/K
    assert u.premium.amount == pytest.approx(u.premium_pct / 100 * u.notional.amount, rel=1e-4)
    assert u.legs[0].notional.amount == pytest.approx(u.notional.amount, abs=AMT)
    assert e.currency_note is None and "1.18" in u.currency_note and "spot" in u.currency_note
    assert usd.sizing_basis.report_currency == "USD" and usd.sizing_basis.capital.currency == "USD"
    assert usd.sizing_basis.capital.amount == pytest.approx(eur.sizing_basis.capital.amount * spot, abs=AMT)
    # At the target the USD P&L is (T − K) per EUR less the premium in USD; in EUR it is (T − K)/T less it.
    T, N = 1.20, e.notional.amount
    assert u.target_pnl.amount == pytest.approx(N * (T - K) - u.premium.amount, abs=10 * AMT)
    assert e.target_pnl.amount == pytest.approx(N * (T - K) / T - e.premium.amount, abs=10 * AMT)
    # USD breakeven: S − K = premium in USD per EUR.
    assert u.breakevens[0] == pytest.approx(K + e.premium_pct / 100 * spot, abs=2e-4)


def test_scenario_pnl_converts_at_each_cells_spot(svc):
    req = lambda ctx: CompareStructuresRequest(context=_ref(ctx), candidates=(StructureSpec(grammar="1x1 1.17 / 1.21"),),
                                               include_vanilla=True, engine_alternatives=3)
    eur = svc.compare_structures(req(_eurusd(svc)), ME)
    usd = svc.compare_structures(req(_eurusd(svc, report_currency="USD")), ME)
    # Showing USD never re-ranks.
    assert [c.structure.label for c in eur.candidates] == [c.structure.label for c in usd.candidates]
    spots = {c.cell_id: c.spot for c in eur.scenarios.cells}
    spot = eur.market.spot
    for ce, cu in zip(eur.candidates, usd.candidates):
        prem = ce.structure.premium.amount
        for cell_id, pe in ce.pnl_by_cell.items():
            # EUR P&L + premium is the mark in EUR at the cell's spot; × that spot = the mark in USD.
            # (Cell spots are shown to 4 dp, hence the relative tolerance.)
            usd_mark = (pe.amount.amount + prem) * spots[cell_id]
            assert cu.pnl_by_cell[cell_id].amount.amount == pytest.approx(usd_mark - prem * spot, abs=abs(usd_mark) * 5e-5 + 4 * AMT)


def test_a_usd_notional_is_the_1x_legs_and_the_legs_show_their_own(svc):
    ctx = _eurusd(svc, report_currency="USD")
    r = _price(svc, ctx, grammar="1x2 1.17 / 1.21", notional=Money(amount=11_700_000, currency="USD"))
    ev = r.evidence
    assert ev.notional.amount == pytest.approx(11_700_000, abs=AMT)
    assert ev.notional_basis == "fixed_by_request" and "11,700,000 USD on the 1x leg" in ev.sizing_note
    long_leg, short_leg = ev.legs
    assert long_leg.notional.amount == pytest.approx(11_700_000, abs=AMT)
    assert short_leg.notional.amount == pytest.approx(2 * 10_000_000 * 1.21, abs=AMT)    # 2 × EUR 10m at 1.21
    assert "differ" in ev.currency_note and "1.21" in ev.currency_note
    # Shown in EUR, the same ticket is EUR 10m.
    e = _price(svc, _eurusd(svc), grammar="1x2 1.17 / 1.21", notional=Money(amount=11_700_000, currency="USD"))
    assert e.evidence.notional.amount == pytest.approx(10_000_000, abs=AMT)


def test_a_usd_notional_digital_pays_usd_and_says_so(svc):
    ctx = _eurusd(svc, report_currency="USD")
    usd_pay = _price(svc, ctx, grammar="digital 1.19", notional=Money(amount=1_000_000, currency="USD"))
    eur_pay = _price(svc, ctx, grammar="digital 1.19", notional=Money(amount=1_000_000, currency="USD"),
                     payout_currency="EUR")
    assert any(n.code == "PAYOUT_CURRENCY_ASSUMED" for n in usd_pay.notices)
    assert usd_pay.evidence.payout_currency == "USD" and eur_pay.evidence.payout_currency == "EUR"
    assert "paying USD" in usd_pay.evidence.label
    # Different products: a fixed USD amount vs a fixed EUR amount, so different prices.
    assert usd_pay.evidence.premium_pct != pytest.approx(eur_pay.evidence.premium_pct, rel=1e-3)
    # Paying USD 1m at the target means the payoff at the target is the whole USD notional.
    assert usd_pay.evidence.payoff_at_target_pct == pytest.approx(100.0, abs=0.01)
    assert "fixed USD amount" in usd_pay.evidence.currency_note


def test_payout_currency_is_for_digitals_only(svc):
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        StructureSpec(family="vanilla", slots=({"role": "strike", "anchor": {"kind": "strike", "level": 1.2}},),
                      payout_currency="USD")


def test_report_currency_must_belong_to_the_pair_and_drops_on_a_new_pair(svc):
    bad = _eurusd(svc, report_currency="JPY")
    assert bad.status != "complete" and any(n.code == "REPORT_CURRENCY" for n in bad.notices)
    ctx = _eurusd(svc, report_currency="USD")
    moved = svc.prepare_analysis(PrepareAnalysisRequest(
        context=_ref(ctx), view_change=ViewUpdate(pair="EURPLN", target=TargetLevel(level=4.40))), ME)
    assert any(n.code == "REPORT_CURRENCY_DROPPED" for n in moved.notices)
    assert moved.sizing_basis.report_currency == "EUR"


# --- crypto (synthetic data) -------------------------------------------------------------------------


def _btc(svc, level=115_000, **risk):
    return svc.prepare_analysis(PrepareAnalysisRequest(
        view_change=ViewUpdate(pair="BTCUSD", expiry=FEB, target=TargetLevel(level=level)),
        risk=RiskUpdate(**risk) if risk else None), ME)


def test_crypto_defaults_to_usd_amounts_and_a_usd_100m_size(crypto_svc):
    ctx = _btc(crypto_svc)
    assert ctx.status == "complete", ctx.notices
    sb = ctx.sizing_basis
    assert (sb.report_currency, sb.capital.currency, sb.capital.amount) == ("USD", "USD", 100_000_000)
    assert "BTCUSD" in ctx.supported_pairs
    assert "100,000,000 USD" in ctx.context_summary
    r = crypto_svc.compare_structures(CompareStructuresRequest(context=_ref(ctx), include_vanilla=True,
                                                               engine_alternatives=4), ME)
    assert r.status == "complete" and r.candidates
    assert {c.structure.premium.currency for c in r.candidates} == {"USD"}
    assert all(c.structure.legs[0].strike == round(c.structure.legs[0].strike) for c in r.candidates)  # 0 dp


def test_crypto_in_btc_does_not_rerank(crypto_svc):
    req = lambda ctx: CompareStructuresRequest(context=_ref(ctx), include_vanilla=True, engine_alternatives=4)
    usd = crypto_svc.compare_structures(req(_btc(crypto_svc)), ME)
    btc = crypto_svc.compare_structures(req(_btc(crypto_svc, report_currency="BTC")), ME)
    assert [c.structure.label for c in usd.candidates] == [c.structure.label for c in btc.candidates]
    assert {c.structure.premium.currency for c in btc.candidates} == {"BTC"}
    assert "showing BTC does not re-rank" in btc.sizing_basis.currency_note


def test_crypto_reads_back_as_cash_settled_with_whole_dollar_labels(crypto_svc):
    ctx = _btc(crypto_svc, level=88_000)
    assert ctx.resolved_view.settlement == "cash_settled"
    assert "cash-settled in USD" in ctx.context_summary
    r = crypto_svc.compare_structures(CompareStructuresRequest(context=_ref(ctx), include_vanilla=False, per_family=3,
                                                               engine_alternatives=3, families=("1x2x1_spread",)), ME)
    import re
    wings = [c.structure.label.split("/")[-1].strip() for c in r.candidates]
    assert wings and all(re.fullmatch(r"\d+", w) for w in wings), wings     # BTC levels in whole dollars
