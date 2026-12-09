"""Today, the expiry and the market data date are three different dates (founder, 2026-12-09).

A tenor counts from today, and so does the option's time to expiry; the market data date (16 Sep 2026
in the shipped snapshot) only says how old the prices are. In testing, "6m" was counted from the market
data date and "mid-March" was read against it.
"""

from datetime import date, datetime, timezone

import pytest
from pydantic import ValidationError

from v2.contracts.context import Owner
from v2.contracts.context import ViewUpdate
from v2.contracts.tools import CompareStructuresRequest, PrepareAnalysisRequest
from v2.engine.config import LocalConfigProvider
from v2.engine.dates import expiry_from_tenor, normalise_tenor, roll_weekend
from v2.engine.facade import EngineFacade
from v2.engine.market import MarketData
from v2.service.service import MacroToolService

TODAY = date(2026, 12, 9)          # a Wednesday, after the snapshot's 16 Sep 2026
CALLER = Owner(tenant_id="t", user_id="u")
NO_QUESTIONS = {"max_questions_per_round": 3, "rules": []}


@pytest.fixture(scope="module")
def market():
    return MarketData.load()


def _svc(market, today=TODAY):
    return MacroToolService(market, LocalConfigProvider(), elicitation_rules=NO_QUESTIONS,
                            clock=lambda: datetime(today.year, today.month, today.day, 14, tzinfo=timezone.utc))


def _prepare(svc, **view):
    return svc.prepare_analysis(PrepareAnalysisRequest(brief="x", view_change={
        "pair": "USDJPY", "target": {"kind": "level", "level": 145.0}, **view}), CALLER)


# --- tenor arithmetic ---------------------------------------------------------


@pytest.mark.parametrize("tenor,expected,rolled", [
    ("6m", date(2027, 6, 9), False),          # calendar months, not 182 days
    ("3m", date(2027, 3, 9), False),
    ("1y", date(2027, 12, 9), False),
    ("2w", date(2026, 12, 23), False),
    ("45d", date(2027, 1, 25), True),         # Sat 23 Jan → Mon 25 Jan
])
def test_a_tenor_counts_from_today_in_calendar_months(tenor, expected, rolled):
    assert expiry_from_tenor(TODAY, tenor) == (expected, rolled)


def test_month_ends_clamp_and_weekends_roll_to_monday():
    assert expiry_from_tenor(date(2026, 8, 31), "6m") == (date(2027, 3, 1), True)   # 28 Feb 2027 is a Sunday
    assert expiry_from_tenor(date(2026, 1, 31), "1m") == (date(2026, 3, 2), True)   # 28 Feb 2026 is a Saturday
    assert roll_weekend(date(2026, 12, 12)) == date(2026, 12, 14)                     # Saturday
    assert roll_weekend(date(2026, 12, 9)) == date(2026, 12, 9)


@pytest.mark.parametrize("text,norm", [("6M", "6m"), ("6 months", "6m"), (" 1 year ", "1y"), ("2 weeks", "2w")])
def test_tenor_wording_is_normalised(text, norm):
    assert normalise_tenor(text) == norm
    assert ViewUpdate(tenor=text).tenor == norm


@pytest.mark.parametrize("bad", ["six months", "0m", "3q", "-1m", ""])
def test_a_tenor_that_isnt_one_is_refused(bad):
    with pytest.raises(ValidationError):
        ViewUpdate(tenor=bad)


# --- the service --------------------------------------------------------------


def test_6m_is_six_months_from_today_not_from_the_market_data_date(market):
    assert market.ref.as_of == date(2026, 9, 16)
    r = _prepare(_svc(market), tenor="6m")
    assert r.status == "complete"
    assert r.resolved_view.expiry == date(2027, 6, 9)
    assert r.resolved_view.horizon_days == (date(2027, 6, 9) - TODAY).days == 182
    assert r.dates.today == TODAY and r.dates.market_data_date == date(2026, 9, 16)
    assert r.market.today == TODAY and r.market.market_data_date == date(2026, 9, 16)
    note = next(n for n in r.notices if n.code == "TENOR_RESOLVED")
    assert "09 Dec 2026" in note.message and "09 Jun 2027" in note.message
    assert "182 days from today, 09 Dec 2026" in r.context_summary


def test_time_to_expiry_counts_from_today(market):
    # The same expiry is a shorter option today than it was on the market data date.
    expiry = date(2027, 6, 9)
    today = EngineFacade(market, LocalConfigProvider().current(), today=TODAY)
    then = EngineFacade(market, LocalConfigProvider().current(), today=market.ref.as_of)
    svc = _svc(market)
    inputs = svc.store.get_context(*_ctx(_prepare(svc, expiry=expiry.isoformat())), CALLER).inputs
    a, b = today.resolve(inputs), then.resolve(inputs)
    assert a.resolved_view.horizon_days == 182 and b.resolved_view.horizon_days == 266
    assert a.market_fields["atm_vol_pct"] != b.market_fields["atm_vol_pct"] or \
        a.market_fields["forward"] != b.market_fields["forward"]


def _ctx(r):
    return r.context_id, r.context_version


def test_an_expiry_between_the_market_data_date_and_today_has_expired(market):
    r = _prepare(_svc(market), expiry="2026-11-20")       # after 16 Sep, before 9 Dec
    assert r.status == "unsupported"
    msg = next(n for n in r.notices if n.code == "EXPIRED").message
    assert "today (09 Dec 2026)" in msg


def test_the_illustrative_notice_names_both_dates(market):
    r = _prepare(_svc(market), tenor="3m")
    msg = next(n for n in r.notices if n.code == "ILLUSTRATIVE_DATA").message
    assert "16 Sep 2026" in msg and "used as today's market" in msg and "from today, 09 Dec 2026" in msg


def test_every_result_carries_both_dates_even_before_a_view(market):
    svc = _svc(market)
    r = svc.prepare_analysis(PrepareAnalysisRequest(brief="long yen"), CALLER)
    assert r.status == "needs_input"
    assert r.dates.today == TODAY and r.dates.market_data_date == date(2026, 9, 16)
    c = svc.compare_structures(CompareStructuresRequest(context={"context_id": r.context_id,
                                                                 "version": r.context_version}), CALLER)
    assert c.dates.today == TODAY


def test_prices_from_yesterday_are_not_today(market):
    # Today is in the pricing key: the same context priced on another day is a different price.
    svc = _svc(market)
    r = _prepare(svc, expiry="2027-06-09")
    ctx = svc.store.get_context(*_ctx(r), CALLER)
    assert ctx.pricing_key(TODAY) != ctx.pricing_key(date(2026, 12, 10))
    tomorrow = _svc(market, date(2026, 12, 10))
    tomorrow.store = svc.store
    c1 = svc.compare_structures(CompareStructuresRequest(context={"context_id": r.context_id, "version": 1}), CALLER)
    c2 = tomorrow.compare_structures(CompareStructuresRequest(context={"context_id": r.context_id, "version": 1}),
                                     CALLER)
    assert c1.resolved_view.horizon_days == 182 and c2.resolved_view.horizon_days == 181
    assert c1.market.evidence_id != c2.market.evidence_id


def test_a_tenor_and_a_date_together_are_refused():
    with pytest.raises(ValidationError):
        ViewUpdate(expiry=date(2027, 6, 9), tenor="6m")


def test_the_guidance_keeps_the_three_dates_apart():
    from v2.mcp_adapter.server import GUIDANCE_PATH
    text = GUIDANCE_PATH.read_text(encoding="utf-8")
    for needle in ("DATES", "dates.today", "dates.market_data_date", "view_change.tenor",
                   "Never count a tenor or time to expiry from it"):
        assert needle in text, needle


def test_the_engine_has_no_default_today(market):
    with pytest.raises(TypeError):
        EngineFacade(market, LocalConfigProvider().current())   # today is required: no silent default
