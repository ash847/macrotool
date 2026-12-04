"""Overshoot participation (founder, 2026-12-02): 'spot can easily carry on and I want to participate'
keeps only structures whose expiry payoff keeps rising past the target."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from v2.contracts.common import ContextRef
from v2.contracts.context import ObjectivesUpdate, Owner, TargetLevel, ViewUpdate
from v2.contracts.tools import CompareStructuresRequest, PrepareAnalysisRequest
from v2.engine.config import LocalConfigProvider
from v2.engine.facade import participates_beyond
from v2.engine.market import MarketData
from v2.service import MacroToolService

ME = Owner(tenant_id="fund-a", user_id="pm-1")
FEB = date(2027, 2, 19)


def call(k):
    return lambda s: np.maximum(s - k, 0.0) / s


def put(k):
    return lambda s: np.maximum(k - s, 0.0) / s


@pytest.mark.parametrize("name, payoff, is_call, ok", [
    ("vanilla call", call(5.5), True, True),
    ("vanilla put", put(150.0), False, True),
    ("call spread capped above target", lambda s: call(5.5)(s) - call(5.9)(s), True, False),
    ("1x2 call", lambda s: call(5.5)(s) - 2 * call(5.9)(s), True, False),
    ("1x2 put", lambda s: put(150.0)(s) - 2 * put(146.0)(s), False, False),
    ("digital call", lambda s: (s > 5.5).astype(float), True, False),
    ("risk reversal", lambda s: call(5.7)(s) - put(5.0)(s), True, True),
])
def test_the_payoff_check(name, payoff, is_call, ok):
    target = 5.6 if is_call else 148.0
    assert participates_beyond(payoff, target, 0.05, is_call) is ok, name


@pytest.fixture(scope="module")
def market():
    return MarketData.load()


def _compare(market, participate: bool | None):
    svc = MacroToolService(market, LocalConfigProvider(), elicitation_rules={"max_questions_per_round": 3, "rules": []})
    obj = ObjectivesUpdate(participate_beyond_target=participate) if participate is not None else None
    r = svc.prepare_analysis(PrepareAnalysisRequest(
        view_change=ViewUpdate(pair="USDBRL", expiry=FEB, target=TargetLevel(level=5.60)), objectives=obj), ME)
    return r, svc.compare_structures(CompareStructuresRequest(
        context=ContextRef(context_id=r.context_id, version=r.context_version), engine_alternatives=4), ME)


def test_the_filter_drops_structures_that_stop_paying_past_the_target(market):
    _, off = _compare(market, None)
    r, on = _compare(market, True)
    off_families = {c.structure.label.split()[0] for c in off.candidates}
    assert off_families & {"1x2_spread", "1x1.5_spread", "european_rko", "1x2x1_spread"}  # baseline has them
    for c in on.candidates:
        assert not c.structure.label.startswith(("1x2", "1x1", "european_rko", "european_digital", "seagull")), \
            c.structure.label
    assert any(e.reason_code == "pm_overshoot_participation" for e in on.exclusions)
    assert "must keep paying if spot runs past the target" in r.context_summary


def test_the_question_is_asked_and_a_stated_answer_closes_it(market):
    svc = MacroToolService(market, LocalConfigProvider())
    r = svc.prepare_analysis(PrepareAnalysisRequest(
        view_change=ViewUpdate(pair="USDBRL", expiry=FEB, target=TargetLevel(level=5.60))), ME)
    asked = [q.question_id for q in r.questions]
    assert "q-overshoot" in asked and asked.index("q-tail-side") < asked.index("q-overshoot")
    stated = svc.prepare_analysis(PrepareAnalysisRequest(
        view_change=ViewUpdate(pair="USDBRL", expiry=FEB, target=TargetLevel(level=5.60)),
        objectives=ObjectivesUpdate(participate_beyond_target=False)), ME)
    assert "q-overshoot" not in {q.question_id for q in stated.questions}


def test_a_capped_put_spread_does_not_count_as_participating():
    # Found 2026-12-03: a 1x1 put spread pays a fixed quote amount past its lower strike; per base-ccy notional
    # that is (K1−K2)/S, which grows only because spot fell. It must not pass as "keeps paying".
    import numpy as np
    from v2.engine.facade import participates_beyond

    k1, k2 = 155.0, 150.0
    put_spread = lambda s: (np.maximum(k1 - s, 0.0) - np.maximum(k2 - s, 0.0)) / s
    vanilla_put = lambda s: np.maximum(k1 - s, 0.0) / s
    assert not participates_beyond(put_spread, 150.0, 0.05, is_call=False)
    assert participates_beyond(vanilla_put, 150.0, 0.05, is_call=False)
