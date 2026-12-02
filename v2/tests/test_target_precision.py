"""Target precision (founder, 2026-12-02): 'Yes, need to make money at the target' keeps only structures whose
net P&L at the target at expiry, premium included, is positive."""

from __future__ import annotations

from datetime import date

import pytest

from v2.contracts.common import ContextRef
from v2.contracts.context import ObjectivesUpdate, Owner, TargetLevel, ViewUpdate
from v2.contracts.structures import StructureSpec
from v2.contracts.tools import CompareStructuresRequest, PrepareAnalysisRequest, PriceStructureRequest
from v2.engine.config import LocalConfigProvider
from v2.engine.market import MarketData
from v2.service import MacroToolService

ME = Owner(tenant_id="fund-a", user_id="pm-1")
FEB = date(2027, 2, 19)
NO_QUESTIONS = {"max_questions_per_round": 3, "rules": []}


@pytest.fixture(scope="module")
def market():
    return MarketData.load()


def _ctx(market, pay: bool | None, rules=NO_QUESTIONS):
    svc = MacroToolService(market, LocalConfigProvider(), elicitation_rules=rules)
    obj = ObjectivesUpdate(pay_at_target=pay) if pay is not None else None
    r = svc.prepare_analysis(PrepareAnalysisRequest(
        view_change=ViewUpdate(pair="USDBRL", expiry=FEB, target=TargetLevel(level=5.60)), objectives=obj), ME)
    return svc, r, ContextRef(context_id=r.context_id, version=r.context_version)


def _compare(market, pay):
    svc, r, ref = _ctx(market, pay)
    return r, svc.compare_structures(CompareStructuresRequest(context=ref, engine_alternatives=4), ME)


def test_every_recommended_structure_makes_money_at_the_target(market):
    _, off = _compare(market, None)
    r, on = _compare(market, True)
    # Baseline (dry run 2026-12-01): engine picks that buy above 5.60 and earn nothing there.
    assert any(c.structure.target_pnl is None or c.structure.target_pnl.amount <= 0 for c in off.candidates)
    assert on.candidates
    for c in on.candidates:
        assert c.structure.target_pnl is not None and c.structure.target_pnl.amount > 0, c.structure.label
    # The filter works per construction: a family stays if any of its constructions pays at the target
    # (USDBRL: 1x1.5 moves from 25Δ/15Δ, losing at 5.60, to 40Δ/20Δ, which pays). Losers are gone.
    losers = {c.structure.label for c in off.candidates if c.structure.target_pnl.amount <= 0}
    assert losers and not losers & {c.structure.label for c in on.candidates}
    assert "must make money at the target itself" in r.context_summary


def test_a_named_structure_that_fails_is_priced_with_a_warning(market):
    svc, _, ref = _ctx(market, True)
    out = svc.price_structure(PriceStructureRequest(
        context=ref, structure=StructureSpec(grammar="1x2 25d/10d")), ME)
    assert out.evidence is not None
    assert "CONFLICTS_WITH_TARGET_PREFERENCE" in {n.code for n in out.notices}


def test_the_question_is_asked_and_a_stated_answer_closes_it(market):
    svc = MacroToolService(market, LocalConfigProvider())
    r = svc.prepare_analysis(PrepareAnalysisRequest(
        view_change=ViewUpdate(pair="USDBRL", expiry=FEB, target=TargetLevel(level=5.60))), ME)
    assert "q-target-precision" in {q.question_id for q in r.questions}
    _, stated, _ = _ctx(market, False, rules=None)
    assert "q-target-precision" not in {q.question_id for q in stated.questions}
