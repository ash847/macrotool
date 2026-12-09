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


def test_a_credit_kept_while_the_options_pay_nothing_does_not_count(market):
    # Founder 2026-12-03: "must pay there". USDBRL 1x2 30Δ/20Δ at 5.60 shows a positive target P&L, but it is
    # only the credit collected: the options are worth nothing at 5.60 (same P&L at 5.40). It must be flagged.
    svc, _, ref = _ctx(market, True)
    out = svc.price_structure(PriceStructureRequest(
        context=ref, structure=StructureSpec(grammar="1x2 30d/20d")), ME)
    assert out.evidence.target_pnl.amount > 0
    msgs = [n.message for n in out.notices if n.code == "CONFLICTS_WITH_TARGET_PREFERENCE"]
    assert msgs and "only premium collected" in msgs[0]


def test_when_preferences_leave_nothing_macrotool_says_so_plainly(market):
    # USDBRL 5.30 sits just inside the forward (5.311): no structure pays there once premium is counted.
    svc = MacroToolService(market, LocalConfigProvider(), elicitation_rules=NO_QUESTIONS)
    r = svc.prepare_analysis(PrepareAnalysisRequest(
        view_change=ViewUpdate(pair="USDBRL", expiry=FEB, target=TargetLevel(level=5.30)),
        objectives=ObjectivesUpdate(pay_at_target=True)), ME)
    out = svc.compare_structures(CompareStructuresRequest(
        context=ContextRef(context_id=r.context_id, version=r.context_version), engine_alternatives=4), ME)
    assert out.candidates == ()
    by_code = {n.code: n.message for n in out.notices}
    assert "make money at the target" in by_code["PREFERENCES_LEAVE_NOTHING"]
    assert "ask the PM which one to relax" in by_code["PREFERENCES_LEAVE_NOTHING"]
    assert "premium is counted" in by_code["NO_VANILLA_REFERENCE"]
    assert "preferences ruled out" in by_code["NO_ALTERNATIVES"]


def test_a_switched_off_family_is_reported_as_not_offered(market):
    # 2026-12-03: the risk reversal is switched off in the affinity file by an unreachable gate (999σ). It was
    # reported as "target too close to spot", which invites the PM to move the target. It is simply not offered.
    svc = MacroToolService(market, LocalConfigProvider(), elicitation_rules=NO_QUESTIONS)
    for level in (5.30, 5.60, 7.00):
        r = svc.prepare_analysis(PrepareAnalysisRequest(
            view_change=ViewUpdate(pair="USDBRL", expiry=FEB, target=TargetLevel(level=level))), ME)
        out = svc.compare_structures(CompareStructuresRequest(
            context=ContextRef(context_id=r.context_id, version=r.context_version), engine_alternatives=4), ME)
        rr = [e for e in out.exclusions if e.family == "risk_reversal"]
        assert rr and rr[0].reason_code == "family_disabled" and "Not offered" in rr[0].reason


# --- 'It stops at the target' → must pay at the target (founder, 2026-12-09) ---------------------------------


def _stops_there(market, **objectives):
    svc = MacroToolService(market, LocalConfigProvider(), elicitation_rules=NO_QUESTIONS)
    r = svc.prepare_analysis(PrepareAnalysisRequest(
        view_change=ViewUpdate(pair="USDBRL", expiry=FEB, target=TargetLevel(level=5.60)),
        objectives=ObjectivesUpdate(**objectives)), ME)
    return svc, r


def _held(svc, r):
    return svc.store.get_context(r.context_id, r.context_version, ME)


def test_saying_the_move_stops_at_the_target_turns_on_pay_at_target(market):
    svc, r = _stops_there(market, participate_beyond_target=False)
    ctx = _held(svc, r)
    assert ctx.inputs.objectives.pay_at_target is True
    assert ctx.field_sources["objectives.pay_at_target"] == "inferred"
    assert any(n.code == "PAY_AT_TARGET_DEFAULT" for n in r.notices)
    assert "must make money at the target itself" in r.context_summary
    out = svc.compare_structures(CompareStructuresRequest(
        context=ContextRef(context_id=r.context_id, version=r.context_version), engine_alternatives=4), ME)
    assert out.candidates and all(c.structure.target_pnl.amount > 0 for c in out.candidates)
    assert any(a.field == "objectives.pay_at_target" and a.source == "inferred" for a in out.assumptions)


def test_the_pms_own_answer_wins(market):
    svc, r = _stops_there(market, participate_beyond_target=False, pay_at_target=False)
    ctx = _held(svc, r)
    assert ctx.inputs.objectives.pay_at_target is False
    assert not any(n.code == "PAY_AT_TARGET_DEFAULT" for n in r.notices)


def test_silence_on_the_overshoot_changes_nothing(market):
    # Not saying anything about the overshoot is not "it stops there": the old default stands.
    svc, r, _ = _ctx(market, None)
    assert _held(svc, r).inputs.objectives.pay_at_target is False


def test_the_default_goes_when_its_reason_does(market):
    svc, r = _stops_there(market, participate_beyond_target=False)
    r2 = svc.prepare_analysis(PrepareAnalysisRequest(
        context=ContextRef(context_id=r.context_id, version=r.context_version),
        objectives=ObjectivesUpdate(participate_beyond_target=True)), ME)
    ctx = _held(svc, r2)
    assert ctx.inputs.objectives.pay_at_target is False
    assert "objectives.pay_at_target" not in ctx.field_sources


def test_the_overshoot_answer_sets_it_too(market):
    # Answering MacroTool's own question "the target is sufficiently aggressive" is the PM saying it stops there.
    from v2.private.elicitation import load_rules
    svc = MacroToolService(market, LocalConfigProvider(), elicitation_rules=load_rules())
    r = svc.prepare_analysis(PrepareAnalysisRequest(
        view_change=ViewUpdate(pair="USDBRL", expiry=FEB, target=TargetLevel(level=5.60))), ME)
    assert any(q.question_id == "q-overshoot" for q in r.questions), [q.question_id for q in r.questions]
    r2 = svc.prepare_analysis(PrepareAnalysisRequest(
        context=ContextRef(context_id=r.context_id, version=r.context_version),
        answers=[{"question_id": "q-overshoot", "option_id": "target_aggressive"}]), ME)
    ctx = _held(svc, r2)
    assert ctx.inputs.objectives.pay_at_target is True
    assert ctx.field_sources["objectives.pay_at_target"] == "inferred"
    assert not any(q.question_id == "q-target-precision" for q in r2.questions)
