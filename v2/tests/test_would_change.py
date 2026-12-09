"""Questions with the results (founder, 2026-12-09: "B plus the list"). In "with_results" mode prepare_analysis
asks no specialist questions; compare_structures lists the open ones whose answer would change the engine's top
three, each answer tested on the engine."""

from __future__ import annotations

from datetime import date

import pytest

from v2.contracts.common import ContextRef
from v2.contracts.context import AnalysisInputs, Owner, TargetLevel, ViewUpdate
from v2.contracts.elicitation import Answer
from v2.contracts.tools import CompareStructuresRequest, PrepareAnalysisRequest
from v2.engine.config import LocalConfigProvider
from v2.engine.market import MarketData
from v2.service import MacroToolService

ME = Owner(tenant_id="fund-a", user_id="pm-1")
FEB = date(2027, 2, 19)
BRL = ViewUpdate(pair="USDBRL", expiry=FEB, target=TargetLevel(level=5.60))


@pytest.fixture(scope="module")
def market():
    return MarketData.load()


def _svc(market, **kw):
    return MacroToolService(market, LocalConfigProvider(), **kw)


def _ref(r):
    return ContextRef(context_id=r.context_id, version=r.context_version)


@pytest.fixture(scope="module")
def brl(market):
    svc = _svc(market, questions="with_results")
    r = svc.prepare_analysis(PrepareAnalysisRequest(view_change=BRL), ME)
    return svc, r, svc.compare_structures(CompareStructuresRequest(context=_ref(r), engine_alternatives=3), ME)


def test_prepare_asks_no_specialist_questions(brl):
    _, r, _ = brl
    assert r.status == "complete" and r.questions == ()


def test_compare_lists_the_questions_that_change_the_top_three(brl):
    _, _, c = brl
    ids = [w.question_id for w in c.would_change]
    assert ids == ["q-tail-side", "q-overshoot", "q-target-precision"]   # rule priority order
    for w in c.would_change:
        assert len(w.top_three_now) == 3
        assert any(e.changes_top_three for e in w.effects)
        for e in w.effects:
            assert e.changes_top_three == (set(e.top_three) != set(w.top_three_now))
    tail = c.would_change[0]
    assert "USDBRL" in next(e.label for e in tail.effects if e.option_id == "short_downside_only")
    assert not next(e for e in tail.effects if e.option_id == "explore_all").changes_top_three   # = the default


def test_an_answer_carries_its_derived_default(brl):
    # "The target is aggressive enough" also turns on paying at the target (2026-12-09), so its effect is the
    # same top three as answering "yes, make money at the target".
    _, _, c = brl
    overshoot = next(w for w in c.would_change if w.question_id == "q-overshoot")
    precision = next(w for w in c.would_change if w.question_id == "q-target-precision")
    aggressive = next(e for e in overshoot.effects if e.option_id == "target_aggressive")
    pay = next(e for e in precision.effects if e.option_id == "pay_at_target")
    assert aggressive.changes_top_three and aggressive.top_three == pay.top_three


def test_answer_by_question_id_applies_closes_and_is_remembered(market):
    svc = _svc(market, questions="with_results")
    r = svc.prepare_analysis(PrepareAnalysisRequest(view_change=BRL), ME)
    c = svc.compare_structures(CompareStructuresRequest(context=_ref(r), engine_alternatives=3), ME)
    tail = next(w for w in c.would_change if w.question_id == "q-tail-side")
    promised = next(e for e in tail.effects if e.option_id == "no_short_options").top_three
    r2 = svc.prepare_analysis(PrepareAnalysisRequest(
        context=_ref(r), answers=[Answer(question_id="q-tail-side", option_id="no_short_options")]), ME)
    assert r2.status == "complete" and "UNKNOWN_QUESTION" not in {n.code for n in r2.notices}
    c2 = svc.compare_structures(CompareStructuresRequest(context=_ref(r2), engine_alternatives=3), ME)
    assert "q-tail-side" not in {w.question_id for w in c2.would_change}
    shown = [x.structure.label for x in c2.candidates]
    assert set(promised) <= set(shown)          # what the list promised is what the PM then gets
    # Remembered for the next analysis (rule remember_answer).
    r3 = svc.prepare_analysis(PrepareAnalysisRequest(view_change=BRL), ME)
    assert "CLIENT_PREFERENCE_APPLIED" in {n.code for n in r3.notices}


def test_a_field_the_pm_sent_closes_its_question(market):
    from v2.contracts.context import ObjectivesUpdate
    svc = _svc(market, questions="with_results")
    r = svc.prepare_analysis(PrepareAnalysisRequest(view_change=BRL,
                                                    objectives=ObjectivesUpdate(tail_constraint="both")), ME)
    c = svc.compare_structures(CompareStructuresRequest(context=_ref(r)), ME)
    assert "q-tail-side" not in {w.question_id for w in c.would_change}


def test_before_results_mode_is_unchanged(market):
    svc = _svc(market)                       # default: questions before results
    r = svc.prepare_analysis(PrepareAnalysisRequest(view_change=BRL), ME)
    assert r.questions
    c = svc.compare_structures(CompareStructuresRequest(context=_ref(r)), ME)
    assert c.would_change == ()


def test_no_list_inline_or_without_private_rules(market, brl):
    _, r, _ = brl
    svc = _svc(market, questions="with_results")
    plain = _svc(market, questions="with_results", elicitation_rules={"max_questions_per_round": 3, "rules": []})
    rp = plain.prepare_analysis(PrepareAnalysisRequest(view_change=BRL), ME)
    assert plain.compare_structures(CompareStructuresRequest(context=_ref(rp)), ME).would_change == ()
    held = brl[0].store.get_context(r.context_id, r.context_version, ME).inputs
    assert isinstance(held, AnalysisInputs)
    assert svc.compare_structures(CompareStructuresRequest(inputs=held), ME).would_change == ()


def test_server_defaults_to_questions_with_results(monkeypatch):
    from v2.mcp_adapter.server import QUESTIONS_ENV, build_service
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv(QUESTIONS_ENV, raising=False)
    assert build_service("full").questions == "with_results"
    monkeypatch.setenv(QUESTIONS_ENV, "before_results")
    assert build_service("full").questions == "before_results"


def test_unknown_mode_is_refused(market):
    with pytest.raises(ValueError):
        _svc(market, questions="sometimes")
