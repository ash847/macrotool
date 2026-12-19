"""Private elicitation: ask only what could change the analysis, never twice, never leak the method."""

from __future__ import annotations

import copy
from datetime import date

import pytest

from v2.contracts.common import ContextRef
from v2.contracts.context import ObjectivesUpdate, Owner, RiskUpdate, TargetLevel, ViewUpdate
from v2.contracts.elicitation import Answer, AnswerOption, Question
from v2.contracts.tools import PrepareAnalysisRequest
from v2.engine.config import LocalConfigProvider
from v2.engine.market import MarketData
from v2.private.elicitation import Elicitor, RulesSelector, load_rules
from v2.private.elicitation.elicitor import Candidate
from v2.service import MacroToolService

ME = Owner(tenant_id="fund-a", user_id="pm-1")
FEB = date(2027, 2, 19)


@pytest.fixture(scope="module")
def market():
    return MarketData.load()


@pytest.fixture
def svc(market):
    return MacroToolService(market, LocalConfigProvider())


def _prepare(svc, pair="USDBRL", expiry=FEB, level=5.60, **kw):
    return svc.prepare_analysis(PrepareAnalysisRequest(
        view_change=ViewUpdate(pair=pair, expiry=expiry, target=TargetLevel(level=level)), **kw), ME)


def _ref(r):
    return ContextRef(context_id=r.context_id, version=r.context_version)


def test_asks_about_tails_when_the_answer_changes_the_top_pick(svc):
    r = _prepare(svc)
    assert [q.question_id for q in r.questions][0] == "q-tail-side"   # first: highest priority
    q = r.questions[0]
    assert not q.blocking and q.default_if_unanswered and q.answer_kind == "choice"
    assert [o.option_id for o in q.options] == ["no_short_options", "short_downside_only",
                                                 "short_upside_only", "explore_all"]
    assert q.ask_before_results     # founder 2026-12-01: ask before results unless already answered
    labels = {o.option_id: o.label for o in q.options}   # founder 2026-12-03: name the pair, not up/downside
    assert labels["short_downside_only"] == "I don't mind being short if USDBRL falls, but never if it rises"
    assert labels["short_upside_only"] == "I don't mind being short if USDBRL rises, but never if it falls"
    assert r.readiness == "ready_with_defaults" and r.status == "complete"


def test_ask_before_results_is_off_unless_the_rule_says_so_and_never_on_blocking(market):
    rules = copy.deepcopy(load_rules())
    tail = next(r for r in rules["rules"] if r["issue"] == "tail_side")
    tail["ask_before_results"] = True
    tail["blocking"] = True
    tail["default_if_unanswered"] = None
    svc = MacroToolService(market, LocalConfigProvider(), elicitation_rules=rules)
    r = _prepare(svc)
    q = next(q for q in r.questions if q.question_id == "q-tail-side")
    assert q.blocking and not q.ask_before_results
    kelly = next(r for r in load_rules()["rules"] if r["issue"] == "kelly_distribution")
    assert "ask_before_results" not in kelly


def test_top_3_asks_when_the_answer_changes_the_top_three_but_not_number_one(market):
    """Founder 2026-12-01: the tail question fires if the answer changes anything in the top 3."""
    def asked(materiality):
        rules = copy.deepcopy(load_rules())
        next(r for r in rules["rules"] if r["issue"] == "tail_side")["materiality"] = materiality
        svc = MacroToolService(market, LocalConfigProvider(), elicitation_rules=rules)
        r = _prepare(svc, pair="GBPUSD", expiry=date(2027, 3, 19), level=1.2846)
        return "q-tail-side" in {q.question_id for q in r.questions}
    assert asked("top_3_changes") and not asked("top_pick_changes")
    assert next(r for r in load_rules()["rules"] if r["issue"] == "tail_side")["materiality"] == "top_3_changes"


def test_skips_the_question_when_every_answer_gives_the_same_top_pick(svc):
    r = _prepare(svc, pair="USDJPY", expiry=date(2026, 12, 18), level=140.0)
    assert "q-tail-side" not in {q.question_id for q in r.questions}


def test_a_stated_tail_preference_is_not_asked_about(svc):
    r = _prepare(svc, objectives=ObjectivesUpdate(tail_constraint="both"))
    assert "q-tail-side" not in {q.question_id for q in r.questions}


def test_an_answer_updates_the_context_and_closes_the_question(svc):
    r1 = _prepare(svc)
    r2 = svc.prepare_analysis(PrepareAnalysisRequest(
        context=_ref(r1), answers=(Answer(question_id="q-tail-side", option_id="short_downside_only"),)), ME)
    ctx = svc.store.get_context(r2.context_id, r2.context_version, ME)
    assert ctx.inputs.objectives.tail_constraint == "higher_spot"
    assert ctx.field_sources["objectives.tail_constraint"] == "pm_confirmed"
    assert "q-tail-side" not in {q.question_id for q in r2.questions}


def _answer_tail(svc, option_id, who=ME, **kw):
    r1 = svc.prepare_analysis(PrepareAnalysisRequest(
        view_change=ViewUpdate(pair="USDBRL", expiry=FEB, target=TargetLevel(level=5.60))), who)
    return svc.prepare_analysis(PrepareAnalysisRequest(
        context=_ref(r1), answers=(Answer(question_id="q-tail-side", option_id=option_id),)), who)


def test_a_remembered_answer_carries_into_the_clients_next_analysis_on_the_same_pair(svc):
    """Founder 2026-12-01: skip the tail question if this client answered it before (any conversation).
    Narrowed 2026-12-19 (Vincent, cases 012 and 013): only for the same pair."""
    _answer_tail(svc, "no_short_options")
    later = Owner(tenant_id=ME.tenant_id, user_id=ME.user_id, conversation_id="another-chat")
    r = svc.prepare_analysis(PrepareAnalysisRequest(
        view_change=ViewUpdate(pair="USDBRL", expiry=date(2027, 3, 19), target=TargetLevel(level=5.70))), later)
    assert "q-tail-side" not in {q.question_id for q in r.questions}
    ctx = svc.store.get_context(r.context_id, r.context_version, later)
    assert ctx.inputs.objectives.tail_constraint == "both"
    assert ctx.field_sources["objectives.tail_constraint"] == "client_profile"
    note = next(n for n in r.notices if n.code == "CLIENT_PREFERENCE_APPLIED")
    assert "I do not want to be short any optionality" in note.message and "for USDBRL" in note.message


def test_a_remembered_answer_does_not_carry_to_another_pair(svc):
    _answer_tail(svc, "no_short_options")
    later = Owner(tenant_id=ME.tenant_id, user_id=ME.user_id, conversation_id="another-chat")
    r = svc.prepare_analysis(PrepareAnalysisRequest(
        view_change=ViewUpdate(pair="GBPUSD", expiry=date(2027, 3, 19), target=TargetLevel(level=1.2846))), later)
    assert "q-tail-side" in {q.question_id for q in r.questions}
    assert "CLIENT_PREFERENCE_APPLIED" not in {n.code for n in r.notices}
    assert svc.store.get_context(r.context_id, r.context_version, later).inputs.objectives.tail_constraint == "none"


def test_switching_pair_drops_the_remembered_answer_but_keeps_one_stated_in_the_chat(svc):
    _answer_tail(svc, "no_short_options")                                    # remembered for USDBRL
    chat = Owner(tenant_id=ME.tenant_id, user_id=ME.user_id, conversation_id="chat-2")
    r1 = svc.prepare_analysis(PrepareAnalysisRequest(
        view_change=ViewUpdate(pair="USDBRL", expiry=FEB, target=TargetLevel(level=5.60))), chat)
    assert any(n.code == "CLIENT_PREFERENCE_APPLIED" for n in r1.notices)
    r2 = svc.prepare_analysis(PrepareAnalysisRequest(
        context=_ref(r1), view_change=ViewUpdate(pair="GBPUSD", expiry=date(2027, 3, 19),
                                                 target=TargetLevel(level=1.2846))), chat)
    assert r2.new_context
    assert any(n.code == "CLIENT_PREFERENCE_NOT_CARRIED" for n in r2.notices)
    assert svc.store.get_context(r2.context_id, r2.context_version, chat).inputs.objectives.tail_constraint == "none"

    stated = svc.prepare_analysis(PrepareAnalysisRequest(
        view_change=ViewUpdate(pair="EURUSD", expiry=FEB, target=TargetLevel(level=1.25)),
        objectives=ObjectivesUpdate(tail_constraint="both")), chat)
    moved = svc.prepare_analysis(PrepareAnalysisRequest(
        context=_ref(stated), view_change=ViewUpdate(pair="GBPUSD", expiry=date(2027, 3, 19),
                                                     target=TargetLevel(level=1.2846))), chat)
    assert svc.store.get_context(moved.context_id, moved.context_version, chat).inputs.objectives.tail_constraint == "both"


def test_what_the_host_sends_now_beats_the_remembered_answer(svc):
    _answer_tail(svc, "no_short_options")
    r = _prepare(svc, objectives=ObjectivesUpdate(tail_constraint="none"))
    ctx = svc.store.get_context(r.context_id, r.context_version, ME)
    assert ctx.inputs.objectives.tail_constraint == "none"
    assert "CLIENT_PREFERENCE_APPLIED" not in {n.code for n in r.notices}


def test_remembered_answers_are_per_client_and_a_decline_is_not_remembered(svc):
    _answer_tail(svc, "no_short_options")
    other = Owner(tenant_id="fund-b", user_id="pm-9")
    assert "q-tail-side" in {q.question_id for q in _prepare_as(svc, other).questions}
    r1 = _prepare_as(svc, Owner(tenant_id="fund-c", user_id="pm-2"))
    svc.prepare_analysis(PrepareAnalysisRequest(
        context=_ref(r1), answers=(Answer(question_id="q-tail-side", declined=True),)),
        Owner(tenant_id="fund-c", user_id="pm-2"))
    assert "q-tail-side" in {q.question_id for q in _prepare_as(svc, Owner(tenant_id="fund-c", user_id="pm-2")).questions}


def test_without_remember_answer_nothing_carries_over(market):
    rules = copy.deepcopy(load_rules())
    next(r for r in rules["rules"] if r["issue"] == "tail_side").pop("remember_answer")
    svc = MacroToolService(market, LocalConfigProvider(), elicitation_rules=rules)
    _answer_tail(svc, "no_short_options")
    assert "q-tail-side" in {q.question_id for q in _prepare(svc).questions}


def _prepare_as(svc, who):
    return svc.prepare_analysis(PrepareAnalysisRequest(
        view_change=ViewUpdate(pair="USDBRL", expiry=FEB, target=TargetLevel(level=5.60))), who)


def test_a_declined_question_is_not_asked_again(svc):
    r1 = _prepare(svc)
    r2 = svc.prepare_analysis(PrepareAnalysisRequest(
        context=_ref(r1), answers=(Answer(question_id="q-tail-side", declined=True),)), ME)
    assert "q-tail-side" not in {q.question_id for q in r2.questions}
    assert svc.store.get_context(r2.context_id, r2.context_version, ME).inputs.objectives.tail_constraint == "none"
    r3 = svc.prepare_analysis(PrepareAnalysisRequest(
        context=_ref(r2), objectives=ObjectivesUpdate(primary_objective="Keep cost low")), ME)
    assert "q-tail-side" not in {q.question_id for q in r3.questions}


def test_an_unknown_option_is_refused(svc):
    r1 = _prepare(svc)
    r2 = svc.prepare_analysis(PrepareAnalysisRequest(
        context=_ref(r1), answers=(Answer(question_id="q-tail-side", option_id="sometimes"),)), ME)
    assert r2.readiness == "unsupported" and r2.notices[0].code == "UNKNOWN_OPTION"


def test_kelly_question_is_parked(svc):
    """Founder 2026-12-02: Kelly is parked until the other questions work; the rule stays, switched off."""
    r = _prepare(svc, risk=RiskUpdate(sizing_method="kelly"), objectives=ObjectivesUpdate(tail_constraint="none"))
    assert "q-kelly-distribution" not in {q.question_id for q in r.questions}


def test_kelly_without_a_distribution_asks_for_one_when_enabled(market):
    rules = copy.deepcopy(load_rules())
    next(r for r in rules["rules"] if r["issue"] == "kelly_distribution")["enabled"] = True
    svc = MacroToolService(market, LocalConfigProvider(), elicitation_rules=rules)
    r = _prepare(svc, risk=RiskUpdate(sizing_method="kelly"),
                 objectives=ObjectivesUpdate(tail_constraint="none"))
    q = next(q for q in r.questions if q.question_id == "q-kelly-distribution")
    assert q.answer_kind == "context_field" and q.context_field == "risk.distribution"
    assert "fixed loss" in q.default_if_unanswered


def test_disabled_rules_are_never_asked(svc):
    r = _prepare(svc)  # no capital, no loss budget, no path: D5 and D6 rules are off
    assert not {"q-risk-budget", "q-expected-path"} & {q.question_id for q in r.questions}


def test_nothing_private_reaches_the_host(svc):
    r = _prepare(svc, risk=RiskUpdate(sizing_method="kelly"))
    text = r.model_dump_json()
    for rule in load_rules()["rules"]:
        assert rule["decision_consequence"] not in text
        assert rule["source"] not in text
    assert "decision_consequence" not in text and '"issue"' not in text


def test_the_private_records_are_kept_server_side(svc):
    r = _prepare(svc)
    state = svc.store.get_elicitation(r.context_id, r.context_version, ME)
    assert state.questions[0].issue == "tail_side" and state.questions[0].decision_consequence


def test_untestable_questions_are_kept_and_the_budget_is_respected(market):
    from v2.contracts.context import AnalysisInputs, PmView
    from v2.engine.facade import EngineFacade

    facade = EngineFacade(market, LocalConfigProvider().current(), today=market.ref.as_of)
    inputs = AnalysisInputs(view=PmView(pair="USDBRL", expiry=FEB, target=TargetLevel(level=5.6)))
    run = Elicitor(facade, engine_call_limit=0).run(inputs, {}, facade.resolve(inputs), set())
    assert run.engine_calls == 0
    assert [q.question_id for q in run.questions] == ["q-tail-side", "q-overshoot", "q-target-precision"]
    assert all(c.material is None for c in run.considered)


@pytest.mark.parametrize("pair,level", [("USDBRL", 5.60), ("USDJPY", 150.0), ("EURUSD", 1.20)])
def test_shared_pricing_gives_the_same_picks_as_separate_runs(market, monkeypatch, pair, level):
    # 2026-12-03: the materiality runs price once and re-filter per answer. Must match pricing each run afresh.
    import contextlib

    from v2.contracts.context import AnalysisInputs, PmView
    from v2.engine import facade as facade_mod

    facade = facade_mod.EngineFacade(market, LocalConfigProvider().current(), today=market.ref.as_of)
    inputs = AnalysisInputs(view=PmView(pair=pair, expiry=FEB, target=TargetLevel(level=level)))
    shared = Elicitor(facade).run(inputs, {}, facade.resolve(inputs), set())
    monkeypatch.setattr(facade_mod, "shared_pricing", contextlib.nullcontext)
    separate = Elicitor(facade).run(inputs, {}, facade.resolve(inputs), set())
    assert [c.picks for c in shared.considered] == [c.picks for c in separate.considered]
    assert any(c.picks for c in shared.considered)
    assert shared.engine_calls == separate.engine_calls == 9


def test_rules_selector_orders_by_priority_and_caps():
    def cand(issue, priority, material):
        q = Question(question_id=f"q-{issue}", issue=issue, wording="w", priority=1, reason="r", blocking=False,
                     decision_consequence="c")
        return Candidate({"issue": issue, "priority": priority}, q, material)

    chosen = RulesSelector().select(
        [cand("a", 30, True), cand("b", 10, None), cand("c", 20, False), cand("d", 5, True), cand("e", 40, True)], 3)
    assert [c.rule["issue"] for c in chosen] == ["d", "b", "a"]


def test_rules_file_is_well_formed():
    rules = load_rules()
    assert rules["max_questions_per_round"] <= 3
    for rule in rules["rules"]:
        q = Question(question_id="q", issue=rule["issue"], wording=rule["wording"], priority=1,
                     reason=rule["reason"], blocking=rule["blocking"], answer_kind=rule["answer_kind"],
                     options=tuple(AnswerOption(option_id=o["option_id"], label=o["label"])
                                   for o in rule.get("options", ())),
                     context_field=rule.get("context_field"), decision_consequence=rule["decision_consequence"])
        assert q.for_host()
        assert rule["materiality"] in {"top_pick_changes", "top_3_changes", "always"}
        for option in rule.get("options", ()):
            assert set(option["update"]) <= {"view", "objectives", "risk"}
