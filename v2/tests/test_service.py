"""The application service: context versions, identity, follow-ups, mismatches and ownership.

These run the real engine through the service, the way the MCP adapter will.
"""

from __future__ import annotations

import itertools
from datetime import date, datetime, timezone

import pytest

from v2.contracts.common import ContextRef, Money
from v2.contracts.context import (
    AnalysisInputs,
    DirectionOnly,
    ObjectivesUpdate,
    Owner,
    PmView,
    RiskUpdate,
    StatedDistribution,
    TargetLevel,
    TargetRange,
    ViewRestatement,
    ViewUpdate,
)
from v2.contracts.elicitation import Answer
from v2.contracts.structures import StructureSpec
from v2.contracts.tools import (
    CompareStructuresRequest,
    PrepareAnalysisRequest,
    PriceStructureRequest,
)
from v2.engine.config import LocalConfigProvider
from v2.engine.market import MarketData
from v2.service import MacroToolService

FEB, MAY = date(2027, 2, 19), date(2027, 5, 21)
ME = Owner(tenant_id="fund-a", user_id="pm-1")


@pytest.fixture(scope="module")
def market():
    return MarketData.load()


@pytest.fixture(scope="module")
def config():
    return LocalConfigProvider()


@pytest.fixture
def svc(market, config):
    counter = itertools.count(1)
    # Specialist questions are covered in test_elicitation.py; off here to keep these fast.
    return MacroToolService(market, config, clock=lambda: datetime(2026, 9, 16, tzinfo=timezone.utc),
                            new_id=lambda prefix: f"{prefix}-{next(counter)}",
                            elicitation_rules={"max_questions_per_round": 3, "rules": []})


def _ref(r):
    return ContextRef(context_id=r.context_id, version=r.context_version)


def _brl(svc, level=5.60, expiry=FEB, **kw):
    return svc.prepare_analysis(PrepareAnalysisRequest(
        view_change=ViewUpdate(pair="USDBRL", expiry=expiry, target=TargetLevel(level=level)), **kw), ME)


# --- prepare_analysis --------------------------------------------------------------


def test_a_brief_without_a_view_asks_for_one(svc):
    r = svc.prepare_analysis(PrepareAnalysisRequest(brief="I think BRL weakens into February."), ME)
    assert (r.readiness, r.status, r.context_version) == ("blocked", "needs_input", 1)
    assert [q.question_id for q in r.questions] == ["q-view"]
    assert r.questions[0].answer_kind == "context_field"
    assert "USDBRL" in r.supported_pairs


def test_a_full_view_is_ready_with_visible_defaults(svc):
    r = _brl(svc)
    assert r.readiness == "ready_with_defaults" and r.status == "complete"
    assert r.resolved_view.direction == "base_higher" and r.resolved_view.option_side == "call"
    assert {a.field for a in r.safe_defaults} >= {"risk.capital", "risk.sizing_method"}
    assert "USDBRL higher (USD stronger, BRL weaker) to 5.60 by 19 Feb 2027" in r.context_summary
    assert r.resolved_view.direction_in_words == "USDBRL higher: USD stronger, BRL weaker"
    assert r.resolved_view.settlement == "ndf"
    assert r.versions.engine_config.startswith("cfg-") and r.versions.engine.startswith("eng-")


def test_answering_the_view_question_creates_version_two(svc):
    r1 = svc.prepare_analysis(PrepareAnalysisRequest(brief="BRL weaker"), ME)
    r2 = svc.prepare_analysis(PrepareAnalysisRequest(
        context=_ref(r1), view_change=ViewUpdate(pair="USDBRL", expiry=FEB, target=TargetLevel(level=5.6)),
        answers=(Answer(question_id="q-view"),)), ME)
    assert (r2.context_id, r2.context_version, r2.readiness) == (r1.context_id, 2, "ready_with_defaults")


def test_follow_up_versions_and_evidence_reuse(svc):
    """'What if May?' → new version, new prices; 'back to February' → prices current again."""
    spec = StructureSpec(grammar="1x2 25d/10d")
    v1 = _brl(svc)
    p1 = svc.price_structure(PriceStructureRequest(context=_ref(v1), structure=spec), ME)
    v2 = svc.prepare_analysis(PrepareAnalysisRequest(context=_ref(v1), view_change=ViewUpdate(expiry=MAY)), ME)
    p2 = svc.price_structure(PriceStructureRequest(context=_ref(v2), structure=spec), ME)
    v3 = svc.prepare_analysis(PrepareAnalysisRequest(context=_ref(v2), view_change=ViewUpdate(expiry=FEB)), ME)
    p3 = svc.price_structure(PriceStructureRequest(context=_ref(v3), structure=spec), ME)
    assert [v.context_version for v in (v1, v2, v3)] == [1, 2, 3]
    get = lambda r: svc.store.get_context(r.context_id, r.context_version, ME)
    assert get(v2).pricing_key(date(2026, 9, 16)) != get(v1).pricing_key(date(2026, 9, 16))
    assert get(v3).pricing_key(date(2026, 9, 16)) == get(v1).pricing_key(date(2026, 9, 16)) and get(v3).parent_version == 2

    assert p1.status == p2.status == p3.status == "complete"
    assert p2.evidence.premium_pct != p1.evidence.premium_pct          # May is a different trade
    assert p1.evidence.evidence_id == p3.evidence.evidence_id          # same fingerprint → same evidence
    assert p1.evidence.model_dump(exclude={"context_version"}) == p3.evidence.model_dump(exclude={"context_version"})


def test_no_change_reuses_the_version(svc):
    v1 = _brl(svc)
    again = svc.prepare_analysis(PrepareAnalysisRequest(context=_ref(v1)), ME)
    assert again.context_version == 1


def test_objective_change_keeps_other_preferences(svc):
    v1 = _brl(svc, objectives=ObjectivesUpdate(tail_constraint="lower_spot"))
    v2 = svc.prepare_analysis(PrepareAnalysisRequest(
        context=_ref(v1), objectives=ObjectivesUpdate(primary_objective="Keep cost low")), ME)
    obj = svc.store.get_context(v2.context_id, 2, ME).inputs.objectives
    assert (obj.primary_objective, obj.tail_constraint) == ("Keep cost low", "lower_spot")


def test_pair_change_starts_a_new_context(svc):
    v1 = _brl(svc)
    r = svc.prepare_analysis(PrepareAnalysisRequest(
        context=_ref(v1), view_change=ViewUpdate(pair="USDMXN", target=TargetLevel(level=20.5))), ME)
    assert r.new_context and r.derived_from == _ref(v1)
    assert r.context_id != v1.context_id and r.context_version == 1


def test_direction_change_starts_a_new_context(svc):
    v1 = _brl(svc, level=5.60)   # above the forward: a call
    r = svc.prepare_analysis(PrepareAnalysisRequest(
        context=_ref(v1), view_change=ViewUpdate(target=TargetLevel(level=5.00))), ME)
    assert r.new_context and r.resolved_view.direction == "base_lower"


def test_direction_conflict_is_asked_then_resolved(svc):
    r = svc.prepare_analysis(PrepareAnalysisRequest(view_change=ViewUpdate(
        pair="USDBRL", expiry=FEB, target=TargetLevel(level=5.00), stated_direction="base_higher")), ME)
    assert r.readiness == "blocked" and r.questions[0].question_id == "q-direction"
    assert {o.option_id for o in r.questions[0].options} == {"keep_level", "keep_direction"}
    r2 = svc.prepare_analysis(PrepareAnalysisRequest(
        context=_ref(r), answers=(Answer(question_id="q-direction", option_id="keep_level"),)), ME)
    assert r2.readiness == "ready_with_defaults" and r2.resolved_view.direction == "base_lower"


def test_kelly_distribution_does_not_follow_a_new_expiry(svc):
    dist = StatedDistribution(pair="USDBRL", expiry=FEB, levels=(5.0, 5.4, 5.8), probs=(0.2, 0.5, 0.3))
    v1 = _brl(svc, risk=RiskUpdate(sizing_method="kelly", distribution=dist))
    v2 = svc.prepare_analysis(PrepareAnalysisRequest(context=_ref(v1), view_change=ViewUpdate(expiry=MAY)), ME)
    assert "KELLY_DISTRIBUTION_DROPPED" in {n.code for n in v2.notices}
    assert "KELLY_NO_DISTRIBUTION" in {n.code for n in v2.notices}
    assert svc.store.get_context(v2.context_id, 2, ME).inputs.risk.distribution is None


def test_unsupported_pair_and_range_are_reported(svc):
    r = svc.prepare_analysis(PrepareAnalysisRequest(view_change=ViewUpdate(
        pair="USDCHF", expiry=FEB, target=TargetLevel(level=0.9))), ME)
    assert r.readiness == "unsupported" and r.notices[-1].code == "UNSUPPORTED_PAIR"
    r = svc.prepare_analysis(PrepareAnalysisRequest(view_change=ViewUpdate(
        pair="USDBRL", expiry=FEB, target=TargetRange(low=5.4, high=5.6))), ME)
    assert r.readiness == "unsupported" and r.notices[-1].code == "UNSUPPORTED_TARGET_RANGE"


# --- compare / price -------------------------------------------------------------------


def test_compare_by_context_equals_compare_inline(svc):
    """Configuration C: the same trade sent inline gives the same numbers."""
    v1 = _brl(svc)
    held = svc.store.get_context(v1.context_id, 1, ME).inputs
    spec = StructureSpec(grammar="1x2 25d/10d")
    by_ctx = svc.compare_structures(CompareStructuresRequest(context=_ref(v1), candidates=(spec,),
                                                             engine_alternatives=3), ME)
    inline = svc.compare_structures(CompareStructuresRequest(inputs=held, candidates=(spec,),
                                                             engine_alternatives=3), ME)
    assert by_ctx.status == inline.status == "complete"
    strip = {"structure": {"evidence_id", "context_id", "context_version"}}
    assert [c.model_dump(exclude=strip) for c in by_ctx.candidates] == \
           [c.model_dump(exclude=strip) for c in inline.candidates]
    assert inline.context_id is None and by_ctx.context_version == 1


def test_compare_is_ranked_and_explains_alternatives(svc):
    v1 = _brl(svc, objectives=ObjectivesUpdate(tail_constraint="lower_spot"))
    r = svc.compare_structures(CompareStructuresRequest(
        context=_ref(v1), candidates=(StructureSpec(grammar="1x2 25d/10d"),), engine_alternatives=3), ME)
    assert [c.rank for c in r.candidates] == list(range(1, len(r.candidates) + 1))
    assert {c.origin for c in r.candidates} == {"requested", "vanilla_reference", "engine_alternative"}
    assert r.alternatives_basis
    assert any(e.reason_code == "pm_tail_constraint" for e in r.exclusions)
    assert len(r.scenarios.cells) > 0
    for c in r.candidates:
        assert set(c.pnl_by_cell) == {cell.cell_id for cell in r.scenarios.cells}
    # Definitions come back for the terms used, including the tail restriction in force.
    assert {"target_distance_sigma", "stop", "vanilla_reference", "tails", "tail_constraint"} <= set(r.definitions)
    assert "falls a long way" in r.definitions["tail_constraint"]


def test_restated_context_mismatch_stops_analysis(svc):
    v1 = _brl(svc)
    r = svc.compare_structures(CompareStructuresRequest(
        context=_ref(v1), restatement=ViewRestatement(expiry=MAY)), ME)
    assert r.status == "needs_input" and not r.candidates
    assert [m.field for m in r.mismatches] == ["view.expiry"]


def test_inline_inputs_mismatch_with_context(svc):
    v1 = _brl(svc)
    other = AnalysisInputs(view=PmView(pair="USDBRL", expiry=FEB, target=TargetLevel(level=5.7)))
    r = svc.price_structure(PriceStructureRequest(context=_ref(v1), inputs=other,
                                                  structure=StructureSpec(grammar="vanilla 25d")), ME)
    assert r.status == "needs_input" and r.evidence is None
    assert "view.target" in {m.field for m in r.mismatches}


def test_an_older_version_is_reported_not_silently_used(svc):
    v1 = _brl(svc)
    svc.prepare_analysis(PrepareAnalysisRequest(context=_ref(v1), view_change=ViewUpdate(expiry=MAY)), ME)
    r = svc.compare_structures(CompareStructuresRequest(context=_ref(v1)), ME)
    assert r.status == "needs_input" and r.mismatches[0].field == "version"


def test_direction_only_prices_but_cannot_compare(svc):
    inputs = AnalysisInputs(view=PmView(pair="USDBRL", expiry=FEB, target=DirectionOnly(direction="base_higher")))
    p = svc.price_structure(PriceStructureRequest(inputs=inputs, structure=StructureSpec(grammar="vanilla 25d")), ME)
    assert p.status == "complete" and p.evidence.notional_basis == "unsized" and p.evidence.notional is None
    c = svc.compare_structures(CompareStructuresRequest(inputs=inputs), ME)
    assert c.status == "unsupported" and c.notices[-1].code == "TARGET_REQUIRED"


def test_fixed_notional_and_dealer_quote_are_carried(svc):
    v1 = _brl(svc)
    spec = StructureSpec(grammar="1x1 25d/10d", notional=Money(amount=5_000_000, currency="USD"),
                         quoted_premium_pct=0.9, label="Dealer A ticket")
    r = svc.price_structure(PriceStructureRequest(context=_ref(v1), structure=spec), ME)
    ev = r.evidence
    assert (ev.notional_basis, ev.notional.amount, ev.quoted_premium_pct, ev.label) == \
           ("fixed_by_request", 5_000_000, 0.9, "Dealer A ticket")
    # Both are rounded at source (premium % to 4 dp, money to whole units), so they agree to rounding.
    assert ev.premium.amount == pytest.approx(ev.premium_pct / 100 * 5_000_000, abs=5_000_000 * 0.00005 / 100 + 1)


def test_unsupported_structure_is_refused_not_approximated(svc):
    v1 = _brl(svc)
    r = svc.price_structure(PriceStructureRequest(context=_ref(v1), structure=StructureSpec(
        family="condor", slots=({"role": "long", "anchor": {"kind": "atmf"}},))), ME)
    assert r.status == "unsupported" and r.notices[-1].code == "UNSUPPORTED_STRUCTURE"


def test_loss_budget_sets_the_sizing(svc):
    v1 = _brl(svc, risk=RiskUpdate(capital=Money(amount=10_000_000, currency="USD"),
                                   loss_budget=Money(amount=250_000, currency="USD")))
    r = svc.price_structure(PriceStructureRequest(context=_ref(v1), structure=StructureSpec(grammar="vanilla 25d")), ME)
    assert r.evidence.notional_basis == "fixed_loss"
    assert "250,000 USD" in r.evidence.sizing_note


# --- ownership -----------------------------------------------------------------------


def test_other_users_cannot_read_a_context(svc):
    v1 = _brl(svc)
    other = Owner(tenant_id="fund-a", user_id="pm-2")
    r = svc.compare_structures(CompareStructuresRequest(context=_ref(v1)), other)
    assert r.status == "failed" and r.notices[0].code == "CONTEXT_NOT_FOUND"
    r = svc.prepare_analysis(PrepareAnalysisRequest(context=_ref(v1), view_change=ViewUpdate(expiry=MAY)), other)
    assert r.readiness == "unsupported" and r.notices[0].code == "CONTEXT_NOT_FOUND"


def test_a_conversation_bound_context_stays_in_its_conversation(svc):
    mine = Owner(tenant_id="fund-a", user_id="pm-1", conversation_id="chat-1")
    v1 = svc.prepare_analysis(PrepareAnalysisRequest(view_change=ViewUpdate(
        pair="USDBRL", expiry=FEB, target=TargetLevel(level=5.6))), mine)
    elsewhere = Owner(tenant_id="fund-a", user_id="pm-1", conversation_id="chat-2")
    r = svc.compare_structures(CompareStructuresRequest(context=_ref(v1)), elsewhere)
    assert r.notices[0].code == "CONTEXT_NOT_FOUND"


def test_evidence_is_stored_per_owner(svc):
    v1 = _brl(svc)
    r = svc.price_structure(PriceStructureRequest(context=_ref(v1), structure=StructureSpec(grammar="vanilla 25d")), ME)
    # The store keeps full precision for the engine; the host gets the rounded copy.
    from v2.service.rounding import rounded
    assert rounded(svc.store.get_evidence(ME, r.evidence.evidence_id)) == r.evidence
    assert svc.store.get_evidence(Owner(tenant_id="fund-b", user_id="pm-1"), r.evidence.evidence_id) is None


def test_analysis_waits_for_an_open_blocking_question(svc):
    """Direction confirmed but the new target is still owed: nothing is priced on the old one."""
    r1 = svc.prepare_analysis(PrepareAnalysisRequest(view_change=ViewUpdate(
        pair="USDBRL", expiry=FEB, target=TargetLevel(level=5.00), stated_direction="base_higher")), ME)
    r2 = svc.prepare_analysis(PrepareAnalysisRequest(
        context=_ref(r1), answers=(Answer(question_id="q-direction", option_id="keep_direction"),)), ME)
    assert r2.readiness == "blocked" and r2.questions[0].question_id == "q-target"
    for result in (
        svc.compare_structures(CompareStructuresRequest(context=_ref(r2)), ME),
        svc.price_structure(PriceStructureRequest(context=_ref(r2), structure=StructureSpec(grammar="vanilla 25d")), ME),
    ):
        assert result.status == "needs_input"
        assert result.notices[0].code == "OPEN_BLOCKING_QUESTION" and result.notices[0].refers_to == ("q-target",)
    r3 = svc.prepare_analysis(PrepareAnalysisRequest(
        context=_ref(r2), view_change=ViewUpdate(target=TargetLevel(level=5.60)),
        answers=(Answer(question_id="q-target"),)), ME)
    assert r3.readiness in ("ready", "ready_with_defaults")
    assert svc.compare_structures(CompareStructuresRequest(context=_ref(r3)), ME).status == "complete"


def test_alternatives_can_show_several_constructions_of_one_family(svc):
    v1 = _brl(svc)
    r = svc.compare_structures(CompareStructuresRequest(
        context=_ref(v1), include_vanilla=False, engine_alternatives=10,
        per_family=3, families=("1x2_spread",)), ME)
    fams = [c.structure.family for c in r.candidates]
    assert fams and set(fams) == {"1x2_spread"} and 1 < len(fams) <= 3
    assert all(c.structure.family_name == "1x2 spread" for c in r.candidates)
    assert "1x2 spread only" in r.alternatives_basis
    assert [c.rank for c in r.candidates] == list(range(1, len(fams) + 1))


def test_up_to_ten_alternatives_and_desk_names(svc):
    v1 = _brl(svc)
    r = svc.compare_structures(CompareStructuresRequest(context=_ref(v1), engine_alternatives=10), ME)
    assert len(r.candidates) > 5
    for c in r.candidates:
        assert "_" not in c.structure.label.split()[0], c.structure.label
        if c.structure.family == "european_rko":
            assert c.structure.label.startswith("ERKO") and c.structure.family_name == "ERKO"


def test_a_capped_vanilla_is_flagged_with_its_equal_risk_rank(svc):
    r0 = svc.prepare_analysis(PrepareAnalysisRequest(view_change=ViewUpdate(
        pair="EURUSD", expiry=FEB, target=TargetLevel(level=1.30))), ME)
    r = svc.compare_structures(CompareStructuresRequest(
        context=_ref(r0), include_vanilla=False, engine_alternatives=5, per_family=5, families=("vanilla",)), ME)
    capped = [c for c in r.candidates if c.structure.notional_basis == "capped" and c.sizing_flag]
    assert capped, [(c.structure.label, c.structure.notional_basis) for c in r.candidates]
    for c in capped:
        assert c.worst_loss_vs_budget_pct < 95 and f"rank #{c.equal_risk_rank}" in c.sizing_flag
    assert sorted(c.equal_risk_rank for c in r.candidates) == list(range(1, len(r.candidates) + 1))
    assert "equal_risk_rank" in r.definitions


def test_a_digital_can_be_priced_at_a_strike_the_pm_names(svc):
    from v2.contracts.structures import SlotSpec, StrikeAnchor

    v1 = _brl(svc)
    for spec in (StructureSpec(grammar="digital 5.70"),
                 StructureSpec(family="european_digital", slots=(SlotSpec(role="strike", anchor=StrikeAnchor(level=5.70)),))):
        r = svc.price_structure(PriceStructureRequest(context=_ref(v1), structure=spec), ME)
        assert r.status == "complete", r.notices
        leg = r.evidence.legs[0]
        assert (leg.option_type, leg.strike) == ("digital_call", 5.70)
        assert "5.7 read as a strike" in leg.read_as
        assert r.evidence.family_name == "Digital" and r.evidence.payoff_at_target_pct == 0.0


def test_the_digital_menu_offers_six_premiums(svc):
    v1 = _brl(svc)
    r = svc.compare_structures(CompareStructuresRequest(
        context=_ref(v1), include_vanilla=False, engine_alternatives=10, per_family=5,
        families=("european_digital",)), ME)
    labels = {c.structure.label for c in r.candidates}
    assert labels and labels <= {f"Digital ~{n}% prem" for n in (5, 10, 15, 20, 25, 30)}
    assert len(labels) == 5


# --- capital in the conversation, and the per-leg breakdown (founder, 2026-12-08) ------------------------


def test_default_capital_is_explicit_on_every_result(svc):
    v1 = _brl(svc)
    assert v1.sizing_basis.capital == Money(amount=100_000_000, currency="USD")
    assert v1.sizing_basis.capital_source == "default" and "default" in v1.sizing_basis.statement
    assert "100,000,000 USD" in v1.context_summary and "default" in v1.context_summary
    r = svc.compare_structures(CompareStructuresRequest(context=_ref(v1)), ME)
    assert r.sizing_basis.capital_source == "default" and r.sizing_basis.loss_budget is not None
    assert r.sizing_basis.method == "fixed_loss"


def test_stated_capital_stays_with_the_conversation_across_a_new_pair(svc):
    v1 = _brl(svc, risk=RiskUpdate(capital=Money(amount=50_000_000, currency="USD")))
    assert v1.sizing_basis.capital_source == "stated"
    assert v1.sizing_basis.capital == Money(amount=50_000_000, currency="USD")
    assert any(a.field == "risk.capital" and "50,000,000 USD" in a.statement for a in v1.assumptions)
    # A new pair derives a new context that keeps the risk inputs; USD is EURUSD's quote currency.
    v2 = svc.prepare_analysis(PrepareAnalysisRequest(context=_ref(v1), view_change=ViewUpdate(
        pair="EURUSD", target=TargetLevel(level=1.20))), ME)
    assert v2.new_context and v2.sizing_basis.capital_source == "stated"
    assert v2.sizing_basis.capital.currency == "EUR"
    assert v2.sizing_basis.capital_as_given == Money(amount=50_000_000, currency="USD")
    assert "converted at spot" in v2.sizing_basis.statement


def test_capital_in_a_currency_the_snapshot_cannot_convert_is_refused(svc):
    r = svc.prepare_analysis(PrepareAnalysisRequest(
        view_change=ViewUpdate(pair="EURPLN", expiry=FEB, target=TargetLevel(level=4.10)),
        risk=RiskUpdate(capital=Money(amount=5_000_000_000, currency="JPY"))), ME)
    assert r.readiness == "unsupported"
    assert any(n.code == "CAPITAL_CURRENCY" for n in r.notices)


def test_legs_carry_delta_and_premium_that_add_up(svc):
    v1 = _brl(svc)
    r = svc.compare_structures(CompareStructuresRequest(context=_ref(v1), engine_alternatives=10, per_family=2), ME)
    seen = set()
    for c in r.candidates:
        ev = c.structure
        if ev.family == "erko":
            assert all(l.premium_pct is None and l.delta is None for l in ev.legs)
            continue
        assert abs(sum(l.premium_pct for l in ev.legs) - ev.premium_pct) < 2e-4, ev.label
        for l in ev.legs:
            assert l.premium is not None and (l.premium.amount > 0) == (l.premium_pct > 0)
            if l.option_type.startswith("digital"):
                assert l.delta is None
            else:
                assert 0 < l.delta < 100 and l.vol_pct is not None
                assert (l.premium_pct > 0) == (l.side == "long")
        seen.add(ev.family)
    assert {"1x2_spread", "seagull"} <= seen


def test_a_delta_anchored_leg_reports_its_own_delta(svc):
    v1 = _brl(svc)
    r = svc.price_structure(PriceStructureRequest(
        context=_ref(v1), structure=StructureSpec(grammar="25d vs 15d 1x2")), ME)
    assert [l.delta for l in r.evidence.legs] == [25.0, 15.0]


# --- reward to risk: a stated default, never inferred (founder 2026-12-09) -------------------------------


def _compare_basis(svc, r):
    return svc.compare_structures(CompareStructuresRequest(context=_ref(r), engine_alternatives=2), ME).sizing_basis


def test_default_reward_to_risk_is_three_to_one_and_said_so(svc):
    p = _brl(svc)
    basis = _compare_basis(svc, p)
    assert (basis.reward_to_risk, basis.reward_to_risk_source) == (3.0, "default")
    assert "3-to-1 reward to risk" in basis.statement and "default" in basis.statement
    assert "3-to-1" in p.context_summary and "default" in p.context_summary


def test_a_ratio_the_pm_asks_for_is_marked_theirs(svc):
    basis = _compare_basis(svc, _brl(svc, risk=RiskUpdate(target_rr=2.0)))
    assert (basis.reward_to_risk, basis.reward_to_risk_source) == (2.0, "stated")
    assert "2-to-1" in basis.statement and "the PM's ratio" in basis.statement


def test_a_loss_amount_sets_the_budget_not_a_ratio(svc):
    basis = _compare_basis(svc, _brl(svc, risk=RiskUpdate(loss_budget=Money(amount=1_000_000, currency="USD"))))
    assert basis.reward_to_risk_source == "loss_budget"
    assert "as the PM gave it" in basis.statement and "default" not in basis.statement.split(":", 1)[1]


def test_guidance_says_three_to_one_up_front_and_never_inferred():
    from pathlib import Path
    text = Path(__file__).resolve().parents[1].joinpath("public", "guidance.md").read_text(encoding="utf-8")
    assert "3-to-1" in text and "first reply that shows results" in text and "Never infer" in text


def test_default_size_is_100m_linear_equivalent_and_said_so(svc):
    p = _brl(svc)
    basis = _compare_basis(svc, p)
    assert (basis.capital.amount, basis.capital_source) == (100_000_000, "default")
    assert basis.statement.startswith("Sized on a linear-equivalent size of 100,000,000 USD (MacroTool's default")
    assert "linear-equivalent size of 100,000,000 USD" in p.context_summary
    given = _compare_basis(svc, _brl(svc, risk=RiskUpdate(capital=Money(amount=50_000_000, currency="USD"))))
    assert given.capital_source == "stated" and "default" not in given.statement.split(":", 1)[0]


def test_guidance_states_size_and_ratio_on_the_first_reply():
    from pathlib import Path
    text = Path(__file__).resolve().parents[1].joinpath("public", "guidance.md").read_text(encoding="utf-8")
    assert "100m USD linear equivalent for 3-to-1 reward to risk" in text and "Don't ask about either" in text


def test_compare_shows_the_two_best_vanillas_and_states_the_rule(svc):
    """Founder, 2026-12-15: two vanillas (not one) as the benchmark, and the PM is told what's shown."""
    v1 = _brl(svc)
    r = svc.compare_structures(CompareStructuresRequest(context=_ref(v1), engine_alternatives=6), ME)
    vanillas = [c for c in r.candidates if c.origin == "vanilla_reference"]
    assert len(vanillas) == 2
    assert len({tuple(l.strike for l in c.structure.legs) for c in vanillas}) == 2       # two different strikes
    assert vanillas[0].rank < vanillas[1].rank                                          # best first
    assert not any(c.structure.family == "vanilla" for c in r.candidates if c.origin == "engine_alternative")
    others = [c.structure.family for c in r.candidates if c.origin == "engine_alternative"]
    assert len(others) == len(set(others))                                              # one of each other type
    assert r.selection_rule.startswith(
        "MacroTool shows the two best-scoring vanillas and the best construction of each other structure type")
    assert "available on request" in r.selection_rule
    assert "two best-scoring single options" in r.definitions["vanilla_reference"]


def test_selection_rule_follows_the_request(svc):
    v1 = _brl(svc)
    r = svc.compare_structures(CompareStructuresRequest(
        context=_ref(v1), include_vanilla=False, engine_alternatives=10,
        per_family=3, families=("1x2_spread",)), ME)
    assert r.selection_rule.startswith("MacroTool shows up to three constructions of each of these types: 1x2 spread")
    assert "vanilla" not in r.selection_rule
    named = svc.compare_structures(CompareStructuresRequest(
        context=_ref(v1), candidates=(StructureSpec(grammar="1x2 25d/10d"),)), ME)
    assert named.selection_rule.startswith("MacroTool shows every structure the PM named and the two best-scoring vanillas")
