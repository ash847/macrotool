"""Fixes from the first graded conversations (founder + Vincent, 2026-12-16; agreed 2026-12-17).

Each test names the conversation that showed the problem (v2/eval/conversations/…)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from v2.contracts.common import ContextRef
from v2.contracts.context import ObjectivesUpdate, Owner, TargetLevel, ViewUpdate
from v2.contracts.tools import CompareStructuresRequest, ContributionShare, PrepareAnalysisRequest
from v2.engine.config import LocalConfigProvider
from v2.engine.market import MarketData
from v2.service import MacroToolService

ME = Owner(tenant_id="fund-a", user_id="pm-1")
FEB = date(2027, 2, 19)


@pytest.fixture(scope="module")
def market():
    return MarketData.load()


def _svc(market, rules=None):
    return MacroToolService(market, LocalConfigProvider(),
                            elicitation_rules=rules or {"max_questions_per_round": 3, "rules": []})


def _compare(svc, pair, level, n=6, expiry=FEB, **objectives):
    r = svc.prepare_analysis(PrepareAnalysisRequest(
        view_change=ViewUpdate(pair=pair, expiry=expiry, target=TargetLevel(level=level)),
        objectives=ObjectivesUpdate(**objectives) if objectives else None), ME)
    return svc.compare_structures(CompareStructuresRequest(
        context=ContextRef(context_id=r.context_id, version=r.context_version), engine_alternatives=n), ME)


# --- 009: direction read the wrong way round -------------------------------------------------------------------


def test_the_direction_comes_back_in_both_currencies(market):
    r = _svc(market).prepare_analysis(PrepareAnalysisRequest(view_change=ViewUpdate(
        pair="USDBRL", expiry=FEB, target=TargetLevel(level=4.80))), ME)
    assert r.resolved_view.direction_in_words == "USDBRL lower: BRL stronger, USD weaker"
    assert r.context_summary.startswith("USDBRL lower (BRL stronger, USD weaker) to 4.80")


# --- 011: "a carry trade" without a direction ------------------------------------------------------------------


@pytest.mark.parametrize("pair, side", [("USDBRL", "base_lower"), ("USDCNH", "base_higher")])
def test_a_carry_trade_takes_the_side_that_earns_the_carry(market, pair, side):
    ccy = market.snapshot.get(pair)
    from pricing.forwards import rate_context_for_snapshot
    fwd = rate_context_for_snapshot(ccy, 0.5).forward
    assert (fwd > ccy.spot) == (side == "base_lower")           # the snapshot agrees with the expectation

    r = _svc(market).prepare_analysis(PrepareAnalysisRequest(view_change=ViewUpdate(
        pair=pair, tenor="6m", stated_direction="with_carry")), ME)
    notice = next(n for n in r.notices if n.code == "CARRY_DIRECTION")
    assert f"stated_direction {side}" in notice.message and "earns the carry" in notice.message
    assert r.status == "needs_input"                             # still needs a target (founder: direction only)


def test_a_carry_trade_with_a_target_is_stored_as_a_plain_direction(market):
    r = _svc(market).prepare_analysis(PrepareAnalysisRequest(view_change=ViewUpdate(
        pair="USDCNH", tenor="6m", stated_direction="with_carry", target=TargetLevel(level=7.40))), ME)
    assert r.status == "complete" and r.resolved_view.direction == "base_higher"


def test_a_carry_trade_needs_the_pair(market):
    r = _svc(market).prepare_analysis(PrepareAnalysisRequest(
        brief="a carry trade", view_change=ViewUpdate(tenor="6m", stated_direction="with_carry")), ME)
    assert "CARRY_NEEDS_PAIR" in [n.code for n in r.notices] and r.status == "needs_input"


# --- 010: "clean payoff if we overshoot" -------------------------------------------------------------------------


GIVE_BACK = {"1x2_spread", "1x1.5_spread", "1x2x1_spread", "erko"}


@pytest.mark.parametrize("level", [5.60, 4.80])        # both directions: the currency check differs by side
def test_keeping_gains_drops_everything_that_gives_back_and_keeps_capped_payoffs(market, level):
    """Founder, 2026-12-17: 'if he thinks it might overshoot and doesn't want to lose his P&L, it's not only KO,
    it's also 1x2, butterfly etc.'"""
    svc = _svc(market)
    plain = _compare(svc, "USDBRL", level, n=8)
    assert GIVE_BACK & {c.structure.family for c in plain.candidates}
    keep = _compare(svc, "USDBRL", level, n=8, keep_gains_past_target=True)
    families = {c.structure.family for c in keep.candidates}
    assert not GIVE_BACK & families
    assert "vanilla" in families and families & {"1x1_spread", "seagull", "european_digital"}
    dropped = {e.family for e in keep.exclusions if e.reason_code == "pm_keep_gains"}
    assert GIVE_BACK & {c.structure.family for c in plain.candidates} <= dropped


def test_a_pm_structure_that_gives_back_is_flagged_not_hidden(market):
    from v2.contracts.structures import StructureSpec
    from v2.contracts.tools import PriceStructureRequest
    svc = _svc(market)
    r = svc.prepare_analysis(PrepareAnalysisRequest(
        view_change=ViewUpdate(pair="USDBRL", expiry=FEB, target=TargetLevel(level=5.60)),
        objectives=ObjectivesUpdate(keep_gains_past_target=True)), ME)
    priced = svc.price_structure(PriceStructureRequest(
        context=ContextRef(context_id=r.context_id, version=r.context_version),
        structure=StructureSpec(grammar="25d vs 15d 1x2")), ME)
    assert any(n.code == "CONFLICTS_WITH_KEEP_GAINS_PREFERENCE" for n in priced.notices)


@pytest.mark.parametrize("name, legs, ok", [
    ("vanilla call", [(1, 5.5)], True),
    ("call spread: flat, worth slightly fewer USD as spot rises", [(1, 5.5), (-1, 5.9)], True),
    ("1x2 call", [(1, 5.5), (-2, 5.9)], False),
    ("1x1.5 call", [(1, 5.5), (-1.5, 5.9)], False),
    ("1x2x1 butterfly", [(1, 5.5), (-2, 5.9), (1, 6.3)], False),
])
def test_the_giveback_check(name, legs, ok):
    from v2.engine.facade import keeps_gains_beyond

    def payoff(s):
        return sum(r * np.maximum(s - k, 0.0) for r, k in legs) / s
    assert keeps_gains_beyond(payoff, 5.6, 0.08, True) is ok, name


def test_a_base_digital_put_keeps_its_gains():
    from v2.engine.facade import keeps_gains_beyond
    assert keeps_gains_beyond(lambda s: (s < 5.0).astype(float), 4.8, 0.08, False)


def test_resetting_overshoot_withdraws_the_pay_at_target_default(market):
    svc = _svc(market)
    r = svc.prepare_analysis(PrepareAnalysisRequest(
        view_change=ViewUpdate(pair="USDBRL", expiry=FEB, target=TargetLevel(level=5.60)),
        objectives=ObjectivesUpdate(participate_beyond_target=False)), ME)
    assert any(n.code == "PAY_AT_TARGET_DEFAULT" for n in r.notices)
    ref = ContextRef(context_id=r.context_id, version=r.context_version)
    again = svc.prepare_analysis(PrepareAnalysisRequest(context=ref, reset=("objectives.participate_beyond_target",)),
                                 ME)
    assert again.context_version > r.context_version
    assert "must make money at the target" not in again.context_summary
    assert any(n.code == "FIELD_RESET" for n in again.notices)


def test_the_overshoot_question_offers_keeping_gains(market):
    from v2.private.elicitation import load_rules
    rule = next(r for r in load_rules()["rules"] if r["issue"] == "overshoot")
    assert {"target_aggressive", "participate_beyond", "keep_gains"} == {o["option_id"] for o in rule["options"]}


def test_preferences_that_leave_few_types_fill_the_list_and_say_why(market):
    c = _compare(_svc(market), "USDBRL", 5.00, n=5, tail_constraint="both", participate_beyond_target=True)
    alts = [x for x in c.candidates if x.origin == "engine_alternative"]
    assert len(alts) == 5 and {x.structure.family for x in alts} == {"vanilla"}
    narrow = next(n for n in c.notices if n.code == "NARROW_CHOICE")
    assert "keep paying past the target" in narrow.message


def test_no_widening_when_no_preference_narrowed_the_list(market):
    c = _compare(_svc(market), "USDJPY", 145.0, n=5, expiry=date(2026, 12, 18))
    assert not any(n.code == "NARROW_CHOICE" for n in c.notices)


# --- 008: every vanilla strike is ranked -------------------------------------------------------------------------


def test_the_vanilla_benchmark_considers_every_strike(market):
    from v2.engine.facade import vanilla_ladder
    assert {e["label"] for e in vanilla_ladder()} >= {"25Δ OTM", "15Δ OTM"}
    c = _compare(_svc(market), "USDJPY", 145.0, n=0, expiry=date(2026, 12, 18))
    refs = [x.structure.label for x in c.candidates if x.origin == "vanilla_reference"]
    assert refs[0] == "Vanilla 25Δ OTM"        # unranked in the app's menu, best here


# --- 004 / 003 / 005: display gaps -------------------------------------------------------------------------------


def test_the_butterfly_label_shows_its_wing_strike(market):
    c = _compare(_svc(market), "USDBRL", 5.60)
    fly = next(x for x in c.candidates if x.structure.family == "1x2x1_spread")
    assert "wing" not in fly.structure.label and fly.structure.label.count("/") == 2


def test_a_gated_family_says_how_far_the_target_is(market):
    c = _compare(_svc(market), "USDJPY", 145.0, n=5, expiry=date(2026, 12, 18))
    far = next(e for e in c.exclusions if e.reason_code == "target_too_far")
    assert "standard deviations from spot" in far.reason and "within" in far.reason


def test_worst_scenario_loss_is_defined_when_a_flag_is_shown(market):
    c = _compare(_svc(market), "USDBRL", 5.60)
    assert any(x.sizing_flag for x in c.candidates)
    assert "not a contractual maximum loss" in c.definitions["worst_scenario_loss"]


# --- 002 / 006 / 011: no machinery ------------------------------------------------------------------------------


def test_contributions_carry_no_shares(market):
    assert "share_pct" not in ContributionShare.model_fields
    c = _compare(_svc(market), "USDBRL", 5.60)
    assert any(x.contributors for x in c.candidates)
    assert "share" not in c.candidates[0].model_dump_json(include={"contributors", "detractors"})


def test_a_credit_structure_at_the_cap_is_not_said_to_risk_less(market):
    c = _compare(_svc(market), "USDBRL", 5.60)
    one_by_two = next(x for x in c.candidates if x.structure.family == "1x2_spread")
    assert one_by_two.structure.notional_basis == "capped"
    assert "below the budget" not in one_by_two.structure.sizing_note
    assert one_by_two.sizing_flag.startswith("Sized at the 10× capital cap, but")


# --- 012: a view without a target is kept between calls ------------------------------------------------------------


def test_a_view_without_a_target_is_kept_until_the_target_arrives(market):
    svc = _svc(market)
    r1 = svc.prepare_analysis(PrepareAnalysisRequest(
        brief="short EURPLN carry for 3m", view_change=ViewUpdate(pair="EURPLN", tenor="3m",
                                                                    stated_direction="base_lower")), ME)
    assert r1.status == "needs_input"
    ref1 = ContextRef(context_id=r1.context_id, version=r1.context_version)
    r2 = svc.prepare_analysis(PrepareAnalysisRequest(
        context=ref1, view_change=ViewUpdate(target=TargetLevel(level=4.3250))), ME)
    assert r2.status == "complete"
    assert r2.resolved_view.pair == "EURPLN" and r2.resolved_view.direction == "base_lower"


def test_each_partial_step_is_kept(market):
    svc = _svc(market)
    r1 = svc.prepare_analysis(PrepareAnalysisRequest(brief="EURPLN", view_change=ViewUpdate(pair="EURPLN")), ME)
    r2 = svc.prepare_analysis(PrepareAnalysisRequest(
        context=ContextRef(context_id=r1.context_id, version=r1.context_version),
        view_change=ViewUpdate(tenor="3m")), ME)
    assert r2.context_version > r1.context_version
    r3 = svc.prepare_analysis(PrepareAnalysisRequest(
        context=ContextRef(context_id=r2.context_id, version=r2.context_version),
        view_change=ViewUpdate(target=TargetLevel(level=4.3250))), ME)
    assert r3.status == "complete" and r3.resolved_view.pair == "EURPLN"


# --- 013: two reward-to-risk ratios, and the stop level ------------------------------------------------------------


def test_the_sizing_ratio_is_named_apart_from_a_structures_reward_to_risk(market):
    c = _compare(_svc(market), "USDBRL", 5.60)
    basis = c.sizing_basis
    assert basis.reward_to_risk == 3 and basis.stop_level is not None
    assert "sizing ratio" in basis.statement and "rr_at_target" in basis.statement
    assert f"{basis.stop_level:.4f}" in basis.statement
    assert "not how good it is" in c.definitions["sizing_ratio"]
    assert "not the sizing ratio" in c.definitions["rr_at_target"]


def test_the_stop_sits_on_the_far_side_of_the_forward(market):
    c = _compare(_svc(market), "USDBRL", 5.60)
    fwd = c.market.forward
    assert c.sizing_basis.stop_level < fwd < 5.60          # target above the forward, stop below it
