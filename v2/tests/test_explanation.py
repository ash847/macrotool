"""Ranking explanation (founder, 2026-12-04).

(a) where each structure stands against #1, in words, never a score;
(b) the weighting context that fired, with its description and the market state behind it, but no weights;
(c) which kinds of scenario hold a structure up or drag it down, in words, plus what every scenario row and
    column means, so the host writes its own sentences;
(d) strikes the PM names are priced and ranked with everything else.
"""

from __future__ import annotations

import json
from datetime import date

import pytest

from v2.contracts.common import ContextRef
from v2.contracts.context import Owner, TargetLevel, ViewUpdate
from v2.contracts.structures import StructureSpec
from v2.contracts.tools import CompareStructuresRequest, PrepareAnalysisRequest
from v2.engine import explain
from v2.engine.config import LocalConfigProvider
from v2.engine.market import MarketData
from v2.service import MacroToolService

ME = Owner(tenant_id="fund-a", user_id="pm-1")
FEB = date(2027, 2, 19)
NO_QUESTIONS = {"max_questions_per_round": 3, "rules": []}


@pytest.fixture(scope="module")
def market():
    return MarketData.load()


def _compare(market, pair="USDBRL", level=5.60, candidates=()):
    svc = MacroToolService(market, LocalConfigProvider(), elicitation_rules=NO_QUESTIONS)
    r = svc.prepare_analysis(PrepareAnalysisRequest(
        view_change=ViewUpdate(pair=pair, expiry=FEB, target=TargetLevel(level=level))), ME)
    return svc.compare_structures(CompareStructuresRequest(
        context=ContextRef(context_id=r.context_id, version=r.context_version),
        candidates=tuple(StructureSpec(grammar=g) for g in candidates), engine_alternatives=4), ME)


@pytest.fixture(scope="module")
def brl(market):
    return _compare(market)


def test_every_candidate_has_a_standing_in_words(brl):
    bands = {b["word"] for b in explain.words()["standing"]["bands"]}
    assert brl.candidates[0].standing == "Ranked first."
    for c in brl.candidates[1:]:
        assert c.standing in bands, c.standing
        assert not any(ch.isdigit() for ch in c.standing.replace("#1", ""))


def test_standing_bands():
    assert explain.standings([100.0, 99.0, 90.0, 70.0, 10.0, None]) == [
        "Ranked first.", "Level with #1: the difference is too small to matter.", "Close behind #1.",
        "Clearly behind #1.", "Well behind #1.", "Could not be sized, so it is ranked last."]
    # A negative leader still ranks first; the scale is the largest absolute score.
    assert explain.standings([-5.0, -50.0])[1] == "Well behind #1."


def test_drivers_are_words_for_all_four_kinds(brl):
    roles = {b["word"] for b in explain.words()["driver_roles"]["bands"]}
    for c in brl.candidates:
        assert set(c.drivers) == {"time", "the move", "adverse moves", "vol"}
        assert set(c.drivers.values()) <= roles


def test_driver_roles_from_contributions():
    assert explain.driver_roles({"Carry": -1.0, "Directional": 6.0, "Adverse": -2.0, "Vega": 0.1}) == {
        "time": "drags", "the move": "main support", "adverse moves": "drags", "vol": "barely matters"}


def test_every_row_and_column_in_the_grid_has_a_meaning(brl):
    s = brl.scenarios
    assert {c.row for c in s.cells} == set(s.row_meanings)
    assert {c.column for c in s.cells} == set(s.column_meanings)
    assert s.sigma_note
    ids = {c.cell_id for c in s.cells}
    for c in brl.candidates:
        for share in (*c.contributors, *c.detractors):
            assert share.cell_id in ids, share


def test_the_lens_names_the_regime_and_hides_the_weights(brl):
    lens = brl.scenario_lens
    assert lens is not None and lens.name and lens.note
    assert lens.market_behavior                               # always says something, even with no regime
    assert any("arry" in s for s in lens.market_state)
    assert set(lens.driver_meanings) == {"time", "the move", "adverse moves", "vol"}
    dumped = brl.model_dump_json()
    for private in ("multiplier", "normalized_weight", "score_pct", "score_ccy", "base_fired", '"weights"'):
        assert private not in dumped, private
    assert "_" not in lens.name                                 # a plain name, not the context id


def test_the_lens_follows_the_market(brl, market):
    # USDBRL long USD at 5.60: no regime matches (against meaningful, not strong, carry) → neutral weighting.
    assert brl.scenario_lens.name == "Neutral weighting" and brl.scenario_lens.trade_guidance is None
    assert "counts the same" not in (brl.scenario_lens.market_behavior or "")   # founder 2026-12-17: no mechanics
    # USDJPY 150: little carry → a regime with commentary from the global store.
    jpy = _compare(market, "USDJPY", 150.0).scenario_lens
    assert jpy.name == "Directional, little carry"
    assert jpy.market_behavior and jpy.trade_guidance
    assert jpy.market_state[0].startswith("Carry is small")


def test_the_pms_own_strikes_are_priced_and_ranked_with_the_rest(market):
    out = _compare(market, candidates=("1x2 5.45/5.60", "1x2 40d/20d"))
    requested = [c for c in out.candidates if c.origin == "requested"]
    assert len(requested) == 2
    by_strikes = {c.structure.label: c for c in requested}
    strike_legs = [l for c in requested for l in c.structure.legs if "strike" in l.read_as]
    assert strike_legs, [l.read_as for c in requested for l in c.structure.legs]
    assert [c.rank for c in out.candidates] == list(range(1, len(out.candidates) + 1))
    for c in requested:
        assert c.standing and c.drivers
    assert len(by_strikes) == 2


def test_the_wording_file_parses_and_has_no_placeholder():
    w = json.loads(explain.PATH.read_text(encoding="utf-8"))
    assert "_placeholder" not in w


def test_definitions_cover_the_terms_feedback_asked_about():
    from v2.engine import explain

    d = explain.definitions(["target_distance_sigma", "rr_at_target", "stop", "vanilla_reference",
                             "contributions", "tails", "not_a_term"], "both")
    assert set(d) == {"target_distance_sigma", "rr_at_target", "stop", "vanilla_reference",
                      "contributions", "tails", "tail_constraint"}
    assert "spot" in d["target_distance_sigma"] and "net of premium" in d["rr_at_target"]
    assert "forward" in d["stop"]
    assert d["tail_constraint"].endswith("No open-ended loss whichever way spot goes.")
    assert "tail_constraint" not in explain.definitions(["tails"], "none")




def test_equal_risk_rank_and_sizing_flags():
    from v2.engine import explain

    rows = [  # in rank order; budget 100
        dict(score_pct=0.010, worst_pct=-0.010, notional=10_000, capped=False, budget=100),  # 1.0 per unit, at budget
        dict(score_pct=0.004, worst_pct=-0.002, notional=25_000, capped=True, budget=100),   # 2.0, capped at 50%
        dict(score_pct=0.003, worst_pct=-0.006, notional=50_000, capped=False, budget=100),  # 0.5, 300% of budget
        dict(score_pct=0.002, worst_pct=0.001, notional=1_000, capped=False, budget=100),    # never loses
        dict(score_pct=None, worst_pct=None, notional=None, capped=False, budget=100),       # unsized
        dict(score_pct=0.001, worst_pct=-0.0099, notional=10_000, capped=True, budget=100),  # capped at 99%: no flag
    ]
    out = explain.equal_risk(rows)
    assert [o["equal_risk_rank"] for o in out] == [3, 2, 4, 1, None, 5]
    assert [o["worst_loss_vs_budget_pct"] for o in out] == [100, 50, 300, 0, None, 99]
    assert out[0]["sizing_flag"] is None and out[5]["sizing_flag"] is None
    assert out[1]["sizing_flag"].startswith("Sized at the 10× capital cap, so") and "50%" in out[1]["sizing_flag"] \
        and "bigger" in out[1]["sizing_flag"] and "#2" in out[1]["sizing_flag"]
    assert out[2]["sizing_flag"].startswith("Its worst scenario loses 300%") and "smaller" in out[2]["sizing_flag"]
    # Not fixed-loss sized: ranks still given, no flag.
    assert all(o["sizing_flag"] is None for o in explain.equal_risk([{**r, "budget": None} for r in rows]))


def test_a_credit_structure_at_the_cap_reads_as_over_budget():
    # Case 006 (2026-12-16): a 1x2 held at the 10× cap lost 401% of the budget in its worst scenario, yet its flag
    # said "capped", which reads as risking LESS than the budget. Over budget wins, and says it would be smaller.
    from v2.engine import explain

    rows = [dict(score_pct=0.010, worst_pct=-0.010, notional=10_000, capped=False, budget=100),
            dict(score_pct=0.008, worst_pct=-0.004, notional=100_000, capped=True, budget=100)]   # 400% of budget
    flag = explain.equal_risk(rows)[1]["sizing_flag"]
    assert flag.startswith("Sized at the 10× capital cap, but its worst scenario loses 400%")
    assert "smaller" in flag and "bigger" not in flag
