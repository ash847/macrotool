"""Figures leave the service at quoting precision (founder, 2026-12-04). The 2026-12-01 dry run had the
host copying `14,979.00467623279 USD` and `0.5056259506605825σ`: the host may not round, so MacroTool does."""

from __future__ import annotations

from datetime import date

import pytest

from v2.contracts.common import ContextRef
from v2.contracts.context import Owner, TargetLevel, ViewUpdate
from v2.contracts.structures import StructureSpec
from v2.contracts.tools import CompareStructuresRequest, PrepareAnalysisRequest, PriceStructureRequest
from v2.engine.config import LocalConfigProvider
from v2.engine.market import MarketData
from v2.service import MacroToolService
from v2.service.rounding import level_decimals

ME = Owner(tenant_id="fund-a", user_id="pm-1")
FEB = date(2027, 2, 19)


def _places(x: float) -> int:
    s = repr(x)
    return 0 if "e" in s or "." not in s else len(s.split(".")[1].rstrip("0"))


@pytest.fixture(scope="module")
def market():
    return MarketData.load()


@pytest.mark.parametrize("pair,level", [("USDBRL", 5.60), ("USDJPY", 150.0)])
def test_compare_and_price_results_are_at_quoting_precision(market, pair, level):
    svc = MacroToolService(market, LocalConfigProvider(), elicitation_rules={"max_questions_per_round": 3, "rules": []})
    r = svc.prepare_analysis(PrepareAnalysisRequest(
        view_change=ViewUpdate(pair=pair, expiry=FEB, target=TargetLevel(level=level))), ME)
    ref = ContextRef(context_id=r.context_id, version=r.context_version)
    out = svc.compare_structures(CompareStructuresRequest(context=ref, engine_alternatives=4), ME)
    lv = level_decimals(pair)
    assert lv == (2 if pair.endswith("JPY") else 4)

    m = out.market
    assert _places(m.spot) <= lv and _places(m.forward) <= lv and _places(m.atm_vol) <= 4
    assert m.target_distance_sigma is None or _places(m.target_distance_sigma) <= 1
    for cell in out.scenarios.cells:
        assert _places(cell.spot) <= lv and _places(cell.forward) <= lv and _places(cell.time_fraction) <= 2
    for c in out.candidates:
        e = c.structure
        assert _places(e.premium_pct) <= 4
        for money in (e.premium, e.notional, e.target_pnl, e.max_loss):
            assert money is None or _places(money.amount) == 0
        for leg in e.legs:
            assert leg.strike is None or _places(leg.strike) <= lv
            assert leg.vol is None or _places(leg.vol) <= 4
        assert all(_places(b) <= lv for b in e.breakevens)
        for p in c.pnl_by_cell.values():
            assert _places(p.pct) <= 2 and (p.amount is None or _places(p.amount.amount) == 0)
        assert all(_places(s.signed_share) <= 2 for s in (*c.contributors, *c.detractors))
        assert c.fit_pct is None or _places(c.fit_pct) == 0

    priced = svc.price_structure(PriceStructureRequest(context=ref, structure=StructureSpec(grammar="1x2 40d/20d")), ME)
    assert all(_places(l.strike) <= lv for l in priced.evidence.legs)
    assert _places(priced.evidence.premium_pct) <= 4


def test_scenario_labels_are_v2s_own(market):
    svc = MacroToolService(market, LocalConfigProvider(), elicitation_rules={"max_questions_per_round": 3, "rules": []})
    r = svc.prepare_analysis(PrepareAnalysisRequest(
        view_change=ViewUpdate(pair="USDBRL", expiry=FEB, target=TargetLevel(level=5.60))), ME)
    out = svc.compare_structures(CompareStructuresRequest(
        context=ContextRef(context_id=r.context_id, version=r.context_version), engine_alternatives=2), ME)
    labels = {c.cell_id: c.label for c in out.scenarios.cells}
    assert labels["50%T|t%→K"] == "On track · 50%T"
    assert "Early touch" not in out.model_dump_json()
    for c in out.candidates:
        for s in (*c.contributors, *c.detractors):
            assert s.scenario == labels[s.cell_id]
