"""Stage 2 gate: numerical parity with the existing agent, and reproducibility.

Parity: for the same view and assumptions, the V2 facade produces the same
numbers as the agent's own paths — ``build_pack`` (the ranked standard pack) and
``price_structure`` + ``evaluate_custom`` (a PM-named structure scored on the
pack's scenarios). Capital is 100 here because that is the agent's default.

Reproducibility: identical inputs, config bundle and engine version give
byte-identical results, including evidence IDs.
"""

from __future__ import annotations

import math
from datetime import date

import pytest

from config.loader import load_base_config
from agentic.price_structure import PricedStructure, price_structure
from agentic.scenario_comparison import evaluate_custom
from agentic.standard_pack import build_pack

from v2.contracts.common import Money
from v2.contracts.context import (
    AnalysisInputs,
    Objectives,
    PmView,
    RiskAssumptions,
    StatedDistribution,
    TargetLevel,
    pricing_key_for,
)
from v2.contracts.structures import DeltaAnchor, SlotSpec, StructureSpec
from v2.engine.config import ConfigBundle, LocalConfigProvider, pinned_config
from v2.engine.facade import EngineFacade, Stamp
from v2.engine.market import MarketData
from v2.engine.structures import engine_family

# (pair, expiry, target): calls and puts, high-carry EM and G10.
VIEWS = [
    ("USDBRL", date(2027, 2, 19), 5.60),
    ("USDBRL", date(2027, 2, 19), 5.00),
    ("EURUSD", date(2027, 3, 19), 1.22),
    ("USDJPY", date(2026, 12, 18), 140.0),
    ("USDTRY", date(2027, 3, 19), 48.0),
]


@pytest.fixture(scope="module")
def market():
    return MarketData.load()


@pytest.fixture(scope="module")
def bundle():
    return LocalConfigProvider().current()


def _inputs(pair, expiry, level, **risk):
    return AnalysisInputs(
        view=PmView(pair=pair, expiry=expiry, target=TargetLevel(level=level)),
        risk=RiskAssumptions(capital=Money(amount=100.0, currency=pair[:3]), **risk),
    )


def _stamp(market, inputs):
    return Stamp(None, None, pricing_key_for(market.ref.snapshot_id, inputs, market.ref.as_of))


def _agent_pack(market, bundle, trade, **kw):
    with pinned_config(bundle):
        return build_pack(trade.trade_view, market.snapshot.get(trade.pair), load_base_config(),
                          linear_notional=100.0, **kw)


def _best_per_family(pack):
    best = {}
    for rec in pack.recommended:
        if rec.structure_id == "linear" or rec.score_ccy is None:
            continue
        if rec.structure_id not in best or rec.score_ccy > best[rec.structure_id].score_ccy:
            best[rec.structure_id] = rec
    return best


def _same_strikes(evidence, variant):
    """Leg strikes in engine order. A European RKO's second engine strike is its
    barrier, which V2 reports as ``barrier`` rather than as an option leg."""
    strikes = [leg.strike for leg in evidence.legs]
    engine = list(variant.strikes)
    if evidence.family == "erko":
        assert evidence.barrier == variant.barrier
        engine = engine[:1]
    assert strikes[:len(engine)] == pytest.approx(engine, rel=1e-12)


def _close(a, b, rel=1e-9):
    return math.isclose(a, b, rel_tol=rel, abs_tol=1e-12)


@pytest.mark.parametrize("pair,expiry,level", VIEWS)
def test_engine_alternatives_match_the_agent_pack(market, bundle, pair, expiry, level, monkeypatch):
    # V2 ranks every vanilla strike (2026-12-17); the agent ranks the app's curated menu. Compare like for like.
    from analytics.structure_pricer import _load_variants
    from v2.engine import facade as facade_mod
    monkeypatch.setattr(facade_mod, "vanilla_ladder", lambda: [
        {k: x for k, x in e.items() if k != "ranked"} for e in _load_variants()["vanilla"] if e.get("ranked", True)])
    facade = EngineFacade(market, bundle, today=market.ref.as_of)
    inputs = _inputs(pair, expiry, level)
    trade = facade.resolve(inputs)
    pack = _agent_pack(market, bundle, trade)
    assert pack.variants_ranked

    # Same market state and target as the pack.
    ms, pms = trade.setup.market_state, pack.market_state
    assert (ms.spot, ms.fwd, ms.vol, ms.T, trade.setup.target) == (pms.spot, pms.fwd, pms.vol, pms.T, pack.target)
    assert trade.budget.loss_budget == pack.loss_budget
    assert trade.frame.weighter.weights == pack.scenario_weights

    _, candidates, _, _, _ = facade.compare(trade, (), include_vanilla=False, engine_alternatives=5,
                                            stamp=_stamp(market, inputs))
    agent = _best_per_family(pack)
    agent_order = sorted(agent, key=lambda f: -agent[f].score_ccy)[:5]
    assert [engine_family(c.structure.family) for c in candidates] == agent_order

    for c in candidates:
        rec = agent[engine_family(c.structure.family)]
        v = rec.variant
        from v2.engine.facade import engine_label, tidy_label
        assert c.structure.label == tidy_label(engine_label(rec.structure_id, v, pair))
        _same_strikes(c.structure, v)
        assert _close(c.structure.premium_pct, v.net_premium_pct * 100)
        assert _close(c.structure.notional.amount, v.structure_notional)
        # P&L per cell and the weighted score: the agent ranks on score_ccy.
        weighted = sum(cell.normalized_weight * c.pnl_by_cell[cell.scenario_id].amount.amount
                       for cell in rec.scenario_evidence.score.cells)
        assert _close(weighted, rec.score_ccy, rel=1e-9)
        for cell in rec.scenario_evidence.score.cells:
            assert _close(c.pnl_by_cell[cell.scenario_id].pct, cell.pnl_pct * 100)


GRAMMARS = ["1x1 25d/10d", "1x3 25d/10d", "1x2 ATMF/25d", "seagull ATMF/25d/25d", "vanilla 30d"]


@pytest.mark.parametrize("pair,expiry,level", VIEWS[:3])
@pytest.mark.parametrize("grammar", GRAMMARS)
def test_priced_structure_matches_the_agent_tool(market, bundle, pair, expiry, level, grammar):
    """The agent's price_structure tool path, number for number."""
    facade = EngineFacade(market, bundle, today=market.ref.as_of)
    inputs = _inputs(pair, expiry, level)
    trade = facade.resolve(inputs)
    pack = _agent_pack(market, bundle, trade)
    ms = pack.market_state
    distance = pack.loss_budget / pack.linear_notional
    with pinned_config(bundle):
        agent = price_structure(
            grammar, ms, is_call=pack.is_call, target=pack.target,
            stop_price=ms.fwd * (1 - distance if pack.is_call else 1 + distance),
            loss_budget=pack.loss_budget, linear_notional=pack.linear_notional,
            smile=ms.surface, sizing_spec=pack.sizing_spec,
        )
        if not isinstance(agent, PricedStructure):
            pytest.skip(f"agent does not price {grammar} for this view")
        agent_scenarios = evaluate_custom(agent, pack)

    ev, cells, _ = facade.price(trade, StructureSpec(grammar=grammar), _stamp(market, inputs))
    v = agent.variant
    assert _close(ev.premium_pct, v.net_premium_pct * 100)
    assert _close(ev.notional.amount, v.structure_notional)
    _same_strikes(ev, v)
    for cell in agent_scenarios.score.cells:
        assert _close(cells[cell.scenario_id].pct, cell.pnl_pct * 100)


def test_typed_slots_price_exactly_like_the_grammar(market, bundle):
    facade = EngineFacade(market, bundle, today=market.ref.as_of)
    inputs = _inputs("USDBRL", date(2027, 2, 19), 5.60)
    trade = facade.resolve(inputs)
    stamp = _stamp(market, inputs)
    typed = StructureSpec(family="ratio_spread", short_ratio=3,
                          slots=(SlotSpec(role="long", anchor=DeltaAnchor(delta=25)),
                                 SlotSpec(role="short", anchor=DeltaAnchor(delta=10))))
    a, ca, _ = facade.price(trade, typed, stamp)
    b, cb, _ = facade.price(trade, StructureSpec(grammar="1x3 25d/10d"), stamp)
    assert a.model_dump(exclude={"evidence_id"}) == b.model_dump(exclude={"evidence_id"})
    assert ca == cb
    assert [(leg.side, leg.ratio) for leg in a.legs] == [("long", 1.0), ("short", 3.0)]


def test_kelly_sizing_matches_the_agent_pack(market, bundle):
    from analytics.sizing import market_distribution

    pair, expiry, level = "USDBRL", date(2027, 2, 19), 5.60
    facade = EngineFacade(market, bundle, today=market.ref.as_of)
    trade0 = facade.resolve(_inputs(pair, expiry, level))
    ms = trade0.setup.market_state
    probs, levels = market_distribution(ms.spot, ms.fwd, ms.vol, ms.T)
    # A stated view: tilt the market curve towards the target (an edge the PM gives).
    tilted = [p * math.exp(0.6 * (math.log(k / ms.fwd)) / (ms.vol * math.sqrt(ms.T))) for p, k in zip(probs, levels)]
    probs = tuple(p / sum(tilted) for p in tilted)
    dist = StatedDistribution(pair=pair, expiry=expiry, levels=levels, probs=probs)
    inputs = _inputs(pair, expiry, level, sizing_method="kelly", distribution=dist)
    trade = facade.resolve(inputs)
    assert trade.sizing_spec is not None and not trade.kelly_fallback

    pack = _agent_pack(market, bundle, trade, sizing_method="kelly", kelly_probs=probs, kelly_bins=levels)
    assert pack.sizing_method == "kelly"
    _, candidates, _, _, _ = facade.compare(trade, (), include_vanilla=False, engine_alternatives=5,
                                            stamp=_stamp(market, inputs))
    agent = _best_per_family(pack)
    assert [engine_family(c.structure.family) for c in candidates] == sorted(agent, key=lambda f: -agent[f].score_ccy)[:5]
    for c in candidates:
        v = agent[engine_family(c.structure.family)].variant
        assert c.structure.kelly_f_star == pytest.approx(v.kelly_fraction, rel=1e-12)
        if v.structure_notional is not None:
            assert _close(c.structure.notional.amount, v.structure_notional)


def test_kelly_without_a_distribution_falls_back_to_fixed_loss(market, bundle):
    facade = EngineFacade(market, bundle, today=market.ref.as_of)
    trade = facade.resolve(_inputs("USDBRL", date(2027, 2, 19), 5.60, sizing_method="kelly"))
    assert trade.sizing_spec is None and trade.kelly_fallback
    assert "KELLY_NO_DISTRIBUTION" in {n.code for n in trade.notices}


def test_identical_inputs_give_identical_results(market, bundle):
    inputs = _inputs("USDBRL", date(2027, 2, 19), 5.60)
    spec = StructureSpec(grammar="1x2 25d/10d")
    outs = []
    for _ in range(2):
        facade = EngineFacade(m := MarketData.load(), bundle, today=m.ref.as_of)  # fresh objects each time
        trade = facade.resolve(inputs)
        scenarios, candidates, exclusions, basis, notices = facade.compare(
            trade, (spec,), include_vanilla=True, engine_alternatives=3, stamp=_stamp(market, inputs))
        outs.append((scenarios.model_dump_json(), [c.model_dump_json() for c in candidates],
                     [e.model_dump_json() for e in exclusions], basis))
    assert outs[0] == outs[1]


def test_different_config_changes_the_result_and_the_version(market, bundle):
    """A change to the scenario weights moves the scores and the config version."""
    import copy


    remote = copy.deepcopy(bundle.remote)
    # An unconditional regime that favours "target hit at expiry".
    remote["scenario_definitions"]["base_weightings"].insert(
        0, {"id": "test_always", "when": [], "multipliers": {"Expiry|K": 5.0}})
    flat = ConfigBundle(remote=remote, sources=bundle.sources, local_digest=bundle.local_digest)
    assert flat.version != bundle.version

    inputs = _inputs("USDBRL", date(2027, 2, 19), 5.60)
    a = EngineFacade(market, bundle, today=market.ref.as_of).resolve(inputs).frame.weighter.weights
    b = EngineFacade(market, flat, today=market.ref.as_of).resolve(inputs).frame.weighter.weights
    assert a != b
    # Nothing leaks: outside the pin the loaders are back to the process config.
    from knowledge_engine.scenario_weighter import load_scenario_weights_config
    assert load_scenario_weights_config() is not remote["scenario_definitions"]


@pytest.mark.parametrize("pair,expiry,level", VIEWS)
@pytest.mark.parametrize("constraint", ["No restriction", "Avoid complex structures", "Avoid capped structures"])
def test_gate_reasons_cover_exactly_the_scorers_ineligible_families(market, bundle, pair, expiry, level, constraint):
    from knowledge_engine.structure_scorer import get_scoring_detail
    from v2.engine.pack_steps import gate_failures

    trade = EngineFacade(market, bundle, today=market.ref.as_of).resolve(_inputs(pair, expiry, level))
    with pinned_config(bundle):
        ineligible = {r["structure_id"] for r in get_scoring_detail(trade.setup.market_state, constraint)
                      if not r["eligible"]}
        assert set(gate_failures(trade.setup.market_state, constraint)) == ineligible


def test_the_butterfly_prices_in_typed_form(market, bundle):
    """1x2x1: same engine pricer as the menu's butterflies; the wing is derived."""
    from analytics.structure_pricer import price_variants

    facade = EngineFacade(market, bundle, today=market.ref.as_of)
    inputs = _inputs("USDBRL", date(2027, 2, 19), 5.60)
    trade = facade.resolve(inputs)
    spec = StructureSpec(family="1x2x1_spread", slots=(SlotSpec(role="long", anchor=DeltaAnchor(delta=25)),
                                                       SlotSpec(role="short", anchor=DeltaAnchor(delta=10))))
    ev, _, _ = facade.price(trade, spec, _stamp(market, inputs))
    assert [leg.role for leg in ev.legs] == ["long", "short", "derived_wing"]
    k1, k2, k3 = (leg.strike for leg in ev.legs)
    assert k3 == pytest.approx(2 * k2 - k1, rel=1e-9)
    assert ev.max_loss_basis == "contractual"
    with pinned_config(bundle):
        menu = price_variants(trade.setup.market_state, "1x2x1_spread", target=trade.setup.target, is_call=True,
                              smile=trade.setup.surface, warnings=[])
    menu_25_10 = next(v for v in menu if v.variant_label.startswith("25Δ / 10Δ"))
    assert ev.premium_pct == pytest.approx(menu_25_10.net_premium_pct * 100, rel=1e-12)
