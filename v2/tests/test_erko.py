"""The ERKO (founder 2026-12-09): it is defined-loss, and it is always called ERKO, never RKO."""

from __future__ import annotations

import itertools
import re
from datetime import date, datetime, timezone

import pytest

from v2.contracts.common import ContextRef
from v2.contracts.context import ObjectivesUpdate, Owner, TargetLevel, ViewUpdate
from v2.contracts.structures import StructureSpec
from v2.contracts.tools import CompareStructuresRequest, PrepareAnalysisRequest, PriceStructureRequest
from v2.engine.config import LocalConfigProvider
from v2.engine.market import MarketData
from v2.service import MacroToolService

ME = Owner(tenant_id="fund-a", user_id="pm-1")
MAR = date(2027, 3, 16)


@pytest.fixture(scope="module")
def svc():
    counter = itertools.count(1)
    return MacroToolService(MarketData.load(), LocalConfigProvider(),
                            clock=lambda: datetime(2026, 9, 16, tzinfo=timezone.utc),
                            new_id=lambda prefix: f"{prefix}-{next(counter)}",
                            elicitation_rules={"max_questions_per_round": 3, "rules": []})


def _eurusd(svc, **objectives):
    p = svc.prepare_analysis(PrepareAnalysisRequest(
        view_change=ViewUpdate(pair="EURUSD", expiry=MAR, target=TargetLevel(level=1.18)),
        objectives=ObjectivesUpdate(**objectives) if objectives else None), ME)
    return ContextRef(context_id=p.context_id, version=p.context_version)


def _compare(svc, ref, **kw):
    return svc.compare_structures(CompareStructuresRequest(context=ref, engine_alternatives=10, **kw), ME)


def test_defined_loss_only_keeps_the_erko(svc):
    """An ERKO can lose at most its premium: 'defined loss only' must keep it, as 'no tail either side' does."""
    for objectives in ({}, {"structure_constraint": "Avoid tail-risky structures"}, {"tail_constraint": "both"}):
        r = _compare(svc, _eurusd(svc, **objectives))
        erko = [c for c in r.candidates if c.structure.family_name == "ERKO"]
        assert erko, objectives
        assert all(not c.structure.can_lose_beyond_premium for c in erko)
        assert not [e for e in r.exclusions if e.family_name == "ERKO"], objectives


def test_results_say_erko_never_rko(svc):
    r = _compare(svc, _eurusd(svc))
    erko = [c.structure for c in r.candidates if c.structure.family_name == "ERKO"]
    assert erko and all(s.family == "erko" and s.label.startswith("ERKO") for s in erko)
    text = r.model_dump_json()
    assert "european_rko" not in text
    assert not re.search(r"(?<![Ee])RKO", text)


@pytest.mark.parametrize("family", ["erko", "european_rko"])
def test_typed_erko_prices_under_either_id(svc, family):
    spec = StructureSpec(family=family, slots=({"role": "strike", "anchor": {"kind": "strike", "level": 1.17}},
                                                {"role": "barrier", "anchor": {"kind": "strike", "level": 1.19}}))
    r = svc.price_structure(PriceStructureRequest(context=_eurusd(svc), structure=spec), ME)
    assert r.evidence is not None and r.evidence.family == "erko" and r.evidence.family_name == "ERKO"


def test_engine_errors_name_the_erko_not_european_rko(svc):
    spec = StructureSpec(family="erko", slots=({"role": "strike", "anchor": {"kind": "atmf"}},
                                               {"role": "barrier", "anchor": {"kind": "target"}}))
    r = svc.price_structure(PriceStructureRequest(context=_eurusd(svc), structure=spec), ME)
    text = " ".join(n.message for n in r.notices)
    assert r.evidence is None and "erko" in text and "european_rko" not in text


def test_families_filter_takes_erko(svc):
    r = _compare(svc, _eurusd(svc), families=("erko",), per_family=3)
    assert r.candidates and {c.structure.family for c in r.candidates if c.origin == "engine_alternative"} == {"erko"}


@pytest.mark.parametrize("spec", [StructureSpec(grammar="rko 1.17 / 1.19"),
                                  StructureSpec(family="rko", slots=({"role": "strike", "anchor": {"kind": "atmf"}},))])
def test_asking_for_an_rko_points_to_the_erko(svc, spec):
    r = svc.price_structure(PriceStructureRequest(context=_eurusd(svc), structure=spec), ME)
    assert r.evidence is None
    text = " ".join(n.message for n in r.notices)
    assert "ERKO" in text and "erko" in text
