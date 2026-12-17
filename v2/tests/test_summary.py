"""The trade summary the host shows the PM to confirm (D9, founder 2026-12-09)."""

from __future__ import annotations

from datetime import date

import pytest

from v2.contracts.common import Money
from v2.contracts.context import ObjectivesUpdate, Owner, RiskUpdate, TargetLevel, ViewUpdate
from v2.contracts.tools import PrepareAnalysisRequest
from v2.engine.config import LocalConfigProvider
from v2.engine.market import MarketData
from v2.service import MacroToolService
from v2.service.service import _quoted_level

ME = Owner(tenant_id="fund-a", user_id="pm-1")
NO_QUESTIONS = {"max_questions_per_round": 3, "rules": []}


@pytest.fixture(scope="module")
def svc():
    return MacroToolService(MarketData.load(), LocalConfigProvider(), elicitation_rules=NO_QUESTIONS)


def _summary(svc, pair, level, objectives=None, risk=None):
    return svc.prepare_analysis(PrepareAnalysisRequest(
        view_change=ViewUpdate(pair=pair, expiry=date(2027, 2, 19), target=TargetLevel(level=level)),
        objectives=objectives, risk=risk), ME).context_summary


def test_plain_trade_says_no_restrictions_and_labels_defaults(svc):
    text = _summary(svc, "USDBRL", 5.6)
    assert text.startswith("USDBRL higher (USD stronger, BRL weaker) to 5.60 by 19 Feb 2027")
    assert "USDBRL is non-deliverable: its NDF is the outright forward." in text
    assert "No restrictions." in text and "the default" in text
    for gone in ("Objective", "management", "structures:", "no tail restriction"):
        assert gone not in text


def test_restrictions_in_plain_words(svc):
    text = _summary(svc, "EURUSD", 1.25,
                    ObjectivesUpdate(structure_constraint="Avoid complex structures", tail_constraint="both"),
                    RiskUpdate(capital=Money(amount=50_000_000, currency="EUR")))
    assert "Restrictions: simple structures only; no open tail on either side." in text
    assert text.endswith("50,000,000 EUR.")


@pytest.mark.parametrize("level, places, shown", [(5.6, 4, "5.60"), (1.1805, 4, "1.1805"), (145, 2, "145.00"),
                                                  (1.25, 4, "1.25"), (162.356, 2, "162.36")])
def test_levels_as_quoted(level, places, shown):
    assert _quoted_level(level, places) == shown


def test_ratio_spread_reads_like_a_desk_label_and_its_open_tail_is_unbounded(svc):
    # Founder 2026-12-09 ("fix the cosmetics"): no "1x3.0", strikes as quoted, open-tail loss stated as unbounded.
    from v2.contracts.common import ContextRef
    from v2.contracts.structures import StructureSpec
    from v2.contracts.tools import PriceStructureRequest
    r = svc.prepare_analysis(PrepareAnalysisRequest(
        view_change=ViewUpdate(pair="USDBRL", expiry=date(2027, 2, 19), target=TargetLevel(level=5.6))), ME)
    ref = ContextRef(context_id=r.context_id, version=r.context_version)
    spec = StructureSpec.model_validate({"family": "ratio_spread", "short_ratio": 3, "slots": [
        {"role": "long", "anchor": {"kind": "strike", "level": 5.45}},
        {"role": "short", "anchor": {"kind": "strike", "level": 5.6}}]})
    e = svc.price_structure(PriceStructureRequest(context=ref, structure=spec), ME).evidence
    assert e.label == "1x3 spread 5.45/5.60" and e.family_name == "1x3 spread"
    assert e.higher_spot_tail and e.max_loss is None and e.max_loss_basis == "unbounded"
    g = svc.price_structure(PriceStructureRequest(context=ref, structure=StructureSpec(grammar="1x3 25d/10d")), ME)
    assert "1x3.0" not in g.evidence.label and g.evidence.max_loss_basis == "unbounded"


def test_a_deliverable_pair_says_nothing_about_ndfs(svc):
    text = _summary(svc, "EURUSD", 1.25)
    assert text.startswith("EURUSD higher (EUR stronger, USD weaker) to 1.25") and "NDF" not in text


def test_keeping_gains_is_a_restriction(svc):
    from v2.contracts.context import ObjectivesUpdate
    text = _summary(svc, "USDBRL", 5.6, objectives=ObjectivesUpdate(keep_gains_past_target=True))
    assert "mustn't give back gains if spot runs past the target" in text
