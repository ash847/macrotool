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
    assert text.startswith("USDBRL higher to 5.60 by 19 Feb 2027")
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
