"""Rejections name the field the host meant (founder, 2026-12-09).

Regression set = every argument Claude guessed in Vincent's MCP log (2026-12-07/08), each paired with the field it
should have used. When a new log shows a new failed guess, add it to GUESSES.
"""

from __future__ import annotations

import asyncio
import itertools
from datetime import datetime, timezone

import pytest

pytest.importorskip("mcp")

from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402

from v2.contracts.context import Owner  # noqa: E402
from v2.contracts.tools import (  # noqa: E402
    CompareStructuresRequest,
    PrepareAnalysisRequest,
    PriceStructureRequest,
)
from v2.engine.config import LocalConfigProvider  # noqa: E402
from v2.engine.market import MarketData  # noqa: E402
from v2.mcp_adapter.hints import check  # noqa: E402
from v2.mcp_adapter.server import GUIDANCE_PATH, build_server  # noqa: E402
from v2.service import MacroToolService  # noqa: E402

CTX = {"context_id": "ctx-1", "version": 1}
MODELS = {"prepare_analysis": PrepareAnalysisRequest, "price_structure": PriceStructureRequest,
          "compare_structures": CompareStructuresRequest}

# (tool, request as Claude sent it, text the rejection must contain)
GUESSES = [
    ("prepare_analysis", {"brief": "x", "view": {"pair": "EURUSD"}}, "request.view_change"),
    ("prepare_analysis", {"context_id": "c", "context_version": 1}, '"context_id": "...", "version": N'),
    ("prepare_analysis", {"context": {"context_id": "c", "context_version": 1}}, "request.context.version"),
    ("prepare_analysis", {"context": CTX, "answers": [{"question_id": "q", "answer": "x"}]}, "answers.0.option_id"),
    ("prepare_analysis", {"context": CTX, "answers": [{"question_id": "q", "value": "x"}]}, "answers.0.option_id"),
    ("prepare_analysis", {"brief": "x", "view_change": {"direction": "base_higher"}}, "view_change.stated_direction"),
    ("prepare_analysis", {"brief": "x", "view_change": {"target": 1.25}}, '{"kind": "level", "level": 1.25}'),
    ("prepare_analysis", {"brief": "x", "view_change": {"expiry": "March 2027"}}, "YYYY-MM-DD"),
    ("prepare_analysis", {"brief": "x", "view_change": {"horizon_days": 91}}, "view_change.tenor"),
    ("prepare_analysis", {"brief": "x", "view_change": {"horizon": "3m"}}, "view_change.tenor"),
    ("prepare_analysis", {"context": CTX, "risk": {"tail": "both"}}, "request.objectives.tail_constraint"),
    ("prepare_analysis", {"context": CTX, "objectives": {"tail_side": "both"}}, "objectives.tail_constraint"),
    ("prepare_analysis", {"context": CTX, "risk": {"no_tail": True}}, "request.objectives.tail_constraint"),
    ("prepare_analysis", {"context": CTX, "risk": {"tail_constraint": "both"}}, "request.objectives.tail_constraint"),
    ("prepare_analysis", {"context": CTX, "objectives": {"tails": "both"}}, "objectives.tail_constraint"),
    ("prepare_analysis", {"context": CTX, "risk": {"tail_preference": "both"}}, "request.objectives.tail_constraint"),
    ("prepare_analysis", {"context": CTX, "objectives": {"target_precision": True}}, "objectives.pay_at_target"),
    ("prepare_analysis", {"context": CTX, "objectives": {"objective": "x"}}, "objectives.primary_objective"),
    ("prepare_analysis", {"context": CTX, "objectives": {"participate_beyond": True}},
     "objectives.participate_beyond_target"),
    ("prepare_analysis", {"context": CTX, "objectives": {"overshoot": True}}, "objectives.participate_beyond_target"),
    ("prepare_analysis", {"context": CTX, "risk": {"premium_budget": 5e4}}, "no premium-budget input"),
    ("compare_structures", {"context": CTX, "alternatives": 10}, "request.engine_alternatives"),
    ("compare_structures", {"context": CTX, "max_alternatives": 10}, "request.engine_alternatives"),
    ("compare_structures", {"context": CTX, "include_alternatives": True}, "request.engine_alternatives"),
    ("compare_structures", {"context": CTX, "engine_alternatives": 20}, "less than or equal to 10"),
    ("price_structure", {"context": CTX, "structure": {"family": "european_rko", "strike": 1.2, "barrier": 1.3}},
     "erko 1.20 / 1.30"),
    ("price_structure", {"context": CTX, "structure": {"family": "european_rko", "slots": [
        {"role": "strike", "name": "k", "value": 1.2, "anchor": "strike"}]}}, "slots.0.role"),
    ("price_structure", {"context": CTX, "structure": {"family": "european_rko", "slots": [
        {"role": "strike", "anchor": {"strike": {"level": 1.2}}}]}}, '{"kind": "strike", "level": 1.30}'),
]


@pytest.mark.parametrize("tool,request_,expected", GUESSES, ids=[f"{t}:{sorted(r)}" for t, r, _ in GUESSES])
def test_each_guess_from_the_log_points_to_the_right_field(tool, request_, expected):
    text = check(MODELS[tool], {"request": request_}, tool)
    assert text is not None, "this guess should be rejected"
    assert expected in text, text


def test_rejections_do_not_echo_the_callers_values():
    text = check(PrepareAnalysisRequest, {"request": {"brief": "x", "risk": {"tail": "SECRET-VALUE"}}},
                 "prepare_analysis")
    assert "SECRET-VALUE" not in text


def test_valid_requests_pass_untouched():
    assert check(PrepareAnalysisRequest, {"request": {"brief": "x", "objectives": {"tail_constraint": "both"}}},
                 "prepare_analysis") is None
    assert check(PriceStructureRequest, {"request": {"context": CTX, "structure": {"grammar": "erko 1.20 / 1.30"}}},
                 "price_structure") is None


def test_missing_request_wrapper_is_explained():
    assert 'one argument called "request"' in check(PrepareAnalysisRequest, {"brief": "x"}, "prepare_analysis")


def test_the_server_returns_the_hint_to_the_host():
    counter = itertools.count(1)
    svc = MacroToolService(MarketData.load(), LocalConfigProvider(),
                           clock=lambda: datetime(2026, 9, 16, tzinfo=timezone.utc),
                           new_id=lambda prefix: f"{prefix}-{next(counter)}")
    server = build_server(svc, profile="public", owner=Owner(tenant_id="f", user_id="u"))
    with pytest.raises(ToolError, match=r"request\.objectives\.tail_constraint"):
        asyncio.run(server.call_tool("prepare_analysis", {"request": {"brief": "x", "risk": {"no_tail": True}}}))


def test_guidance_maps_the_pms_words_to_inputs():
    text = GUIDANCE_PATH.read_text(encoding="utf-8")
    for needle in ("objectives.tail_constraint \"both\"", "view_change.tenor", "engine_alternatives 10",
                   "objectives.participate_beyond_target", "objectives.pay_at_target", "option_id",
                   "risk.capital", "no premium-budget input"):
        assert needle in text, needle


def test_guidance_fills_an_open_strike_from_macrotool():
    # Founder 2026-12-09 (information-model question 8): an open strike comes from MacroTool's best construction.
    from v2.mcp_adapter.server import GUIDANCE_PATH
    text = GUIDANCE_PATH.read_text(encoding="utf-8")
    assert "use MacroTool's strike, never one of your own" in text
    assert "Don't choose strikes yourself" not in text


def test_guidance_sends_no_caps_as_upside_past_target():
    # Founder 2026-12-09 (information-model question 2): "no caps" and "upside past the target" are one question.
    from v2.mcp_adapter.server import GUIDANCE_PATH
    text = GUIDANCE_PATH.read_text(encoding="utf-8")
    line = next(l for l in text.splitlines() if '"no caps"' in l)
    assert "participate_beyond_target true" in line
