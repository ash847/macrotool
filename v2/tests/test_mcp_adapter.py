"""The MCP adapter: tools per profile, parity with direct service calls, the full workflow, no leakage."""

from __future__ import annotations

import asyncio
import itertools
import json
import os
import re
import subprocess
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

mcp = pytest.importorskip("mcp")

from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402

from v2.contracts.context import Owner  # noqa: E402
from v2.contracts.tools import (  # noqa: E402
    CompareStructuresRequest,
    PrepareAnalysisRequest,
    PriceStructureRequest,
)
from v2.engine.config import LocalConfigProvider  # noqa: E402
from v2.engine.market import MarketData  # noqa: E402
from v2.mcp_adapter.server import DESCRIPTIONS, GUIDANCE_PATH, NO_PRIVATE_QUESTIONS, build_server, print_config  # noqa: E402
from v2.private.assessment import FakeAssessmentModel  # noqa: E402
from v2.private.assessment.assessor import PRINCIPLES_PATH  # noqa: E402
from v2.private.elicitation.elicitor import RULES_PATH  # noqa: E402
from v2.service import MacroToolService  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
ME = Owner(tenant_id="fund-a", user_id="pm-1")
BRL = {"pair": "USDBRL", "expiry": "2027-02-19", "target": {"kind": "level", "level": 5.60}}


@pytest.fixture(scope="module")
def market():
    return MarketData.load()


def _service(market, *, rules=None, model=None):
    counter = itertools.count(1)
    return MacroToolService(market, LocalConfigProvider(),
                            clock=lambda: datetime(2026, 9, 16, tzinfo=timezone.utc),
                            new_id=lambda prefix: f"{prefix}-{next(counter)}",
                            elicitation_rules=rules, assessment_model=model)


def call(server, tool, request):
    result = asyncio.run(server.call_tool(tool, {"request": request}))
    assert not result.is_error, result.content
    return result.structured_content


def _ref(r):
    return {"context_id": r["context_id"], "version": r["context_version"]}


def test_tools_per_profile(market):
    svc = _service(market)
    full = {t.name for t in asyncio.run(build_server(svc, profile="full", owner=ME).list_tools())}
    public = {t.name for t in asyncio.run(build_server(svc, profile="public", owner=ME).list_tools())}
    # assess_trade is on the roadmap (founder 2026-12-03): off unless switched on
    assert full == public == {"prepare_analysis", "price_structure", "compare_structures"}
    on = {t.name for t in asyncio.run(build_server(svc, profile="full", owner=ME, assessment=True).list_tools())}
    off = {t.name for t in asyncio.run(build_server(svc, profile="public", owner=ME, assessment=True).list_tools())}
    assert on == full | {"assess_trade"} and off == public


def test_tool_schemas_are_the_contracts(market):
    tools = {t.name: t for t in asyncio.run(build_server(_service(market), owner=ME).list_tools())}
    for name, title in (("prepare_analysis", "PrepareAnalysisRequest"), ("compare_structures", "CompareStructuresRequest")):
        assert tools[name].input_schema["properties"]["request"]["$ref"].endswith(title)
        assert tools[name].output_schema["title"] == title.replace("Request", "Result")


def test_mcp_and_direct_calls_give_the_same_results(market):
    """Plan §5 MVP acceptance: direct service calls and MCP calls produce equivalent outputs."""
    direct, via = _service(market, rules=NO_PRIVATE_QUESTIONS), _service(market, rules=NO_PRIVATE_QUESTIONS)
    server = build_server(via, profile="public", owner=ME)

    p_direct = direct.prepare_analysis(PrepareAnalysisRequest.model_validate({"view_change": BRL}), ME)
    p_mcp = call(server, "prepare_analysis", {"view_change": BRL})
    assert p_mcp == p_direct.model_dump(mode="json")

    ref = _ref(p_mcp)
    req = {"context": ref, "candidates": [{"grammar": "1x2 25d/10d"}], "engine_alternatives": 3}
    c_direct = direct.compare_structures(CompareStructuresRequest.model_validate(req), ME)
    c_mcp = call(server, "compare_structures", req)
    assert c_mcp == c_direct.model_dump(mode="json")

    req = {"context": ref, "structure": {"grammar": "vanilla 25d"}}
    assert call(server, "price_structure", req) == \
        direct.price_structure(PriceStructureRequest.model_validate(req), ME).model_dump(mode="json")


def test_full_workflow_with_a_follow_up(market):
    """Elicitation → answer → compare → changed assumption → assess, all over MCP."""
    def assess_reply(system, messages):
        subject = re.search(r"SUBJECT TO ASSESS: (ev-\w+)", messages[0]["content"]).group(1)
        return json.dumps({"disagrees_with_ranking": False, "points": [{
            "kind": "objection", "basis": "fact", "statement": "It starts losing above {fig:0}.",
            "figures": [{"evidence_id": subject, "field": "breakevens[0]"}],
            "evidence_refs": [], "alternative_ref": None}]})

    server = build_server(_service(market, model=FakeAssessmentModel([assess_reply])), profile="full", owner=ME,
                          assessment=True)

    p = call(server, "prepare_analysis", {"brief": "USDBRL to 5.60 by Feb", "view_change": BRL})
    asked = {q["question_id"] for q in p["questions"]}
    assert "q-tail-side" in asked                     # private rule fires in the full profile
    q = next(q for q in p["questions"] if q["question_id"] == "q-tail-side")
    p = call(server, "prepare_analysis", {"context": _ref(p), "answers": [
        {"question_id": "q-tail-side", "option_id": q["options"][-1]["option_id"]}]})
    assert p["readiness"] in ("ready", "ready_with_defaults") and p["context_summary"]

    c = call(server, "compare_structures", {"context": _ref(p), "engine_alternatives": 3})
    assert c["status"] == "complete" and c["candidates"][0]["rank"] == 1

    p2 = call(server, "prepare_analysis", {"context": _ref(p), "view_change": {"expiry": "2027-05-21"}})
    assert p2["context_version"] > p["context_version"] and not p2["new_context"]
    stale = call(server, "compare_structures", {"context": _ref(p), "engine_alternatives": 0})
    assert stale["status"] != "complete"              # an old version is reported, not used

    a = call(server, "assess_trade", {"context": _ref(p2), "subject_structure": {"grammar": "1x2 25d/10d"}})
    assert a["status"] == "complete" and a["points"][0]["rendered"].startswith("It starts losing above ")


def test_public_profile_asks_no_private_questions(market):
    server = build_server(_service(market, rules=NO_PRIVATE_QUESTIONS), profile="public", owner=ME)
    p = call(server, "prepare_analysis", {"view_change": BRL})
    assert "q-tail-side" not in {q["question_id"] for q in p["questions"]}


def test_contexts_are_private_to_their_owner(market):
    svc = _service(market)
    mine = build_server(svc, profile="public", owner=ME)
    theirs = build_server(svc, profile="public", owner=Owner(tenant_id="fund-b", user_id="pm-9"))
    p = call(mine, "prepare_analysis", {"view_change": BRL})
    r = call(theirs, "compare_structures", {"context": _ref(p)})
    assert r["status"] == "failed" and r["notices"][0]["code"] == "CONTEXT_NOT_FOUND"


def test_a_malformed_request_is_an_error_not_a_crash(market):
    server = build_server(_service(market), owner=ME)
    with pytest.raises(ToolError, match="a new analysis needs a brief or a view"):
        asyncio.run(server.call_tool("prepare_analysis", {"request": {}}))


def test_public_text_carries_no_private_material():
    public = GUIDANCE_PATH.read_text(encoding="utf-8") + "\n".join(DESCRIPTIONS.values())
    principles = [ln.strip() for ln in PRINCIPLES_PATH.read_text(encoding="utf-8").splitlines() if len(ln.strip()) > 30]
    rules = json.loads(RULES_PATH.read_text(encoding="utf-8"))
    texts = [r.get(k) for r in rules["rules"] for k in ("question", "reason", "source") if isinstance(r.get(k), str)]
    for item in principles + [t for t in texts if len(t) > 30]:
        assert item not in public, item
    assert "MACROTOOL-PLACEHOLDER" not in public


def test_print_config(capsys):
    print_config("public")
    entry = json.loads(capsys.readouterr().out)["mcpServers"]["macrotool-v2-public"]
    assert entry["args"] == ["-m", "v2.mcp_adapter.server", "--profile", "public"]


def test_server_speaks_mcp_over_stdio():
    """Start the real server process and list its tools through the MCP client."""
    from mcp.client.session import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "MACROTOOL_V2_SECRETS")}
    params = StdioServerParameters(command=sys.executable, args=["-m", "v2.mcp_adapter.server", "--profile", "full"],
                                   cwd=str(REPO), env=env)

    async def go():
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                init = await session.initialize()
                tools = await session.list_tools()
                return init, {t.name for t in tools.tools}

    init, names = asyncio.run(go())
    assert "prepare_analysis" in names and "assess_trade" not in names   # roadmap: off by default
    assert "MacroTool is an FX options structuring service" in (init.instructions or "")
