"""Trimmed tool definitions (founder 2026-12-09: "trim"). What Claude is sent stays a valid description of what the
server accepts, without the inline-trade form and the schema boilerplate."""

from __future__ import annotations

import asyncio
import itertools
import json
from datetime import datetime, timezone

import pytest

from v2.contracts.context import Owner
from v2.engine.config import LocalConfigProvider
from v2.engine.market import MarketData
from v2.mcp_adapter.server import build_server, slim_schema
from v2.service import MacroToolService

ME = Owner(tenant_id="fund-a", user_id="pm-1")
BRL = {"pair": "USDBRL", "expiry": "2027-02-19", "target": {"kind": "level", "level": 5.60}}


@pytest.fixture(scope="module")
def server():
    c = itertools.count(1)
    svc = MacroToolService(MarketData.load(), LocalConfigProvider(), new_id=lambda p: f"{p}-{next(c)}",
                           clock=lambda: datetime(2026, 9, 16, tzinfo=timezone.utc))
    return build_server(svc, owner=ME)


def _tools(server):
    return {t.name: t for t in asyncio.run(server.list_tools())}


def _keys(node, found=None):
    found = set() if found is None else found
    if isinstance(node, dict):
        for k, v in node.items():
            if k != "properties":
                found.add(k)
            _keys(v, found) if k != "properties" else [_keys(x, found) for x in v.values()]
    elif isinstance(node, list):
        for v in node:
            _keys(v, found)
    return found


def test_definitions_are_trimmed(server):
    tools = _tools(server)
    total = sum(len(json.dumps(t.input_schema, separators=(",", ":"))) + len(t.description or "") for t in tools.values())
    assert total < 32_000          # was ~53K characters (~13K tokens) before 2026-12-09
    for t in tools.values():
        assert "title" not in _keys(t.input_schema)
    for name in ("price_structure", "compare_structures"):
        request = tools[name].input_schema["$defs"]
        req = next(v for k, v in request.items() if k.startswith("Mcp"))
        assert "inputs" not in req["properties"] and "context" in req["properties"]


def test_field_descriptions_survive(server):
    text = json.dumps(_tools(server)["prepare_analysis"].input_schema)
    assert "tail_constraint" in text and "'no caps'" in text and "participate_beyond_target" in text


def test_the_trimmed_tools_still_work(server):
    r = asyncio.run(server.call_tool("prepare_analysis", {"request": {"view_change": BRL}})).structured_content
    ref = {"context_id": r["context_id"], "version": r["context_version"]}
    c = asyncio.run(server.call_tool("compare_structures", {"request": {"context": ref, "engine_alternatives": 3}}))
    assert not c.is_error and c.structured_content["candidates"]


def test_inline_trades_are_refused_over_mcp(server):
    from mcp.server.mcpserver.exceptions import ToolError
    with pytest.raises(ToolError):
        asyncio.run(server.call_tool("compare_structures", {"request": {"inputs": {"view": BRL}}}))


def test_slim_schema_keeps_a_property_called_title():
    out = slim_schema({"type": "object", "title": "X", "properties": {"title": {"type": "string", "title": "Title"},
                                                                     "n": {"anyOf": [{"type": "integer"}, {"type": "null"}],
                                                                           "default": None}}})
    assert out == {"type": "object", "properties": {"title": {"type": "string"}, "n": {"type": "integer"}}}
