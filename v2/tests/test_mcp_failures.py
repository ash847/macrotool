"""A failed call tells Claude to stop and report, never to improvise; internals stay on the server.

The first hosted test (2026-12-09) hit a bad Supabase key: Claude got only "Error executing tool prepare_analysis"
and wrote its own structures and levels instead."""

from __future__ import annotations

import asyncio
import re

import pytest

pytest.importorskip("mcp")

from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402

from v2.contracts.context import Owner  # noqa: E402
from v2.engine.config import LocalConfigProvider  # noqa: E402
from v2.engine.market import MarketData  # noqa: E402
from v2.mcp_adapter.server import GUIDANCE_PATH, build_server  # noqa: E402
from v2.service import MacroToolService  # noqa: E402

ME = Owner(tenant_id="fund-a", user_id="pm-1")
SECRET = "Invalid API key sb_secret_abc123"


class Broken(MacroToolService):
    def prepare_analysis(self, request, caller):
        raise RuntimeError(SECRET)


class Log:
    def __init__(self):
        self.rows = []

    def record(self, **row):
        self.rows.append(row)


@pytest.fixture(scope="module")
def broken():
    return Broken(MarketData.load(), LocalConfigProvider())


def test_a_crash_tells_claude_to_stop_and_report(broken):
    log = Log()
    server = build_server(broken, owner=ME, call_log=log)
    with pytest.raises(ToolError) as caught:
        asyncio.run(server.call_tool("prepare_analysis", {"request": {"brief": "3m USDTRY to 48"}}))
    text = str(caught.value)
    assert "Do not fill the gap yourself" in text and "offer to try again" in text
    assert SECRET not in text and "RuntimeError" not in text
    error_id = re.search(r"error ([0-9a-f]{8})", text).group(1)
    assert log.rows[0]["error"].startswith(f"[{error_id}] RuntimeError: {SECRET}")


def test_a_request_mistake_still_says_what_to_fix(broken):
    log = Log()
    server = build_server(broken, owner=ME, call_log=log)
    with pytest.raises(ToolError, match="a new analysis needs a brief or a view") as caught:
        asyncio.run(server.call_tool("prepare_analysis", {"request": {}}))
    assert "Do not fill the gap" not in str(caught.value)


def test_guidance_says_never_fill_a_failed_call():
    assert "WHEN A CALL FAILS\nIf a MacroTool call returns an error, never fill the gap yourself" in \
        GUIDANCE_PATH.read_text(encoding="utf-8")
