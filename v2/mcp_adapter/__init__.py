"""MCP delivery adapter for MacroToolService (plan §5).

Describes the four tools and translates requests and results. It owns no
financial rules, private prompts or conversation state: every call goes
straight to ``MacroToolService`` with the same contract models a direct caller
uses, so MCP and direct calls produce the same results (a test checks).
"""

from v2.mcp_adapter.server import PROFILES, build_server

__all__ = ["PROFILES", "build_server"]
