"""MCP delivery adapter for MacroToolService (plan §5).

Describes the four tools and translates requests and results. It owns no
financial rules, private prompts or conversation state: every call goes
straight to ``MacroToolService`` with the same contract models a direct caller
uses, so MCP and direct calls produce the same results (a test checks).

``server`` is imported lazily: Claude Desktop runs ``python -m v2.mcp_adapter.server``, and importing it here
first made Python warn that the module was already loaded (RuntimeWarning in the MCP log).
"""

__all__ = ["PROFILES", "build_server"]


def __getattr__(name):
    if name in __all__:
        from v2.mcp_adapter import server
        return getattr(server, name)
    raise AttributeError(name)
