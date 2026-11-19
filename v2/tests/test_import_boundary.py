"""V2 must not depend on the Streamlit UI, the legacy conversation path, the
existing agent or the agent-tab workspace (plan: dependencies flow from V2 into
the reusable engine only)."""

from __future__ import annotations

import ast
from pathlib import Path

V2_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = {"interface", "conversation", "agentic", "workspace", "streamlit", "mcp_server"}


def _imported_roots(path: Path):
    tree = ast.parse(path.read_text(), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name.split(".")[0], node.lineno
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            yield node.module.split(".")[0], node.lineno


def test_v2_does_not_import_ui_or_legacy_agent():
    offenders = [
        f"{p.relative_to(V2_ROOT)}:{line} imports {root}"
        for p in V2_ROOT.rglob("*.py")
        if "tests" not in p.parts
        for root, line in _imported_roots(p)
        if root in FORBIDDEN
    ]
    assert not offenders, "\n".join(offenders)
