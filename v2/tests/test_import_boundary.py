"""V2 must not depend on the Streamlit UI, the legacy conversation path, the
existing agent or the agent-tab workspace (plan: dependencies flow from V2 into
the reusable engine only)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

V2_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = V2_ROOT.parent
FORBIDDEN = {"interface", "conversation", "agentic", "workspace", "streamlit", "mcp_server"}
ENGINE_PACKAGES = ("analytics", "pricing", "knowledge_engine", "data", "config")


def _imported_roots(path: Path):
    """Every absolute import in the file, including ones inside functions (lazy imports)."""
    tree = ast.parse(path.read_text(), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name.split(".")[0], node.lineno
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            yield node.module.split(".")[0], node.lineno


def _offenders(root: Path, skip_tests: bool):
    return [
        f"{p.relative_to(REPO_ROOT)}:{line} imports {mod}"
        for p in root.rglob("*.py")
        if not (skip_tests and "tests" in p.parts)
        for mod, line in _imported_roots(p)
        if mod in FORBIDDEN
    ]


def test_v2_does_not_import_ui_or_legacy_agent():
    offenders = _offenders(V2_ROOT, skip_tests=True)
    assert not offenders, "\n".join(offenders)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Known Stage 2 decision: knowledge_engine/loader.py and scenario_weighter.py lazily import "
        "interface.* for remote/personal config. V2 reaches them through the engine, so the V2-only "
        "check above cannot see it. When the seam is cut this test passes, strict xfail fails, "
        "and this marker must be removed."
    ),
)
def test_engine_v2_depends_on_does_not_import_ui():
    offenders = [o for pkg in ENGINE_PACKAGES for o in _offenders(REPO_ROOT / pkg, skip_tests=False)]
    assert not offenders, "\n".join(offenders)
