"""V2's dependency rules (plan: V2 depends on the engine, never on the Streamlit app).

* V2 never imports the UI (interface, streamlit), the legacy conversation path,
  the agent-tab workspace or the MCP server.
* From ``agentic/`` V2 may import only the five pure calculation modules (pack,
  pricing, grammar, family registry, scenario evidence), read-only. They import
  nothing but the engine and each other, which is checked here too.
* V2 changes no shared file. The engine still has two lazy imports of the app's
  Supabase helpers; V2 never triggers them because its pinned config fills the
  caches those paths sit behind. The known set is pinned here so a new one is
  noticed, and a runtime check confirms no UI module is ever loaded.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

V2_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = V2_ROOT.parent
NEVER = {"interface", "conversation", "workspace", "streamlit", "mcp_server"}
AGENT_CALC = {
    "agentic.family_registry", "agentic.structure_request", "agentic.price_structure",
    "agentic.standard_pack", "agentic.scenario_comparison",
}
ENGINE_PACKAGES = ("analytics", "pricing", "knowledge_engine", "data", "config")
# Engine → app imports that exist today (lazy, inside functions). V2 bypasses them.
KNOWN_ENGINE_TO_APP = {
    ("knowledge_engine/loader.py", "interface.supabase_logger"),
    ("knowledge_engine/scenario_weighter.py", "interface.supabase_logger"),
    ("knowledge_engine/scenario_weighter.py", "interface.security"),
}


def _imports(path: Path):
    """Every absolute import in the file, including lazy ones inside functions."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, node.lineno
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            yield node.module, node.lineno


def _v2_files():
    return [p for p in V2_ROOT.rglob("*.py") if "tests" not in p.parts]


def test_v2_never_imports_the_app():
    offenders = [f"{p.relative_to(REPO_ROOT)}:{line} imports {mod}"
                 for p in _v2_files() for mod, line in _imports(p) if mod.split(".")[0] in NEVER]
    assert not offenders, "\n".join(offenders)


def test_v2_uses_only_the_agents_calculation_modules():
    offenders = [f"{p.relative_to(REPO_ROOT)}:{line} imports {mod}"
                 for p in _v2_files() for mod, line in _imports(p)
                 if mod.split(".")[0] == "agentic" and mod not in AGENT_CALC]
    assert not offenders, "\n".join(offenders)


def test_the_agent_calculation_modules_depend_only_on_the_engine():
    offenders = []
    for mod in AGENT_CALC:
        path = REPO_ROOT / (mod.replace(".", "/") + ".py")
        for imported, line in _imports(path):
            root = imported.split(".")[0]
            if root == "agentic" and imported not in AGENT_CALC:
                offenders.append(f"{mod}:{line} imports {imported}")
            elif root in NEVER | {"anthropic", "openai"}:
                offenders.append(f"{mod}:{line} imports {imported}")
    assert not offenders, "\n".join(offenders)


def test_engine_to_app_imports_are_only_the_known_lazy_ones():
    found = {(p.relative_to(REPO_ROOT).as_posix(), mod)
             for pkg in ENGINE_PACKAGES for p in (REPO_ROOT / pkg).rglob("*.py") if "tests" not in p.parts
             for mod, _ in _imports(p) if mod.split(".")[0] in NEVER | {"agentic"}}
    assert found == KNOWN_ENGINE_TO_APP


def test_a_full_v2_run_loads_no_app_module():
    """Run price + compare through the service in a fresh process and inspect sys.modules."""
    code = """
import sys
from datetime import date
from v2.contracts.context import AnalysisInputs, Owner, PmView, TargetLevel
from v2.contracts.structures import StructureSpec
from v2.contracts.tools import CompareStructuresRequest, PriceStructureRequest
from v2.engine.config import LocalConfigProvider
from v2.engine.market import MarketData
from v2.service import MacroToolService
svc = MacroToolService(MarketData.load(), LocalConfigProvider())
me = Owner(tenant_id="t", user_id="u")
inputs = AnalysisInputs(view=PmView(pair="USDBRL", expiry=date(2027, 2, 19), target=TargetLevel(level=5.6)))
assert svc.price_structure(PriceStructureRequest(inputs=inputs, structure=StructureSpec(grammar="1x2 25d/10d")), me).status == "complete"
assert svc.compare_structures(CompareStructuresRequest(inputs=inputs, engine_alternatives=3), me).status == "complete"
print(",".join(sorted(m for m in sys.modules if m.split(".")[0] in {"interface", "conversation", "workspace", "streamlit", "mcp_server", "agentic"})))
"""
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    loaded = set(filter(None, out.stdout.strip().split(",")))
    assert loaded <= AGENT_CALC | {"agentic"}, loaded - AGENT_CALC
