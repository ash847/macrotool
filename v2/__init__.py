"""MacroTool V2 — derivatives intelligence service (see v2/PLAN.md).

Dependency rule: v2 may import the reusable engine (analytics, pricing,
knowledge_engine, data, knowledge, config). It must never import the Streamlit
UI (interface), the legacy conversation path (conversation), the existing agent
(agentic) or the agent-tab workspace (workspace). Guarded by
v2/tests/test_import_boundary.py.
"""

CONTRACTS_VERSION = "0.3.0"
