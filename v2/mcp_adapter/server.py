"""MacroTool V2 as an MCP server.

Two profiles, matching the evaluation configurations (plan §6):

* ``full``   (config D): numerical tools + private question selection + ``assess_trade``.
  Questions come with the results by default (``would_change`` on compare_structures, founder
  2026-12-09); ``MACROTOOL_V2_QUESTIONS=before_results`` restores asking them in prepare_analysis.
* ``public`` (config C): the same numerical tools and public guidance only. No
  private question rules, no ``assess_trade``. This is the standing A/C track's C.

Both profiles send the public guidance and the information model as the server instructions.

Run (stdio, for Claude Desktop):
    .venv/bin/python -m v2.mcp_adapter.server --profile full
Print the Claude Desktop config block for this checkout:
    .venv/bin/python -m v2.mcp_adapter.server --print-config
"""

from __future__ import annotations

import argparse
import asyncio
import time
import json
import os
import sys
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from mcp.server.mcpserver import Context, MCPServer  # noqa: E402
from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402

from v2.contracts.context import Owner  # noqa: E402
from v2.contracts.tools import (  # noqa: E402
    AssessTradeRequest,
    AssessTradeResult,
    CompareStructuresRequest,
    CompareStructuresResult,
    PrepareAnalysisRequest,
    PrepareAnalysisResult,
    PriceStructureRequest,
    PriceStructureResult,
)

GUIDANCE_PATH = Path(__file__).resolve().parents[1] / "public" / "guidance.md"
INFORMATION_MODEL_PATH = Path(__file__).resolve().parents[1] / "public" / "information_model.md"
QUESTIONS_ENV = "MACROTOOL_V2_QUESTIONS"


def information_model_text() -> str:
    """The information model as the host reads it: the file without its HTML review comments."""
    import re

    text = INFORMATION_MODEL_PATH.read_text(encoding="utf-8")
    return re.sub(r"<!--.*?-->\s*", "", text, flags=re.S).strip()


def server_instructions(information_model: bool = True) -> str:
    text = GUIDANCE_PATH.read_text(encoding="utf-8")
    return text + ("\n\n" + information_model_text() if information_model else "")
PROFILES = ("full", "public")
PROGRESS_EVERY_S = 5
NO_PRIVATE_QUESTIONS = {"max_questions_per_round": 3, "rules": []}
# assess_trade is on the roadmap, not in the MVP (founder, 2026-12-03). The code stays and is tested; the
# tool is offered only when MACROTOOL_V2_ASSESSMENT=1 (and the full profile, and an Anthropic key).
ASSESSMENT_ENV = "MACROTOOL_V2_ASSESSMENT"


def assessment_enabled() -> bool:
    return os.environ.get(ASSESSMENT_ENV) == "1"

# Tool descriptions are public: assume anyone can read them.
DESCRIPTIONS = {
    "prepare_analysis": (
        "Start or update an FX options analysis. Send the PM's brief in their words (and view fields you are "
        "sure of) to start; send the context reference plus only what changed, or answers to MacroTool's "
        "questions, to update. The PM's capital goes in risk.capital once; it stays with the context. Returns "
        "readiness, the questions worth asking (in priority order, with defaults), a one-paragraph summary for "
        "the PM to confirm, and the context reference to use next."
    ),
    "price_structure": (
        "Price one named structure for the current trade: legs (strike, vol, delta, premium), net premium, "
        "notional, payoff at target, "
        "breakevens, maximum loss and scenario P&L. Give the structure as a family with typed slots, or as a "
        "grammar string where deltas are marked (25d) and bare numbers are strikes."
    ),
    "compare_structures": (
        "Compare structures for the current trade under shared scenario assumptions: the PM's candidates, a "
        "plain vanilla, and optionally up to ten engine-chosen alternatives. Every candidate is ranked, with "
        "the scenarios that help and hurt it most."
    ),
    "assess_trade": (
        "A specialist second opinion on a trade or structure: hidden costs, overshoot, path and mark-to-market, "
        "excluded tails, assumptions that would change the answer, and whether a different ranked structure "
        "fits better. Points come rendered with MacroTool's figures. Slower (up to ~40 s) and uses a model."
    ),
}


def load_secrets(path: str | None) -> None:
    """Copy keys from a TOML secrets file into the environment (never overwriting what's set)."""
    if not path:
        return
    p = Path(path).expanduser()
    if not p.is_file():
        print(f"[macrotool-v2] secrets file not found: {p}", file=sys.stderr)
        return
    for k, v in tomllib.loads(p.read_text(encoding="utf-8")).items():
        if isinstance(v, str):
            os.environ.setdefault(k, v)


def default_owner() -> Owner:
    """Local prototype: one tenant, one user (per-customer identity arrives with hosting, Stage 6)."""
    return Owner(tenant_id=os.environ.get("MACROTOOL_V2_TENANT", "local"),
                 user_id=os.environ.get("MACROTOOL_V2_USER", "local-pm"))


def build_service(profile: str, questions: str | None = None, store=None):
    """The service a profile runs on. Config: Supabase when configured (D8), else local JSON."""
    from v2.engine.config import LocalConfigProvider
    from v2.engine.market import MarketData
    from v2.service import MacroToolService

    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {PROFILES}")
    config = LocalConfigProvider()
    if os.environ.get("SUPABASE_URL") and os.environ.get("SUPABASE_SERVICE_KEY"):
        try:
            from v2.engine.config import SupabaseConfigProvider
            config = SupabaseConfigProvider.from_env()
        except Exception as e:  # noqa: BLE001 — fall back, but say so
            print(f"[macrotool-v2] Supabase config unavailable ({e}); using local config", file=sys.stderr)
    model = None
    if profile == "full" and assessment_enabled() and os.environ.get("ANTHROPIC_API_KEY"):
        from v2.private.assessment import AnthropicAssessmentModel
        model = AnthropicAssessmentModel()
    return MacroToolService(
        MarketData.load(), config, store,
        elicitation_rules=None if profile == "full" else NO_PRIVATE_QUESTIONS,
        assessment_model=model,
        questions=questions or os.environ.get(QUESTIONS_ENV) or "with_results",
    )


# --- request shapes Claude sees ----------------------------------------------------
# The read tools also accept a whole trade inline (``inputs``) for direct calls and tests. Over MCP Claude always works
# from the analysis reference, so the inline form is hidden from the schemas: it was about 9K characters of each
# read tool's definition (the full trade format, repeated). ``inputs`` must be null here; prepare_analysis builds trades.
from pydantic.json_schema import SkipJsonSchema  # noqa: E402


def slim_schema(schema: dict) -> dict:
    """A JSON schema with the bulk Claude doesn't need: no auto-generated "title"s, no "default": null, optional
    fields as their plain type (not "X or null": omitting them is the way to leave them out), and each nested type's
    developer note cut to its first paragraph. Field descriptions, which are written for Claude, stay whole."""
    import copy

    def walk(node, in_defs=False):
        if isinstance(node, list):
            return [walk(v) for v in node]
        if not isinstance(node, dict):
            return node
        out = {}
        for key, value in node.items():
            if key == "title" and isinstance(value, str):
                continue
            if key == "default" and value is None:
                continue
            if key in ("properties", "$defs"):
                out[key] = {name: walk(v, in_defs=key == "$defs") for name, v in value.items()}
            else:
                out[key] = walk(value)
        if in_defs and isinstance(out.get("description"), str):
            out["description"] = out["description"].split("\n\n")[0].replace("\n", " ").strip()
        options = out.get("anyOf")
        if isinstance(options, list) and len(options) == 2 and {"type": "null"} in options:
            keep = next(o for o in options if o != {"type": "null"})
            del out["anyOf"]
            out = {**keep, **out}
        return out

    return walk(copy.deepcopy(schema))


class McpPriceStructureRequest(PriceStructureRequest):
    inputs: SkipJsonSchema[None] = None


class McpCompareStructuresRequest(CompareStructuresRequest):
    inputs: SkipJsonSchema[None] = None


class McpAssessTradeRequest(AssessTradeRequest):
    inputs: SkipJsonSchema[None] = None


class _MacroToolMCP(MCPServer):
    """MCPServer that checks each request against its contract first, so a mistake comes back saying what to send
    instead (``hints``), not pydantic's bare "Extra inputs are not permitted"."""

    request_models: dict[str, type] = {}

    async def list_tools(self):
        """The tools as Claude sees them, with the schemas trimmed (``slim_schema``). Validation still runs on the
        full contracts."""
        tools = await super().list_tools()
        return [t.model_copy(update={"input_schema": slim_schema(t.input_schema)}) for t in tools]

    async def call_tool(self, name, arguments, context=None):
        from v2.mcp_adapter.hints import check

        model = self.request_models.get(name)
        if model is not None:
            problem = check(model, arguments, name)
            if problem is not None:
                raise ToolError(problem)
        return await super().call_tool(name, arguments, context)


# What Claude is told when a call fails. Without it the SDK sends only "Error executing tool X", and on the first
# hosted test (2026-12-09) Claude then wrote its own structures and levels instead. A crash's own text stays on
# the server (it can carry internals); the reply carries a short id that matches the call log and server log.
FAILURE_REPLY = (
    "MacroTool could not complete this call because of a problem on its side (error {error_id}). Nothing was "
    "priced. Do not fill the gap yourself: no structures, strikes, levels, prices or recommendations of your own, "
    "and no market levels from elsewhere in their place. Tell the PM MacroTool hit an error and could not run the "
    "analysis, and offer to try again. If a retry fails too, say MacroTool is unavailable right now and stop there."
)


def failure_reply(e: Exception) -> tuple[ToolError, str]:
    """The ToolError Claude receives for ``e``, and its error id ("-" when the error is the caller's to fix).
    A ToolError (a request mistake, already worded for Claude) and an unknown context reference pass through;
    anything else is a failure on MacroTool's side."""
    from v2.service import ContextNotFound

    if isinstance(e, ToolError):
        return e, "-"
    if isinstance(e, ContextNotFound):
        return ToolError(f"MacroTool has no analysis {e} for this user. Check the context reference, or start a "
                         "new analysis with prepare_analysis (the PM's brief, no context reference)."), "-"
    import uuid

    error_id = uuid.uuid4().hex[:8]
    return ToolError(FAILURE_REPLY.format(error_id=error_id)), error_id


def build_server(service, *, profile: str = "full", owner: Owner | None = None,
                 assessment: bool | None = None, information_model: bool = True,
                 call_log=None, owner_from_token: bool = False, **settings) -> MCPServer:
    """An MCP server over ``service``. ``assess_trade`` is offered only on the full profile with ``assessment`` on
    (default: the MACROTOOL_V2_ASSESSMENT switch, off).

    Who the caller is: locally, every call runs as ``owner``. Hosted (``owner_from_token``), each call runs as the
    signed-in user from the verified sign-in token (``v2.mcp_adapter.auth.owner_from_access_token``), and a call
    without one is refused. ``call_log`` (``CallLog``) records every call. ``settings`` go to the SDK server
    (``token_verifier``, ``auth``)."""
    if assessment is None:
        assessment = assessment_enabled()
    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {PROFILES}")
    caller = owner or default_owner()
    server = _MacroToolMCP("macrotool-v2", instructions=server_instructions(information_model), **settings)
    server.request_models = {"prepare_analysis": PrepareAnalysisRequest, "price_structure": McpPriceStructureRequest,
                             "compare_structures": McpCompareStructuresRequest, "assess_trade": McpAssessTradeRequest}
    lock = asyncio.Lock()  # one engine call at a time (the engine's config pinning is process-wide)

    def who() -> Owner:
        if not owner_from_token:
            return caller
        from v2.mcp_adapter.auth import owner_from_access_token
        return owner_from_access_token()

    async def run(method, request, ctx: Context | None):
        me = who()
        started = time.monotonic()
        try:
            result = await _run(method, request, ctx, me)
        except Exception as e:
            reply, error_id = failure_reply(e)
            if call_log is not None:
                call_log.record(owner=me, tool=method.__name__, seconds=time.monotonic() - started,
                                request=request, error=f"[{error_id}] {type(e).__name__}: {e}")
            if error_id != "-":
                print(f"[macrotool-v2] {method.__name__} failed [{error_id}]: {type(e).__name__}: {e}",
                      file=sys.stderr)
            raise reply from e
        if call_log is not None:
            call_log.record(owner=me, tool=method.__name__, seconds=time.monotonic() - started,
                            request=request, result=result)
        return result

    async def _run(method, request, ctx: Context | None, me: Owner):
        async with lock:
            task = asyncio.create_task(asyncio.to_thread(method, request, me))
            waited = 0
            while True:
                done, _ = await asyncio.wait({task}, timeout=PROGRESS_EVERY_S)
                if done:
                    return task.result()
                waited += PROGRESS_EVERY_S
                if ctx is not None:
                    try:
                        await ctx.report_progress(waited, None, f"MacroTool is working ({waited}s)…")
                    except Exception:  # noqa: BLE001 — a progress ping must never fail the call
                        pass           # (e.g. no request context when the tool is called in-process)

    @server.tool(name="prepare_analysis", description=DESCRIPTIONS["prepare_analysis"])
    async def prepare_analysis(request: PrepareAnalysisRequest, ctx: Context | None = None) -> PrepareAnalysisResult:
        return await run(service.prepare_analysis, request, ctx)

    @server.tool(name="price_structure", description=DESCRIPTIONS["price_structure"])
    async def price_structure(request: McpPriceStructureRequest, ctx: Context | None = None) -> PriceStructureResult:
        return await run(service.price_structure, request, ctx)

    @server.tool(name="compare_structures", description=DESCRIPTIONS["compare_structures"])
    async def compare_structures(request: McpCompareStructuresRequest,
                                 ctx: Context | None = None) -> CompareStructuresResult:
        return await run(service.compare_structures, request, ctx)

    if profile == "full" and assessment:
        @server.tool(name="assess_trade", description=DESCRIPTIONS["assess_trade"])
        async def assess_trade(request: McpAssessTradeRequest, ctx: Context | None = None) -> AssessTradeResult:
            return await run(service.assess_trade, request, ctx)

    return server


def print_config(profile: str) -> None:
    python = REPO / ".venv" / "bin" / "python"
    entry = {
        "command": str(python),
        "args": ["-m", "v2.mcp_adapter.server", "--profile", profile],
        "cwd": str(REPO),
        "env": {"MACROTOOL_V2_SECRETS": "/ABSOLUTE/PATH/TO/secrets.toml (ANTHROPIC_API_KEY; optional SUPABASE_URL, SUPABASE_SERVICE_KEY)"},
    }
    print(json.dumps({"mcpServers": {f"macrotool-v2-{profile}": entry}}, indent=2))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", choices=PROFILES, default="full")
    ap.add_argument("--print-config", action="store_true")
    args = ap.parse_args(argv)
    if args.print_config:
        print_config(args.profile)
        return
    load_secrets(os.environ.get("MACROTOOL_V2_SECRETS"))
    service = build_service(args.profile)
    print(f"[macrotool-v2] profile={args.profile} assessment="
          f"{'on' if service.assessment_model else 'off'}", file=sys.stderr)
    build_server(service, profile=args.profile).run("stdio")


if __name__ == "__main__":
    main()
