# Stage 4: MCP adapter and Claude

**Status (2026-11-23):** adapter built and tested in-process and over stdio. Not yet driven by a live Claude. Plan reference: §5 (MCP delivery), §6 (standing A/C track).

## What was built

`v2/mcp_adapter/server.py` puts `MacroToolService` behind MCP. It owns no financial rules, private prompts or conversation state.

| Tool | Request → result (contracts) | Profile |
|---|---|---|
| `prepare_analysis` | `PrepareAnalysisRequest` → `PrepareAnalysisResult` | full, public |
| `price_structure` | `PriceStructureRequest` → `PriceStructureResult` | full, public |
| `compare_structures` | `CompareStructuresRequest` → `CompareStructuresResult` | full, public |
| `assess_trade` | `AssessTradeRequest` → `AssessTradeResult` | full only |

- **Schemas are the contracts.** Each tool takes one argument, `request`, whose JSON schema is generated from the request model; results come back as structured output with the result model's schema. Nothing is re-described by hand, so the MCP surface can't drift from the service.
- **Profiles** match the evaluation configurations:
  - `full` = config D: numerical tools, private question rules, `assess_trade` (on when `ANTHROPIC_API_KEY` is set).
  - `public` = config C: the same numerical tools and the public guidance; no private rules, no `assess_trade`. This is the C side of the standing A/C track.
- **Guidance.** `v2/public/guidance.md` is sent as the server's instructions: when to use MacroTool, the numbers rule, the usual flow, how to read statuses, notices and mismatches, and the market conventions. It's public by design (a test checks it holds no private text).
- **Long calls** run in a worker thread with a progress ping every 5 s, as the legacy server does, so the client doesn't time out during `assess_trade`.
- **Errors.** Refusals come back as normal results with a status and notices written for the PM. A malformed request comes back as an MCP tool error with the validation message.
- **Config.** Supabase (D8) when `SUPABASE_URL` and `SUPABASE_SERVICE_KEY` are set, else local JSON (said on stderr).

## Tests (`v2/tests/test_mcp_adapter.py`)

Tools per profile; schemas are the contracts; **MCP results identical to direct service calls** (prepare, compare, price — the plan's MVP acceptance check); the full workflow over MCP (question → answer → compare → changed expiry → stale version refused → assess); the public profile asks no private questions; another owner can't read a context; a malformed request is an error not a crash; public text carries no private material; the real server process answers over stdio.

## Connecting Claude Desktop (manual check)

1. Print the config block: `.venv/bin/python -m v2.mcp_adapter.server --print-config --profile full` (from the worktree).
2. Point `MACROTOOL_V2_SECRETS` at a TOML file holding `ANTHROPIC_API_KEY` (and optionally `SUPABASE_URL`, `SUPABASE_SERVICE_KEY`).
3. Quit Claude Desktop, merge the block into `~/Library/Application Support/Claude/claude_desktop_config.json` alongside the existing `macrotool` entry, restart.
4. Keep both connectors on only if you want to compare them side by side; otherwise switch the legacy one off for the session, or Claude may route to it.

Each `assess_trade` call spends API money (a few cents).

## Still to do in Stage 4

1. A live dry run of the host harness (`v2/eval/host_harness.py`, built 2026-11-26) through the API (STATUS next step 1).
2. Founder's hands-on check in Claude Desktop.
3. Founder decision on context mismatches (proposal in the guidance).
4. Standing A/C track: harness ready after (1); runs need a fixed holdout subset.
