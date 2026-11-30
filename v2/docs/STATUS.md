# MacroTool V2: execution status and handover

**Read this first when picking the work up.** It says where things are, how to run them, the rules the work follows, and what's next. Update it at the end of every working session. **Last updated: 2026-11-23 (Stage 4 started: MCP adapter built).**

## Where

- Branch `agentic-workflow`, worktree `/Users/ash/Documents/Coding work/agentic-workflow`. Everything V2 is under `v2/`.
- **V2 runs in the worktree's own venv** (`.venv` in the worktree; MCP SDK 2.3.0 installed there offline from the uv cache on 2026-11-23). Earlier sessions used the main checkout's venv, which has no MCP SDK; don't install it there (the app runs from it).

```bash
cd "/Users/ash/Documents/Coding work/agentic-workflow"
.venv/bin/python -m pytest v2/tests -q          # V2 only, ~90 s
.venv/bin/python -m pytest -q                   # whole repo
.venv/bin/python -m v2.mcp_adapter.server --print-config --profile full   # Claude Desktop config block
```

- The live MacroTool connector in Claude Desktop (`ask_macrotool`) runs from a different checkout, `/Users/ash/macrotool-mcp`, with its own venv. V2 never touches it; it stays the legacy benchmark (plan §5).

## Documents

| Doc | Purpose |
|---|---|
| `v2/PLAN.md` | The plan. Edited only when a decision changes it (marked *updated*) |
| `v2/docs/STATUS.md` | This file: status, rules, next steps |
| `v2/docs/required_inputs.md` | What the build needs from the founder, by stage |
| `v2/docs/01_prompt_inventory.md` | Where each piece of today's agent prompt goes (public / private / engine / contract / obsolete) |
| `v2/docs/02_evaluation_rubric.md` | Critical failures, scored dimensions, thresholds, **required verdict format** |
| `v2/docs/03_stage1_decisions.md` | Decisions D1–D11 with status, worked example, contract change log |
| `v2/docs/04_stage2.md` | Stage 2 write-up: engine facade, parity evidence, contract 0.3.0 changes |
| `v2/docs/05_stage4.md` | Stage 4: the MCP adapter, profiles, connecting Claude Desktop, what's left |
| `v2/public/guidance.md` | **Public** host guidance (the MCP server instructions). Assume competitors read it |
| `v2/private/casebook/README.md`, `TEMPLATE.md` | Casebook rules and case template |

## Standing rules

1. **Never modify files the Streamlit app runs** (engine packages, `agentic/`, `interface/`, `config/`, `data/`, `mcp_server/`, the root `CLAUDE.md`). All V2 work goes under `v2/`. Reuse existing code read-only. *(Founder, 2026-11-19.)*
2. **No number from a model.** Engine evidence only. Private-layer text cites figures as `{fig:n}` placeholders resolved from `FigureRef(evidence_id, field)`; the contract rejects written numbers.
3. **Parity is a test, not a hope.** Glue repeated in `v2/engine/pack_steps.py` is checked against the agent's path (`test_engine_parity.py`); MCP results are checked against direct service calls (`test_mcp_adapter.py`).
4. **Judgment lives in editable JSON** (`v2/private/elicitation/rules.json`); Python detects, computes and validates.
5. **Private stays private.** Nothing under `v2/private/` reaches a host except through public contract models. Tests check host output and the public guidance for private text.
6. **Evaluation verdicts** state each threshold criterion against its bar, explain what drove it, and end by reminding the founder the bars are provisional and asking whether to change them (`02_evaluation_rubric.md`).
7. **No evaluation on placeholder material.** Stand-in private files carry a marker (`<!-- MACROTOOL-PLACEHOLDER: why -->` in markdown, `"_placeholder"` in JSON). While any marker remains, results show `private_layer` ending in `-placeholder`, and `v2.eval.guard.authorise_run()` refuses an evaluation and names the files. Dry runs to test the harness are allowed and labelled. Every eval runner must start with `authorise_run` (a test checks). Engineering never writes the founder's real casebook, principles or holdout set; deleting a marker is the founder's sign-off. *(Founder, 2026-11-23: build through Stage 4 on placeholders, stop before Stage 5.)*
8. **Ask before spending or outward-facing actions** (live API runs, pushes, PRs, Supabase writes, changing Claude Desktop config). Commit locally when asked.

## Map of `v2/`

| Path | What |
|---|---|
| `contracts/` | Public request/result models (contracts 0.4.0) and the versioned `AnalysisContext` |
| `engine/market.py` | Snapshot loading with a content-hash ID; `engine_version()` hash |
| `engine/config.py` | D8: Supabase read (own client), `ConfigBundle` + version, `pinned_config`, `BundleStore` for replay |
| `engine/pack_steps.py` | Step-for-step copies of the agent's pack glue |
| `engine/structures.py` | `StructureSpec` (family + slots, or grammar) → validated engine request |
| `engine/facade.py` | `resolve` / `price` / `compare` → contract evidence |
| `service/service.py` | `MacroToolService`: `prepare_analysis`, `price_structure`, `compare_structures`, `assess_trade` |
| `service/store.py` | `InMemoryStore`: contexts, private question records and evidence, owner-checked |
| `mcp_adapter/server.py` | MCP server over the service; profiles `full` (config D) and `public` (config C); stdio |
| `public/guidance.md` | Host guidance sent as the MCP server instructions |
| `private/elicitation/` | `rules.json` (question rules, placeholder) + `elicitor.py` (detect → answer-would-matter test → rules selector) |
| `private/assessment/` | `assess_trade`: `principles.md` (placeholder), `assessor.py`, `model.py` (Claude: Opus 5.5, effort high, adaptive thinking, refusal fallback) |
| `private/casebook/` | Founder cases (empty; template ready) |
| `private/__init__.py` | `private_layer_version()` (suffix `-placeholder` while any marker remains); `placeholder_files()` |
| `eval/case_schema.py`, `eval/guard.py` | Evaluation case format (draft; `dummy` flag for engineering stand-ins); the run guard |
| `eval/host_harness.py` | Claude drives the MCP tools (schemas + instructions as a client sees them, calls through the MCP server in-process), a second model plays the PM from the case profile, scripted follow-ups sent verbatim. Writes JSON + markdown transcripts to `eval/runs/` (gitignored) with tool calls, statuses, token use per model, and the run authorisation. Plan-only unless `--yes`. Dummy cases only as dry runs; holdout cases never on dry runs |
| `eval/dry_run/cases.json` | 3 dummy cases (BRL interactive with follow-ups + assessment, JPY comparison, a non-trade question) |
| `tests/` | Contracts, import boundary, config, parity, service, elicitation, assessment, placeholder guard, MCP adapter |

## Stage status

| Stage | Status |
|---|---|
| 1. Inventory, contracts, rubric | **Done.** D3, D8, D10, D11 decided; D1, D2, D4–D7, D9 run on the proposals until confirmed |
| 2. Engine facade, price + compare | **Done.** Parity with the agent across 5 views; byte-identical reruns |
| 3. Private elicitation, casebook, assessment | **Done for the MVP, on placeholder material.** Rules-based question selection with the answer-would-matter test (2 live rules; D5/D6 written but off); analysis refused while a blocking question is open; `assess_trade` with evidence-cited points, one repair, budget, refusals reported; live-tested twice on Opus 5.5. Selector experiment and casebook loader **postponed past the MVP** (PLAN updated 2026-11-23). Waiting on the founder's casebook, principles and rule review |
| 4. MCP adapter + Claude; standing A/C track | **In progress.** Adapter built and tested (see `05_stage4.md`). Next: a live host run through the API, then the founder tries it in Claude Desktop |
| 5. Four-configuration evaluation | Blocked on founder inputs (enforced by the guard) |
| 6. Hosted pilot | Not started |

## Next steps (in order)

1. **Live dry run of the host harness** (needs approval: API spend). The harness is built (`v2/eval/host_harness.py`, 2026-11-26) and tested offline on a scripted fake Claude. Run the 3 dummy cases in `v2/eval/dry_run/cases.json` with `--profile full --dry-run --yes` to check Claude completes questions → compare → follow-up → assess (the Stage 4 MVP acceptance) and stays out of the way on a non-trade question.
2. **Founder tries it in Claude Desktop** (`05_stage4.md` has the steps; the founder edits the desktop config, or approves engineering doing it).
3. **Founder decision (plan, Stage 4):** what Claude does when the context MacroTool holds and the PM's restatement disagree. Proposed in `public/guidance.md`: show each difference in one line and ask which is right; never pick silently.
4. Standing A/C track: harness ready after step 1; runs need a fixed holdout subset (founder).

## Done log

- **2026-11-20** Live `assess_trade` smoke test (USDBRL 1x2 25d/10d, target 5.60, Feb-27): one Opus 5.5 call, 38 s, `complete`, 6 points, no repair. Formatting fixed afterwards: levels at quoting precision (2 dp JPY-quoted, else 4); signed figures split by direction (`premium_paid`/`premium_received`, `target_gain`/`target_loss`, per-scenario `gain_pct`/`loss_pct`), all positive, money with currency; a wrong-direction citation is sent back with a hint. Second run with adaptive thinking: 34 s, 5,195 in + 1,863 cache-write, 3,470 out; `complete`; an uncited claim was checked against the engine and was correct. Not re-run live since the gain/loss split.
- **2026-11-23** Placeholder guard (rule 7). Selector experiment postponed past the MVP. MCP adapter built: 4 tools (`public` profile: 3), schemas are the contracts, MCP results identical to direct calls, full workflow + follow-up + stale-version refusal + owner isolation tested in-process, and the real server tested over stdio. 183 V2 tests pass.
- **2026-11-26** Host harness built (configs C and D), with conversation caching, call budgets, dry-run labelling and 3 dummy cases; 8 offline tests on a scripted fake Claude over the real MCP server. 191 V2 tests pass. Not yet run live.

## Known gaps and decisions deferred

- Contexts live in memory only (`InMemoryStore`): a server restart forgets every analysis. A persistent store implements the same interface.
- Local prototype has one owner (`MACROTOOL_V2_TENANT` / `MACROTOOL_V2_USER`, defaults `local` / `local-pm`). Per-customer identity comes with hosting (Stage 6). Protecting the private layer for a pilot needs a hosted remote MCP (plan §5).
- Tool definitions are ~52K characters (~13K tokens) because the full contract schemas go to the host. Cached after the first call of a conversation, but they occupy host context in every MacroTool chat. Trim (shorter descriptions, shared definitions, flatter request shapes) if the live runs or Desktop show it matters.
- The harness covers configs C and D. Config A (no tools, a readable market snapshot instead) still needs the snapshot text; add it before the standing A/C track's first run.
- Result size: a comparison with four candidates is ~42K characters (~10K tokens) as the SDK sends it (indented JSON); compact JSON would be ~27K. Acceptable for the MVP; trim (compact text, optional scenario grid) if host context becomes a problem.
- Engine labels pass through unchanged (e.g. `1x3.0 spread 25Δ/10Δ`). A 1x3's maximum loss shows `unknown`. Fixing either means editing shared code.
- The engine lock serialises engine calls within one process.
- The path question can't change anything until D6 defines what each path does to the scenario weights.
- `assess_trade` needs a target. A direction-only view returns `unsupported`.
- A service built without an assessment model returns `ASSESSMENT_NOT_CONFIGURED` (the MCP server turns assessment on only when `ANTHROPIC_API_KEY` is set).
