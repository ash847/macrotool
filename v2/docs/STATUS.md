# MacroTool V2: execution status and handover

**Read this first when picking the work up.** It says where things are, how to run them, the rules the work follows, and what's next. Update it at the end of every working session. **Last updated: 2026-11-19 (assess_trade built).**

## Where

- Branch `agentic-workflow`, worktree `/Users/ash/Documents/Coding work/agentic-workflow`. Everything V2 is under `v2/`.
- Tests use the main checkout's venv:

```bash
cd "/Users/ash/Documents/Coding work/agentic-workflow"
"/Users/ash/Documents/Coding work/MacroTool/.venv/bin/python" -m pytest v2/tests -q          # V2 only, ~45 s
"/Users/ash/Documents/Coding work/MacroTool/.venv/bin/python" -m pytest -q                   # whole repo, ~3.5 min
```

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
| `v2/private/casebook/README.md`, `TEMPLATE.md` | Casebook rules and case template |

## Standing rules

1. **Never modify files the Streamlit app runs** (engine packages, `agentic/`, `interface/`, `config/`, `data/`, the root `CLAUDE.md`). All V2 work goes under `v2/`. Reuse existing code read-only. *(Founder, 2026-11-19.)*
2. **No number from a model.** Engine evidence only. Private-layer text cites figures as `{fig:n}` placeholders resolved from `FigureRef(evidence_id, field)`; the contract rejects written numbers.
3. **Parity with the agent is a test, not a hope.** Any glue repeated in `v2/engine/pack_steps.py` is checked against the agent's own path in `v2/tests/test_engine_parity.py`.
4. **Judgment lives in editable JSON** (`v2/private/elicitation/rules.json`); Python detects, computes and validates.
5. **Private stays private.** Nothing under `v2/private/` reaches a host except through public contract models; a test checks host output for rule text.
6. **Evaluation verdicts** state each threshold criterion against its bar, explain what drove it, and end by reminding the founder the bars are provisional and asking whether to change them (`02_evaluation_rubric.md`).
7. **Ask before shared-code or outward-facing actions** (pushes, PRs, Supabase writes). Commit locally when asked.

## Map of `v2/`

| Path | What |
|---|---|
| `contracts/` | Public request/result models (contracts 0.4.0: 0.3.0 + `AssessmentPoint.rendered`, filled by the service) and the versioned `AnalysisContext` |
| `engine/market.py` | Snapshot loading with a content-hash ID; `engine_version()` hash |
| `engine/config.py` | D8: Supabase read (own client), `ConfigBundle` + version, `pinned_config` (fills engine caches under a lock), `BundleStore` for replay |
| `engine/pack_steps.py` | Step-for-step copies of the agent's pack glue (market setup, loss budget, Kelly spec, scenario frame, gate reasons, pricing one structure) |
| `engine/structures.py` | `StructureSpec` (family + slots, or grammar) → validated engine request |
| `engine/facade.py` | `resolve` / `price` / `compare` → contract evidence |
| `service/service.py` | `MacroToolService`: `prepare_analysis`, `price_structure`, `compare_structures`, `assess_trade` |
| `service/store.py` | `InMemoryStore`: contexts, private question records and evidence, owner-checked |
| `private/elicitation/` | `rules.json` (question rules) + `elicitor.py` (detect → answer-would-matter test → select) |
| `private/assessment/` | `assess_trade`: `principles.md` (seed — founder's list replaces it), `assessor.py` (evidence → model → checks → one repair → rendering, budgeted), `model.py` (Claude seam + fake for tests) |
| `private/casebook/` | Founder cases (empty; template ready) |
| `private/__init__.py` | `private_layer_version()`: hash of all private material, recorded on every result |
| `eval/case_schema.py` | Evaluation case and PM-profile format (draft) |
| `tests/` | Contracts, import boundary, config, parity, service, elicitation, assessment (fake model, no API cost) |

## Stage status

| Stage | Status |
|---|---|
| 1. Inventory, contracts, rubric | **Done.** D3, D8, D10, D11 decided; D1, D2, D4–D7, D9 open (see `required_inputs.md`) |
| 2. Engine facade, price + compare | **Done.** Parity with the agent across 5 views; byte-identical reruns |
| 3. Private elicitation, casebook, assessment | **In progress.** Done: question selection with the answer-would-matter test, 2 live rules (tail side, Kelly distribution), D5/D6 rules written but off; analysis refused while a blocking question is open; casebook template; `assess_trade` (evidence-cited points, one repair, budget ≤ 4 model / ≤ 20 engine calls, refusals reported) tested on a fake model only. Next: a live smoke test against Claude (needs founder approval: real API spend), model and hybrid question selectors, casebook loader. Needs: founder casebook + assessment principles |
| 4. MCP adapter + Claude; standing A/C track | Not started |
| 5. Four-configuration evaluation | Not started |
| 6. Hosted pilot | Not started |

## Next steps (in order)

1. Live smoke test of `assess_trade` against Claude (`AnthropicAssessmentModel`, default `claude-opus-5-5`, effort high, server-side refusal fallback on). **Needs the founder's go-ahead: it spends real API money (a few cents per run).** Check the points are sensible and that structured outputs + fallbacks work on the installed SDK (0.86.0).
2. Model-judgment and hybrid question selectors behind `Selector`, for the Stage 3 experiment.
3. Casebook loader (markdown → structured, provenance enforced, holdout path unreadable by the service), once the first cases arrive.
4. Stage 4: MCP adapter over `MacroToolService` + public integration guide.

## Known gaps and decisions deferred

- Contexts live in memory only (`InMemoryStore`). A persistent store implements the same interface.
- Engine labels pass through unchanged (e.g. `1x3.0 spread 25Δ/10Δ`). A 1x3's maximum loss shows `unknown` (the engine's classification). Fixing either would mean editing shared code.
- The engine lock serialises engine calls within one process. Multiple workers are needed for concurrency.
- The path question can't change anything until D6 defines what each path does to the scenario weights.
- `assess_trade` needs a target (it runs the comparison). A direction-only view returns `unsupported`.
- The assessment model is injected; a service built without one returns `ASSESSMENT_NOT_CONFIGURED` (deliberate: no accidental API spend).
