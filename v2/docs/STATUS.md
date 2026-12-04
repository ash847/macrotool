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
| `contracts/` | Public request/result models (contracts 0.5.0: questions carry `ask_before_results`) and the versioned `AnalysisContext` |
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

1. **Explain the ranking: built, founder to review the wording** (`v2/engine/explanation.json`: standing bands, driver-role bands, row/column meanings, market-state sentences, regime names; `_open` notes it is engineering's draft). Watch it in the dry run: does Claude use the lens only when asked, and describe cells in words?
2. **Founder tries it in Claude Desktop.** Configured 2026-12-04 (founder approved): server `macrotool-v2` (profile full, written critique off) added to `~/Library/Application Support/Claude/claude_desktop_config.json`; the legacy `macrotool` connector removed (founder), so V2 is the only one; backup at `claude_desktop_config.json.bak-20261204`; secrets from `~/.config/macrotool/secrets.toml`; `PYTHONPATH` set as well as `cwd`. Checked: the server starts from `/` with that config and lists prepare / price / compare. Founder restarts Desktop to pick it up.
3. Standing A/C track: harness ready (dry run 2026-12-04 clean); runs need a fixed holdout subset (founder).

## Done log

- **2026-11-20** Live `assess_trade` smoke test (USDBRL 1x2 25d/10d, target 5.60, Feb-27): one Opus 5.5 call, 38 s, `complete`, 6 points, no repair. Formatting fixed afterwards: levels at quoting precision (2 dp JPY-quoted, else 4); signed figures split by direction (`premium_paid`/`premium_received`, `target_gain`/`target_loss`, per-scenario `gain_pct`/`loss_pct`), all positive, money with currency; a wrong-direction citation is sent back with a hint. Second run with adaptive thinking: 34 s, 5,195 in + 1,863 cache-write, 3,470 out; `complete`; an uncited claim was checked against the engine and was correct. Not re-run live since the gain/loss split.
- **2026-11-23** Placeholder guard (rule 7). Selector experiment postponed past the MVP. MCP adapter built: 4 tools (`public` profile: 3), schemas are the contracts, MCP results identical to direct calls, full workflow + follow-up + stale-version refusal + owner isolation tested in-process, and the real server tested over stdio. 183 V2 tests pass.
- **2026-11-26** Host harness built (configs C and D), with conversation caching, call budgets, dry-run labelling and 3 dummy cases; 8 offline tests on a scripted fake Claude over the real MCP server. 191 V2 tests pass. Not yet run live.
- **2026-12-01** First live dry run (`eval/runs/20261201T114344Z-full-dry`, profile full, Opus 5.5 host, Sonnet 5.5 PM, config read from Supabase). Non-trade question: no tool call ✓. JPY comparison: prepare → compare → requested structures → price ✓. BRL: tail question asked and answered, compare, expiry follow-up ✓, but **every `assess_trade` failed (6/6)** with a bare "Error executing tool" after the assessment model had replied (8 model calls, ~25K output tokens). The same requests pass offline with a fake model, so the failure is in handling real model output (suspect: a `{fig:n}` with no matching figure is never checked before `_render`). The MCP layer hides the exception text, so the harness can't see the cause. Other findings: hosts copied unrounded engine floats (e.g. `14,979.00467623279 USD`, `0.5056259506605825σ`); after the critique failed the host wrote its own critique from engine figures, labelled as its own; a 1x1 call spread showed a second breakeven at 15.17; a 1x1 spread with a strike slot was `UNSUPPORTED_STRUCTURE` in compare but priced in `price_structure`; "fit" and rank disagree in the table (rank 1 fit 60, rank 2 fit 70) with nothing saying why.
- **2026-12-01** Founder's tail question in `rules.json` (own wording + 4 options mapped to `both` / `higher_spot` / `lower_spot` / `none`; "short options" = uncovered only; `_open` lists what's still to decide). New per-rule `ask_before_results` (contracts 0.5.0): non-blocking, but the host asks before comparing/pricing unless already answered; tail question has it on; ignored on blocking rules. Guidance updated. `assess_trade` now turns a model-call error into a `partial` result with an `ASSESSMENT_MODEL_ERROR` notice carrying the error text, instead of a bare tool error (found offline: a failed repair call escaped as an exception — the likely shape of the live 6/6 failures). Then: new materiality `top_3_changes` (asked if any answer changes the set of the engine's top three; reorders inside it don't count); the tail question uses it. Across a 30-view scan (8 pairs, Mar-27) it fired on 22 views vs 13 under `top_pick_changes`. 195 V2 tests pass. Not re-run live.
- **2026-12-02** Remembered answers (founder: skip the tail question if the client answered it before). Rules marked `remember_answer` save the client's option per tenant+user (not per conversation) once the answer is in a stored context; a brand-new analysis starts from it (field source `client_profile`, a `CLIENT_PREFERENCE_APPLIED` warning notice telling the host to tell the PM), so the question isn't asked; anything the host sends now wins; a decline isn't remembered; an option removed from the rule since is asked again. **In memory only**: a server restart forgets, so real cross-conversation memory needs the persistent store (Stage 6). Tail rule has it on.
- **2026-12-02** Overshoot and target-precision questions live (founder's wording; both `top_3_changes`, priority 15, not ask-before-results). Overshoot "participate" (`objectives.participate_beyond_target`): drop constructions whose expiry payoff stops rising, or falls, out to 3σ√T past the target (`facade.participates_beyond`). Target precision "yes" (`objectives.pay_at_target`): drop constructions whose engine net P&L at the target at expiry, premium included, isn't positive; works per construction, so a family can survive on a construction that pays (USDBRL 1x1.5 moves 25Δ/15Δ → 40Δ/20Δ); a net-credit 1x2 qualifies on its credit. Named structures that fail are priced with a warning. **Kelly question parked** (founder: ignore Kelly until the rest works; MCP has no input screens, elicitation must be rebuilt). Preparing an analysis now makes 8 engine runs for the materiality checks (several seconds; the server's progress ping was made failure-proof). 211+ V2 tests pass. Not re-run live.
- **2026-12-03** Question rules to MVP (founder decisions): placeholder reason/default lines approved as written; overshoot and target precision stay offered, not ask-before-results; tail labels name the pair ("if USDBRL falls, but never if it rises"); target precision "yes" now also requires the structure itself to pay at the target (a net credit kept while the options expire worthless no longer counts). Engineering: when the PM's answers leave nothing to recommend, compare now says so in plain words (`PREFERENCES_LEAVE_NOTHING`, naming what each preference removed, and telling the host to ask which to relax) instead of a misleading "no vanilla could be priced" — e.g. USDBRL 5.30 (just inside the forward) with "pay at the target". Fixed the overshoot check: capped put spreads and put seagulls passed "keep paying past the target" because a fixed quote-ccy payout grows per base-ccy notional as spot falls; it now has to keep rising in both currencies. Observation: with "participate" on, only the vanilla survives (every other offered family is capped, turns down, pays flat or knocks out). A switched-off family (the risk reversal: unreachable 999σ gate) was reported as "target too close to spot"; now `family_disabled`, "Not offered by MacroTool at present." Speed: the 8 materiality runs now price once and re-filter per answer (`facade.shared_pricing`), since those answers only remove priced constructions; prepare 6.2 s → 0.9 s, same picks (tested). 219 V2 tests pass (suite 4¾ → 2¼ min). Not re-run live.
- **2026-12-04** Ranking explanation (MVP blocker; founder decisions). `compare_structures` now returns, all in words, with numbers kept in the engine: (a) `standing` per candidate, the gap to #1 against the largest absolute weighted P&L in the table ("Close behind #1.", "Well behind #1."), never a score; (b) `scenario_lens`, the weighting regime that fired (plain name, its global "market behaviour" and "trade guidance" commentary, PM-preference adjustments, and the market state in sentences: carry strength, with/against carry, target distance, tenor, high vol), and no weights. When no regime matches it says so ("Even weighting", every scenario counts the same; e.g. USDBRL long USD at 5.60); (c) `drivers` per candidate: time / the move / adverse moves / vol, each "main support", "supports", "barely matters", "drags" or "main drag", plus `row_meanings` / `column_meanings` / `sigma_note` on the scenario set and a `cell_id` on each contributor, so Claude writes its own sentences ("the target reached halfway through") instead of "50%T is a key driver"; (d) strikes the PM names are already priced and ranked as candidates (tested with absolute strikes). Guidance: new EXPLAINING A RANKING section: use it when asked, ignore otherwise; the lens never overrides the rank; if the PM says "move the strikes" without saying where, ask. Row/column meanings written from `scenario_generator.py`; the app's own column notes are off in places (it calls `t%→K` "early touch & retrace"; it is a steady move on track to the target), not touched. Not re-run live.
- **2026-12-04** Context mismatches (founder, plan decision 4): "PM's words win". MacroTool still analyses nothing and returns each difference; the host then resolves it without asking: a value the PM stated in the conversation is a change (sent to `prepare_analysis`, announced in one line), anything else is the host's slip and the held value wins, an old version is re-run on the latest; ask only when it can't tell. Guidance, the `CONTEXT_MISMATCH` notice text and PLAN updated. Not re-run live.
- **2026-12-04** Rounding at source (founder). Every public result is rounded on its way out (`service/rounding.py`, applied to all four tools): exchange-rate levels at quoting precision (2 dp yen-quoted, else 4), money to whole units, premium % to 4 dp (2 dp misstated the amount: 1.03% of 5M vs 51,455), scenario P&L % and contribution shares to 2 dp, vols to 4 dp as decimals (= 2 dp in vol points), σ distance and deltas to 1 dp, fit to whole %. The engine still ranks, filters and sizes on full precision and the evidence store keeps it; only the returned copy is rounded; PM inputs and their echoes are untouched. Scenario cell and contributor labels now use V2's own names ("On track · 50%T"), not the app's "Early touch & retrace". 231 V2 tests pass. Not re-run live.
- **2026-12-04** Second live dry run (`eval/runs/20261204T121258Z-full-dry`, profile full, Opus 5.5 host, Sonnet 5.5 PM, config from Supabase; BRL case's follow-ups updated: why #1 beats #3, the PM's own strikes, the hard critique). **Host behaviour all as intended:** no tool errors (6/6 failures last time); tail question asked before results, the two optional ones shown with defaults and declined on the PM's say-so; standing and drivers quoted in MacroTool's words; regime and market state used only when asked why; cells described in words ("target hit two weeks in", "full reversal by expiry"), never as codes; figures quoted as sent, rounded; the PM's 1x2 5.45/5.60 priced as strikes and ranked in the table; asked for a hard critique, it said MacroTool gives none, wrote none of its own, set out MacroTool's figures against the pick and named the settings that would change the ranking; the non-trade question used no tool. **Findings:** (1) credit structures are sized at the 10× notional cap while debit structures are sized to the loss budget, so they are ranked at different risk (May: the PM's 1x2 5.45/5.60 ranks #1 with a worst scenario loss of −358,373 USD vs the 12,067 USD budget; per unit of worst loss it would rank about fourth). Founder decision: leave as is; (2) ATM vol shows as a decimal ("0.1603"), not vol points; minor. Host 13 calls (11.6K output, 107K cache write, 675K cache read tokens), PM 7 calls; 2¾ min.

## Known gaps and decisions deferred

- **Credit structures are ranked at a different size from debit structures** (founder, 2026-12-04: leave as is). Debit structures are sized so the premium equals the loss budget; net-credit structures are fixed at 10× capital, and ranking is by notional × weighted P&L, so size feeds the rank. The engine's deferred "size on the scenario-grid worst-case loss" fix would rank at equal risk; V2 could do it in its own layer. Revisit if PMs question credit picks.
- **Roadmap: `assess_trade` (the written critique) is out of the MVP** (founder, 2026-12-03). Code and tests stay; the MCP server offers the tool only with `MACROTOOL_V2_ASSESSMENT=1` (full profile + Anthropic key). Guidance now tells the host to answer "what's wrong with this" by comparing the PM's structure against the alternatives, and never to write its own critique. Before switching it back on: find the live root cause of the 2026-12-01 6/6 failures (offline fix in place, unconfirmed live), and decide the fallback when it fails.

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
