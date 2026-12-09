# Stage 1 — Decisions for the founder

Stage 1 output:

- `v2/docs/01_prompt_inventory.md`: where each part of today's prompt goes.
- `v2/contracts/` (contracts 0.2.0): typed requests, results and the versioned context. 59 tests in `v2/tests/` (+1 strict xfail marking the engine→UI import seam).
- `v2/docs/02_evaluation_rubric.md`: draft critical failures, rubric and threshold.
- `v2/eval/case_schema.py`: the eval case and PM-profile format.

Below: one worked example, then the decisions. Each has a proposal; reply with "agree" or a change.

---

## Worked example (shapes only — the numbers are placeholders, not engine output)

**PM to Claude:** "I think BRL weakens, USDBRL to 5.60 by February. Want something cheap, no nasty tails."

**1. Claude → `prepare_analysis`**

```json
{"brief": "I think BRL weakens, USDBRL to 5.60 by February. Want something cheap, no nasty tails.",
 "view_change": {"pair": "USDBRL", "expiry": "2027-02-19", "stated_direction": "base_higher",
                 "target": {"kind": "level", "level": 5.60}},
 "objectives": {"primary_objective": "Keep cost low"}}
```

**MacroTool → Claude**

```json
{"request_id": "r-001", "context_id": "ctx-7f", "context_version": 1, "status": "needs_input",
 "readiness": "blocked",
 "questions": [
   {"question_id": "q-tail", "priority": 1, "blocking": true, "answer_kind": "choice",
    "options": [{"option_id": "lower", "label": "Only if USDBRL falls"},
                {"option_id": "both", "label": "Either way"}],
    "wording": "When you say no nasty tails — both sides, or only if USDBRL falls?",
    "reason": "It decides whether the cheapest ratio structures are allowed at all."},
   {"question_id": "q-path", "priority": 2, "blocking": false,
    "wording": "Do you expect the move early, steadily, or late in the period?",
    "reason": "Cheap structures differ most in how they hold up if the move is slow.",
    "default_if_unanswered": "No path view: structures are compared at expiry and two interim dates."}],
 "context_summary": "Long USDBRL to 5.60 by 19-Feb-27, cost-sensitive, tail preference unclear.",
 "assumptions": [{"field": "risk.sizing_method", "statement": "Sized to a fixed loss budget.", "source": "default"}],
 "notices": [{"code": "ILLUSTRATIVE_DATA", "severity": "warning", "message": "Market data is a synthetic snapshot."}],
 "versions": {"service": "…", "contracts": "0.2.0", "engine": "…", "engine_config": "…", "snapshot_id": "snap-…"}}
```

Kept on the server, never sent: for `q-tail`, *"lower-spot only → 1x2 allowed with upside tail; both → 1x2 and seagull excluded, 1x2x1 becomes the cheap candidate"*.

**2. PM answers; Claude → `prepare_analysis`** with `context: {"context_id": "ctx-7f", "version": 1}` and `answers: [{"question_id": "q-tail", "option_id": "lower"}]`. MacroTool returns `context_version: 2`, `readiness: "ready_with_defaults"`, and no further blocking questions.

**3. Claude → `compare_structures`** with `context` (version 2), `include_vanilla: true`, `engine_alternatives: 3`. MacroTool returns the resolved view (direction, target level, call/put), market evidence (spot, forward, vol, carry alignment), a scenario set, each candidate's priced evidence (`ev-…`) with P&L by cell in % and in money, exclusions with public reason codes, and `alternatives_basis` saying how the alternatives were picked. Every comparison is ranked by scenario-weighted P&L, with the PM's own trade in its place in the order (D11).

A host that lost the ID, or configuration C (no private layer), sends the same call with `inputs: {view, objectives, risk}` instead of `context`.

**4. Claude → `assess_trade`** on the top candidate. MacroTool returns points such as:

```json
{"kind": "objection", "basis": "fact",
 "statement": "Most of the cheapness comes from selling the second option above the target; above {fig:0} the gain falls away.",
 "figures": [{"evidence_id": "ev-12", "field": "breakevens[1]"}]}
```

The contract rejects a `fact` point that cites no evidence, and any statement that writes a figure itself (decimals, percentages, 3+ digit numbers). Figures appear only as `{fig:n}` placeholders, which the service fills from the referenced evidence field.

**5. Follow-up:** "What if I make it May?" → `prepare_analysis` with `view_change: {"expiry": "2027-05-21"}` only; every other input is unchanged. MacroTool creates version 3. Version 2's prices carry a different `pricing_key`, so they are not current for version 3. A February Kelly distribution is rejected rather than reused for May.

"Actually, go back to February" (sent against version 3) → version 4. Its `pricing_key` equals version 2's, so the February prices and evidence IDs are current again. Referring back to version 2 directly once version 3 exists is reported as a `version` mismatch rather than used silently. "Make it USDMXN instead" → a new context (`new_context: true`, `derived_from` the old one), not a version.

---

## Decisions

| ID | Decision | Proposal |
|---|---|---|
| **D1** | Prompt classification (`01_prompt_inventory.md`) | **Decided (2026-12-09): accepted as drafted.** The ones to check: #12–13 (forward ≠ forecast, vol term structure) proposed **public**, being general literacy; #15 carry implications and #19 context synthesis proposed **private**; #33 glossary public after a read-through. |
| **D2** | What goes to the host | **Decided (2026-12-09): confirmed as built**, plus the would-change list (each answer's resulting top three; outcomes, not rules). Questions: id, wording, priority, reason, blocking, default. **Private:** the issue key, the decision consequence, and the internal priority logic. Assessments: statement, basis, kind, evidence refs. **Private:** which casebook case or rule produced it. |
| **D3** | Critical failures, rubric weights, improvement threshold | **Decided (2026-11-19):** rubric and critical failures as drafted. Threshold numbers adopted as drafted but provisional. Every verdict explains each criterion against its bar and ends with a reminder to reassess the bars (`02_evaluation_rubric.md`, "Verdict reports"). |
| **D4** | Cost and latency bounds per call | **Decided (2026-12-09) for the MVP: no model calls in any MVP tool (prepare, price, compare); each call under 5 s** (measured locally 2026-12-09 over 5 trades: slowest 2.4 s, the first compare with the would-change list). `assess_trade` bounds wait for the critique (post-MVP). Original proposal: `prepare_analysis`: ≤ 2 private model calls, target < 8 s. `price_structure` / `compare_structures`: no model calls, target < 5 s. `assess_trade`: ≤ 4 model calls, ≤ 20 engine calls, target < 30 s. Past the limit → `status: "partial"`. |
| **D5** | May MacroTool ask the PM for a risk budget? (Today's agent is told never to.) | **Decided (2026-12-09): never ask.** A loss budget the PM gives is sent as `risk.loss_budget` and used; size and reward to risk are stated defaults (founder, same day); the `risk_budget` rule stays off. Original proposal: Yes, but as a non-blocking question with a stated default (reference budget from R:R). It matters for sizing comparisons, and PMs normally have one. |
| **D6** | Expected-path vocabulary | **Parked past the MVP (founder, 2026-12-09):** vocabulary kept; not asked; a path the PM states is recorded but changes nothing until the founder defines what each path does to the scenario weights. Original proposal: `unspecified`, `early_move`, `steady`, `late_move`, `choppy`. Change if you think about paths differently. |
| **D7** | Target ranges ("between 5.40 and 5.60") | **Decided (2026-12-09): keep as proposed.** Claude asks for the level the PM would plan around (information model item 3); no midpoint guess. Original proposal: Keep in the schema. The engine has no range support today, so a range returns `unsupported` with a suggestion to give a point target, until there's demand. |
| **D8** | Engine config in V2 | **Decided: read config from Supabase** (as the app does today). To keep results reproducible, every result records the exact Supabase config version it ran with in `Versions.engine_config`, and evals can replay that version. The Supabase fetch moves out of `interface/` into an engine-side module so V2 needs no UI import. **Global weights only** (no personal profiles in V2). |
| **D9** | Host-visible `context_summary` | **Decided (2026-12-09): kept, tidied** (objective and management left out as unused; restrictions in plain words, or "No restrictions."; target at quoting precision, at least two decimals). Original proposal: One plain paragraph restating the trade, for the host to confirm with the PM. No internal labels. |
| **D10** | Typed structures | **Decided.** Family + named slots (`strike`, `long`, `short`, `wing`, `barrier`), anchors per slot; sides from the family, call/put from the view. Anything the engine cannot express as a family template is `unsupported`, never approximated. A dealer ticket can carry a fixed `notional` and a `quoted_premium_pct`. **Two-leg spreads take any ratio** (`ratio_spread` + `short_ratio`, e.g. 1x3), as the current agent does. Generic multi-leg structures are out of scope for now. |
| **D11** | Ranking in comparisons | **Decided: always ranked.** There is one scoring model (affinity fit to pick families, scenario-weighted P&L to order them), so the request has no `scoring_model` field. Every candidate — the PM's trade, the vanilla and engine alternatives — carries a rank, fit % where the family has one, and contribution shares. `alternatives_basis` still says how alternatives were picked. This departs from the plan's "named scoring model when requested". |

## Status

Decided: D1, D2, D4, D5, D7, D9 (2026-12-09), D3, D8, D10, D11. Parked: D6 (post-MVP). None open. D5's question stays switched off (decided: never ask); D6's is written in `v2/private/elicitation/rules.json` and stays off (parked). Execution status lives in `STATUS.md`.

## Changes after the boundary review (contracts 0.1.0 → 0.2.0)

| Problem | Change |
|---|---|
| Read tools could only run on a context created by the private layer, so configuration C was impossible | `price` / `compare` / `assess` accept `context`, inline `inputs` (`AnalysisInputs`), or both (checked → `mismatches`) |
| Recording evidence needed a new version, and every revision wiped all evidence | Evidence lives beside the context, stamped with `pricing_key`. It is current wherever the fingerprint matches. Assessments use `assessment_key`, which also covers path, conviction and answers |
| Risk assumptions and Kelly distributions could only arrive as free text | `RiskUpdate` on `prepare_analysis`; questions carry `answer_kind` (choice / context field / free text) and options; answers send `option_id` |
| Free legs (side, call/put, any ratio) promised more than the engine prices | Family + slots (D10) |
| Evidence IDs pointed at whole structures, so CF1 could not be checked field by field | `FigureRef(evidence_id, field)` + `{fig:n}` placeholders. Evidence now carries breakevens, payoff and R:R at target, capped / fixed notional basis, Kelly f* and risk, barrier, quoted premium. Results carry `resolved_view` and `market` |
| Full-object updates would reset unset preferences; restatement doubled as a write | `ViewUpdate` / `ObjectivesUpdate` / `RiskUpdate` are partial (prepare only); `ViewRestatement` is a check only; `ContextMismatch` is structured; readiness gains `unsupported` and `mismatch` |
| Linear version chain; no pair-change rule; optional version allowed races | Versions form a tree; pair or direction change → new context with `derived_from`; `ContextRef.version` required |
| Hidden ranking and internal gate names | D11; `ExclusionCode` public vocabulary; every comparison ranked (D11) |
| Private question records lived inside the context | Moved to `ElicitationState`, stored separately; `issue` is now private too |
| Eval cases could not give configurations identical inputs or script follow-ups | `complete_inputs` / `truth_inputs` are typed `AnalysisInputs`; `follow_ups` with expected changes; rubric re-weighted per track |
| Scenario cells and P&L too thin | Cells carry row, column, time fraction, scenario forward and vol shift; P&L in % and money |
| A stated direction conflicting with a level target had no field | `PmView.stated_direction`; the service raises `DIRECTION_CONFLICT` |
| Import guard missed lazy engine→UI imports | Strict-xfail test over the engine packages; it flips when the Stage 2 seam is cut |
| No private-model IDs per run | `Versions.models` |
| `subject: str | StructureSpec` union | Split into `subject_evidence_id` / `subject_structure` |

Still open for Stage 4: discriminated unions (`target`, `anchor`) produce `oneOf` in the tool schemas. Test them against Claude's tool calling as soon as the adapter exists.

## Found while doing Stage 1 (for Stage 2)

- Only two engine files reach outside the engine: `knowledge_engine/loader.py` and `knowledge_engine/scenario_weighter.py` import `interface.supabase_logger` (and `interface.security`) for remote and personal config. The facade will load pinned config without those paths. A small seam is needed in those two files; that is shared code, so it will come to you as a Stage 2 decision.
- `price_structure`'s grammar family registry (`agentic/family_registry.py`) does not list `1x2x1_spread` or `risk_reversal`, which the scorer can pick. The facade should read supported families from one place.
- The existing structure grammar parser lives in `agentic/structure_request.py`. V2 may not import `agentic`, so Stage 2 moves the parser into the engine layer (or a shared module) rather than copying it.
