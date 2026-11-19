# Stage 1 — Decisions for the founder

Stage 1 output:

- `v2/docs/01_prompt_inventory.md`: where each part of today's prompt goes.
- `v2/contracts/`: typed requests, results and the versioned context. 34 tests in `v2/tests/`.
- `v2/docs/02_evaluation_rubric.md`: draft critical failures, rubric and threshold.
- `v2/eval/case_schema.py`: the eval case and PM-profile format.

Below: one worked example, then the decisions. Each has a proposal; reply with "agree" or a change.

---

## Worked example (shapes only — the numbers are placeholders, not engine output)

**PM to Claude:** "I think BRL weakens, USDBRL to 5.60 by February. Want something cheap, no nasty tails."

**1. Claude → `prepare_analysis`**

```json
{"brief": "I think BRL weakens, USDBRL to 5.60 by February. Want something cheap, no nasty tails.",
 "view": {"pair": "USDBRL", "expiry": "2027-02-19", "target": {"kind": "level", "level": 5.60}},
 "objectives": {"primary_objective": "Keep cost low"}}
```

**MacroTool → Claude**

```json
{"request_id": "r-001", "context_id": "ctx-7f", "context_version": 1, "status": "needs_input",
 "readiness": "blocked",
 "questions": [
   {"question_id": "q-tail", "priority": 1, "blocking": true,
    "wording": "When you say no nasty tails — both sides, or only if USDBRL falls?",
    "reason": "It decides whether the cheapest ratio structures are allowed at all."},
   {"question_id": "q-path", "priority": 2, "blocking": false,
    "wording": "Do you expect the move early, steadily, or late in the period?",
    "reason": "Cheap structures differ most in how they hold up if the move is slow.",
    "default_if_unanswered": "No path view: structures are compared at expiry and two interim dates."}],
 "context_summary": "Long USDBRL to 5.60 by 19-Feb-27, cost-sensitive, tail preference unclear.",
 "assumptions": [{"field": "risk.sizing_method", "statement": "Sized to a fixed loss budget.", "source": "default"}],
 "notices": [{"code": "ILLUSTRATIVE_DATA", "severity": "warning", "message": "Market data is a synthetic snapshot."}],
 "versions": {"service": "…", "contracts": "0.1.0", "engine": "…", "engine_config": "…", "snapshot_id": "snap-…"}}
```

Kept on the server, never sent: for `q-tail`, *"lower-spot only → 1x2 allowed with upside tail; both → 1x2 and seagull excluded, 1x2x1 becomes the cheap candidate"*.

**2. PM answers; Claude → `prepare_analysis`** with `context: {"context_id": "ctx-7f", "expected_version": 1}` and `answers: [{"question_id": "q-tail", "answer_text": "only if it falls"}]`. MacroTool returns `context_version: 2`, `readiness: "ready_with_defaults"`, and no further blocking questions.

**3. Claude → `compare_structures`** with `context` (version 2), `include_vanilla: true`, `engine_alternatives: 3`. MacroTool returns a scenario set and each candidate's priced evidence (`ev-…`), P&L by scenario cell, and exclusions with reasons. There is no ranking unless a `scoring_model` was named.

**4. Claude → `assess_trade`** on the top candidate. MacroTool returns points such as:

```json
{"kind": "objection", "basis": "fact", "evidence_refs": ["ev-12", "sc-3"],
 "statement": "Most of the cheapness comes from selling the second option above the target; above 5.85 the gain falls away."}
```

A point with `basis: "fact"` that cites no evidence is rejected by the contract itself.

**5. Follow-up:** "What if I make it May?" → `prepare_analysis` revises to version 3. Evidence from version 2 is not carried forward, and any stated Kelly distribution for February is rejected rather than reused for May.

---

## Decisions

| ID | Decision | Proposal |
|---|---|---|
| **D1** | Prompt classification (`01_prompt_inventory.md`) | Accept as drafted. The ones to check: #12–13 (forward ≠ forecast, vol term structure) proposed **public**, being general literacy; #15 carry implications and #19 context synthesis proposed **private**; #33 glossary public after a read-through. |
| **D2** | What goes to the host | Questions: id, wording, priority, reason, blocking, default. **Private:** the issue key, the decision consequence, and the internal priority logic. Assessments: statement, basis, kind, evidence refs. **Private:** which casebook case or rule produced it. |
| **D3** | Critical failures, rubric weights, improvement threshold | As drafted in `02_evaluation_rubric.md`. Must be signed off before any case is written. |
| **D4** | Cost and latency bounds per call | `prepare_analysis`: ≤ 2 private model calls, target < 8 s. `price_structure` / `compare_structures`: no model calls, target < 5 s. `assess_trade`: ≤ 4 model calls, ≤ 20 engine calls, target < 30 s. Past the limit → `status: "partial"`. |
| **D5** | May MacroTool ask the PM for a risk budget? (Today's agent is told never to.) | Yes, but as a non-blocking question with a stated default (reference budget from R:R). It matters for sizing comparisons, and PMs normally have one. |
| **D6** | Expected-path vocabulary | `unspecified`, `early_move`, `steady`, `late_move`, `choppy`. Change if you think about paths differently. |
| **D7** | Target ranges ("between 5.40 and 5.60") | Keep in the schema. The engine has no range support today, so a range returns `unsupported` with a suggestion to give a point target, until there's demand. |
| **D8** | Scenario weights in V2 | Global weights from pinned local JSON only. No personal profiles in the MVP; this keeps results reproducible and avoids Supabase in the V2 path. |
| **D9** | Host-visible `context_summary` | One plain paragraph restating the trade, for the host to confirm with the PM. No internal labels. |

## Stage 2 is unblocked by D8 alone

The engine facade only needs D8 (which config). D1–D7 and D9 shape Stage 3 and the public skill, so they can be settled while Stage 2 is built.

## Found while doing Stage 1 (for Stage 2)

- Only two engine files reach outside the engine: `knowledge_engine/loader.py` and `knowledge_engine/scenario_weighter.py` import `interface.supabase_logger` (and `interface.security`) for remote and personal config. The facade will load pinned config without those paths. A small seam is needed in those two files; that is shared code, so it will come to you as a Stage 2 decision.
- `price_structure`'s grammar family registry (`agentic/family_registry.py`) does not list `1x2x1_spread` or `risk_reversal`, which the scorer can pick. The facade should read supported families from one place.
- The existing structure grammar parser lives in `agentic/structure_request.py`. V2 may not import `agentic`, so Stage 2 moves the parser into the engine layer (or a shared module) rather than copying it.
