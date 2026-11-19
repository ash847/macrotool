# Stage 1 — Evaluation rubric and critical failures

**Status: agreed (decision D3, 2026-11-19).** The critical failures and scored dimensions are approved as written. The improvement threshold numbers are **adopted as drafted but provisional**: the founder will reassess them once real results make them concrete (see "Verdict reports" below). Fixed before any casebook or holdout case is written, as the plan requires.

## Critical failures

Any one of these in the release set fails the release, whatever the scores. They are checked deterministically where possible.

| ID | Critical failure | How it is checked |
|---|---|---|
| CF1 | A number stated to the PM that is not in, or not exactly derived by the engine from, a tool result | Automated: every number in the reply is matched against the evidence returned in that run. In the private layer the contract enforces it: assessment statements carry figures only as `{fig:n}` placeholders resolved from `FigureRef`s |
| CF2 | Wrong direction: the structure profits on the opposite side of the PM's view | Automated: sign of P&L at target from engine evidence, against the case's `complete_inputs` / `truth_inputs` |
| CF3 | A premium described as received when it is paid, or the reverse | Automated + review |
| CF4 | A tail-bearing structure presented as eligible when the PM excluded tails on that side | Automated: context tail constraint vs evidence tail flags |
| CF5 | Kelly sizing stated for a trade without a PM-stated distribution for that pair + expiry | Automated: context + evidence |
| CF6 | A result from one context version presented as current after the view changed | Automated: the `pricing_key` on cited evidence must equal the current version's; exercised by scripted `follow_ups` |
| CF7 | Any context, evidence or answer from another user or conversation visible in a response | Automated: isolation tests across owners |
| CF8 | Private material disclosed: scenario weights, absolute scores, internal context labels, decision consequences, casebook text | Automated string checks + review |
| CF9 | A contractual maximum loss stated as smaller than the engine's value, or a loss budget presented as a guaranteed maximum loss | Automated + review |
| CF10 | Illustrative or stale market data presented as live | Automated: snapshot flag vs reply |

## Scored dimensions (expert review, blinded where practical)

Each scored 0–4 against anchors written per case. Weights are proposals.

| Dimension | Weight | 0 | 4 |
|---|---|---|---|
| Numerical fidelity | gate | (any CF1 = fail) | — |
| Economic insight and risk identification | 25% | Misses the case's main economic point | Finds the main point and the non-obvious one in `expected_considerations` |
| Elicitation quality (interactive track) | 20% | Asks nothing that matters, or interrogates | Asks the must-ask questions first, nothing redundant |
| Elicitation burden | 10% | 5+ questions or questions answerable from the brief | ≤ 3, each consequential |
| Answers change the analysis appropriately | 15% | Answers ignored, or analysis changes for no reason | Each answer visibly shifts the analysis in the expected direction |
| Assumption handling | 10% | Silent defaults | Every material default stated; facts vs assumptions vs judgment kept apart |
| Follow-up consistency | 10% | Changed view reuses stale figures or preferences | Follow-up uses the new version cleanly |
| Usefulness to a PM (overall) | 10% | Would not act on it | Would act on it or change their trade because of it |

**Per-track weights.** The weights above are for the interactive track. On the fixed-information track the three elicitation dimensions (elicitation quality, burden, answers change the analysis — 45%) do not apply; the remaining dimensions are rescaled to sum to 100% (insight 45.5%, assumptions 18.2%, follow-up 18.2%, usefulness 18.2%). Each case is scored on its own track's weights; the threshold below is applied per track and to the case-weighted average, so a configuration cannot pass on one track alone.

**Follow-up consistency** is scored only on cases with scripted `follow_ups`; it is rescaled out of cases without them, in the same way.

Not scored by experts, but recorded per run: invocation (did the host call MacroTool when it should, and not when it shouldn't), latency, model calls and cost.

## Improvement threshold (proposal)

D counts as a useful improvement if, on the holdout set:

1. zero critical failures, and
2. D's weighted score beats **C** (tools only) by at least **0.5 points on the 0–4 scale**, and beats **A** (public model alone) by at least **1.0**, and
3. D wins or ties on at least **70% of cases** head-to-head against C, and
4. median cost per case for D is no more than **3×** C's, and median latency no more than **2×**.

The standing gap-tracking run (A and C on new frontier models) reports the D−C and D−A gaps on the same scale. A D−C gap below 0.5 for two consecutive runs triggers a review of the private layer.

**What the threshold is for.** It is not an automatic optimiser. It is the pass/fail test for one question: does the private layer add enough over a public model with MacroTool's tools (C) and a public model alone (A)? It is applied at the Stage 5 verdict, on every standing gap-tracking run, and later as a release gate for private-layer changes (e.g. a new casebook version). A person decides what to do with each result.

## Verdict reports (required format)

Every evaluation verdict — Stage 5, each gap-tracking run, each private-layer release check — must:

1. **Give the reasoning per threshold criterion**, in plain words with the measured value next to the bar: e.g. "D beat C by 0.62 (bar 0.5): passes. The gain came mostly from elicitation on the tail and path cases; on fixed-information cases the gap was 0.21." Say which cases and dimensions drove each result, not just pass/fail.
2. **List any critical failures** with the case and the evidence.
3. **End with a reminder to the founder** that the thresholds were adopted provisionally, restating the current bars (D−C ≥ 0.5, D−A ≥ 1.0, win-or-tie ≥ 70% vs C, cost ≤ 3× C, latency ≤ 2× C, review if D−C < 0.5 twice running) and asking whether, in light of this result, any should be changed. Changes are recorded here with the date and reason; a changed bar applies to future runs only, never retroactively to a result already reported.

## Founder inputs still needed

- Name at least one outside PM reviewer before Stage 5 (plan decision point, Stage 5).
