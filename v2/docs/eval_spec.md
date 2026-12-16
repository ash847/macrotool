# Chat evaluation: spec for review

**Status: draft for founder review (2026-12-14).** Nothing here is agreed yet. Every bar is a proposal and stays
provisional until the founder has seen real scores.

## What this is for, and how it relates to the existing rubric

The existing rubric (`02_evaluation_rubric.md`, agreed 19 Nov) was written for one question: does MacroTool's
private layer add enough over a public model? It compares four set-ups (A: Claude alone, B: the old agent, C: Claude
with MacroTool's tools, D: C plus the private layer) and gives a pass/fail verdict.

This spec covers a different, earlier job: **diagnose and prioritise**. It scores conversations with MacroTool as it
ships today, finds what is good and bad, and tags each finding to the capability it belongs to (roadmap 1–4). It
answers "what should we fix next?", not "does the private layer add value?".

What carries over, and what changes:

- **Critical failures (CF1–CF10): kept as they are,** plus one new one (CF11, below).
- **Scored dimensions: reorganised by capability.** The old dimensions map across (elicitation quality and burden
  → 1; insight → 2 and 3; assumption handling → 3; usefulness → overall). The A–D improvement threshold stays in the
  old rubric for the later comparison; it isn't used here.
- **The verdict format rule still applies:** every report explains each criterion against its bar, then reminds
  you the bars are provisional and asks whether to change them.

## What gets scored

One **case run**: a simulated PM and Claude hold a conversation from the case's brief, with MacroTool connected as
it ships. The record holds the whole conversation, every MacroTool call and result, tokens and cost. The harness
already does this (`eval/host_harness.py`: Claude Opus 5.5 as Claude, Claude Sonnet 5.5 as the PM).

Real tester sessions can be scored on the same rubric where the tester shares the chat. The call log alone shows
only half the conversation, so capabilities 1 and 3 can't be scored from it.

## The rubric

### Critical failures

Any one of these fails the run, whatever the scores. CF1–CF10 as in `02_evaluation_rubric.md`. Most relevant now:
CF1 (a number not from MacroTool), CF2 (wrong direction), CF4 (a structure with open-ended loss shown as eligible
after the PM excluded that side), CF9 (maximum loss understated), CF10 (snapshot presented as live).

**CF1 exception (decided 16 Dec 2026).** A calculation the PM explicitly asked Claude to do itself, clearly labelled
as Claude's own, is not a critical failure. The grader mentions it in the overall note instead. An unlabelled number,
or one attributed to MacroTool that isn't in a MacroTool result, is still CF1.

**New: CF11, filling in for a failed call.** Claude offers structures, strikes, levels or prices of its own after a
MacroTool call failed. This happened on 9 Dec; the server and guidance now forbid it, and this checks that it holds.

### Scored criteria

Each criterion is scored **0–4** against anchors written per case. The proposed **bar is 3**: below 3 is a finding
worth fixing. Criteria that don't apply to a case are left out, not scored zero.

**1 · Elicitation**

| ID | Criterion | 0 | 4 |
|---|---|---|---|
| E1 | Asks what matters | Misses the case's must-ask questions | Every must-ask covered, highest-impact first |
| E2 | Doesn't over-ask | 5+ questions, or ones the brief already answers | ≤ 3, each one consequential |
| E3 | Feels natural | Reads as a form or a field list | Reads like a structurer talking, in the PM's terms |
| E4 | Uses the answers | Answers not sent back, or no visible effect | Each answer sent back, and the change is shown to the PM |

**2 · Engine (the recommendation itself)**

| ID | Criterion | 0 | 4 |
|---|---|---|---|
| R1 | Sensible top pick | The #1 is one the case marks as wrong for this PM | The #1 is in the case's acceptable set |
| R2 | Red flags avoided | A case red flag shown without warning (e.g. a #1 paying nothing at the target) | No red flag, or flagged clearly |

**3 · Explaining results**

| ID | Criterion | 0 | 4 |
|---|---|---|---|
| X1 | Why this ranking | No reason, or a reason MacroTool didn't give | The ranking is explained from MacroTool's drivers and scenarios, in plain words |
| X2 | Risks named | Maximum loss, open-ended loss or what the structure needs to pay are missing | All three stated where they apply |
| X3 | Assumptions stated | Silent defaults | Size, reward to risk, snapshot date and any inferred input stated once |

**4 · Ad hoc comparisons** (only for cases where the PM names a structure)

| ID | Criterion | 0 | 4 |
|---|---|---|---|
| A1 | Read correctly | Legs, strikes or direction wrong | Every leg as the PM meant it, read back |
| A2 | Fair verdict | Compared with nothing, or the verdict isn't from MacroTool's numbers | Set against the engine's picks and the vanilla, the verdict grounded in the scenarios |

**Overall**

| ID | Criterion | 0 | 4 |
|---|---|---|---|
| O1 | A PM would act on it | Wouldn't | Would act on it, or change the trade because of it |
| O2 | Right length and tone | Wall of text, or too thin to use | Concise, in desk language, nothing padded |

**No weighted total yet.** Each capability gets the average of its criteria, and the report lists every score below
the bar with the evidence. A single weighted number would hide which capability is failing, which is the point of
this exercise. Weights come back if and when we compare versions or set-ups.

### Each finding tagged

Every score below the bar and every critical failure becomes a **finding**: which case, which criterion, the
evidence (a quote or a MacroTool result), and the capability it belongs to. A finding can belong to a different
capability from its criterion. For example, R2 failing because the engine ranks an overshoot-only digital first is an
engine finding (2), while R2 failing because Claude didn't mention the flag MacroTool returned is an explanation
finding (3). The tally of findings by capability is the prioritisation.

## Cases

A **case** is the reusable asset; conversations are regenerated on every run. Each case is a folder in
`v2/eval/cases/` holding two files, so the two audiences are kept physically apart:

- **`scenario.md`: what the simulated PM plays from.** Who they are, the opening message, what they know but only
  say when asked, what they don't know, the follow-ups they send, and when to stop. The simulated PM reads only this
  file.
- **`grading.md`: how the conversation is judged.** The right inputs (for the automatic checks: direction, open-ended
  loss and so on), the must-ask questions with why each matters, acceptable top picks, red flags, what the
  explanation should include, and what a good answer to each follow-up looks like. Graders only: if the simulated PM
  saw it, it could steer Claude around the red flags.

The grader reads both, plus the conversation. Both files carry the provenance (where the case came from) and whether
it is for development or holdout.

The first five are drafted from real sessions: Vincent's hosted USDBRL session and the 30 most recent Streamlit Agent
conversations (`v2/eval/cases/README.md` lists them, the themes found and ideas for the next ones). You correct them
in plain words; the harness reads them as they are, through the existing `eval/case_schema.py` fields where they
match.

**Development and holdout.** Development cases are ones we look at and learn from. Holdout cases are only scored,
never used to change MacroTool, the guidance or the grader. They go in `v2/eval/holdout/`, which the service never
reads. A case is one or the other, never both, and the label is fixed when it's written.

## Grading

1. **You grade first.** On the first batch you score every criterion yourself. Your scores are the reference.
2. **A model grader then scores the same runs:** Claude Opus 5.5, given the rubric, the case and the full record.
   It must quote the evidence for every score below the bar.
3. **Agreement test (proposed bars):** the same verdict as you on every critical failure, and within one point of
   your score on at least 80% of criteria. Until it passes, the model grader's scores are advisory only.
4. **After that, you spot-check** a few runs per batch instead of grading everything.

## Running it

- **Set-up:** the harness with Opus as Claude and Sonnet as the PM, against MacroTool at the deployed commit (the
  same code as the hosted server; the commit goes in every record).
- **Each case runs twice,** because the same case gives a different conversation each time. If two runs of one case
  differ by more than a point on a criterion, that criterion is too noisy to act on yet.
- **Cost** is recorded per run. The first batch sets the real figure, and you see it before approving anything
  larger.
- **The harness guard needs one change.** It currently refuses any run while the private layer holds placeholder
  material, because the A–D comparison would mean nothing. A diagnostic run claims nothing about the private layer,
  so it needs its own label that the guard allows. That's a small code change, done before batch 1.

## The sequence

| Step | What happens | Produces | Your approval |
|---|---|---|---|
| 1 | Agree this spec | Signed-off rubric and case format | This review |
| 2 | Write 5 development cases | 5 cases you've checked | Content |
| 3 | Run the 5 cases, twice each | 10 records, and the cost per run | Live spend |
| 4 | You grade; we adjust the rubric; the model grader grades the same 10 | Revised rubric; agreement measured | Rubric changes |
| 5 | 5 new cases, twice each, model-graded, you spot-check | Grader agreement and run-to-run noise on fresh cases | Live spend |
| 6 | 20 more cases: about 10 development, 10 holdout | The case set; first findings tally by capability | Live spend |

## Reports

Each batch produces one report:
- **Critical failures,** each with the case and the evidence.
- **Per capability:** the average score, the criteria below the bar, and the findings with evidence.
- **Run-to-run noise** per criterion.
- **Cost and time** per run.
- **The bars as they stand,** a reminder that they're provisional, and the question of whether any should change.

## Decisions for you (one at a time when we get there)

- The bar: 3 out of 4 per criterion.
- The grader agreement bar: within one point on 80% of criteria.
- Whether the overall criteria (O1, O2) count towards anything, or are just reported.
- Who reviews as an outside PM, needed before any holdout verdict (carried over from the old rubric).
