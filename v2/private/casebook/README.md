# Casebook (PRIVATE): method notes

**Status (2026-12-14): reserved, empty for now.** Nothing here is read by the service yet.

## What this will hold

One master set of **method notes**: the founder's judgment about how to handle a trade, written as general
principles and organised by topic, not by trade. For example:

- **When to ask what:** "ask about booking constraints early: they change the whole list."
- **Reading the PM:** "'struggles above 160' means the move stops there, so the trade must pay at 160."
- **Judging structures:** "a view stated as a level is tested first on whether it pays at that level."
- **Explaining:** "say the scenario weighting is MacroTool's choice, not a fact about the market."

Each note cites its evidence: the graded runs or cases it came from. A note may carry a short worked example, but the
principle is the unit.

## Where the notes come from

From **graded runs**: evaluation conversations the founder has scored, with why each worked or didn't and what better
would have looked like. When the same "what better looks like" turns up across several runs, it's a pattern worth
teaching MacroTool, and it becomes a note here.

**Evaluation cases are not kept here.** They live in `v2/eval/cases/` (a scenario for the simulated PM and a grading
guide for the graders), with holdout cases in `v2/eval/holdout/`.

## How the notes are used

They are private: never sent to Claude or to a tester as text. MacroTool applies them on its own side:

1. **What MacroTool says:** a note becomes a check that adds a flag to the results or changes the ranking.
2. **Which questions MacroTool raises:** the question rules (`v2/private/elicitation/rules.json`) and the "would
   change the top three" list.
3. **Engine tuning:** affinity scores or scenario weights. Engine changes need the founder's approval.
4. **Grading:** the grader can use them to judge whether a conversation did the right thing.

A note can graduate into the public information model (`v2/public/information_model.md`) if it should shape every
conversation. Which notes stay private is the founder's call, note by note.

## Rules

1. **Never sent to a host.** Notes reach a PM only as MacroTool's own questions, flags and results, never quoted.
2. **Evidence is required.** A note without the runs or cases behind it is not used.
3. **Feedback becomes a note only after review.** A PM correction is a proposed note, not a note.
4. **The service never reads `v2/eval/holdout/`.**
5. **Placeholder material is marked.** A file written by engineering to test the plumbing starts with
   `<!-- MACROTOOL-PLACEHOLDER: <why> -->`. While any such file exists under `v2/private/`, evaluations that measure
   the private layer are refused (`v2/eval/guard.py`).
