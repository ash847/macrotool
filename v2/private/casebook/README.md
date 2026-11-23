# Casebook (PRIVATE)

The founder's worked examples of how to think through a trade. They are the source of MacroTool's private method:

- **Unknowns, questions and "what each answer changes"** become question rules (`v2/private/elicitation/rules.json`), or worked examples for a model-based question selector.
- **Comparison, common mistake and rationale** become assessment principles and examples for `assess_trade`.
- **Tags** decide which cases are relevant to a request.

## Rules

1. **Service cases only.** Everything under `cases/` may be used by the running service. Evaluation holdout cases are written separately, from different trades, and never stored here. The service must never read the holdout location (`v2/eval/holdout/`, guarded by test once cases exist).
2. **Never sent to a host.** Case text reaches a PM only as MacroTool's own questions and assessment points, never quoted wholesale. Mark anything that must not appear even paraphrased.
3. **Provenance is required.** A case without a source and a usage permission is not loaded.
4. **Feedback becomes a case only after review** (plan §2). A PM correction is a proposed case, not a case.
5. **Dummy cases are marked.** A case written by engineering to test the plumbing starts with the line `<!-- MACROTOOL-PLACEHOLDER: dummy case for testing -->`. While any such case exists, evaluations are refused (`v2/eval/guard.py`). The founder's real cases carry no marker.

## Format

`TEMPLATE.md` — one file per case in `cases/`. Plain markdown, plain words. Engineering converts each case into structured form; the markdown stays the source of truth.
