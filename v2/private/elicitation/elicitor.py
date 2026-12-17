"""PRIVATE. Decides which specialist questions to ask before analysis.

Three steps, kept apart so the selection method can be swapped for the plan's
experiment (expert rules vs model judgment vs hybrid):

1. **Detect** — which rules in ``rules.json`` apply to this context version
   (deterministic: the context says what is known, stated or defaulted).
2. **Test materiality** — for ``top_pick_changes`` / ``top_3_changes`` rules,
   re-run the comparison under each possible answer. If the engine's top
   structure (or the set of its top three) is the same for every answer, asking
   adds nothing and the question is dropped. This is the
   service's "recognise when further questioning adds little value" (plan §1),
   done with engine evidence rather than a model's guess.
3. **Select** — a ``Selector`` orders and caps the survivors (≤ 3 per round).
   ``RulesSelector`` uses the rule priorities; model and hybrid selectors plug
   in behind the same interface.

A question is never asked twice in one context lineage: an answered or
declined question's issue is closed.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Protocol

from v2.contracts.context import AnalysisInputs
from v2.contracts.elicitation import AnswerOption, Question

RULES_PATH = Path(__file__).with_name("rules.json")

# materiality → how many of the engine's top structures an answer must change to be worth asking.
# "top_3_changes" compares the SET of the top three: a pure reorder inside it doesn't count.
TESTED_DEPTH = {"top_pick_changes": 1, "top_3_changes": 3}


@lru_cache(maxsize=4)
def load_rules(path: str = str(RULES_PATH)) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def question_id(issue: str) -> str:
    return f"q-{issue.replace('_', '-')}"


@dataclass
class Candidate:
    rule: dict
    question: Question
    material: bool | None = None          # None = not tested
    picks: dict[str, str] = field(default_factory=dict)   # option_id → top structure label (private)


@dataclass
class Effects:
    question: Question
    now: tuple[str, ...]                       # engine's top three as things stand, rank order
    by_option: dict[str, tuple[str, ...]]      # option_id → top three under that answer


@dataclass
class ElicitationRun:
    questions: list[Question]
    considered: list[Candidate]
    engine_calls: int


class Selector(Protocol):
    def select(self, candidates: list[Candidate], limit: int) -> list[Candidate]: ...


class RulesSelector:
    """Expert-rule selection: material questions, by rule priority, capped."""

    def select(self, candidates: list[Candidate], limit: int) -> list[Candidate]:
        keep = [c for c in candidates if c.material is not False]
        keep.sort(key=lambda c: (c.rule["priority"], c.rule["issue"]))
        return keep[:limit]


# --- detection --------------------------------------------------------------------


def _applies(issue: str, inputs: AnalysisInputs, sources: dict, kelly_fallback: bool) -> bool:
    risk, obj, view = inputs.risk, inputs.objectives, inputs.view
    if issue == "tail_side":
        return "objectives.tail_constraint" not in sources
    if issue == "kelly_distribution":
        return risk.sizing_method == "kelly" and risk.distribution is None
    if issue == "risk_budget":
        return risk.capital is None and risk.loss_budget is None
    if issue == "target_precision":
        return (view is not None and view.target.kind != "direction"
                and "objectives.pay_at_target" not in sources)
    if issue == "overshoot":
        return (view is not None and view.target.kind != "direction"
                and "objectives.participate_beyond_target" not in sources)
    if issue == "expected_path":
        return view is not None and view.expected_path == "unspecified"
    return False


def _fill(text: str, trade) -> str:
    pair = trade.pair
    against = "falls" if trade.direction == "base_higher" else "rises"
    return text.format(pair=pair, base=pair[:3], quote=pair[3:], up_down_against=against,
                       expiry=f"{trade.resolved_view.expiry:%d %b %Y}")


def _fill_plain(text: str) -> str:
    """Wording with no trade to fill it from (e.g. recalling an answer from an earlier analysis)."""
    return text.format(pair="the pair", base="the base currency", quote="the quote currency",
                       up_down_against="moves against the view", expiry="expiry")


def _question(rule: dict, trade) -> Question:
    options = tuple(AnswerOption(option_id=o["option_id"], label=_fill(o["label"], trade))
                    for o in rule.get("options", ()))
    return Question(
        question_id=question_id(rule["issue"]), issue=rule["issue"], wording=_fill(rule["wording"], trade),
        priority=1, reason=rule["reason"], blocking=rule["blocking"],
        ask_before_results=rule.get("ask_before_results", False) and not rule["blocking"],
        default_if_unanswered=None if rule["blocking"] else rule.get("default_if_unanswered"),
        answer_kind=rule["answer_kind"], options=options, context_field=rule.get("context_field"),
        decision_consequence=rule["decision_consequence"],
    )


def apply_update(inputs: AnalysisInputs, update: dict) -> AnalysisInputs:
    """Apply a rule option's update (e.g. {"objectives": {"tail_constraint": "both"}})."""
    dump = inputs.model_dump()
    for section, fields in update.items():
        if dump.get(section) is None:
            raise ValueError(f"cannot update missing section '{section}'")
        dump[section].update(copy.deepcopy(fields))
    return AnalysisInputs.model_validate(dump)


# --- the elicitor ---------------------------------------------------------------------


class Elicitor:
    def __init__(self, facade, *, rules: dict | None = None, selector: Selector | None = None,
                 engine_call_limit: int = 9, derive=None):
        """``engine_call_limit``: one engine run per answer option tested; 9 = every live question (tail 4, overshoot
        3, target precision 2; the third overshoot option, 'keep what I've made', added 2026-12-17). ``derive(inputs, update)``: the service's own consequences of an answer (e.g. "the target is
        aggressive enough" also turns on paying at the target), so a tested answer is the answer as applied."""
        self.facade = facade
        self.derive = derive or (lambda inputs, update: inputs)
        self.rules = rules or load_rules()
        self.selector = selector or RulesSelector()
        self.engine_call_limit = engine_call_limit

    def rule_for(self, issue: str) -> dict | None:
        return next((r for r in self.rules["rules"] if r["issue"] == issue), None)

    def run(self, inputs: AnalysisInputs, sources: dict, trade, closed_issues: set[str]) -> ElicitationRun:
        candidates = [
            Candidate(rule, _question(rule, trade))
            for rule in self.rules["rules"]
            if rule["enabled"] and rule["issue"] not in closed_issues
            and _applies(rule["issue"], inputs, sources, trade.kelly_fallback)
        ]
        from v2.engine.facade import shared_pricing

        with shared_pricing():   # answers only filter priced constructions: price once, filter per option
            self._test_materiality(candidates, inputs, trade)
        calls = sum(len(c.rule["options"]) for c in candidates if c.material is not None)
        chosen = self.selector.select(candidates, self.rules["max_questions_per_round"])
        questions = [c.question.model_copy(update={"priority": i}) for i, c in enumerate(chosen, 1)]
        return ElicitationRun(questions, candidates, calls)

    def _test_materiality(self, candidates: list[Candidate], inputs: AnalysisInputs, trade) -> None:
        calls = 0
        for c in sorted(candidates, key=lambda c: c.rule["priority"]):
            depth = TESTED_DEPTH.get(c.rule["materiality"])
            if depth is None:
                continue
            needed = len(c.rule["options"])
            if trade.frame is None or calls + needed > self.engine_call_limit:
                continue  # cannot test: keep it (material unknown), the selector decides
            c.picks = {o["option_id"]: self._top_picks(self._answered(inputs, o["update"]), depth)
                       for o in c.rule["options"]}
            calls += needed
            c.material = len(set(c.picks.values())) > 1

    def effects(self, inputs: AnalysisInputs, sources: dict, trade, closed_issues: set[str]) -> list[Effects]:
        """For the open questions, the engine's top three now and under each answer (in rank order). Only
        questions where some answer changes the top three (as a set) are returned, by rule priority."""
        from v2.engine.facade import shared_pricing

        if trade.frame is None:
            return []
        rules = sorted((r for r in self.rules["rules"]
                        if r["enabled"] and r["issue"] not in closed_issues and r.get("options")
                        and TESTED_DEPTH.get(r["materiality"]) is not None
                        and _applies(r["issue"], inputs, sources, trade.kelly_fallback)),
                       key=lambda r: (r["priority"], r["issue"]))
        out, calls = [], 0
        with shared_pricing():
            now = self._top_list(inputs)
            for rule in rules:
                if calls + len(rule["options"]) > self.engine_call_limit:
                    continue
                calls += len(rule["options"])
                by_option = {o["option_id"]: self._top_list(self._answered(inputs, o["update"])) for o in rule["options"]}
                if any(set(v) != set(now) for v in by_option.values()):
                    out.append(Effects(_question(rule, trade), now, by_option))
        return out

    def _answered(self, inputs: AnalysisInputs, update: dict) -> AnalysisInputs:
        return self.derive(apply_update(inputs, update), update)

    def _top_list(self, inputs: AnalysisInputs, depth: int = 3) -> tuple[str, ...]:
        """The engine's top ``depth`` structures for these inputs (vanilla + alternatives), by label, in rank
        order. Empty if nothing can be recommended."""
        from v2.engine.facade import Stamp, Unsupported

        try:
            trade = self.facade.resolve(inputs)
            _, candidates, _, _, _ = self.facade.compare(
                trade, (), include_vanilla=True, engine_alternatives=3, stamp=Stamp(None, None, "voi"))
        except Unsupported:
            return ()
        return tuple(c.structure.label for c in candidates[:depth])

    def _top_picks(self, inputs: AnalysisInputs, depth: int = 1) -> str:
        """The engine's top ``depth`` structures for these inputs (vanilla + alternatives), by label.
        Depth 1 → the #1 label; deeper → the sorted set of labels, joined (order inside ignored)."""
        from v2.engine.facade import Stamp, Unsupported

        try:
            trade = self.facade.resolve(inputs)
            _, candidates, _, _, _ = self.facade.compare(
                trade, (), include_vanilla=True, engine_alternatives=3, stamp=Stamp(None, None, "voi"))
        except Unsupported as e:
            return f"unavailable:{e.code}"
        if not candidates:
            return "none"
        labels = [c.structure.label for c in candidates[:depth]]
        return labels[0] if depth == 1 else " | ".join(sorted(labels))
