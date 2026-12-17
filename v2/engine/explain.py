"""Turns engine quantities into the words a host uses to explain a ranking (founder, 2026-12-04).

Numbers stay in the engine. The host gets:

* what each scenario row and column means, so it can describe a cell ("the target reached
  halfway through") instead of reciting a cell code;
* for each structure, where it stands against #1, and which kinds of scenario hold it up or
  drag it down, in words;
* the weighting context that fired, its commentary, and the market state behind it.

Wording and thresholds live in ``explanation.json``.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

PATH = Path(__file__).with_name("explanation.json")


@lru_cache(maxsize=1)
def words() -> dict:
    with open(PATH, encoding="utf-8") as f:
        return json.load(f)


def scenario_meanings(rows: set[str], columns: set[str]) -> tuple[dict[str, str], dict[str, str], str]:
    w = words()
    return ({r: w["scenario_rows"][r] for r in rows if r in w["scenario_rows"]},
            {c: w["scenario_columns"][c] for c in columns if c in w["scenario_columns"]},
            w["scenario_sigma_note"])


def cell_label(row: str, column: str) -> str:
    return f"{words()['scenario_column_labels'].get(column, column)} · {row}"


def standing(score: float | None, leader: float | None, scale: float) -> str:
    w = words()["standing"]
    if score is None:
        return w["unsized"]
    if leader is None or score >= leader:
        return w["leader"]
    gap = (leader - score) / scale if scale > 0 else 0.0
    return next(b["word"] for b in w["bands"] if gap < b["below"])


def standings(scores: list[float | None]) -> list[str]:
    """One phrase per structure, in rank order (scores already sorted best first)."""
    sized = [s for s in scores if s is not None]
    leader = sized[0] if sized else None
    scale = max((abs(s) for s in sized), default=0.0)
    out = []
    for i, s in enumerate(scores):
        out.append(words()["standing"]["leader"] if i == 0 and s is not None else standing(s, leader, scale))
    return out


def driver_roles(contribs: dict[str, float]) -> dict[str, str]:
    """{driver name: role word}, e.g. {"the move": "main support", "time": "drags"}."""
    w = words()
    total = math.fsum(abs(v) for v in contribs.values())
    out = {}
    for bucket, value in contribs.items():
        meta = w["drivers"].get(bucket)
        if meta is None:
            continue
        share = value / total if total > 0 else 0.0
        out[meta["name"]] = next(b["word"] for b in w["driver_roles"]["bands"] if share >= b["min_share"])
    return out


def driver_meanings() -> dict[str, str]:
    return {m["name"]: m["meaning"] for m in words()["drivers"].values()}


def market_state_sentences(ms) -> tuple[str, ...]:
    w = words()["market_state"]
    out = [w["carry_regime"][str(ms.carry_regime)]]
    if ms.carry_regime:
        out.append(w["with_carry"]["true" if ms.with_carry else "false"])
    if ms.target_z_spot is not None:
        z = abs(ms.target_z_spot)
        out.append(next(b["word"] for b in w["target_distance"]["bands"] if z <= b["max"]))
    out.append(next(b["word"] for b in w["tenor"]["bands"] if ms.T < b["below"]))
    vol_word = w["vol"]["high"] if ms.vol > w["vol"]["high_above"] else w["vol"]["normal"]
    if vol_word:
        out.append(vol_word)
    return tuple(out)


def context_name(ctx_id: str) -> str:
    return words()["contexts"].get(ctx_id) or ctx_id.replace("_", " ").capitalize()


def no_context() -> dict:
    return words()["no_context"]


def lens_note() -> str:
    return words()["lens_note"]


def tail_constraint_words(constraint: str) -> str:
    """The PM's tail restriction in plain words (never the engine's internal code)."""
    return words()["tail_constraint"].get(constraint, constraint)


def definitions(terms, tail_constraint: str | None = None) -> dict[str, str]:
    """Plain definitions for the given terms, in the order given. Unknown terms are skipped.
    When a tail restriction is in force its wording is added as ``tail_constraint``."""
    d = words()["definitions"]
    out = {t: d[t] for t in terms if t in d and not t.startswith("_")}
    if tail_constraint and tail_constraint != "none":
        out["tail_constraint"] = "Tail restriction in force: " + tail_constraint_words(tail_constraint)
    return out


def selection_rule(*, include_vanilla: bool, vanillas: int, alternatives: bool, per_family: int,
                   families: tuple[str, ...] = (), named: bool = False) -> str | None:
    """How compare_structures chose what it shows, in words the host can pass on to the PM.

    ``vanillas`` is how many vanillas the rule shows (facade.VANILLAS_SHOWN)."""
    count = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
    parts = []
    if named:
        parts.append("every structure the PM named")
    if include_vanilla:
        parts.append("the best-scoring vanilla" if vanillas == 1 else
                     f"the {count.get(vanillas, vanillas)} best-scoring vanillas")
    if alternatives:
        scope = ("the best construction" if per_family == 1 else
                 f"up to {count.get(per_family, per_family)} constructions")
        if families:
            parts.append(f"{scope} of each of these types: " + ", ".join(family_name(f) for f in families))
        else:
            parts.append(f"{scope} of each {'other ' if include_vanilla else ''}structure type")
    if not parts:
        return None
    listed = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    return (f"MacroTool shows {listed}, ranked by scenario-weighted P&L. Vanilla strikes run from "
            "at-the-money-forward out to 10 delta. Other strikes and more constructions of any type are "
            "available on request.") if include_vanilla else \
        (f"MacroTool shows {listed}, ranked by scenario-weighted P&L. More constructions of any type are "
         "available on request.")


def family_name(family: str) -> str:
    """Short desk name for an engine family (e.g. european_rko → ERKO)."""
    names = words()["family_names"]
    return names.get(family) or family.replace("_", " ")


def named(family: str, label: str) -> str:
    """Replace a leading engine family id in ``label`` with its desk name."""
    for prefix in (family, family.replace("_", " ")):
        if label == prefix or label.startswith(prefix + " "):
            return family_name(family) + label[len(prefix):]
    return label


def equal_risk(rows) -> list[dict]:
    """Equal-risk rank and sizing flag per candidate, in rank order.

    ``rows``: dicts with score_pct, worst_pct (most negative cell P&L per unit notional), notional,
    capped (bool) and budget (loss budget in money, or None when not fixed-loss sized). Unsized
    candidates (no score or notional) get no equal-risk rank.
    """
    w = words()["equal_risk"]
    eff = []
    for i, r in enumerate(rows):
        if r["score_pct"] is None or r["notional"] is None or r["worst_pct"] is None:
            eff.append(None)
        elif r["worst_pct"] >= 0:
            eff.append(float("inf"))                    # loses in no scenario
        else:
            eff.append(r["score_pct"] / -r["worst_pct"])
    order = sorted((i for i, e in enumerate(eff) if e is not None), key=lambda i: (-eff[i], i))
    rank = {i: n for n, i in enumerate(order, 1)}
    out = []
    for i, r in enumerate(rows):
        share = flag = None
        if r["budget"] and r["notional"] is not None and r["worst_pct"] is not None:
            share = round(100.0 * max(0.0, -r["worst_pct"]) * r["notional"] / r["budget"])
            if share > 100 * w["over_budget_above"]:
                # Over budget whether or not it sits at the cap (a credit structure is always held there): it would
                # be SMALLER at equal risk. Only an under-budget capped structure would be bigger (founder 2026-12-17).
                key = "over_budget_capped" if r["capped"] else "over_budget"
            elif r["capped"] and share < 100 * w["capped_flag_below"]:
                key = "capped"
            else:
                key = None
            if key and i in rank:
                flag = w[key].format(share=share, rank=rank[i])
        out.append({"equal_risk_rank": rank.get(i), "worst_loss_vs_budget_pct": share, "sizing_flag": flag})
    return out


def quietest_ranks(daily_vols: list[float | None]) -> list[int | None]:
    """Rank by expected daily P&L vol at notional, 1 = quietest, in the candidates' order. None stays unranked;
    ties keep the ranking order. Explains a daily vol budget; never re-ranks."""
    order = sorted((i for i, v in enumerate(daily_vols) if v is not None), key=lambda i: (daily_vols[i], i))
    rank = {i: n for n, i in enumerate(order, 1)}
    return [rank.get(i) for i in range(len(daily_vols))]
