"""Rejections that say what to send instead (founder, 2026-12-09).

The MCP library validates a tool's arguments and, on a mistake, returns pydantic's text: "Extra inputs are not
permitted" with no hint of the right field. In Vincent's 2026-12-07/08 sessions Claude guessed six names for the
tail restriction (risk.tail, objectives.tail_side, risk.no_tail, ...), never found ``objectives.tail_constraint``,
and told the PM MacroTool had no such input. This module validates the request first and, on a mistake, writes an
error that names the field the host most likely meant, where it lives, and its allowed values.

Only field names and schema facts are written back; the caller's values are not echoed.
"""

from __future__ import annotations

import difflib
import typing
from typing import Any

from pydantic import BaseModel, ValidationError

# Names a host has been seen to guess (Vincent's MCP log, 2026-12-07/08) or plausibly would, mapped to the field
# it meant. The value is a field name; where it lives is found in the request schema. None = no such input.
SYNONYMS: dict[str, tuple[str, ...] | None] = {
    "tail": ("tail_constraint",), "tails": ("tail_constraint",), "no_tail": ("tail_constraint",),
    "tail_side": ("tail_constraint",), "tail_preference": ("tail_constraint",), "tail_risk": ("tail_constraint",),
    "horizon": ("tenor",), "horizon_days": ("tenor",), "tenor_days": ("tenor",),
    "days": ("tenor",), "maturity": ("expiry",), "expiry_date": ("expiry",),
    "direction": ("stated_direction",),
    "overshoot": ("participate_beyond_target",), "participate_beyond": ("participate_beyond_target",),
    "participation": ("participate_beyond_target",),
    "no_knockout": ("keep_gains_past_target",), "knockout": ("keep_gains_past_target",),
    "no_giveback": ("keep_gains_past_target",), "keep_gains": ("keep_gains_past_target",),
    "clear": ("reset",), "unset": ("reset",),
    "target_precision": ("pay_at_target",), "pay_at": ("pay_at_target",),
    "objective": ("primary_objective",),
    "alternatives": ("engine_alternatives",), "max_alternatives": ("engine_alternatives",),
    "include_alternatives": ("engine_alternatives",), "top_n": ("engine_alternatives",),
    "n_alternatives": ("engine_alternatives",),
    "answer": ("option_id",), "choice": ("option_id",),
    "value": ("option_id", "anchor", "level"),
    "context_id": ("context",), "context_version": ("version", "context"),
    "view": ("view_change",),
    "strike": ("slots", "anchor", "level"), "strikes": ("slots",), "barrier": ("slots",), "legs": ("slots",),
    "name": ("role",),
    "premium_budget": None, "max_premium": None, "premium_cap": None,
}

NO_SUCH_INPUT = {
    "premium_budget": "MacroTool has no premium-budget input. risk.loss_budget is what the PM is prepared to lose "
                      "at the stop; or compare structures and say which fit the PM's premium limit.",
}
NO_SUCH_INPUT.update({k: NO_SUCH_INPUT["premium_budget"] for k in ("max_premium", "premium_cap")})

# Fuller help for a few fields, shown instead of the one-line description when a host was pointed at them.
_CONTEXT_HELP = ("Send context: {\"context_id\": \"...\", \"version\": N}, with the context_id and context_version "
                 "prepare_analysis returned.")
_SLOT_HELP = ("Strikes and barriers go in slots, e.g. slots: [{\"role\": \"strike\", \"anchor\": {\"kind\": \"strike\", "
              "\"level\": 1.20}}, {\"role\": \"barrier\", \"anchor\": {\"kind\": \"strike\", \"level\": 1.30}}], or use "
              "grammar: \"erko 1.20 / 1.30\".")


def _models_in(annotation) -> list[type[BaseModel]]:
    """Every pydantic model inside an annotation (Optional, Union, tuple, Annotated...)."""
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return [annotation]
    out: list[type[BaseModel]] = []
    for arg in typing.get_args(annotation):
        out += _models_in(arg)
    return out


def _tag(model: type[BaseModel]) -> str | None:
    field = model.model_fields.get("kind")
    return field.default if field is not None and isinstance(field.default, str) else None


def _container(root: type[BaseModel], loc: tuple) -> list[type[BaseModel]]:
    """The model(s) that hold the last element of ``loc`` (pydantic error locations include union tags)."""
    candidates = [root]
    for part in loc[:-1]:
        if isinstance(part, int):
            continue
        holder = next((m for m in candidates if part in m.model_fields), None)
        if holder is not None:
            candidates = _models_in(holder.model_fields[part].annotation)
            continue
        picked = [m for m in candidates if part in (m.__name__, _tag(m))]
        if not picked:
            return []
        candidates = picked
    return candidates


def _paths(root: type[BaseModel], name: str, prefix: str = "request", seen=None) -> list[str]:
    """Every path in the request schema that ends in a field called ``name``."""
    seen = set() if seen is None else seen
    if root in seen:
        return []
    seen = seen | {root}
    out = []
    for fname, field in root.model_fields.items():
        here = f"{prefix}.{fname}"
        if fname == name:
            out.append(here)
        for m in _models_in(field.annotation):
            out += _paths(m, name, here, seen)
    return out


def _describe(model: type[BaseModel], name: str) -> str:
    field = model.model_fields[name]
    kind = ""
    values = _literal_values(field.annotation)
    if values:
        kind = " (one of: " + ", ".join(map(str, values)) + ")"
    desc = (field.description or "").split(". ")[0].rstrip(".")
    return f"{name}{kind}" + (f": {desc}" if desc else "")


def _literal_values(annotation) -> list:
    if typing.get_origin(annotation) is typing.Literal:
        return list(typing.get_args(annotation))
    out = []
    for arg in typing.get_args(annotation):
        out += _literal_values(arg)
    return out


def _suggest(bad: str, fields: list[str]) -> str | None:
    for target in SYNONYMS.get(bad.lower()) or ():
        if target in fields:
            return target
    close = difflib.get_close_matches(bad, fields, n=1, cutoff=0.6)
    if close:
        return close[0]
    sub = [f for f in fields if bad.lower() in f or f in bad.lower()]
    return sub[0] if len(sub) == 1 else None


def _dotted(loc: tuple) -> str:
    return ".".join(["request", *(str(p) for p in loc)])


def _extra_hint(root: type[BaseModel], loc: tuple) -> str:
    bad = str(loc[-1])
    where = _dotted(loc[:-1])
    if bad.lower() in NO_SUCH_INPUT:
        return f"{_dotted(loc)} is not an input. {NO_SUCH_INPUT[bad.lower()]}"
    holders = _container(root, loc)
    fields = [f for m in holders for f in m.model_fields]
    lines = [f"{_dotted(loc)} is not a field of {where}."]
    meant = _suggest(bad, fields)
    if meant is None and SYNONYMS.get(bad.lower()):
        # The field exists, but in another section (e.g. risk.tail_constraint → objectives.tail_constraint).
        elsewhere = next((found for t in SYNONYMS[bad.lower()] if (found := _paths(root, t))), [])
        if elsewhere:
            lines.append(f"Did you mean {' or '.join(elsewhere)}? It is not in {where}.")
    elif meant is None:
        elsewhere = _paths(root, bad)
        if elsewhere:
            lines.append(f"{bad} is in {' or '.join(elsewhere)}, not in {where}.")
    if meant is not None:
        holder = next(m for m in holders if meant in m.model_fields)
        if meant == "slots" and "grammar" in holder.model_fields:
            lines.append(_SLOT_HELP)
        elif meant == "context" and "context_id" not in holder.model_fields:
            lines.append(_CONTEXT_HELP)
        else:
            lines.append(f"Did you mean {where}.{meant}? {_describe(holder, meant)}.")
    if holders:
        listing = ", ".join(f for m in holders for f in m.model_fields)
        lines.append(f"{where} accepts: {listing}.")
    return " ".join(lines)


def explain(model: type[BaseModel], exc: ValidationError, tool: str) -> str:
    """A rejection message for ``tool`` that says what to send instead. One line per mistake."""
    out = [f"MacroTool could not read the {tool} request. Fix these and call again:"]
    for err in exc.errors(include_url=False, include_input=False):
        loc = tuple(err["loc"])
        if err["type"] == "extra_forbidden" and loc:
            out.append("- " + _extra_hint(model, loc))
            continue
        line = f"- {_dotted(loc)}: {err['msg']}."
        holders = _container(model, loc) if loc else []
        name = str(loc[-1]) if loc else ""
        holder = next((m for m in holders if name in m.model_fields), None)
        if holder is not None and holder.model_fields[name].description:
            line += f" ({_describe(holder, name)}.)"
        out.append(line)
    return "\n".join(out)


def check(model: type[BaseModel], arguments: dict[str, Any], tool: str) -> str | None:
    """None when ``arguments`` (the tool's {"request": ...}) validate; otherwise the rejection text."""
    if not isinstance(arguments, dict) or "request" not in arguments:
        keys = ", ".join(sorted(arguments)) if isinstance(arguments, dict) else type(arguments).__name__
        return (f"MacroTool could not read the {tool} request: put every field inside one argument called "
                f"\"request\", e.g. {{\"request\": {{...}}}}. Received top-level keys: {keys}.")
    try:
        model.model_validate(arguments["request"])
    except ValidationError as exc:
        return explain(model, exc, tool)
    return None


__all__ = ["check", "explain", "SYNONYMS"]
