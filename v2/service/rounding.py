"""Round figures at the edge, before a result leaves the service (founder, 2026-12-04).

The host must copy every number verbatim and may not round, so MacroTool sends figures already at the
precision a desk quotes them. The engine still ranks, filters and sizes on full precision; only the
returned copy is rounded. Inputs the PM gave (and echoes of them) are never touched.
"""

from __future__ import annotations

from pydantic import BaseModel

# Exchange-rate levels at the market's quoting precision: two decimals for yen-quoted pairs, four otherwise.
_LEVEL_DECIMALS = {"JPY": 2}
LEVEL = "level"

# (model class name, field) → decimals, or LEVEL for an exchange-rate level.
RULES: dict[tuple[str, str], int | str] = {
    ("Money", "amount"): 0,
    ("ResolvedView", "target_level"): LEVEL,
    ("MarketEvidence", "spot"): LEVEL,
    ("SizingBasis", "stop_level"): LEVEL,
    ("MarketEvidence", "forward"): LEVEL,
    ("MarketEvidence", "atm_vol_pct"): 2,             # vol points: 14.35
    ("MarketEvidence", "target_distance_sigma"): 1,
    ("PricedLeg", "strike"): LEVEL,
    ("PricedLeg", "vol_pct"): 2,
    ("PricedLeg", "delta"): 1,
    ("PricedLeg", "premium_pct"): 4,              # as the structure premium
    ("StructureEvidence", "barrier"): LEVEL,
    ("StructureEvidence", "breakevens"): LEVEL,
    ("StructureEvidence", "premium_pct"): 4,      # desks quote premium to 4 dp; 2 dp misstates the amount
    ("StructureEvidence", "kelly_f_star"): 1,
    ("StructureEvidence", "kelly_risk_pct"): 2,
    ("StructureEvidence", "payoff_at_target_pct"): 2,
    ("StructureEvidence", "rr_at_target"): 2,
    ("ScenarioCell", "spot"): LEVEL,
    ("ScenarioCell", "forward"): LEVEL,
    ("ScenarioCell", "time_fraction"): 2,
    ("ScenarioCell", "vol_shocks_pct"): 2,
    ("CellPnl", "pct"): 2,
    ("CandidateResult", "worst_loss_vs_budget_pct"): 0,
    ("DailyPnlVol", "pct"): 3,                    # daily vol, % of notional: 0.214
    ("DailyPnlVol", "peak_pct"): 3,
}


def level_decimals(pair: str | None) -> int:
    """A pair's quoting precision: its facts file's ``level_decimals`` when set (BTCUSD 0, ETHUSD 1),
    else two decimals for yen-quoted pairs and four otherwise."""
    pair = (pair or "").upper()
    if len(pair) == 6:
        from knowledge_engine.loader import load_convention_facts
        try:
            set_ = load_convention_facts(pair).get("level_decimals")
        except Exception:  # noqa: BLE001 - no facts file: the quote-currency rule
            set_ = None
        if set_ is not None:
            return int(set_)
    return _LEVEL_DECIMALS.get(pair[3:6], 4)


def _round(value, places: int):
    if isinstance(value, float):
        r = round(value, places)
        return 0.0 if r == 0 else r                   # no "-0.0"
    if isinstance(value, tuple):
        return tuple(_round(v, places) for v in value)
    return value


def _walk(value, level_places: int):
    if isinstance(value, BaseModel):
        cls = type(value).__name__
        update = {}
        for name in type(value).model_fields:
            v = getattr(value, name)
            rule = RULES.get((cls, name))
            new = _round(v, level_places if rule == LEVEL else rule) if rule is not None else _walk(v, level_places)
            if new is not v:
                update[name] = new
        return value.model_copy(update=update) if update else value
    if isinstance(value, tuple):
        out = tuple(_walk(v, level_places) for v in value)
        return value if all(a is b for a, b in zip(out, value)) else out
    if isinstance(value, dict):
        out = {k: _walk(v, level_places) for k, v in value.items()}
        return value if all(out[k] is value[k] for k in value) else out
    return value


def rounded(result: BaseModel) -> BaseModel:
    """A copy of ``result`` with every engine figure at quoting precision."""
    view = getattr(result, "resolved_view", None)
    return _walk(result, level_decimals(getattr(view, "pair", None)))
