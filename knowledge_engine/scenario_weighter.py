"""
Scenario-grid context selector and multiplier loader.

Pure function: MarketState + PM preferences -> active context, plus normalized
weights over explicit scenario-grid cells.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from analytics.market_state import MarketState
from analytics.scenario_generator import (
    GRID_COLS,
    GRID_ROWS,
    cell_id,
    valid_grid_cells_for_tenor,
)

_REPO_ROOT = Path(__file__).parent.parent
_WEIGHTS_PATH = _REPO_ROOT / "knowledge" / "defaults" / "scenario_definitions.json"


@dataclass(frozen=True)
class FiredWeighting:
    id: str
    multipliers: dict[str, float]
    comment: str


FiredContext = FiredWeighting


@dataclass(frozen=True)
class WeighterResult:
    weights: dict[str, float]
    multipliers: dict[str, float]
    fired: list[FiredWeighting]
    base_fired: FiredWeighting | None
    overlay_fired: list[FiredWeighting]
    baseline: float
    min_multiplier: float


# Per-profile config cache and source label, keyed by the resolved config-history key
# ("scenario_definitions" for global, "scenario_definitions::<email>" for personal).
# Keying by profile is the load-bearing correctness fix: on Streamlit Cloud one process
# serves all sessions, so a single shared cache would bleed one user's weights to another.
_GLOBAL_KEY = "scenario_definitions"
_INHERIT_GLOBAL = "_inherit_global"  # sentinel personal config → behave as global (revert)
_weights_cache: dict[str, dict] = {}
_weights_source: dict[str, str] = {}


def _empty_grid_multipliers() -> dict[str, float]:
    return {cell_id(r, c): 1.0 for r in GRID_ROWS for c in GRID_COLS}


def _migrate_config_shape(cfg: dict) -> dict:
    cfg = dict(cfg)
    cfg.setdefault("baseline", 1.0)
    cfg.setdefault("min_multiplier", 0.1)
    raw_weightings = cfg.pop("weightings", None)
    if raw_weightings is not None:
        base_weightings = []
        preference_overlays = []
        for ctx in raw_weightings:
            migrated = dict(ctx)
            migrated.setdefault("multipliers", {})
            migrated.pop("adjustments", None)
            ctx_id = str(migrated.get("id", ""))
            if ctx_id == "cheap_carry":
                preference_overlays.append({
                    "id": "objective_keep_cost_low",
                    "comment": migrated.get("comment", ""),
                    "when": [{"field": "primary_objective", "op": "==", "value": "Keep cost low"}],
                    "multipliers": migrated.get("multipliers", {}),
                })
                continue
            if ctx_id == "conservative_carry":
                preference_overlays.append({
                    "id": "objective_keep_risk_clean",
                    "comment": migrated.get("comment", ""),
                    "when": [{"field": "primary_objective", "op": "==", "value": "Keep risk clean"}],
                    "multipliers": migrated.get("multipliers", {}),
                })
                continue
            if ctx_id == "delta_carry":
                preference_overlays.append({
                    "id": "management_monetise_early",
                    "comment": migrated.get("comment", ""),
                    "when": [{"field": "trade_management", "op": "==", "value": "May monetise early"}],
                    "multipliers": migrated.get("multipliers", {}),
                })
                continue
            migrated["when"] = [
                cond for cond in migrated.get("when", [])
                if cond.get("field") not in {"primary_objective", "trade_management"}
            ]
            base_weightings.append(migrated)
        cfg["base_weightings"] = base_weightings
        cfg["preference_overlays"] = preference_overlays
    cfg.setdefault("base_weightings", [])
    cfg.setdefault("preference_overlays", [])
    for bucket in ("base_weightings", "preference_overlays"):
        for ctx in cfg[bucket]:
            if "multipliers" not in ctx:
                ctx["multipliers"] = {}
            ctx.pop("adjustments", None)
    return cfg


def _load_global_config() -> dict:
    """Global scenario-weights config: Supabase latest → local JSON. Cached under the
    global key on a real Supabase hit only (so a transient outage self-heals)."""
    if _GLOBAL_KEY in _weights_cache:
        return _weights_cache[_GLOBAL_KEY]
    try:
        from interface.supabase_logger import fetch_config_for_engine_with_meta
        data, source = fetch_config_for_engine_with_meta(_GLOBAL_KEY)
        if data:
            cfg = _migrate_config_shape(data)
            _weights_cache[_GLOBAL_KEY] = cfg
            _weights_source[_GLOBAL_KEY] = source
            return cfg
        if source == "error":
            _weights_source[_GLOBAL_KEY] = "local-fallback-error"
            with open(_WEIGHTS_PATH) as f:
                return _migrate_config_shape(json.load(f))
    except Exception:
        pass
    _weights_source[_GLOBAL_KEY] = "local"
    with open(_WEIGHTS_PATH) as f:
        return _migrate_config_shape(json.load(f))


def load_scenario_weights_config(user_email: str | None = None) -> dict:
    """Resolve the active scenario-weights config for a user.

    Order: personal profile (only if `user_email` is allowlisted AND a non-sentinel
    personal config exists) → global → local JSON. The allowlist check lives here so a
    de-allowlisted user immediately reverts to global even if a personal row lingers.
    """
    if user_email:
        try:
            from interface.security import can_have_personal_weights
            allowed = can_have_personal_weights(user_email)
        except Exception:
            allowed = False
        if allowed:
            from interface.supabase_logger import (
                personal_weights_key,
                fetch_config_for_engine_with_meta,
            )
            pkey = personal_weights_key(user_email)
            if pkey in _weights_cache:
                return _weights_cache[pkey]
            try:
                data, _source = fetch_config_for_engine_with_meta(pkey)
            except Exception:
                data = None
            # A sentinel ({_inherit_global: true}) or missing config → fall to global.
            if data and not data.get(_INHERIT_GLOBAL):
                cfg = _migrate_config_shape(data)
                _weights_cache[pkey] = cfg
                _weights_source[pkey] = f"supabase (personal: {user_email})"
                return cfg
    return _load_global_config()


def clear_scenario_weights_cache(profile_key: str | None = None) -> None:
    """Clear the whole cache (default) or just one profile's entry (e.g. after saving
    that profile). Existing no-arg callers clear everything, as before."""
    if profile_key is None:
        _weights_cache.clear()
        _weights_source.clear()
    else:
        _weights_cache.pop(profile_key, None)
        _weights_source.pop(profile_key, None)


def get_scenario_weights_source(user_email: str | None = None) -> str:
    """Source label for the profile a user resolves to. Personal source if a personal
    config was loaded for them, else the global source. No arg → global."""
    if user_email:
        try:
            from interface.supabase_logger import personal_weights_key
            pkey = personal_weights_key(user_email)
            if pkey in _weights_source:
                return _weights_source[pkey]
        except Exception:
            pass
    return _weights_source.get(_GLOBAL_KEY, "local")


# --- Context commentary: a GLOBAL store (shared across all profiles, NOT per-user) ---
# The verbal spec of each context's scoring philosophy. Decoupled from the per-user
# weights so it stays singular: Supabase key "context_commentary" → local JSON.
_COMMENTARY_PATH = _REPO_ROOT / "knowledge" / "defaults" / "context_commentary.json"
_COMMENTARY_KEY = "context_commentary"
_commentary_cache: dict | None = None


def load_context_commentary() -> dict:
    """Global commentary store: {"contexts": {id: {market_behavior, trade_guidance}},
    "driver_glossary": {...}}. Supabase (latest) → local JSON. Single global cache."""
    global _commentary_cache
    if _commentary_cache is not None:
        return _commentary_cache
    try:
        from interface.supabase_logger import fetch_config_for_engine_with_meta
        data, _src = fetch_config_for_engine_with_meta(_COMMENTARY_KEY)
        if data:
            _commentary_cache = data
            return data
    except Exception:
        pass
    try:
        with open(_COMMENTARY_PATH) as f:
            _commentary_cache = json.load(f)
    except Exception:
        _commentary_cache = {"contexts": {}, "driver_glossary": {}}
    return _commentary_cache


def clear_context_commentary_cache() -> None:
    global _commentary_cache
    _commentary_cache = None


def get_context_commentary(ctx_id: str | None) -> dict:
    """Commentary ({market_behavior, trade_guidance}) for a base-weighting context id, from
    the GLOBAL store. Empty dict if absent. Global by design — the verbal spec of the
    canonical scoring philosophy, shared across all profiles."""
    if not ctx_id:
        return {}
    return (load_context_commentary().get("contexts") or {}).get(ctx_id, {}) or {}


def get_driver_glossary() -> dict:
    """Plain-English glossary for the P&L driver buckets (Carry/Directional/Adverse/Vega),
    from the GLOBAL commentary store. Empty dict if absent."""
    return load_context_commentary().get("driver_glossary", {}) or {}


_FIELD_GETTERS = {
    # Target distance in σ from SPOT (founder, 2026-12-08) — the same basis as the
    # affinity scorer. Construction still uses the forward-anchored `target_z`.
    "target_z_abs":      lambda ms, prefs: abs(ms.target_z_spot) if ms.target_z_spot is not None else None,
    "carry_regime":      lambda ms, prefs: ms.carry_regime,
    "with_carry":        lambda ms, prefs: ms.with_carry,
    "T":                 lambda ms, prefs: ms.T,
    "vol":               lambda ms, prefs: ms.vol,
    "atmfsratio":        lambda ms, prefs: ms.atmfsratio,
    "primary_objective": lambda ms, prefs: prefs.get("primary_objective"),
    "trade_management":  lambda ms, prefs: prefs.get("trade_management"),
}

_OPS = {
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
    "in": lambda a, b: a in b,
}


def _evaluate_condition(cond: dict, ms: MarketState, prefs: dict) -> bool:
    field = cond["field"]
    op = cond["op"]
    value = cond["value"]
    if field not in _FIELD_GETTERS or op not in _OPS:
        raise ValueError(f"Unsupported scenario weighting condition: {cond}")
    actual = _FIELD_GETTERS[field](ms, prefs)
    if actual is None:
        return False
    return _OPS[op](actual, value)


def _all_conditions_met(when: list[dict], ms: MarketState, prefs: dict) -> bool:
    return all(_evaluate_condition(c, ms, prefs) for c in when)


def compute_family_weights(
    ms: MarketState,
    primary_objective: str = "Balanced",
    trade_management: str = "Standard hold",
    user_email: str | None = None,
) -> WeighterResult:
    """
    Backwards-compatible entry point. Returns normalized scenario-cell weights
    plus the raw multipliers used to derive them. `user_email` selects the active
    weights profile (personal for allowlisted users, else global); None → global.
    """
    cfg = load_scenario_weights_config(user_email)
    baseline = float(cfg["baseline"])
    min_multiplier = float(cfg["min_multiplier"])

    valid_cells = [cell_id(r, c) for r, c in valid_grid_cells_for_tenor(ms.T)]
    multipliers = {cid: baseline for cid in valid_cells}

    prefs = {
        "primary_objective": primary_objective,
        "trade_management": trade_management,
    }

    base_fired: FiredContext | None = None
    for ctx in cfg["base_weightings"]:
        if not _all_conditions_met(ctx.get("when", []), ms, prefs):
            continue
        overrides = ctx.get("multipliers", {})
        for cid, value in overrides.items():
            if cid in multipliers:
                multipliers[cid] = max(float(value), min_multiplier)
        base_fired = FiredWeighting(
            id=ctx["id"],
            multipliers={cid: multipliers[cid] for cid in valid_cells},
            comment=ctx.get("comment", ""),
        )
        break

    overlay_fired: list[FiredWeighting] = []
    for ctx in cfg["preference_overlays"]:
        if not _all_conditions_met(ctx.get("when", []), ms, prefs):
            continue
        overrides = ctx.get("multipliers", {})
        for cid, value in overrides.items():
            if cid in multipliers:
                multipliers[cid] = max(multipliers[cid] * float(value), min_multiplier)
        overlay_fired.append(FiredWeighting(
            id=ctx["id"],
            multipliers={cid: multipliers[cid] for cid in valid_cells},
            comment=ctx.get("comment", ""),
        ))

    fired: list[FiredContext] = ([base_fired] if base_fired else []) + overlay_fired

    total = sum(multipliers.values())
    if total <= 0:
        weights = {cid: 1.0 / len(multipliers) for cid in multipliers}
    else:
        weights = {cid: m / total for cid, m in multipliers.items()}

    return WeighterResult(
        weights=weights,
        multipliers=multipliers,
        fired=fired,
        base_fired=base_fired,
        overlay_fired=overlay_fired,
        baseline=baseline,
        min_multiplier=min_multiplier,
    )
