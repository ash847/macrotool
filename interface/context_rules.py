"""
Scenario Weightings page — edit explicit scenario-grid multipliers.
"""

from __future__ import annotations

import copy
import uuid

import pandas as pd
import streamlit as st

from analytics.scenario_generator import GRID_COLS, GRID_ROWS, VALID_GRID_CELLS, cell_id, col_label
from interface.security import assert_admin, current_user_email, is_admin_user
from knowledge_engine.scenario_weighter import (
    _FIELD_GETTERS,
    _OPS,
    clear_scenario_weights_cache,
    get_scenario_weights_source,
    load_scenario_weights_config,
)

_BASE_COND_FIELDS = [
    "carry_regime",
    "with_carry",
    "T",
    "vol",
    "target_z_abs",
    "atmfsratio",
]
_OVERLAY_COND_FIELDS = [
    "primary_objective",
    "trade_management",
]
_COND_OPS = ["==", "!=", ">", ">=", "<", "<=", "in"]
_PRIM_OPTS = [
    "Balanced",
    "Keep cost low",
    "Hold up if the path is slow/noisy",
    "Keep risk clean",
]
_MGMT_OPTS = [
    "Standard hold",
    "May monetise early",
    "Need defendable mark-to-market",
]
_BASE_PRIORITY_STATE_KEY = "ctx_priority_edit"
_OVERLAY_PRIORITY_STATE_KEY = "overlay_priority_edit"

_FIELD_LABELS = {
    "target_z_abs": "Target distance (σ)",
    "carry_regime": "Carry regime",
    "with_carry": "Direction vs carry",
    "T": "Tenor (years)",
    "vol": "ATM vol",
    "atmfsratio": "ATM/FS ratio",
    "primary_objective": "Primary objective",
    "trade_management": "Trade management",
}

_PM_OVERLAY_SPECS = [
    ("primary_objective", "Balanced", "Primary objective"),
    ("primary_objective", "Keep cost low", "Primary objective"),
    ("primary_objective", "Hold up if the path is slow/noisy", "Primary objective"),
    ("primary_objective", "Keep risk clean", "Primary objective"),
    ("trade_management", "Standard hold", "Trade management style"),
    ("trade_management", "May monetise early", "Trade management style"),
    ("trade_management", "Need defendable mark-to-market", "Trade management style"),
]


def _valid_cell_ids() -> list[str]:
    return [cell_id(r, c) for r in GRID_ROWS for c in VALID_GRID_CELLS[r]]


def _ctx_label(ctx: dict) -> str:
    return ctx["id"].replace("_", " ")


def _overlay_id_for_preference(field: str, value: str) -> str:
    prefix = "objective" if field == "primary_objective" else "management"
    slug = "".join(ch.lower() if ch.isalnum() else "_" for ch in value).strip("_")
    while "__" in slug:
        slug = slug.replace("__", "_")
    return f"{prefix}_{slug}"


def _overlay_comment_for_preference(field: str, value: str, current_comment: str = "") -> str:
    if current_comment:
        return current_comment
    if field == "primary_objective":
        return f"PM overlay for the '{value}' primary objective."
    return f"PM overlay for the '{value}' trade management style."


def _label_for_preference(field: str, value: str, label: str) -> str:
    return f"{label}: {value}"


def _ensure_preference_overlays(cfg: dict) -> list[dict]:
    existing = {
        str(ctx.get("id", "")): copy.deepcopy(ctx)
        for ctx in cfg.get("preference_overlays", [])
    }
    overlays: list[dict] = []
    for field, value, label in _PM_OVERLAY_SPECS:
        overlay_id = _overlay_id_for_preference(field, value)
        ctx = existing.get(overlay_id, {})
        overlays.append({
            "id": overlay_id,
            "comment": _overlay_comment_for_preference(field, value, str(ctx.get("comment", ""))),
            "when": [{"field": field, "op": "==", "value": value}],
            "multipliers": copy.deepcopy(ctx.get("multipliers", {})),
            "_display_label": _label_for_preference(field, value, label),
        })
    return overlays


def _fmt_conditions(when: list[dict]) -> str:
    if not when:
        return "Always"
    return "  AND  ".join(
        f"{_FIELD_LABELS.get(c['field'], c['field'])} {c['op']} {c['value']}"
        for c in when
    )


def _grid_df(ctx: dict, baseline: float) -> pd.DataFrame:
    multipliers = ctx.get("multipliers", {})
    rows = []
    for row in GRID_ROWS:
        item = {"Row": row}
        for col in GRID_COLS:
            cid = cell_id(row, col)
            item[col_label(col)] = multipliers.get(cid, baseline) if col in VALID_GRID_CELLS[row] else None
        rows.append(item)
    return pd.DataFrame(rows).set_index("Row")


def _compact_multipliers(multipliers: dict[str, float], baseline: float) -> dict[str, float]:
    return {
        cid: float(value)
        for cid, value in multipliers.items()
        if abs(float(value) - float(baseline)) > 1e-9
    }


def _render_grid_editor(ctx: dict, baseline: float, min_multiplier: float) -> None:
    st.caption(
        f"Baseline multiplier **{baseline:.2f}**. Valid cells are editable with minimum "
        f"**{min_multiplier:.1f}**. Invalid cells are fixed as `-`. "
        "Leaving a cell at the baseline means that scenario keeps its default importance."
    )
    multipliers = copy.deepcopy(ctx.get("multipliers", {}))
    header_cols = st.columns([1] + [1] * len(GRID_COLS))
    header_cols[0].markdown("**Row**")
    for i, col in enumerate(GRID_COLS, start=1):
        header_cols[i].markdown(f"**{col_label(col)}**")

    for row in GRID_ROWS:
        cols = st.columns([1] + [1] * len(GRID_COLS))
        cols[0].markdown(f"`{row}`")
        for i, col in enumerate(GRID_COLS, start=1):
            cid = cell_id(row, col)
            if col not in VALID_GRID_CELLS[row]:
                cols[i].markdown("-")
                continue
            val = float(multipliers.get(cid, baseline))
            multipliers[cid] = cols[i].number_input(
                f"{row}-{col}",
                min_value=float(min_multiplier),
                value=val,
                step=0.1,
                format="%.1f",
                key=f"grid_{ctx['id']}_{cid}",
                label_visibility="collapsed",
            )
    ctx["multipliers"] = _compact_multipliers(multipliers, baseline)


def _resolved_weights(ctx: dict, baseline: float) -> dict[tuple[str, str], float]:
    """Per-(row, col) effective weight over valid cells: the cell's multiplier, or
    the baseline where unset. This is the importance each scenario carries before
    normalisation (scoring normalises these over the valid cells)."""
    mult = ctx.get("multipliers", {})
    weights: dict[tuple[str, str], float] = {}
    for row in GRID_ROWS:
        for col in VALID_GRID_CELLS[row]:
            weights[(row, col)] = float(mult.get(cell_id(row, col), baseline))
    return weights


def _render_weight_totals(ctx: dict, baseline: float) -> None:
    """On-the-fly (non-input) summary: total weight per row and per column, each as
    a share of the grand total. Recomputes live from the editor's current values."""
    weights = _resolved_weights(ctx, baseline)
    grand = sum(weights.values())
    st.markdown("**Weighting totals** — live, computed from the grid above (not an input)")
    if grand <= 0:
        st.caption("No positive weights to total.")
        return

    row_rows = []
    for row in GRID_ROWS:
        rt = sum(w for (r, _c), w in weights.items() if r == row)
        row_rows.append({"Row": row, "Total weight": round(rt, 2), "% of total": rt / grand})
    col_rows = []
    for col in GRID_COLS:
        ct = sum(w for (_r, c), w in weights.items() if c == col)
        col_rows.append({"Column": col_label(col), "Total weight": round(ct, 2), "% of total": ct / grand})

    pct_cfg = {"% of total": st.column_config.NumberColumn("% of total", format="%.1f%%")}
    df_rows = pd.DataFrame(row_rows)
    df_rows["% of total"] = df_rows["% of total"] * 100
    df_cols = pd.DataFrame(col_rows)
    df_cols["% of total"] = df_cols["% of total"] * 100

    c1, c2 = st.columns(2)
    with c1:
        st.caption("Per row")
        st.dataframe(df_rows, hide_index=True, use_container_width=True, column_config=pct_cfg)
    with c2:
        st.caption("Per column")
        st.dataframe(df_cols, hide_index=True, use_container_width=True, column_config=pct_cfg)
    st.caption(
        f"Grand total weight across valid cells: **{grand:.2f}** "
        "(row totals and column totals each sum to this; their percentages each sum to 100%)."
    )


def _render_context_weights(cfg: dict, save_key: str = "scenario_definitions") -> None:
    contexts = cfg["base_weightings"]
    if not contexts:
        st.info("No base weightings configured yet.")
        return
    labels = [_ctx_label(c) for c in contexts]
    selected = st.selectbox("Weighting", labels, key="ctx_grid_select")
    ctx = next(c for c in contexts if _ctx_label(c) == selected)
    overrides = {
        cid: val for cid, val in ctx.get("multipliers", {}).items()
        if abs(float(val) - float(cfg["baseline"])) > 1e-9
    }
    st.markdown(f"**Reasoning:** {ctx.get('comment', '')}")
    st.markdown(f"**Fires when:** {_fmt_conditions(ctx.get('when', []))}")
    st.caption(f"Explicit overrides in this weighting: **{len(overrides)}**")
    _render_grid_editor(ctx, cfg["baseline"], cfg["min_multiplier"])

    st.divider()
    _render_weight_totals(ctx, cfg["baseline"])
    st.divider()

    # Commentary — verbal spec of this context's scoring philosophy. GLOBAL (shared across
    # all profiles), keyed by context id, with its OWN Save (separate from the per-profile
    # grid below). Edited here so words and weights sit side by side and stay in sync.
    from knowledge_engine.scenario_weighter import (
        load_context_commentary, clear_context_commentary_cache,
    )
    st.markdown("**Commentary** — verbal spec of this weighting's philosophy. Keep it in sync with the grid above.")
    st.caption(":material/warning: Commentary is **global** — shared across all profiles, **not** per-account.")
    _all_comm = copy.deepcopy(load_context_commentary())
    _ctx_comm = (_all_comm.get("contexts") or {}).get(ctx["id"], {})
    _mb = st.text_area(
        "Market behaviour", value=_ctx_comm.get("market_behavior", ""),
        key=f"comm_mb_{ctx['id']}", height=110,
        help="What the market tends to do in this regime (spot path, carry, vol, overshoot/undershoot).",
    )
    _tg = st.text_area(
        "Privileges (trade guidance)", value=_ctx_comm.get("trade_guidance", ""),
        key=f"comm_tg_{ctx['id']}", height=110,
        help="What kinds of trades this weighting privileges — the verbalization of where the weight sits.",
    )
    if st.button("Save commentary (global)", key=f"save_comm_{ctx['id']}", use_container_width=True):
        try:
            from interface.supabase_logger import save_config as _save
            _all_comm.setdefault("contexts", {})[ctx["id"]] = {
                "market_behavior": _mb.strip(), "trade_guidance": _tg.strip(),
            }
            ok = _save("context_commentary", _all_comm, _admin=is_admin_user(), user_email=current_user_email())
            if ok:
                clear_context_commentary_cache()
                st.success("Commentary saved (global — applies to all profiles).")
            else:
                st.error("Save failed — Supabase not configured or unreachable.")
        except Exception as e:
            st.error(f"Save error: {e}")
    st.divider()

    if st.button("Save multipliers", type="primary", use_container_width=True):
        try:
            from interface.supabase_logger import save_config as _save
            ok = _save(
                save_key,
                cfg,
                _admin=is_admin_user(),
                user_email=current_user_email(),
            )
            if ok:
                clear_scenario_weights_cache(save_key)
                st.success("Saved. New scenario-grid multipliers apply on the next trade query.")
            else:
                st.error("Save failed — Supabase not configured or unreachable.")
        except Exception as e:
            st.error(f"Save error: {e}")


def _render_choosing_a_context(cfg: dict) -> None:
    rows = []
    for ctx in cfg["base_weightings"]:
        overrides = sum(
            1
            for cid, val in ctx.get("multipliers", {}).items()
            if cid in _valid_cell_ids() and abs(float(val) - float(cfg["baseline"])) > 1e-9
        )
        rows.append({
            "Weighting": _ctx_label(ctx),
            "Fires when": _fmt_conditions(ctx.get("when", [])),
            "Overrides": overrides,
            "Reasoning": ctx.get("comment", ""),
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def _render_pm_overlay_editor(cfg: dict, save_key: str = "scenario_definitions") -> None:
    overlays = _ensure_preference_overlays(cfg)
    cfg["preference_overlays"] = [
        {k: copy.deepcopy(v) for k, v in ctx.items() if not k.startswith("_")}
        for ctx in overlays
    ]
    labels = [ctx["_display_label"] for ctx in overlays]
    selected = st.selectbox("PM preference", labels, key="overlay_grid_select")
    ctx = next(c for c in overlays if c["_display_label"] == selected)
    overrides = {
        cid: val for cid, val in ctx.get("multipliers", {}).items()
        if abs(float(val) - float(cfg["baseline"])) > 1e-9
    }
    st.markdown(f"**Applies when:** {_fmt_conditions(ctx.get('when', []))}")
    st.caption(
        f"Editing the PM overlay for **{selected}**. "
        f"Explicit overrides in this grid: **{len(overrides)}**."
    )
    _render_grid_editor(ctx, cfg["baseline"], cfg["min_multiplier"])
    for idx, existing_ctx in enumerate(cfg["preference_overlays"]):
        if existing_ctx["id"] == ctx["id"]:
            cfg["preference_overlays"][idx]["multipliers"] = copy.deepcopy(ctx["multipliers"])
            break

    if st.button("Save PM overlay", type="primary", use_container_width=True):
        try:
            from interface.supabase_logger import save_config as _save
            ok = _save(
                save_key,
                cfg,
                _admin=is_admin_user(),
                user_email=current_user_email(),
            )
            if ok:
                clear_scenario_weights_cache(save_key)
                st.success("Saved. This PM overlay will apply on the next trade query.")
            else:
                st.error("Save failed — Supabase not configured or unreachable.")
        except Exception as e:
            st.error(f"Save error: {e}")


def _init_priority_state(cfg: dict) -> list[dict]:
    result = []
    for ctx in cfg["weightings"]:
        c = copy.deepcopy(ctx)
        c["_uid"] = str(uuid.uuid4())
        c["_original_id"] = ctx.get("id", "")
        result.append(c)
    return result


def _merge_contexts_with_latest_multipliers(
    contexts: list[dict],
    latest_cfg: dict,
    config_key: str = "base_weightings",
) -> list[dict]:
    latest_mult = {
        c["id"]: copy.deepcopy(c.get("multipliers", {}))
        for c in latest_cfg.get(config_key, [])
    }
    merged: list[dict] = []
    for ctx in contexts:
        source_id = str(ctx.get("_original_id") or ctx.get("id") or "")
        clean = {k: copy.deepcopy(v) for k, v in ctx.items() if not k.startswith("_")}
        clean["multipliers"] = latest_mult.get(source_id, clean.get("multipliers", {}))
        merged.append(clean)
    return merged


def _parse_condition_value(s: str):
    s = s.strip()
    if s.lower() == "true":
        return True
    if s.lower() == "false":
        return False
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        pass
    return s


def _format_value_for_editor(value) -> str:
    if isinstance(value, list):
        return ", ".join(_format_value_for_editor(v) for v in value)
    if value is True:
        return "true"
    if value is False:
        return "false"
    return str(value)


def _conditions_to_df(when: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([
        {"field": c["field"], "op": c["op"], "value": _format_value_for_editor(c["value"])}
        for c in when
    ], columns=["field", "op", "value"])


def _df_to_conditions(df: pd.DataFrame, allowed_fields: list[str]) -> tuple[list[dict], list[str]]:
    conds: list[dict] = []
    errors: list[str] = []
    for idx, row in df.iterrows():
        field = str(row.get("field", "") or "").strip()
        op = str(row.get("op", "") or "").strip()
        val_s = str(row.get("value", "") or "").strip()
        if not field and not op and not val_s:
            continue
        if field not in allowed_fields:
            errors.append(f"Row {idx + 1}: unknown field '{field}'")
            continue
        if op not in _COND_OPS:
            errors.append(f"Row {idx + 1}: unknown op '{op}'")
            continue
        if not val_s:
            errors.append(f"Row {idx + 1}: missing value")
            continue
        value = [_parse_condition_value(p.strip()) for p in val_s.split(",")] if op == "in" else _parse_condition_value(val_s)
        conds.append({"field": field, "op": op, "value": value})
    return conds, errors


def _simulate_context_fire(contexts: list[dict], field_values: dict, *, all_matches: bool = False) -> str | list[str] | None:
    matches: list[str] = []
    for ctx in contexts:
        match = True
        for cond in ctx.get("when", []):
            actual = _FIELD_GETTERS[cond["field"]](field_values["ms"], field_values["prefs"])
            if actual is None or not _OPS[cond["op"]](actual, cond["value"]):
                match = False
                break
        if match:
            matches.append(ctx["id"])
            if not all_matches:
                return ctx["id"]
    if all_matches:
        return matches
    return None


def _validate_contexts(contexts: list[dict]) -> list[str]:
    errors: list[str] = []
    ids = [str(ctx.get("id", "")).strip() for ctx in contexts]
    for i, ctx_id in enumerate(ids):
        if not ctx_id:
            errors.append(f"Weighting #{i + 1} has an empty ID.")
    seen: set[str] = set()
    for ctx_id in ids:
        if ctx_id and ctx_id in seen:
            errors.append(f"Duplicate weighting ID: '{ctx_id}'.")
        seen.add(ctx_id)
    return errors


def _render_base_priority_conditions(
    cfg: dict, save_key: str = "scenario_definitions", profile_email: str | None = None
) -> None:
    # Session-state editing buffer is per-profile so switching profiles re-seeds it.
    _state_key = f"{_BASE_PRIORITY_STATE_KEY}::{save_key}"
    if _state_key not in st.session_state:
        st.session_state[_state_key] = _init_priority_state({"weightings": cfg["base_weightings"]})
    contexts: list[dict] = st.session_state[_state_key]

    st.subheader("Live preview")
    p1 = st.columns(6)
    with p1[0]:
        prev_carry = st.selectbox("Carry regime", [0, 1, 2], index=1, key="pv_carry")
    with p1[1]:
        prev_wc = st.selectbox("With carry", [True, False], index=0, format_func=lambda x: "with carry" if x else "counter carry", key="pv_wc")
    with p1[2]:
        prev_T = st.number_input("Tenor (yrs)", min_value=0.01, max_value=3.0, value=0.25, step=0.01, format="%.2f", key="pv_T")
    with p1[3]:
        prev_vol = st.number_input("ATM vol", min_value=0.01, max_value=1.0, value=0.12, step=0.01, format="%.2f", key="pv_vol")
    with p1[4]:
        prev_tz = st.number_input("Target |σ|", min_value=0.0, max_value=5.0, value=1.0, step=0.1, format="%.2f", key="pv_tz")
    with p1[5]:
        prev_atmfs = st.number_input("ATM/FS ratio", min_value=0.0, max_value=10.0, value=1.0, step=0.1, format="%.2f", key="pv_atmfs")
    class _PreviewMS:
        carry_regime = prev_carry
        with_carry = prev_wc
        T = prev_T
        vol = prev_vol
        target_z = prev_tz
        target_z_spot = prev_tz   # context selection reads σ from spot
        atmfsratio = prev_atmfs

    fired = _simulate_context_fire(contexts, {
        "ms": _PreviewMS,
        "prefs": {"primary_objective": "Balanced", "trade_management": "Standard hold"},
    })
    st.success(f"Fires: **{fired}**") if fired else st.info("No weighting matches → baseline grid")

    st.divider()
    for i, ctx in enumerate(contexts):
        uid = ctx.get("_uid", str(i))
        with st.expander(f"**#{i + 1}** — {ctx.get('id', '(unnamed)')}"):
            b = st.columns([1, 1, 1, 5])
            if b[0].button("▲ Up", key=f"up_{uid}", disabled=(i == 0), use_container_width=True):
                contexts[i - 1], contexts[i] = contexts[i], contexts[i - 1]
                st.rerun()
            if b[1].button("▼ Down", key=f"dn_{uid}", disabled=(i == len(contexts) - 1), use_container_width=True):
                contexts[i], contexts[i + 1] = contexts[i + 1], contexts[i]
                st.rerun()
            if b[2].button("Delete", key=f"del_{uid}", use_container_width=True):
                contexts.pop(i)
                st.rerun()
            id_col, cmt_col = st.columns([1, 2])
            ctx["id"] = id_col.text_input("Weighting ID", value=ctx.get("id", ""), key=f"cid_{uid}")
            ctx["comment"] = cmt_col.text_area("Reasoning / comment", value=ctx.get("comment", ""), key=f"cmt_{uid}", height=110)
            cond_df = _conditions_to_df(ctx.get("when", []))
            edited_df = st.data_editor(
                cond_df, key=f"cond_{uid}", use_container_width=True, num_rows="dynamic",
                column_config={
                    "field": st.column_config.SelectboxColumn("Field", options=_BASE_COND_FIELDS, required=True),
                    "op": st.column_config.SelectboxColumn("Op", options=_COND_OPS, required=True),
                    "value": st.column_config.TextColumn("Value"),
                },
            )
            new_conds, parse_errs = _df_to_conditions(edited_df, _BASE_COND_FIELDS)
            for err in parse_errs:
                st.caption(f":material/warning: {err}")
            ctx["when"] = new_conds

    if st.button(":material/add: Add weighting", key="add_ctx_btn"):
        contexts.append({
            "_uid": str(uuid.uuid4()),
            "_original_id": "",
            "id": f"new_weighting_{len(contexts) + 1}",
            "comment": "",
            "when": [],
            "multipliers": {},
        })
        st.rerun()

    save_col, revert_col, _ = st.columns([1, 1, 4])
    if save_col.button("Save changes", type="primary", key="save_prio", use_container_width=True):
        errors = _validate_contexts(contexts)
        if errors:
            for e in errors:
                st.error(e)
        else:
            try:
                from interface.supabase_logger import save_config as _save_cfg
                clear_scenario_weights_cache(save_key)
                latest_cfg = load_scenario_weights_config(profile_email)
                new_cfg = copy.deepcopy(latest_cfg)
                new_cfg["base_weightings"] = _merge_contexts_with_latest_multipliers(
                    contexts,
                    latest_cfg,
                    config_key="base_weightings",
                )
                ok = _save_cfg(
                    save_key,
                    new_cfg,
                    _admin=is_admin_user(),
                    user_email=current_user_email(),
                )
                if ok:
                    clear_scenario_weights_cache(save_key)
                    st.success("Saved. Updated scenario weighting rules apply on the next trade query.")
                else:
                    st.error("Save failed — Supabase not configured or unreachable.")
            except Exception as e:
                st.error(f"Save error: {e}")
    if revert_col.button("Revert", key="revert_prio", use_container_width=True):
        st.session_state.pop(_state_key, None)
        clear_scenario_weights_cache(save_key)
        st.rerun()


def render() -> None:
    assert_admin()
    st.header("Scenario Weightings")
    st.caption(
        "Edit the two-layer scenario weighting system: one base grid selected from market state, "
        "plus PM preference overlays stacked on top. Edits are saved to Supabase and every version is retained."
    )

    # Profile selector — Global, or a personal profile for an allowlisted user.
    from interface.security import personal_weights_emails
    from interface.supabase_logger import GLOBAL_SCENARIO_WEIGHTS_KEY, personal_weights_key, save_config

    _options = ["Global (default)"] + personal_weights_emails()
    selected = st.selectbox(
        "Profile", _options, key="weights_profile_select",
        help="Edit the shared global weights, or a specific user's personal profile. "
             "Personal profiles only exist for users in the `personal_weights_emails` secret.",
    )
    is_global = selected == "Global (default)"
    profile_email = None if is_global else selected
    save_key = GLOBAL_SCENARIO_WEIGHTS_KEY if is_global else personal_weights_key(profile_email)

    cfg = copy.deepcopy(load_scenario_weights_config(profile_email))
    src = get_scenario_weights_source(profile_email)

    if is_global:
        st.caption(f"Profile: **Global** · loaded from `{src}`")
    else:
        has_personal = src.startswith("supabase (personal")
        state = "**personal profile** active" if has_personal else "**inheriting global** (not yet forked — Save on any tab forks it)"
        st.caption(f"Profile: **{profile_email}** · {state} · loaded from `{src}`")
        if has_personal and st.button(
            "Revert this user to global",
            help="Stop using a personal profile — this user falls back to global weights. "
                 "Reversible: edit and Save again to re-fork.",
        ):
            try:
                ok = save_config(save_key, {"_inherit_global": True}, _admin=is_admin_user(), user_email=current_user_email())
                if ok:
                    clear_scenario_weights_cache(save_key)
                    st.session_state.pop(f"{_BASE_PRIORITY_STATE_KEY}::{save_key}", None)
                    st.success(f"{profile_email} reverted to global weights.")
                    st.rerun()
                else:
                    st.error("Revert failed — Supabase not configured or unreachable.")
            except Exception as e:
                st.error(f"Revert error: {e}")

    tab_base_grid, tab_base_read, tab_base_write, tab_pm_overlay = st.tabs(
        [
            "Base scenario grid",
            "Base weighting selection",
            "Base weighting editor",
            "PM overlay editor",
        ]
    )
    with tab_base_grid:
        _render_context_weights(cfg, save_key)
    with tab_base_read:
        _render_choosing_a_context(cfg)
    with tab_base_write:
        _render_base_priority_conditions(cfg, save_key, profile_email)
    with tab_pm_overlay:
        _render_pm_overlay_editor(cfg, save_key)
