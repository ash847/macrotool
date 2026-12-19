"""The deterministic "standard pack" — the Tier-1 engine chain, factored out of
``conversation.flow.ConversationFlow._run_engines`` so the agent loop and the
legacy state machine share one implementation (no divergence).

``build_pack`` runs the full chain for a view: market state → structure scorer →
sizing → price distributions. It is pure orchestration over the existing engines;
it computes no numbers itself. The agent's Tier-1 ``run_standard_pack`` tool calls
this; ``flow._run_engines`` delegates its core chain to it too.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from analytics.market_state import MarketState
from analytics.models import MaturityHistogram, PriceDistribution
from analytics.structure_pricer import PricedVariant, price_variants
from agentic.scenario_comparison import ScenarioEvidence
from knowledge_engine.models import SizingOutput, StructureSelectionResult, TradeView


def target_from_reference(
    reference: float, direction: str, magnitude_pct: float | None
) -> float | None:
    """Target spot level from a reference (forward or spot) + signed magnitude.

    Lives here (not in ``conversation.flow``) so the shared pack builder can use it
    without importing the flow module; ``flow`` re-exports it for back-compat.
    """
    if magnitude_pct is None:
        return None
    sign = 1 if direction == "base_higher" else -1
    return reference * (1 + sign * magnitude_pct / 100)


def _priced_structure_for(family, label, ms, is_call, target, surface, stop_price, *, variant=None):
    """Reuse the exact entry result for migrated families, including custom labels.

    Unmigrated/older objects retain the best-effort family+label lookup so their
    leg displays keep working until their own consumer migration.
    """
    retained = getattr(variant, "product_price", None)
    if retained is not None:
        return retained
    try:
        from analytics.product_pricer import build_structure, price
        from analytics.structure_pricer import _load_variants
        vd = next((v for v in _load_variants().get(family, []) if v.get("label") == label), None)
        if vd is None:
            return None
        st = build_structure(family, vd, is_call)
        if st is None:
            return None
        return price(st, ms, target=target, smile=surface, stop_price=stop_price)
    except Exception:
        return None


@dataclass
class RecommendedStructure:
    """A specific priced variant with its retained scenario evidence."""

    structure_id: str
    display_name: str
    rank: int
    rationale: str
    variant: PricedVariant
    score_ccy: float | None = None   # scenario-weighted P&L the variant was ranked on
    major_risk: str = ""
    priced_structure: object | None = None   # product-model PricedStructure (legs first-class)
    drivers: dict | None = None      # P&L driver split (Carry/Directional/Adverse/Vega), pct
                                     # — kept server-side for derivation; NOT rendered to the LLM
    attributes: frozenset = frozenset()   # IP-clean qualitative tags (the LLM-facing findings)
    cell_drivers: tuple[list, list] | None = None   # (top contributors, top detractors) —
                                     # CellBreakdown lists from top_bottom_cells(pm_score);
                                     # same numbers as Trade View's "Key P&L drivers" panel
    score_pct: float | None = None
    absolute_contribution_total_pct: float | None = None
    scenario_evidence: ScenarioEvidence | None = None


@dataclass
class StandardPack:
    """The deterministic engine output for one view — the agent's Tier-1 result."""

    market_state: MarketState
    selector_result: StructureSelectionResult
    sizing: SizingOutput | None
    flat_distribution: PriceDistribution | None
    smile_distribution: PriceDistribution | None
    maturity_histogram: MaturityHistogram | None
    target: float | None        # target spot (from forward + magnitude), or None
    is_call: bool               # direction → call/put, for downstream Tier-2 pricing
    recommended: list[RecommendedStructure]
    loss_budget: float | None = None          # base-ccy max-loss budget the trades are sized to
                                              # (= LINEAR_NOTIONAL × stop%, R:R-derived)
    active_context: str | None = None         # fired scenario-weighting context id
    deciding_axis: str | None = None          # IP-clean gloss: what separated #1 from #2
    scenario_weights: dict | None = None      # resolved PM weights (Tier-2 reuses to score a PM structure)
    scenario_grid: list[dict] = field(default_factory=list)
    sizing_method: str = "fixed_loss"         # active sizing regime the trades were sized under
    kelly_lambda: float = 0.5                 # fractional-Kelly multiplier (Kelly regime only)
    linear_notional: float = 100.0            # sizing capital W
    kelly_fallback: bool = False              # Kelly selected, no stated distribution → fixed-loss
    expiry: object | None = None              # trade expiry date (pricing date + horizon)
    sizing_spec: object | None = None         # the SizingSpec used (Tier-2 reuses it)
    affinity_shortlist: list[dict] = field(default_factory=list)
    market_quotes: dict = field(default_factory=dict)
    variants_ranked: bool = False
    tail_constraint: str = "none"
    resolved_tail_constraint: str = "none"
    tail_exclusions: list[dict] = field(default_factory=list)


_COMPARATOR_LINEAR_NOTIONAL = 100.0


def _recommend_ranked(
    ms: MarketState, selector_result, target, is_call, surface,
    primary_objective, trade_management, structure_constraint, target_rr,
    user_email=None, linear_notional: float = _COMPARATOR_LINEAR_NOTIONAL,
    sizing_spec: object | None = None,
    tail_constraint: str = "none", tail_exclusions: list | None = None,
) -> list[RecommendedStructure]:
    """Rank all priced variants, including Trade View's linear comparator.

    Uses the comparator's scenario evaluation (pm_score.score_ccy — PM-overlay
    weighted P&L in base ccy, the same metric the Trade View variants table and
    Kelly's Trade-Rec ranking use). Requires a target (the scenario grid is target-
    centred); callers fall back to the first-curated representative without one.
    """
    from knowledge_engine.comparator import PMPreferences, build_comparator_inputs

    fwd = ms.fwd
    move_pct = abs(target - fwd) / fwd if fwd else 0.0
    if move_pct <= 0:
        raise ValueError("no usable move for comparator")
    stop_pct = move_pct / max(target_rr, 1e-6)
    stop_price = fwd * (1 - stop_pct) if is_call else fwd * (1 + stop_pct)
    # Loss budget computed on the fly, identical to the Trade View screen:
    # LINEAR_NOTIONAL × stop% (stop% = move/R:R). Each variant is sized so its max
    # loss equals this; the displayed notionals are on this standard 100-unit basis.
    loss_budget = linear_notional * stop_pct

    inputs = build_comparator_inputs(
        ms, selector_result,
        target=target, is_call=is_call,
        stop_price=stop_price, loss_budget=loss_budget,
        linear_notional=linear_notional,
        sizing_spec=sizing_spec,
        preferences=PMPreferences(
            primary_objective=primary_objective,
            trade_management=trade_management,
            structure_constraint=structure_constraint,
        ),
        smile=surface,
        user_email=user_email,
    )

    from knowledge_engine.scenario_scorer import driver_contribs, top_bottom_cells
    from knowledge_engine.structure_attributes import attributes as _attributes, deciding_axis as _deciding_axis

    out: list[RecommendedStructure] = []
    agg_by_sid: dict[tuple[str, str], object] = {}
    for item in selector_result.shortlist:
        evals = inputs.variant_evaluations_by_structure.get(item.structure_id) or []
        for best in evals:
            if best.variant.sizing_trace is not None and best.variant.sizing_trace.effective_method == "fixed_loss":
                best.variant.sizing_trace = replace(
                    best.variant.sizing_trace, budget_distance=stop_pct,
                    budget_reference=fwd, budget_target=target,
                    budget_input_rr=max(target_rr, 1e-6),
                )
            _cd_pos, _cd_neg = top_bottom_cells(best.pm_score)
            out.append(RecommendedStructure(
                structure_id=item.structure_id,
                display_name=item.display_name,
                rank=item.rank,
                rationale=item.rationale,
                variant=best.variant,
                score_ccy=best.pm_score.score_ccy,
                score_pct=best.pm_score.score_pct,
                scenario_evidence=ScenarioEvidence(tuple(best.rows), best.pm_score),
                absolute_contribution_total_pct=best.pm_score.absolute_contribution_total_pct,
                priced_structure=_priced_structure_for(
                    item.structure_id, best.variant.variant_label, ms, is_call,
                    target, surface, stop_price, variant=best.variant,
                ),
                drivers=driver_contribs(best.pm_score),
                attributes=_attributes(item.structure_id, best.pm_score, best.aggregates),
                cell_drivers=(_cd_pos, _cd_neg) if (_cd_pos or _cd_neg) else None,
            ))
            agg_by_sid[(item.structure_id, best.variant.variant_label)] = best.aggregates

    from analytics.scenario_pricer import price_linear_scenarios
    from knowledge_engine.scenario_scorer import score_structure
    from knowledge_engine.comparator import summarize_scenario_rows

    trade_inputs = dict(spot=ms.spot, forward=ms.fwd, implied_vol=ms.vol,
                        tenor_years=ms.T, target=target, r_d=ms.r_d, r_f=ms.r_f,
                        pnl_basis=getattr(ms, "pnl_basis", "base"))
    linear_rows = price_linear_scenarios(inputs.scenarios, trade_inputs, is_call, linear_notional, loss_budget)
    linear_score = score_structure(linear_rows, inputs.weights)
    linear_variant = PricedVariant(
        variant_label="Delta 1 (scenario loss capped; not contractual)", strikes=[], barrier=None,
        net_premium_pct=0.0, breakeven=None, payoff_at_target_pct=None,
        rr_at_target=None, max_loss_pct=stop_pct, wing_ratio=None, is_zero_cost=True,
        structure_notional=linear_notional, net_premium_ccy=0.0,
        payoff_at_target_ccy=None, max_loss_ccy=loss_budget,
    )
    out.append(RecommendedStructure(
        structure_id="linear", display_name="Linear", rank=0,
        rationale="Modelled linear benchmark; scenario losses are capped, not a contractual loss guarantee.",
        variant=linear_variant, score_ccy=linear_score.score_ccy,
        score_pct=linear_score.score_pct,
        scenario_evidence=ScenarioEvidence(tuple(linear_rows), linear_score),
        absolute_contribution_total_pct=linear_score.absolute_contribution_total_pct,
        major_risk="The modelled loss cap is not a guaranteed executable stop or contractual protection.",
        cell_drivers=top_bottom_cells(linear_score),
    ))
    agg_by_sid[("linear", linear_variant.variant_label)] = summarize_scenario_rows(linear_rows)

    # Order by scenario-weighted P&L (score_ccy), NOT affinity rank, so the agent
    # surfaces the same top structures as the Trade View Structure Evaluation (which
    # ranks by score_ccy) and matches this pack's own "best ... by PnL score" label
    # (render.py — "PnL score" is the external name for score_ccy; kept vague on
    # purpose). Display rank then follows that order. None scores sort last.
    from knowledge_engine.preference_policy import preference_exclusion_reason

    eligible = []
    for rec in out:
        reason = preference_exclusion_reason(rec.structure_id, rec.variant, structure_constraint)
        if reason is None:
            eligible.append(rec)
        elif tail_exclusions is not None:
            tail_exclusions.append({"structure_id": rec.structure_id, "variant": rec.variant.variant_label, "reason": reason})
    out = _filter_directional_tails(eligible, is_call, tail_constraint, tail_exclusions)
    out.sort(key=lambda r: r.score_ccy if r.score_ccy is not None else 0.0, reverse=True)
    for i, r in enumerate(out, 1):
        r.rank = i

    # Deciding axis: the single scenario bucket that most separates the top pick
    # from the runner-up (IP-clean gloss; numbers stay server-side).
    deciding = None
    if len(out) >= 2:
        deciding = _deciding_axis(
            agg_by_sid[(out[0].structure_id, out[0].variant.variant_label)],
            agg_by_sid[(out[1].structure_id, out[1].variant.variant_label)],
        )

    return out, loss_budget, inputs.active_context, deciding, inputs.weights, inputs.scenarios


def _filter_directional_tails(recommendations, is_call, constraint, exclusions):
    from knowledge_engine.tail_policy import assign_variant_tails, tail_exclusion_reason

    kept = []
    for rec in recommendations:
        assign_variant_tails(rec.structure_id, rec.variant, is_call)
        reason = tail_exclusion_reason(rec.variant, constraint, "base_higher" if is_call else "base_lower")
        if reason is None:
            kept.append(rec)
        elif exclusions is not None:
            exclusions.append({"structure_id": rec.structure_id, "variant": rec.variant.variant_label, "reason": reason})
    return kept


def _price_recommended_fallback(
    ms: MarketState, selector_result, target, is_call, surface, cap: int = 6,
    structure_constraint: str = "No restriction",
    tail_constraint: str = "none", tail_exclusions: list | None = None,
) -> list[RecommendedStructure]:
    """Fallback when no target: first curated variant that prices, per family."""
    out: list[RecommendedStructure] = []
    for item in selector_result.shortlist[:cap]:
        try:
            variants = price_variants(
                ms, item.structure_id, target=target, is_call=is_call,
                smile=surface, warnings=[],
                structure_constraint=structure_constraint,
            )
        except Exception:
            variants = []
        from knowledge_engine.tail_policy import assign_variant_tails, tail_exclusion_reason
        eligible = []
        for variant in variants:
            assign_variant_tails(item.structure_id, variant, is_call)
            reason = tail_exclusion_reason(variant, tail_constraint, "base_higher" if is_call else "base_lower")
            if reason is None:
                eligible.append(variant)
            elif tail_exclusions is not None:
                tail_exclusions.append({"structure_id": item.structure_id, "variant": variant.variant_label, "reason": reason})
        rep = next((v for v in eligible if v.net_premium_pct is not None), None)
        if rep is not None:
            out.append(RecommendedStructure(
                structure_id=item.structure_id,
                display_name=item.display_name,
                rank=item.rank,
                rationale=item.rationale,
                variant=rep,
                priced_structure=_priced_structure_for(
                    item.structure_id, rep.variant_label, ms, is_call, target, surface, None, variant=rep,
                ),
            ))
    return out


def build_pack(
    view: TradeView,
    ccy,                                # CurrencySnapshot
    cfg,                                # ResolvedConfig
    structure_constraint: str = "No restriction",
    primary_objective: str = "Balanced",
    trade_management: str = "Standard hold",
    target_rr: float = 3.0,
    user_email: str | None = None,
    linear_notional: float = _COMPARATOR_LINEAR_NOTIONAL,
    sizing_method: str = "fixed_loss",
    kelly_lambda: float = 0.5,
    kelly_probs: tuple | None = None,
    kelly_bins: tuple | None = None,
    tail_constraint: str = "none",
) -> StandardPack:
    """Run the full deterministic chain for a view. Pure orchestration.

    Mirrors ``flow._run_engines``' core: identical inputs → identical engine calls.
    Distributions are best-effort (non-fatal), matching the flow's contract.
    """
    from pricing.forwards import rate_context_for_snapshot
    from knowledge_engine.loader import load_affinity_scores
    from analytics.distributions import (
        interpolate_atm_vol,
        compute_flat_vol_distribution,
        compute_smile_distribution,
        compute_maturity_histogram,
    )
    from analytics.market_state import compute_market_state
    from knowledge_engine.structure_scorer import score_structures
    from knowledge_engine.sizing_engine import compute_sizing
    from knowledge_engine.tail_policy import resolved_tail_constraint

    resolved_tails = resolved_tail_constraint(tail_constraint, view.direction)
    tail_exclusions = []

    T = view.horizon_years
    rate_ctx = rate_context_for_snapshot(ccy, T)
    atm_vol = interpolate_atm_vol(ccy, view.horizon_days)
    target = target_from_reference(rate_ctx.forward, view.direction, view.magnitude_pct)
    carry_regime_cuts = load_affinity_scores()["thresholds"]["carry_regime"]

    # Build the vol surface once; reuse everywhere a vanilla is priced. Falls back
    # to flat ATM vol on a thin/incomplete surface so the pipeline never breaks.
    surface = None
    try:
        from analytics.vol_surface import build_vol_surface
        surface = build_vol_surface(ccy)
    except Exception:
        surface = None

    from analytics.pnl_currency import pnl_basis_for_pair

    market_state = compute_market_state(
        spot=rate_ctx.spot,
        fwd=rate_ctx.forward,
        vol=atm_vol,
        T=T,
        r_d=rate_ctx.r_d,
        r_f=rate_ctx.r_f,
        target=target,
        direction=view.direction,
        carry_regime_cuts=carry_regime_cuts,
        surface=surface,
        pnl_basis=pnl_basis_for_pair(ccy.pair),
    )

    selector_result = score_structures(
        market_state,
        structure_constraint=structure_constraint,
    )

    top = selector_result.shortlist[0] if selector_result.shortlist else None
    sizing = compute_sizing(view, ccy, top, cfg) if top else None

    flat_distribution = smile_distribution = maturity_histogram = None
    try:
        flat_distribution = compute_flat_vol_distribution(ccy, view.horizon_days)
        smile_distribution = compute_smile_distribution(ccy, view.horizon_days)
        maturity_histogram = compute_maturity_histogram(
            flat_distribution, smile_distribution
        )
    except Exception:
        pass  # distributions are enrichment; never break the pack

    is_call = view.direction == "base_higher"
    # Kelly regime: size against the PM's stated distribution for THIS trade (the
    # caller passes it only if it was stated for this pair + expiry). No stated
    # distribution → FIXED-LOSS, flagged (kelly_fallback) so the PM is told — the tool
    # never sizes on an edge the PM didn't give.
    sizing_spec = None
    kelly_fallback = False
    if sizing_method == "kelly":
        if kelly_probs and kelly_bins:
            from analytics.sizing import SizingSpec
            sizing_spec = SizingSpec(
                method="kelly", target_rr=target_rr, kelly_lambda=kelly_lambda,
                bankroll=linear_notional,
                kelly_probs=tuple(kelly_probs), kelly_bins=tuple(kelly_bins),
            )
        else:
            kelly_fallback = True
    from analytics.sizing import expiry_for
    expiry = expiry_for(ccy.as_of, view.horizon_days) if getattr(ccy, "as_of", None) else None

    recommended: list[RecommendedStructure] = []
    loss_budget: float | None = None
    active_context: str | None = None
    deciding_axis: str | None = None
    scenario_weights: dict | None = None
    scenario_grid: list[dict] = []
    ranked_completed = False
    if target is not None:
        try:
            recommended, loss_budget, active_context, deciding_axis, scenario_weights, scenario_grid = _recommend_ranked(
                market_state, selector_result, target, is_call, surface,
                primary_objective, trade_management, structure_constraint, target_rr,
                user_email=user_email, linear_notional=linear_notional,
                sizing_spec=sizing_spec,
                tail_constraint=resolved_tails, tail_exclusions=tail_exclusions,
            )
            ranked_completed = True
        except Exception:
            recommended, loss_budget, active_context, deciding_axis, scenario_weights = [], None, None, None, None
    variants_ranked = ranked_completed
    if not ranked_completed:
        recommended = _price_recommended_fallback(
            market_state, selector_result, target, is_call, surface,
            structure_constraint=structure_constraint,
            tail_constraint=resolved_tails, tail_exclusions=tail_exclusions,
        )

    for recommendation in recommended:
        trace = recommendation.variant.sizing_trace
        if trace is not None:
            recommendation.variant.sizing_trace = replace(
                trace, requested_method=sizing_method,
                fallback_reason="No stated Kelly distribution for this pair/expiry" if kelly_fallback else None,
            )

    from knowledge_engine.structure_scorer import get_scoring_detail, max_possible_score
    ceiling = max_possible_score() or 1.0
    affinity_shortlist = [
        {"structure_id": row["structure_id"], "display_name": row["display_name"],
         "fit_pct": max(0.0, min(100.0, 100.0 * (row["total_score"] or 0.0) / ceiling))}
        for row in get_scoring_detail(market_state, structure_constraint=structure_constraint)
        if not row["overlay_only"] and row["eligible"]
        and ((resolved_tails == "none" and structure_constraint != "Avoid tail-risky structures")
             or any(rec.structure_id == row["structure_id"] for rec in recommended))
    ][:3]
    market_quotes = {}
    try:
        from analytics.distributions import interpolate_vol
        call_vol = interpolate_vol(ccy, view.horizon_days, "25DC")
        put_vol = interpolate_vol(ccy, view.horizon_days, "25DP")
        market_quotes = {"rr25": call_vol - put_vol, "fly25": 0.5 * (call_vol + put_vol) - market_state.vol}
    except (ValueError, KeyError, TypeError):
        pass

    from knowledge_engine.payoff_risk import payoff_risk_note
    for recommendation in recommended:
        recommendation.major_risk = payoff_risk_note(
            recommendation.structure_id, recommendation.variant,
            recommendation.priced_structure, is_call,
        )

    return StandardPack(
        market_state=market_state,
        selector_result=selector_result,
        sizing=sizing,
        flat_distribution=flat_distribution,
        smile_distribution=smile_distribution,
        maturity_histogram=maturity_histogram,
        target=target,
        is_call=is_call,
        recommended=recommended,
        loss_budget=loss_budget,
        active_context=active_context,
        deciding_axis=deciding_axis,
        scenario_weights=scenario_weights,
        scenario_grid=scenario_grid,
        sizing_method=("kelly" if sizing_spec is not None else "fixed_loss"),
        kelly_lambda=kelly_lambda,
        linear_notional=linear_notional,
        kelly_fallback=kelly_fallback,
        expiry=expiry,
        sizing_spec=sizing_spec,
        affinity_shortlist=affinity_shortlist,
        market_quotes=market_quotes,
        variants_ranked=variants_ranked,
        tail_constraint=tail_constraint,
        resolved_tail_constraint=resolved_tails,
        tail_exclusions=tail_exclusions,
    )
