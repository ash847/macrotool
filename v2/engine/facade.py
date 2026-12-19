"""The engine facade: typed V2 inputs in, V2 evidence out, numbers from the shared engine.

Three operations, all deterministic and all run under one pinned config bundle:

* ``resolve(inputs)`` — turn the PM's view and assumptions into the engine's
  market state, target, loss budget, sizing regime and scenario frame.
* ``price(trade, spec)`` — price one explicitly specified structure, with its
  P&L across the shared scenario grid when the view has a target.
* ``compare(trade, specs, …)`` — the PM's structures, a vanilla reference and the
  engine's own alternatives, all on the same scenarios and weights, ranked by
  scenario-weighted P&L.

Pricing and comparison do not need a ranked standard pack (plan §3); only the
engine-alternatives step runs the structure selector. Every slice of the chain is
the agent's own calculation modules (imported read-only) or a step-for-step copy
in ``pack_steps``, so the numbers match the agent's (guarded by v2 parity tests).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import date
from typing import Mapping

from v2.engine.config import ConfigBundle, pinned_config

from v2.contracts.common import Assumption, Money, Notice, Source
from v2.contracts.context import AnalysisInputs
from v2.contracts.structures import (
    DailyPnlVol,
    MarketEvidence,
    PricedLeg,
    ResolvedView,
    StructureEvidence,
    StructureSpec,
)
from v2.contracts.tools import (
    CandidateResult,
    CellPnl,
    ContributionShare,
    Exclusion,
    ScenarioCell,
    ScenarioLens,
    ScenarioSet,
    SizingBasis,
)
from analytics.pnl_currency import notional_unit, unit_amount
from analytics.product_model import net_rr_at_target
from v2.engine.market import MarketData, engine_version
from v2.engine.structures import ReadStructure, StructureNotSupported, engine_family, public_family, read_structure

DEFAULT_CAPITAL = 100_000_000.0  # base-ccy units unless the pair's facts set default_capital (BTCUSD: USD 100m);
                                 # sizing is linear in capital, so rankings do not depend on it


# How many vanillas compare_structures shows as the plain benchmark (best first). Every other family shows
# per_family constructions (default 1). Stated to the PM through CompareStructuresResult.selection_rule.
VANILLAS_SHOWN = 2


class Unsupported(Exception):
    """The request cannot be analysed as given. ``code`` is a stable notice code."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class Stamp:
    context_id: str | None
    context_version: int | None
    pricing_key: str


@dataclass
class ResolvedTrade:
    inputs: AnalysisInputs
    pair: str
    base_ccy: str
    trade_view: object            # knowledge_engine.models.TradeView
    setup: object                 # standard_pack.MarketSetup
    capital: float
    capital_source: str           # "stated" | "default"
    target_rr: float
    target_rr_source: str         # "default" (3-to-1) | "stated" (the PM asked) | "loss_budget" (set by the PM's amount)
    budget: object | None         # standard_pack.LossBudget
    sizing_spec: object | None
    kelly_fallback: bool
    frame: object | None          # comparator.ScenarioFrame
    resolved_view: ResolvedView
    market_fields: dict
    assumptions: list[Assumption] = field(default_factory=list)
    notices: list[Notice] = field(default_factory=list)
    # Currencies (analytics/pnl_currency.py). The engine ranks and sizes with P&L counted in
    # ``engine_basis`` (the pair's P&L currency); amounts are shown in ``report_ccy``.
    report_ccy: str = ""
    report_basis: str = "base"
    engine_basis: str = "base"
    capital_report: float = 0.0   # the capital in report_ccy (converted at spot)

    @property
    def spot(self) -> float:
        return self.setup.market_state.spot

    @property
    def quote_ccy(self) -> str:
        return self.pair[3:6]

    @property
    def is_call(self) -> bool:
        return self.setup.is_call

    @property
    def direction(self) -> str:
        return "base_higher" if self.setup.is_call else "base_lower"


@dataclass(frozen=True)
class _Scored:
    """One priced structure with everything needed for evidence and ranking."""

    origin: str
    family: str
    label: str
    variant: object                  # PricedVariant
    legs_struct: object | None       # product-model PricedStructure
    read: ReadStructure | None
    roles: tuple[str, ...]
    read_as: tuple[str, ...]
    notional: float | None
    notional_basis: str
    scenario: object | None          # ScenarioEvidence
    spec: StructureSpec | None = None

    @property
    def score_ccy(self) -> float | None:
        if self.scenario is None or self.notional is None:
            return None
        return self.notional * self.scenario.score.score_pct


def _digest(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def _pct(x: float | None) -> float | None:
    return None if x is None else x * 100.0


# Pricing shared across engine runs that differ only in answers that filter priced constructions (tail,
# overshoot, target precision). The elicitor's materiality test re-runs the comparison once per answer option;
# inside ``shared_pricing()`` the expensive part (pricing + scenario scoring) runs once and each run only
# re-applies its filters. Scoped per call (a ContextVar), so concurrent requests never share entries.
_PRICING_CACHE: ContextVar[dict | None] = ContextVar("_PRICING_CACHE", default=None)
_FILTER_ONLY_FIELDS = ("tail_constraint", "participate_beyond_target", "pay_at_target", "keep_gains_past_target")


@contextmanager
def shared_pricing():
    token = _PRICING_CACHE.set({})
    try:
        yield
    finally:
        _PRICING_CACHE.reset(token)


def _cached(trade: "ResolvedTrade", what: str, build):
    cache = _PRICING_CACHE.get()
    if cache is None:
        return build()
    dump = trade.inputs.model_dump(mode="json")
    for f in _FILTER_ONLY_FIELDS:
        (dump.get("objectives") or {}).pop(f, None)
    key = (what, json.dumps(dump, sort_keys=True, default=str))
    if key not in cache:
        cache[key] = build()
    return cache[key]


# Daily P&L vol per unit notional, keyed by market inputs + package. It does not depend on the notional or on any
# PM answer, so the elicitor's re-runs and follow-ups on the same trade reuse it. Bounded; shared across requests.
_DAILY_VOL_CACHE: OrderedDict = OrderedDict()
_DAILY_VOL_CACHE_MAX = 4096
_DAILY_VOL_LOCK = threading.Lock()
DAILY_VOL_BASIS = ("Held to expiry with no stop or early exit; spot moves at today's implied vol for the expiry, "
                   "around the forward; vanilla legs keep the smile.")


def daily_pnl_vol_per_unit(snapshot_id: str, trade: "ResolvedTrade", family: str, variant):
    """The engine-layer daily P&L vol (per unit notional) of one priced variant, or None if not covered."""
    from v2.engine.pnl_vol import package_daily_pnl_vol, package_for

    pkg = package_for(family, variant, trade.is_call)
    if pkg is None or not pkg.features:
        return None
    ms, surface = trade.setup.market_state, trade.setup.surface
    basis = trade.report_basis   # measured in the currency it is shown in
    key = (snapshot_id, trade.pair, ms.spot, ms.vol, ms.T, ms.r_d, ms.r_f, surface is not None, pkg, basis)
    with _DAILY_VOL_LOCK:
        if key in _DAILY_VOL_CACHE:
            _DAILY_VOL_CACHE.move_to_end(key)
            return _DAILY_VOL_CACHE[key]
    out = package_daily_pnl_vol(pkg, spot=ms.spot, vol=ms.vol, T=ms.T, r_d=ms.r_d, r_f=ms.r_f, surface=surface,
                                pnl_basis=basis)
    with _DAILY_VOL_LOCK:
        _DAILY_VOL_CACHE[key] = out
        while len(_DAILY_VOL_CACHE) > _DAILY_VOL_CACHE_MAX:
            _DAILY_VOL_CACHE.popitem(last=False)
    return out


class EngineFacade:
    def __init__(self, market: MarketData, bundle: ConfigBundle, *, today: date):
        """``today`` is the trade date: time to expiry counts from it. It is passed in, never taken
        from the market data (whose date only says how old the data is) — see ``v2.engine.dates``."""
        self.market = market
        self.bundle = bundle
        self.today = today

    # ------------------------------------------------------------------ resolve

    def resolve(self, inputs: AnalysisInputs, field_sources: Mapping[str, Source] | None = None) -> ResolvedTrade:
        with pinned_config(self.bundle):
            return self._resolve(inputs, dict(field_sources or {}))

    def _resolve(self, inputs: AnalysisInputs, sources: dict) -> ResolvedTrade:
        from knowledge_engine.comparator import PMPreferences
        from knowledge_engine.models import TradeView
        from v2.engine.pack_steps import fixed_loss_budget, kelly_sizing_spec, market_setup, scenario_frame
        from pricing.forwards import rate_context_for_snapshot

        view = inputs.view
        if view is None:
            raise Unsupported("NO_VIEW", "No view yet: give the pair, the expiry and a target level or direction.")
        if view.pair not in self.market.snapshot.currencies:
            raise Unsupported("UNSUPPORTED_PAIR",
                              f"{view.pair} is not available. Supported pairs: {', '.join(self.market.pairs)}.")
        ccy = self.market.snapshot.get(view.pair)
        today, data_date = self.today, self.market.ref.as_of
        horizon = (view.expiry - today).days
        if horizon <= 0:
            raise Unsupported("EXPIRED", f"Expiry {view.expiry:%d %b %Y} is not after today ({today:%d %b %Y}).")
        base = view.pair[:3]
        spot = ccy.spot
        fwd = rate_context_for_snapshot(ccy, horizon / 365.0).forward

        notices: list[Notice] = []
        assumptions: list[Assumption] = []
        target = view.target
        if target.kind == "range":
            raise Unsupported("UNSUPPORTED_TARGET_RANGE",
                              "Target ranges are not supported yet; give a single target level.")
        if target.kind == "level":
            level, basis = target.level, "level as given"
            spot_side = None if level == spot else ("base_higher" if level > spot else "base_lower")
            if view.stated_direction and spot_side and spot_side != view.stated_direction:
                raise Unsupported(
                    "DIRECTION_CONFLICT",
                    f"The target {level:g} is on the other side of spot ({spot:g}) from the stated direction; "
                    "ask which is right.",
                )
            said = view.stated_direction or spot_side
        elif target.kind == "move":
            ref = spot if target.reference == "spot" else fwd
            sign = 1 if target.direction == "base_higher" else -1
            level = ref * (1 + sign * target.pct / 100.0)
            if level <= 0:
                raise Unsupported("BAD_TARGET", "The move does not give a positive target level.")
            basis, said = f"{target.pct:g}% from {target.reference}", target.direction
        else:  # direction only
            level, basis, said = None, "no target (direction only)", target.direction

        if level is not None:
            # As the agent does: an absolute level sets the direction against the FORWARD
            # (construction is forward-anchored); magnitude is measured off the forward.
            direction = "base_higher" if level >= fwd else "base_lower"
            magnitude = abs(level / fwd - 1.0) * 100.0
            direction_basis = "target_vs_forward"
            if said and said != direction:
                notices.append(Notice(
                    code="TARGET_BETWEEN_SPOT_AND_FORWARD", severity="warning",
                    message=(f"The target {level:g} lies between spot {spot:g} and the forward {fwd:g}. "
                             f"Options are built against the forward, so this is priced as a "
                             f"{'call' if direction == 'base_higher' else 'put'} on {view.pair}."),
                ))
        else:
            direction, magnitude, direction_basis = said, None, "stated"

        trade_view = TradeView(
            pair=view.pair, direction=direction, direction_conviction=view.conviction or "medium",
            horizon_days=horizon, magnitude_pct=magnitude, mode="recommend",
        )
        setup = market_setup(trade_view, ccy)
        ms = setup.market_state

        risk = inputs.risk
        if risk.capital is not None:
            capital, via = self._in_base(risk.capital, view.pair, "CAPITAL_CURRENCY", "capital")
            capital_source = "stated"
            assumptions.append(Assumption(
                field="risk.capital", source=sources.get("risk.capital", "host_inline"),
                statement=f"Linear-equivalent size: {capital:,.0f} {base}{via}, as the PM gave it.",
            ))
        else:
            default = _default_capital(view.pair)
            capital, via = self._in_base(default, view.pair, "CAPITAL_CURRENCY", "capital")
            capital_source = "default"
            shown = f"{default.amount:,.0f} {default.currency}" + (
                f" ({capital:,.0f} {base} at spot)" if default.currency != base else "")
            assumptions.append(Assumption(
                field="risk.capital", source="default",
                statement=(f"Linear-equivalent size: {shown}, MacroTool's default (the PM has not "
                           f"given one; they can change it). "
                           f"Every amount scales with it; the ranking does not."),
            ))

        target_rr = risk.target_rr
        target_rr_source = "default" if sources.get("risk.target_rr", "default") == "default" else "stated"
        if risk.loss_budget is not None:
            loss_budget_amount, _ = self._in_base(risk.loss_budget, view.pair, "LOSS_BUDGET_CURRENCY", "loss budget")
            if not magnitude:
                notices.append(Notice(code="LOSS_BUDGET_NEEDS_TARGET", severity="warning",
                                      message="A loss budget needs a target level away from the forward; ignored."))
            else:
                # The engine's budget is capital × stop distance and stop = move / R:R,
                # so a stated budget fixes the R:R exactly.
                target_rr = (magnitude / 100.0) * capital / loss_budget_amount
                target_rr_source = "loss_budget"
                assumptions.append(Assumption(
                    field="risk.loss_budget", source=sources.get("risk.loss_budget", "host_inline"),
                    statement=(f"Each structure is sized so its modelled loss at the stop is "
                               f"{loss_budget_amount:,.0f} {base}."),
                ))
        else:
            assumptions.append(Assumption(
                field="risk.target_rr", source=sources.get("risk.target_rr", "default"),
                statement=(f"Loss budget set from a reward:risk of {target_rr:g} to 1"
                           + (" (MacroTool's default; changed only if the PM asks)"
                              if target_rr_source == "default" else " (the PM's ratio)")
                           + f": the stop is 1/{target_rr:g} of the move to target, from the forward."),
            ))

        dist = risk.distribution
        sizing_spec, kelly_fallback = kelly_sizing_spec(
            risk.sizing_method, target_rr, risk.kelly_lambda, capital,
            dist.probs if dist else None, dist.levels if dist else None,
        )
        if kelly_fallback:
            notices.append(Notice(
                code="KELLY_NO_DISTRIBUTION", severity="warning",
                message=(f"Kelly sizing was chosen but no distribution was stated for {view.pair} "
                         f"expiring {view.expiry:%d-%b-%y}, so the trade is sized to a fixed loss."),
            ))
        if sources.get("objectives.pay_at_target") == "inferred" and inputs.objectives.pay_at_target:
            assumptions.append(Assumption(
                field="objectives.pay_at_target", source="inferred",
                statement=("Only structures that make money if spot finishes at the target: the PM said the move "
                           "ends around it. MacroTool's default in that case; the PM can turn it off."),
            ))
        assumptions.append(Assumption(
            field="risk.sizing_method", source=sources.get("risk.sizing_method", "default"),
            statement=("Sized by fractional Kelly on the stated distribution."
                       if sizing_spec is not None else "Sized to a fixed loss budget."),
        ))

        budget = frame = None
        if setup.target is not None and magnitude:
            budget = fixed_loss_budget(ms, setup.target, setup.is_call, target_rr, capital)
            obj = inputs.objectives
            frame = scenario_frame(ms, setup.target, PMPreferences(
                primary_objective=obj.primary_objective, trade_management=obj.trade_management,
                structure_constraint=obj.structure_constraint,
            ))  # D8: global weights only (no user)
        elif setup.target is not None:
            notices.append(Notice(code="TARGET_AT_FORWARD", severity="warning",
                                  message="The target equals the forward, so there is no move to size or score."))

        resolved_view = ResolvedView(
            pair=view.pair, direction=direction, direction_basis=direction_basis,
            target_level=setup.target, target_basis=basis, expiry=view.expiry, horizon_days=horizon,
            option_side="call" if setup.is_call else "put",
            direction_in_words=direction_in_words(view.pair, direction),
            settlement=settlement(view.pair),
        )
        market_fields = dict(
            today=today, market_data_date=data_date, spot=ms.spot, forward=ms.fwd, atm_vol_pct=ms.vol * 100.0,
            target_distance_sigma=ms.target_z_spot,
            carry_alignment="none" if ms.carry_regime == 0 else ("with" if ms.with_carry else "counter"),
            illustrative=self.market.ref.illustrative,
        )
        if self.market.ref.illustrative:
            notices.append(Notice(code="ILLUSTRATIVE_DATA", severity="warning",
                                  message=(f"Market data is an illustrative snapshot dated {data_date:%d %b %Y}, used as "
                                           f"today's market; it is not live. Time to expiry counts from today, "
                                           f"{today:%d %b %Y}.")))
        report_ccy, report_basis, engine_basis = self._currencies(view.pair, inputs.risk.report_currency, ms)
        if report_basis != "base" or engine_basis != "base":
            assumptions.append(Assumption(
                field="risk.report_currency", source=sources.get("risk.report_currency", "default"),
                statement=_currency_statement(view.pair, report_ccy, report_basis, engine_basis, ms.spot),
            ))
        return ResolvedTrade(
            inputs=inputs, pair=view.pair, base_ccy=base, trade_view=trade_view, setup=setup,
            capital=capital, capital_source=capital_source, target_rr=target_rr,
            target_rr_source=target_rr_source, budget=budget,
            sizing_spec=sizing_spec,
            kelly_fallback=kelly_fallback, frame=frame, resolved_view=resolved_view,
            market_fields=market_fields, assumptions=assumptions, notices=notices,
            report_ccy=report_ccy, report_basis=report_basis, engine_basis=engine_basis,
            capital_report=unit_amount(capital, ms.spot, report_basis),
        )

    @staticmethod
    def _currencies(pair: str, requested: str | None, ms) -> tuple[str, str, str]:
        """(report currency, its basis, the engine's P&L basis). Default report currency = the pair's P&L
        currency (its facts' pnl_currency, else the base)."""
        from analytics.pnl_currency import basis_of

        engine_basis = getattr(ms, "pnl_basis", "base")
        default = pair[3:6] if engine_basis == "quote" else pair[:3]
        ccy = requested or default
        try:
            return ccy, basis_of(ccy, pair), engine_basis
        except ValueError:
            raise Unsupported("REPORT_CURRENCY", f"Amounts can be shown in {pair[:3]} or {pair[3:6]}, not {ccy}.")

    def _in_base(self, money: Money, pair: str, code: str, what: str) -> tuple[float, str]:
        """An amount in the pair's base currency, converted at snapshot spot when the PM gave another
        currency: the pair's quote currency directly, anything else through a snapshot pair that links it
        to the base. Returns (amount, wording of the conversion, '' when none)."""
        base, quote = pair[:3], pair[3:]
        if money.currency == base:
            return money.amount, ""
        snap = self.market.snapshot.currencies
        for p in snap:
            ccy = self.market.snapshot.get(p)
            if p == base + money.currency:          # BASExxx quotes xxx per base
                amount, rate = money.amount / ccy.spot, f"{p} {ccy.spot:g}"
            elif p == money.currency + base:        # xxxBASE quotes base per xxx
                amount, rate = money.amount * ccy.spot, f"{p} {ccy.spot:g}"
            else:
                continue
            return amount, f" ({money.amount:,.0f} {money.currency} at {rate})"
        raise Unsupported(code, f"Give the {what} in {base} or {quote}; {money.currency} cannot be converted "
                                f"with this market snapshot.")

    def sizing_basis(self, trade: ResolvedTrade) -> SizingBasis:
        risk = trade.inputs.risk
        base = trade.report_ccy                      # every amount below is in the report currency
        capital = Money(amount=trade.capital_report, currency=base)
        given = risk.capital if risk.capital is not None and risk.capital.currency != base else None
        method = "kelly" if trade.sizing_spec is not None else "fixed_loss"
        # The budget is capital × stop distance, a fraction of capital: it converts at spot like the capital.
        budget = (Money(amount=unit_amount(trade.budget.loss_budget, trade.spot, trade.report_basis), currency=base)
                  if method == "fixed_loss" and trade.budget is not None else None)
        cap_words = f"{trade.capital_report:,.0f} {base}" + (
            f" ({given.amount:,.0f} {given.currency} converted at spot)" if given else "") + (
            " (MacroTool's default; the PM can give their own)" if trade.capital_source == "default" else "")
        from v2.service.rounding import level_decimals

        if method == "kelly":
            how = f"fractional Kelly (λ {risk.kelly_lambda:g}) on the stated distribution"
        elif budget is not None:
            how = f"a loss budget of {budget.amount:,.0f} {base} per structure"
            if trade.target_rr_source == "loss_budget":
                how += ", as the PM gave it"
            else:
                how += (f", set for {_ratio(trade.target_rr)} reward to risk on a forward: its gain on the move to "
                        f"the target against its loss at the stop, {trade.budget.stop_price:.{level_decimals(trade.pair)}f}")
                how += (" (MacroTool's default; the PM can ask for a different ratio)"
                        if trade.target_rr_source == "default" else " (the PM's ratio)")
                how += (". This is the sizing ratio, not a structure's own reward to risk at the target "
                        "(rr_at_target)")
        else:
            how = "no loss budget (no target away from the forward), so structures are unsized"
        fixed = method == "fixed_loss" and budget is not None
        return SizingBasis(
            capital=capital, capital_source=trade.capital_source, capital_as_given=given, method=method,
            report_currency=trade.report_ccy,
            currency_note=(_currency_statement(trade.pair, trade.report_ccy, trade.report_basis, trade.engine_basis,
                                               trade.spot)
                           if trade.report_basis != "base" or trade.engine_basis != "base" else None),
            loss_budget=budget, reward_to_risk=trade.target_rr if fixed else None,
            reward_to_risk_source=trade.target_rr_source if fixed else None,
            stop_level=trade.budget.stop_price if fixed else None,
            statement=(f"Sized on a linear-equivalent size of {cap_words}: {how}." if method == "fixed_loss"
                       else f"Sized on a bankroll of {cap_words}: {how}."),
        )

    def market_evidence(self, trade: ResolvedTrade, stamp: Stamp) -> MarketEvidence:
        return MarketEvidence(
            evidence_id="mk-" + _digest(stamp.pricing_key, self.bundle.version, engine_version())[:12],
            context_id=stamp.context_id, context_version=stamp.context_version, pricing_key=stamp.pricing_key,
            **trade.market_fields,
        )

    # -------------------------------------------------------------------- price

    def price(self, trade: ResolvedTrade, spec: StructureSpec, stamp: Stamp
              ) -> tuple[StructureEvidence, dict[str, CellPnl] | None, list[Notice]]:
        """Price one structure. Raises Unsupported if it cannot be priced for this view."""
        with pinned_config(self.bundle):
            scored, notices = self._price_requested(trade, spec, origin="requested")
            ev = self._evidence(trade, scored, stamp)
            cells = self._cell_pnl(trade, scored) if scored.scenario is not None else None
            return ev, cells, notices

    def _price_requested(self, trade: ResolvedTrade, spec: StructureSpec, origin: str) -> tuple[_Scored, list[Notice]]:
        from knowledge_engine.preference_policy import preference_exclusion_reason
        from agentic.price_structure import PricedStructure, PricingUnavailable
        from v2.engine.pack_steps import price_request, variant_dict
        from knowledge_engine.tail_policy import assign_variant_tails, resolved_tail_constraint, tail_exclusion_reason

        try:
            read = read_structure(spec)
        except StructureNotSupported as e:
            raise Unsupported(e.code, e.message) from e
        ms, b = trade.setup.market_state, trade.budget
        notices: list[Notice] = []
        payout = _payout_currency(trade, spec, read.request.family, notices)
        result = price_request(
            read.request, ms, is_call=trade.is_call, target=trade.setup.target,
            stop_price=b.stop_price if b else None, loss_budget=b.loss_budget if b else None,
            linear_notional=trade.capital, smile=trade.setup.surface, sizing_spec=trade.sizing_spec,
            structure_constraint=trade.inputs.objectives.structure_constraint,
            payout_ccy="quote" if payout == trade.quote_ccy else None,
        )
        if isinstance(result, PricingUnavailable):
            raise Unsupported(_unavailable_code(result.detail, result.warnings), result.detail)
        if not isinstance(result, PricedStructure):  # pragma: no cover - parse already done
            raise Unsupported("UNSUPPORTED_STRUCTURE", "The structure could not be priced.")

        variant = result.variant
        assign_variant_tails(read.request.family, variant, trade.is_call, construction=variant_dict(read.request))
        from v2.engine import explain
        label = spec.label or explain.named(read.request.family, read.request.canonical)
        if payout == trade.quote_ccy and not spec.label:
            label += f" paying {payout}"
        tails = resolved_tail_constraint(trade.inputs.objectives.tail_constraint, trade.direction)
        tail_reason = tail_exclusion_reason(variant, tails, trade.direction)
        if tail_reason:
            notices.append(Notice(code="CONFLICTS_WITH_TAIL_CONSTRAINT", severity="warning",
                                  message=f"{label}: {tail_reason}. Priced for inspection; the engine would not recommend it."))
        part_reason = participation_exclusion_reason(trade, read.request.family, variant)
        if part_reason:
            notices.append(Notice(code="CONFLICTS_WITH_OVERSHOOT_PREFERENCE", severity="warning",
                                  message=f"{label}: {part_reason}. Priced for inspection; the engine would not "
                                          "recommend it."))
        keep_reason = giveback_exclusion_reason(trade, read.request.family, variant)
        if keep_reason:
            notices.append(Notice(code="CONFLICTS_WITH_KEEP_GAINS_PREFERENCE", severity="warning",
                                  message=f"{label}: {keep_reason}. Priced for inspection; the engine would not "
                                          "recommend it."))
        target_reason = target_precision_exclusion_reason(trade, read.request.family, variant)
        if target_reason:
            notices.append(Notice(code="CONFLICTS_WITH_TARGET_PREFERENCE", severity="warning",
                                  message=f"{label}: {target_reason}. Priced for inspection; the engine would not "
                                          "recommend it."))
        pref_reason = preference_exclusion_reason(read.request.family, variant,
                                                  trade.inputs.objectives.structure_constraint)
        if pref_reason:
            notices.append(Notice(code="CONFLICTS_WITH_STRUCTURE_CONSTRAINT", severity="warning",
                                  message=f"{label}: {pref_reason}."))

        notional, basis = _notional(variant, spec, trade)
        scenario = self._score(trade, read.request.family, variant) if trade.frame is not None else None
        return _Scored(origin, read.request.family, label, variant, result.priced_structure, read,
                       read.slot_roles, read.read_as, notional, basis, scenario, spec), notices

    def _score(self, trade: ResolvedTrade, family: str, variant):
        from analytics.scenario_pricer import price_scenarios
        from agentic.scenario_comparison import ScenarioEvidence, validate_evidence
        from knowledge_engine.scenario_scorer import score_structure

        rows = price_scenarios(variant, family, trade.frame.scenarios, trade.frame.trade_inputs,
                               trade.is_call, surface=trade.setup.surface)
        evidence = ScenarioEvidence(tuple(rows), score_structure(rows, trade.frame.weighter.weights))
        validate_evidence(evidence)
        return evidence

    # ------------------------------------------------------------------ compare

    def compare(self, trade: ResolvedTrade, specs: tuple[StructureSpec, ...], *, include_vanilla: bool,
                engine_alternatives: int, stamp: Stamp, per_family: int = 1, families: tuple[str, ...] = ()):
        """Returns (ScenarioSet, [CandidateResult], [Exclusion], alternatives_basis, [Notice])."""
        if trade.frame is None:
            raise Unsupported("TARGET_REQUIRED",
                              "Comparing structures needs a target level away from the forward: "
                              "the scenarios are built around it.")
        return self.compare_with_specs(trade, specs, include_vanilla=include_vanilla,
                                       engine_alternatives=engine_alternatives, stamp=stamp,
                                       per_family=per_family, families=families)[:5]

    def compare_with_specs(self, trade: ResolvedTrade, specs: tuple[StructureSpec, ...], *, include_vanilla: bool,
                           engine_alternatives: int, stamp: Stamp, per_family: int = 1,
                           families: tuple[str, ...] = ()):
        """As ``compare``, plus {evidence_id: StructureSpec} for the requested candidates."""
        if trade.frame is None:
            raise Unsupported("TARGET_REQUIRED",
                              "Comparing structures needs a target level away from the forward: "
                              "the scenarios are built around it.")
        with pinned_config(self.bundle):
            return self._compare(trade, specs, include_vanilla, engine_alternatives, stamp, per_family, families)

    def _compare(self, trade, specs, include_vanilla, n_alt, stamp, per_family=1, families=()):
        notices: list[Notice] = []
        exclusions: list[Exclusion] = []
        scored: list[_Scored] = []
        for spec in specs:
            try:
                s, extra = self._price_requested(trade, spec, origin="requested")
                scored.append(s)
                notices.extend(extra)
            except Unsupported as e:
                name = spec.label or spec.family or spec.grammar or "structure"
                notices.append(Notice(code=e.code, severity="error", message=f"{name}: {e.message}"))
                exclusions.append(Exclusion(family=engine_family(spec.family) or "requested", reason_code=_exclusion_code(e.code),
                                            reason=e.message))

        if include_vanilla:
            vanillas, filtered = self._vanilla_reference(trade)
            if vanillas:
                scored.extend(vanillas)
            elif filtered:
                notices.append(Notice(code="NO_VANILLA_REFERENCE", message=(
                    "No vanilla makes money at the target once its premium is counted, so none is shown "
                    "(the PM's 'make money at the target' preference).")))
            else:
                notices.append(Notice(code="NO_VANILLA_REFERENCE", message="No vanilla could be priced for this view."))

        basis = None
        if n_alt:
            from v2.engine.structures import supported_families
            unknown = [f for f in families if public_family(engine_family(f)) not in supported_families()]
            families = tuple(engine_family(f) for f in families)
            if unknown:
                notices.append(Notice(code="UNKNOWN_FAMILY", severity="warning", message=(
                    f"Not a MacroTool family: {', '.join(unknown)}. Supported: {', '.join(supported_families())}.")))
            alts, alt_exclusions, widened = self._alternatives(trade, n_alt, skip_vanilla=include_vanilla,
                                                               per_family=per_family, families=tuple(families))
            scored.extend(alts)
            exclusions.extend(alt_exclusions)
            if alts:
                from v2.engine.explain import family_name
                scope = (f"from {', '.join(family_name(f) for f in families)} only, " if families else "")
                each = "best construction of each family" if per_family == 1 else \
                    f"up to {per_family} constructions of each family, best first"
                basis = (f"The engine's {len(alts)} highest-scoring supported "
                         f"{'structure' if len(alts) == 1 else 'structures'} for this view by scenario-weighted "
                         f"P&L, {scope}{each}, after your structure and tail preferences.")
                if widened:
                    from v2.engine.explain import family_name as _fn
                    names = ", ".join(_fn(f) for f in widened)
                    basis += f" Few types qualify, so more constructions of {names} are shown to fill the list."
                    prefs, pm = _active_preferences(trade), _preference_exclusions(alt_exclusions)
                    notices.append(Notice(code="NARROW_CHOICE", severity="warning", message=(
                        "Only a few types of structure qualify for this view"
                        + (f" under the PM's preferences ({prefs})" if prefs else "")
                        + (f"; they ruled out: {pm}" if pm else "")
                        + f". To fill the list MacroTool shows more constructions of {names}. Tell the PM this "
                          "is why several of the same type appear, and which preference narrowed it, so they can "
                          "relax it if they want a wider choice.")))
            else:
                pm = _preference_exclusions(exclusions)
                notices.append(Notice(code="NO_ALTERNATIVES", message=(
                    "The engine found no eligible alternative for this view"
                    + (f". The PM's preferences ruled out: {pm}." if pm else "."))))

        scored = _dedupe(scored)
        if not scored and (include_vanilla or n_alt):
            pm = _preference_exclusions(exclusions)
            prefs = _active_preferences(trade)
            if prefs:
                notices.append(Notice(code="PREFERENCES_LEAVE_NOTHING", severity="warning", message=(
                    f"Nothing meets all of the PM's preferences for this view ({prefs})"
                    + (f"; they ruled out: {pm}" if pm else "")
                    + ". Say so plainly, name which preference removes what, and ask the PM which one to relax. "
                      "Do not suggest a structure MacroTool has not priced.")))
        origin_order = {"requested": 0, "vanilla_reference": 1, "engine_alternative": 2}
        scored.sort(key=lambda s: (s.score_ccy is None, -(s.score_ccy or 0.0), origin_order[s.origin], s.label))
        if any(s.score_ccy is None for s in scored):
            notices.append(Notice(code="UNSIZED_CANDIDATE",
                                  message="A candidate could not be sized, so it is ranked last."))

        from knowledge_engine.scenario_scorer import driver_contribs
        from v2.engine import explain

        scenario_set = self._scenario_set(trade, stamp)
        from knowledge_engine.scenario_scorer import CELL_COL_LABELS

        # The engine names contributors with its own labels; key them to cells, then use V2's labels.
        cell_ids = {f"{CELL_COL_LABELS.get(c.column, c.column)} · {c.row}": c.cell_id for c in scenario_set.cells}
        v2_labels = {c.cell_id: c.label for c in scenario_set.cells}
        standing = explain.standings([s.score_ccy for s in scored])
        budget = trade.budget.loss_budget if (trade.budget is not None and trade.sizing_spec is None) else None
        risk = explain.equal_risk([dict(
            score_pct=s.scenario.score.score_pct if s.scenario else None,
            worst_pct=min((c.pnl_pct for c in s.scenario.score.cells), default=None) if s.scenario else None,
            notional=s.notional, capped=s.notional_basis == "capped", budget=budget,
        ) for s in scored])
        candidates, spec_by_id = [], {}
        evidence = [self._evidence(trade, s, stamp) for s in scored]
        quiet = explain.quietest_ranks([None if (e.daily_pnl_vol is None or e.daily_pnl_vol.amount is None)
                                        else e.daily_pnl_vol.amount.amount for e in evidence])
        for rank, (s, ev) in enumerate(zip(scored, evidence), 1):
            if s.spec is not None:
                spec_by_id[ev.evidence_id] = s.spec
            pos, neg = self._attribution(s, cell_ids, v2_labels)
            candidates.append(CandidateResult(
                structure=ev, pnl_by_cell=self._cell_pnl(trade, s), origin=s.origin, rank=rank,
                contributors=pos, detractors=neg,
                standing=standing[rank - 1], drivers=explain.driver_roles(driver_contribs(s.scenario.score)),
                quietest_rank=quiet[rank - 1],
                **risk[rank - 1],
            ))
        exclusions = [e.model_copy(update={"family": public_family(e.family), "family_name": _family_name(e.family)})
                      for e in exclusions]
        return scenario_set, candidates, exclusions, basis, notices, spec_by_id

    def scenario_lens(self, trade: ResolvedTrade) -> ScenarioLens | None:
        """The weighting context that fired for this view, in words (no weights)."""
        from knowledge_engine.scenario_weighter import get_context_commentary
        from v2.engine import explain

        if trade.frame is None:
            return None
        w = trade.frame.weighter
        fired = w.base_fired
        with pinned_config(self.bundle):
            text = get_context_commentary(fired.id) if fired else explain.no_context()
        return ScenarioLens(
            name=explain.context_name(fired.id) if fired else explain.no_context()["name"],
            adjusted_for=tuple(explain.context_name(o.id) for o in w.overlay_fired),
            market_behavior=text.get("market_behavior") or None,
            trade_guidance=text.get("trade_guidance") or None,
            market_state=explain.market_state_sentences(trade.setup.market_state),
            driver_meanings=explain.driver_meanings(), note=explain.lens_note(),
        )

    def _vanilla_options(self, trade: ResolvedTrade) -> list:
        """Every vanilla strike on the engine's ladder (ATMF … 10Δ, the 25Δ and 15Δ included), priced and scored on
        the shared scenarios: [(variant, ScenarioEvidence)]. The app's curated menu leaves 25Δ and 15Δ unranked
        ("ranked": false in structure_variants.json); V2 ranks them (founder, 2026-12-17: a 15Δ that beat the 20Δ
        never appeared in MacroTool's own list). The shared file is not changed."""
        from analytics.structure_pricer import price_variants

        b = trade.budget

        def build():
            ladder = vanilla_ladder()
            variants = price_variants(
                trade.setup.market_state, "vanilla", target=trade.setup.target, is_call=trade.is_call,
                stop_price=b.stop_price, loss_budget=b.loss_budget, linear_notional=trade.capital,
                sizing_spec=trade.sizing_spec, smile=trade.setup.surface, warnings=[],
                structure_constraint=trade.inputs.objectives.structure_constraint, variants_override=ladder,
            )
            return [(v, self._score(trade, "vanilla", v)) for v in variants]

        return _cached(trade, "vanilla", build)

    def _vanilla_reference(self, trade: ResolvedTrade) -> tuple[list[_Scored], bool]:
        """The VANILLAS_SHOWN best-scoring vanillas on the full strike ladder, best first, and whether the PM's
        target-precision preference removed every one."""
        kept, filtered = [], False
        for v, scenario in self._vanilla_options(trade):
            if target_precision_exclusion_reason(trade, "vanilla", v):
                filtered = True
                continue
            s = self._engine_built(trade, "vanilla", v, None, "vanilla_reference", scenario)
            if s.score_ccy is not None:
                kept.append(s)
        kept.sort(key=lambda s: -s.score_ccy)
        return kept[:VANILLAS_SHOWN], filtered and not kept

    def _engine_built(self, trade, family, variant, legs_struct, origin, scenario) -> _Scored:
        from knowledge_engine.tail_policy import assign_variant_tails

        assign_variant_tails(family, variant, trade.is_call)
        notional, basis = _notional(variant, None, trade)
        from v2.engine.structures import FAMILY_SLOTS
        roles = FAMILY_SLOTS.get(family, ())
        return _Scored(origin, family, engine_label(family, variant, trade.pair), variant,
                       legs_struct or getattr(variant, "product_price", None), None, roles,
                       tuple(f"engine construction: {variant.variant_label}" for _ in roles),
                       notional, basis, scenario)

    def _alternatives(self, trade: ResolvedTrade, n: int, *, skip_vanilla: bool, per_family: int = 1,
                      families: tuple[str, ...] = ()):
        from knowledge_engine.comparator import PMPreferences, build_comparator_inputs
        from knowledge_engine.preference_policy import preference_exclusion_reason
        from agentic.scenario_comparison import ScenarioEvidence
        from knowledge_engine.structure_scorer import score_structures
        from v2.engine.pack_steps import gate_failures
        from knowledge_engine.tail_policy import assign_variant_tails, resolved_tail_constraint, tail_exclusion_reason

        ms, obj, b = trade.setup.market_state, trade.inputs.objectives, trade.budget

        def build():
            selector = score_structures(ms, structure_constraint=obj.structure_constraint)
            return selector, build_comparator_inputs(
                ms, selector, target=trade.setup.target, is_call=trade.is_call,
                stop_price=b.stop_price, loss_budget=b.loss_budget, linear_notional=trade.capital,
                sizing_spec=trade.sizing_spec, smile=trade.setup.surface,
                preferences=PMPreferences(primary_objective=obj.primary_objective,
                                          trade_management=obj.trade_management,
                                          structure_constraint=obj.structure_constraint),
            )

        selector, inputs = _cached(trade, "alternatives", build)
        if inputs.weights != trade.frame.weighter.weights or \
                [s["id"] for s in inputs.scenarios] != [s["id"] for s in trade.frame.scenarios]:
            raise Unsupported("SCENARIO_MISMATCH", "Engine alternatives were not scored on the shared scenarios.")

        tails = resolved_tail_constraint(obj.tail_constraint, trade.direction)
        exclusions = [Exclusion(family=f, reason_code=code, reason=_gate_text(code, f, ms))
                      for f, code in sorted(gate_failures(ms, obj.structure_constraint).items())]
        pools: dict[str, list[_Scored]] = {}
        for item in selector.shortlist:
            family = item.structure_id
            if families and family not in families:
                continue
            if family == "vanilla":
                # The full strike ladder, not the curated menu (see _vanilla_options).
                priced = self._vanilla_options(trade)
            else:
                priced = [(e.variant, ScenarioEvidence(tuple(e.rows), e.pm_score))
                          for e in (inputs.variant_evaluations_by_structure.get(family) or [])]
            if not priced:
                exclusions.append(Exclusion(family=family, reason_code="pricing_failed",
                                            reason="No construction of this family could be priced for this view."))
                continue
            kept, why = [], None
            for variant, scenario in priced:
                reason = preference_exclusion_reason(family, variant, obj.structure_constraint)
                if reason:
                    why = why or ("pm_structure_constraint", reason)
                    continue
                reason = giveback_exclusion_reason(trade, family, variant)
                if reason:
                    why = why or ("pm_keep_gains", reason)
                    continue
                assign_variant_tails(family, variant, trade.is_call)
                reason = tail_exclusion_reason(variant, tails, trade.direction)
                if reason:
                    why = why or ("pm_tail_constraint", reason)
                    continue
                reason = participation_exclusion_reason(trade, family, variant)
                if reason:
                    why = why or ("pm_overshoot_participation", reason)
                    continue
                reason = target_precision_exclusion_reason(trade, family, variant)
                if reason:
                    why = why or ("pm_target_precision", reason)
                    continue
                kept.append((variant, scenario))
            if not kept:
                code, reason = why
                exclusions.append(Exclusion(family=family, reason_code=code, reason=reason))
                continue
            options = [self._engine_built(trade, family, v, None, "engine_alternative", sc) for v, sc in kept]
            options.sort(key=lambda s: (s.score_ccy is not None, s.score_ccy or 0.0), reverse=True)
            if family == "vanilla" and skip_vanilla:
                options = options[VANILLAS_SHOWN:]   # the best ones are already shown as the vanilla reference
            pools[family] = options

        def order(rows):
            return sorted(rows, key=lambda s: (s.score_ccy is None, -(s.score_ccy or 0.0), s.family))

        primary = [o for f, opts in pools.items() if not (f == "vanilla" and skip_vanilla) for o in opts[:per_family]]
        best = order(primary)[:n]
        widened: tuple[str, ...] = ()
        if not families and len(best) < n and _preference_exclusions(exclusions):
            # The PM's preferences removed whole types and too few are left: show more constructions of those that
            # survive rather than a short list, and say which preference did it (founder, 2026-12-17; case 010 came
            # down to two vanillas). A view where few types are eligible anyway is left as it is.
            shown = {id(o) for o in best}
            spare = order([o for f, opts in pools.items() for o in
                           (opts if (f == "vanilla" and skip_vanilla) else opts[per_family:]) if id(o) not in shown])
            extra = spare[:n - len(best)]
            if extra:
                best = order(best + extra)
                widened = tuple(dict.fromkeys(o.family for o in extra))
        return best, exclusions, widened

    # ----------------------------------------------------------------- evidence

    def _scenario_set(self, trade: ResolvedTrade, stamp: Stamp) -> ScenarioSet:
        from v2.engine import explain

        weights = trade.frame.weighter.weights
        cells = []
        for sc in trade.frame.scenarios:
            if sc["id"] not in weights:
                continue
            d = sc["derived"]
            cells.append(ScenarioCell(
                cell_id=sc["id"], row=sc["row"], column=sc["col"],
                label=explain.cell_label(sc["row"], sc["col"]),
                time_fraction=min(1.0, max(0.0, sc["time_fraction"])),
                spot=d["scenario_spot"], forward=d["scenario_fwd"],
                vol_shocks_pct=tuple(x * 100.0 for x in (sc.get("vol_shifts") or ())),
            ))
        rows, cols, sigma_note = explain.scenario_meanings({c.row for c in cells}, {c.column for c in cells})
        return ScenarioSet(
            evidence_id="sc-" + _digest(stamp.pricing_key, self.bundle.version, engine_version())[:12],
            context_id=stamp.context_id, context_version=stamp.context_version, pricing_key=stamp.pricing_key,
            cells=tuple(cells), row_meanings=rows, column_meanings=cols, sigma_note=sigma_note,
        )

    def _cell_pnl(self, trade: ResolvedTrade, s: _Scored) -> dict[str, CellPnl]:
        """Each cell's P&L in the report currency: the mark converts at the cell's own spot, the premium
        (paid today) at today's spot."""
        out = {}
        spots = {sc["id"]: sc["derived"]["scenario_spot"] for sc in trade.frame.scenarios}
        prem, k_ref = s.variant.net_premium_pct, _k_ref(s.variant)
        for cell in s.scenario.score.cells:
            pnl = _rep_pnl(trade, cell.pnl_pct, prem, spots[cell.scenario_id])
            amount = None if s.notional is None else _rep_money(trade, pnl, s.notional)
            out[cell.scenario_id] = CellPnl(pct=_rep_pct(trade, pnl, k_ref), amount=amount)
        return out

    def _attribution(self, s: _Scored, cell_ids: dict[str, str] | None = None,
                     labels: dict[str, str] | None = None):
        from agentic.scenario_comparison import public_attribution

        drivers = public_attribution(s.scenario)
        cell_ids, labels = cell_ids or {}, labels or {}

        def shares(rows):
            def cid(r):
                return cell_ids.get(r["scenario"])
            return tuple(ContributionShare(scenario=labels.get(cid(r), r["scenario"]), cell_id=cid(r))
                         for r in rows if r[_SHARE] is not None)
        return shares(drivers["contributors"]), shares(drivers["detractors"])

    def _evidence(self, trade: ResolvedTrade, s: _Scored, stamp: Stamp) -> StructureEvidence:
        from knowledge_engine.payoff_profile import payoff_profile, render_payoff
        from v2.service.rounding import level_decimals

        v, n = s.variant, s.notional
        legs = _legs(s, trade)
        k_ref = _k_ref(v)

        def money(pct_fraction):
            """An amount in the report currency from a fraction already on the report basis."""
            return None if (n is None or pct_fraction is None) else _rep_money(trade, pct_fraction, n)

        target = trade.setup.target
        payoff = (None if v.payoff_at_target_pct is None or target is None
                  else _rep_value(trade, v.payoff_at_target_pct, target))
        econ_pnl = getattr(v.economics, "target_net_pnl_pct", None)
        target_pnl = (None if econ_pnl is None or target is None
                      else _rep_pnl(trade, econ_pnl, v.net_premium_pct, target))

        profile = payoff_profile(
            s.family,
            [(l.ratio if l.side == "long" else -l.ratio, l.strike, l.option_type.endswith("call"))
             for l in legs if l.strike is not None and not l.option_type.startswith("digital")],
            net_premium_pct=v.net_premium_pct, is_zero_cost=v.is_zero_cost, is_call=trade.is_call,
            strikes=list(v.strikes), barrier=v.barrier, payout_ccy=v.payout_ccy,
        )
        econ = v.economics
        status = getattr(econ, "contractual_loss_status", "unknown")
        bound = getattr(econ, "contractual_max_loss_pct", None)
        if status == "unknown" and (v.lower_spot_tail or v.higher_spot_tail):
            status = "unbounded"   # an open tail (read from the legs) means the loss has no contractual limit
        breakevens = _report_breakevens(trade, s)
        evidence_id = "ev-" + _digest(stamp.pricing_key, self.bundle.version, engine_version(), s.origin,
                                      s.family, s.label, list(v.strikes), v.barrier, n)[:12]
        return StructureEvidence(
            evidence_id=evidence_id, context_id=stamp.context_id, context_version=stamp.context_version,
            pricing_key=stamp.pricing_key,
            family=public_family(s.family),
            family_name=(" ".join(tidy_label(s.label, level_decimals(trade.pair)).split()[:2]) if s.family == "ratio_spread"
                         else _family_name(s.family)),   # "1x3 spread", whichever route named it
            label=tidy_label(s.label, level_decimals(trade.pair)), legs=legs, barrier=v.barrier,
            premium=money(v.net_premium_pct), premium_pct=_rep_pct(trade, v.net_premium_pct, k_ref),
            quoted_premium_pct=s.spec.quoted_premium_pct if s.spec else None,
            is_zero_cost=v.is_zero_cost,
            notional=None if n is None else Money(amount=n * notional_unit(k_ref, trade.report_basis),
                                                  currency=trade.report_ccy),
            currency_note=_structure_currency_note(trade, s, legs),
            payout_currency=((trade.quote_ccy if v.payout_ccy == "quote" else trade.base_ccy)
                             if s.family == "european_digital" else None),
            notional_basis=s.notional_basis,
            sizing_note=_sizing_note(s, trade),
            kelly_f_star=v.kelly_fraction,
            kelly_risk_pct=None if v.kelly_fraction is None else v.kelly_fraction * v.max_loss_pct * 100.0,
            payoff_summary=(render_payoff(profile, indent="").removeprefix("PAYOFF: ")
                            .replace("quote-ccy", trade.quote_ccy).replace("base-ccy", trade.base_ccy)
                            if profile is not None else "Payoff geometry unavailable for this structure."),
            breakevens=breakevens,
            payoff_at_target_pct=None if payoff is None else _rep_pct(trade, payoff, k_ref),
            target_pnl=money(target_pnl),
            rr_at_target=(v.rr_at_target if trade.report_basis == trade.engine_basis or payoff is None
                          else net_rr_at_target(payoff, v.net_premium_pct, v.is_zero_cost)),
            max_loss=money(bound) if status == "bounded" and bound is not None and math.isfinite(bound) else None,
            max_loss_basis="contractual" if status == "bounded" and bound is not None else (
                "unbounded" if status == "unbounded" else "unknown"),
            can_lose_beyond_premium=v.can_lose_beyond_premium,
            lower_spot_tail=v.lower_spot_tail, higher_spot_tail=v.higher_spot_tail,
            daily_pnl_vol=self._daily_pnl_vol(trade, s),
        )

    def _daily_pnl_vol(self, trade: ResolvedTrade, s: _Scored) -> DailyPnlVol | None:
        d = daily_pnl_vol_per_unit(self.market.ref.snapshot_id, trade, s.family, s.variant)
        if d is None:
            return None
        n, k_ref = s.notional, _k_ref(s.variant)
        peak_days = max(d.profile, key=lambda p: p[1])[0]
        return DailyPnlVol(
            pct=_rep_pct(trade, d.daily_vol_pct, k_ref),
            amount=None if n is None else _rep_money(trade, d.daily_vol_pct, n),
            peak_pct=_rep_pct(trade, d.peak_daily_vol_pct, k_ref),
            peak=None if n is None else _rep_money(trade, d.peak_daily_vol_pct, n),
            peak_business_days_to_expiry=peak_days, business_days=d.n_business_days, basis=DAILY_VOL_BASIS,
        )


# --- helpers -----------------------------------------------------------------


def vanilla_ladder() -> list[dict]:
    """Every vanilla strike in the shared catalog, the ones the app leaves unranked included (see
    EngineFacade._vanilla_options). Parity tests swap in the app's curated menu to compare like for like."""
    from analytics.structure_pricer import _load_variants

    return [{k: v for k, v in entry.items() if k != "ranked"} for entry in _load_variants()["vanilla"]]


def engine_label(family: str, variant, pair: str) -> str:
    """'1x2 spread 25Δ / 10Δ' — the desk name and the catalog construction. The butterfly's wing is derived
    (K3 = 2·K2 − K1), so its catalog label says 'wing': show the wing strike instead (case 004)."""
    from v2.engine.explain import family_name
    from v2.service.rounding import level_decimals

    label = variant.variant_label
    if family == "1x2x1_spread" and label.endswith("/ wing") and len(variant.strikes) >= 3:
        label = label[: -len("wing")] + f"{variant.strikes[2]:.{level_decimals(pair)}f}"
    return f"{family_name(family)} {label}"


def direction_in_words(pair: str, direction: str) -> str:
    """'USDBRL lower: BRL stronger, USD weaker' — the direction in both currencies, so a PM who named one
    currency ('$BRL down') can check it was read the right way round."""
    base, quote = pair[:3], pair[3:6]
    up = direction == "base_higher"
    return (f"{pair} {'higher' if up else 'lower'}: {quote if not up else base} stronger, "
            f"{base if not up else quote} weaker")


def settlement(pair: str) -> str:
    """'ndf' for a non-deliverable pair (its facts file says instrument_type NDF), 'cash_settled' for one settled
    in cash without being an NDF (crypto), else 'deliverable'."""
    from knowledge_engine.loader import load_convention_facts

    try:
        facts = load_convention_facts(pair)
    except Exception:  # noqa: BLE001 — a pair without a facts file is priced as deliverable
        return "deliverable"
    kind = str(facts.get("instrument_type", "")).upper()
    if kind == "NDF" or "ndf" in facts:
        return "ndf"
    return "cash_settled" if kind == "CASH-SETTLED" else "deliverable"


def carry_direction(forward: float, spot: float) -> str | None:
    """The side that earns the carry: forward above spot → the quote currency yields more → base_lower;
    below → base_higher (CLAUDE.md, with_carry). None when the forward equals spot (no carry to earn)."""
    if forward > spot:
        return "base_lower"
    if forward < spot:
        return "base_higher"
    return None

_SHARE = "signed_share_of_total_absolute_contribution"

# ------------------------------------------------------------ overshoot participation

# How far past the target the expiry payoff is checked, in σ√T, and how finely.
PARTICIPATION_REACH_SIGMA = 3.0
PARTICIPATION_STEPS = 12


def participates_beyond(payoff, target: float, sigma_sqrt_t: float, is_call: bool) -> bool:
    """True when the expiry payoff (per notional) never falls from the target outward, in the view's
    direction, and is still rising at the far end (PARTICIPATION_REACH_SIGMA past the target).
    Fails: 1x2 / 1x1.5 (fall past the short strike), knock-outs and digitals (drop or flat), capped
    spreads (flat). Passes: vanillas, risk reversals — anything net long beyond its last strike."""
    import numpy as np

    sign = 1.0 if is_call else -1.0
    steps = np.linspace(0.0, PARTICIPATION_REACH_SIGMA, PARTICIPATION_STEPS + 1)
    spots = target * np.exp(sign * steps * sigma_sqrt_t)
    base = np.asarray(payoff(spots), dtype=float)
    eps = 1e-9

    def rising(values) -> bool:
        diffs = np.diff(values)
        return bool((diffs >= -eps).all() and diffs[-1] > eps)

    # Both currencies: a capped put spread pays a fixed quote-ccy amount, which "grows" in base-ccy terms only
    # because spot fell (K1−K2)/S; a base-ccy digital is flat in base but grows in quote. Neither participates.
    return rising(base) and rising(base * spots)


def participation_exclusion_reason(trade: ResolvedTrade, family: str, variant) -> str | None:
    """Why a construction fails the PM's 'participate past the target' preference (None = keeps it,
    or the preference is off). A payoff the bridge can't build is kept, not guessed at."""
    if not trade.inputs.objectives.participate_beyond_target or trade.setup.target is None:
        return None
    from analytics.payoffs import base_ccy_payoff_for_trade_rec

    ms = trade.setup.market_state
    try:
        payoff = base_ccy_payoff_for_trade_rec(
            family, strikes=list(variant.strikes), barrier=variant.barrier, is_call=trade.is_call,
            entry_spot=ms.spot, wing_ratio=getattr(variant, "wing_ratio", None),
            resolved_contract=getattr(variant, "resolved_contract", None))
        ok = participates_beyond(payoff, trade.setup.target, ms.vol * ms.T ** 0.5, trade.is_call)
    except Exception:  # noqa: BLE001 — an unbuildable payoff is not evidence against the structure
        return None
    if ok:
        return None
    side = "rises" if trade.is_call else "falls"
    return f"its payoff stops growing, or shrinks, if spot {side} well past your target"


# ------------------------------------------------------------------ target precision


def payoff_at_target(trade: ResolvedTrade, family: str, variant) -> float | None:
    """Gross expiry payoff per notional at the target, premium excluded, from the payoff bridge (the same
    one the overshoot check uses; it counts short legs). None when the bridge can't build this payoff."""
    from analytics.payoffs import base_ccy_payoff_for_trade_rec

    ms = trade.setup.market_state
    try:
        payoff = base_ccy_payoff_for_trade_rec(
            family, strikes=list(variant.strikes), barrier=variant.barrier, is_call=trade.is_call,
            entry_spot=ms.spot, wing_ratio=getattr(variant, "wing_ratio", None),
            resolved_contract=getattr(variant, "resolved_contract", None))
        import numpy as np

        value = float(np.asarray(payoff(np.array([trade.setup.target])), dtype=float)[0])
    except Exception:  # noqa: BLE001 — an unbuildable payoff is not evidence against the structure
        return None
    return value if math.isfinite(value) else None


def target_precision_exclusion_reason(trade: ResolvedTrade, family: str, variant) -> str | None:
    """Why a construction fails the PM's 'must make money at the target' preference (None = keeps it, or the
    preference is off). Two tests, both at the target at expiry:
    1. the structure itself pays there (gross payoff > 0) — founder 2026-12-03: a net credit kept while the
       options expire worthless does not count as making money at the target;
    2. the engine's net P&L there, premium included, is positive — the figure the PM sees.
    Either figure unknown is kept, not guessed."""
    if not trade.inputs.objectives.pay_at_target or trade.setup.target is None:
        return None
    gross = payoff_at_target(trade, family, variant)
    if gross is not None and gross <= 1e-9:
        return "it pays nothing if spot finishes exactly at your target; any profit there is only premium collected"
    pnl = getattr(getattr(variant, "economics", None), "target_net_pnl_pct", None)
    if pnl is None or not math.isfinite(pnl) or pnl > 1e-9:
        return None
    return "it doesn't make money if spot finishes exactly at your target, once the premium is counted"


# Families whose payoff switches off past a level (a knock-out barrier). The ERKO is the one MacroTool offers today.
KNOCKOUT_FAMILIES = frozenset({"european_rko", "rko", "european_digital_rko"})


GIVEBACK_STEPS = 120   # fine enough to catch a butterfly's fall between its short strike and its wing


def keeps_gains_beyond(payoff, target: float, sigma_sqrt_t: float, is_call: bool) -> bool:
    """True when the expiry payoff (per notional) never falls from the target outward, in the view's direction,
    out to PARTICIPATION_REACH_SIGMA past it. Flat is fine: a capped spread or a digital keeps what it made.

    Judged in the currency the payoff is paid in: a capped call spread pays a fixed quote amount, worth slightly
    fewer base units as spot rises, and a base digital is worth fewer quote units as spot falls. Neither gives
    anything back, so a payoff that holds in either currency keeps its gains. A 1x2, 1x1.5 or butterfly falls in
    both (founder, 2026-12-17)."""
    import numpy as np

    sign = 1.0 if is_call else -1.0
    spots = target * np.exp(sign * np.linspace(0.0, PARTICIPATION_REACH_SIGMA, GIVEBACK_STEPS + 1) * sigma_sqrt_t)
    base = np.asarray(payoff(spots), dtype=float)
    eps = 1e-9

    def holds(values) -> bool:
        return bool((np.diff(values) >= -eps).all())

    return holds(base) or holds(base * spots)


def giveback_exclusion_reason(trade: ResolvedTrade, family: str, variant) -> str | None:
    """Why a construction fails the PM's 'don't give back what I've made' preference (None = keeps it, or the
    preference is off). A knock-out fails whatever the barrier: past it, everything made is gone. Other payoffs
    are tested by shape, so a new family needs no list. A payoff the bridge can't build is kept, not guessed at."""
    obj = trade.inputs.objectives
    if not obj.keep_gains_past_target or trade.setup.target is None:
        return None
    side = "rises" if trade.is_call else "falls"
    if family in KNOCKOUT_FAMILIES:
        return f"it knocks out if spot {side} past its barrier, giving back what it had made"
    from analytics.payoffs import base_ccy_payoff_for_trade_rec

    ms = trade.setup.market_state
    try:
        payoff = base_ccy_payoff_for_trade_rec(
            family, strikes=list(variant.strikes), barrier=variant.barrier, is_call=trade.is_call,
            entry_spot=ms.spot, wing_ratio=getattr(variant, "wing_ratio", None),
            resolved_contract=getattr(variant, "resolved_contract", None),
            payout_ccy=getattr(variant, "payout_ccy", "base"))
        ok = keeps_gains_beyond(payoff, trade.setup.target, ms.vol * ms.T ** 0.5, trade.is_call)
    except Exception:  # noqa: BLE001 — an unbuildable payoff is not evidence against the structure
        return None
    return None if ok else f"its payoff falls back if spot {side} well past your target"


_PREF_CODES = {"pm_tail_constraint": "tail", "pm_overshoot_participation": "keep paying past the target",
               "pm_keep_gains": "don't give back gains past the target",
               "pm_target_precision": "make money at the target", "pm_structure_constraint": "structure type"}


def _ratio(rr: float) -> str:
    """3.0 → '3-to-1'; 2.5 → '2.5-to-1'."""
    return f"{rr:.3g}-to-1"


_RATIO = re.compile(r"\b1x(\d+)\.0\b")
_STRIKE = re.compile(r"(?<![\w.~+-])(\d+(?:\.\d+)?)(?![\w.%Δσ])")


def tidy_label(label: str, decimals: int = 2) -> str:
    """Desk-style label whichever route built it: "1x3.0 spread 5.45/5.6" → "1x3 spread 5.45/5.60". Bare strikes
    keep at least two decimals, or the pair's own quoting precision when that is fewer (BTCUSD whole dollars,
    ETHUSD one decimal); ratios, deltas (25Δ), σ offsets, premiums (10%) and family names are untouched."""
    pad = min(2, decimals)

    def strike(m):
        whole, _, frac = m.group(1).partition(".")
        frac = frac.ljust(pad, "0")
        return f"{whole}.{frac}" if frac else whole
    label = _RATIO.sub(r"1x\1", label)
    head, sep, rest = label.partition(" ")
    return head + sep + _STRIKE.sub(strike, rest)


def _family_name(family: str) -> str:
    from v2.engine.explain import family_name
    return family_name(family)


def _preference_exclusions(exclusions) -> str:
    """'1x2 spread (tail), seagull (keep paying past the target)' — families a PM preference removed."""
    from v2.engine.explain import family_name
    return ", ".join(f"{family_name(e.family)} ({_PREF_CODES[e.reason_code]})"
                     for e in exclusions if e.reason_code in _PREF_CODES)


def _active_preferences(trade: ResolvedTrade) -> str:
    """The PM preferences that filter structures, in plain words ('' when none is on)."""
    obj = trade.inputs.objectives
    out = []
    if obj.tail_constraint and obj.tail_constraint != "none":
        out.append("no open tail" + ("" if obj.tail_constraint == "both" else " on one side"))
    if obj.participate_beyond_target:
        out.append("keep paying past the target")
    if obj.pay_at_target:
        out.append("make money at the target")
    if obj.keep_gains_past_target:
        out.append("don't give back gains past the target")
    if obj.structure_constraint and obj.structure_constraint != "No restriction":
        out.append(obj.structure_constraint.lower())
    return "; ".join(out)


def _gate_text(code: str, family: str, ms) -> str:
    """The reason a family is gated out, with the target's distance where that is the reason: the PM sees how
    far their target is and what the family needs, not just 'too close'."""
    if code in ("target_too_close", "target_too_far") and ms.target_z_spot is not None:
        from knowledge_engine.loader import load_affinity_scores

        gates = load_affinity_scores()["structures"].get(family, {}).get("gates", {})
        z = abs(ms.target_z_spot)
        if code == "target_too_close" and "target_z_abs_min" in gates:
            return (f"Your target is {z:.2f} standard deviations from spot, a small move for this expiry. MacroTool "
                    f"only considers this type for targets at least {gates['target_z_abs_min']:g} standard deviations "
                    f"away; closer in, a plain option does the job.")
        if code == "target_too_far" and "target_z_abs_max" in gates:
            return (f"Your target is {z:.2f} standard deviations from spot, a big move for this expiry. MacroTool "
                    f"only considers this type for targets within {gates['target_z_abs_max']:g} standard "
                    f"deviations.")
    return _GATE_TEXT[code]


_GATE_TEXT = {
    "pm_structure_constraint": "Excluded by your structure preference.",
    "target_required": "Needs a target level.",
    "target_too_close": "The target is too close to spot for this family to add value.",
    "target_too_far": "The target is too far from spot for this family.",
    "family_disabled": "Not offered by MacroTool at present.",
}


def _notional(variant, spec: StructureSpec | None, trade: ResolvedTrade) -> tuple[float | None, str]:
    """The structure's BASE notional. A quote-currency notional is the 1x leg's and converts at its strike."""
    if spec is not None and spec.notional is not None:
        if spec.notional.currency == trade.base_ccy:
            return spec.notional.amount, "fixed_by_request"
        if spec.notional.currency == trade.quote_ccy:
            return spec.notional.amount / _k_ref(variant), "fixed_by_request"
        raise Unsupported("NOTIONAL_CURRENCY",
                          f"Give the notional in {trade.base_ccy} or {trade.quote_ccy}, the pair's currencies.")
    n = variant.structure_notional
    if n is None:
        return None, "unsized"
    if variant.capped:
        return n, "capped"
    return n, "kelly" if variant.kelly_fraction is not None else "fixed_loss"


def _sizing_note(s: _Scored, trade: ResolvedTrade) -> str:
    ccy, cap = trade.report_ccy, trade.capital_report
    given = s.spec.notional if (s.spec is not None and s.spec.notional is not None) else None
    as_given = "Notional as given in the request."
    if given is not None and given.currency == trade.quote_ccy:
        as_given = (f"Notional as given: {given.amount:,.0f} {given.currency} on the 1x leg, i.e. "
                    f"{s.notional:,.0f} {trade.base_ccy} at its strike {_k_ref(s.variant):g}.")
    budget = (unit_amount(trade.budget.loss_budget, trade.spot, trade.report_basis) if trade.budget else None)
    note = {
        "fixed_by_request": as_given,
        "unsized": "Not sized: a target away from the forward is needed to set a loss budget.",
        "capped": (f"Notional held at the 10× capital cap ({10 * cap:,.0f} {ccy}): a structure that collects "
                   "premium is always sized there, so its loss can exceed the budget (see sizing_flag)."
                   if (s.variant.net_premium_pct or 0.0) < 0 else
                   f"Notional capped at 10× capital ({10 * cap:,.0f} {ccy}); "
                   "its modelled loss at the stop is below the budget."),
        "kelly": f"Fractional Kelly: λ = {trade.inputs.risk.kelly_lambda:g} of the growth-optimal size "
                 f"on the stated distribution, capital {cap:,.0f} {ccy}.",
        "fixed_loss": (f"Sized so the modelled loss at the stop is {budget:,.0f} {ccy}. "
                       "The stop is modelled, not a guaranteed maximum loss.") if trade.budget else "Fixed loss.",
    }[s.notional_basis]
    if trade.kelly_fallback:
        note += " Kelly was chosen but no distribution was stated for this trade, so fixed-loss sizing applies."
    return note


def _legs(s: _Scored, trade: ResolvedTrade) -> tuple[PricedLeg, ...]:
    """Each leg as the PM would see it on a ticket: strike, vol, delta, notional and its part of the premium.

    Leg premium = signed notional × Black-76 unit premium ÷ spot, the same base-currency basis as the
    structure's premium (see CLAUDE.md "Premium basis"), so the legs add up to the net premium; shown as a
    % of the structure's notional in the report currency. A leg's quote notional converts at its own strike.
    Delta is the forward delta of one unit at the leg's smile vol, unsigned in delta points, in the pair's
    convention (premium-adjusted where the premium is paid in the base currency), as a desk quotes it."""
    from analytics.strike_resolver import delta_at_strike

    is_call, ms = trade.is_call, trade.setup.market_state
    v, roles, n = s.variant, s.roles, s.notional
    k_ref = _k_ref(v)
    priced = getattr(s.legs_struct, "priced_legs", None) or []
    req_legs = s.read.request.legs if s.read else ()

    def money(base_pct):
        """Premium (paid at spot) given in % of base notional → amount in the report currency."""
        return None if (n is None or base_pct is None) else _rep_money(trade, base_pct / 100.0, n)

    def shown_pct(base_pct):
        return None if base_pct is None else _rep_pct(trade, base_pct / 100.0, k_ref)

    def leg_notional(qty, strike):
        if n is None:
            return None
        return Money(amount=n * abs(qty) * notional_unit(strike if strike else k_ref, trade.report_basis),
                     currency=trade.report_ccy)

    out = []
    if priced:
        for i, pl in enumerate(priced):
            right = pl.leg.right.value  # "call" | "put"
            digital = pl.leg.instrument.value == "digital"
            role = roles[i] if i < len(roles) else "derived_wing"
            read_as = s.read_as[i] if i < len(s.read_as) else "derived: twice the short strike minus the long"
            if s.family == "seagull" and role == "wing":
                read_as += " (wing ratio solved)"
            delta = None
            if not digital and pl.vol and ms.T > 0:
                delta = delta_at_strike(pl.strike, ms.fwd, ms.T, pl.vol, right == "call",
                                        premium_adjusted=bool(getattr(ms.surface, "premium_adjusted", False))) * 100.0
            prem_pct = pl.notional * pl.unit_premium / ms.spot * 100.0
            out.append(PricedLeg(
                role=role, side="long" if pl.notional > 0 else "short", ratio=abs(pl.notional),
                option_type=f"digital_{right}" if digital else right, strike=pl.strike,
                vol_pct=None if pl.vol is None else pl.vol * 100.0, delta=delta,
                notional=leg_notional(pl.notional, pl.strike),
                premium_pct=shown_pct(prem_pct), premium=money(prem_pct), read_as=read_as,
            ))
        return tuple(out)
    # Wrapped families (digital, European RKO): legs from the priced strikes. A digital is one leg, so its
    # premium is the structure's; an ERKO is a priced package with no per-leg split.
    right = "call" if is_call else "put"
    digital = s.family == "european_digital"
    for i, k in enumerate(v.strikes[:1]):
        prem_pct = v.net_premium_pct * 100.0 if digital else None
        out.append(PricedLeg(
            role=roles[0] if roles else "strike", side="long", ratio=1.0,
            option_type=f"digital_{right}" if digital else right,
            strike=k, vol_pct=None, delta=None, notional=leg_notional(1.0, k),
            premium_pct=shown_pct(prem_pct), premium=money(prem_pct),
            read_as=s.read_as[0] if s.read_as else "engine construction",
        ))
    return tuple(out)


def _unavailable_code(detail: str, warnings) -> str:
    text = (detail + " " + " ".join(warnings or ())).lower()
    if "preference" in text:
        return "EXCLUDED_BY_PREFERENCE"
    if "arbitrage" in text:
        return "SMILE_ARBITRAGE"
    if "needs a target" in text:
        return "TARGET_REQUIRED"
    if "standard deviations" in text or "long strike must be" in text:
        return "UNSUPPORTED_STRUCTURE"
    return "PRICING_FAILED"


def _exclusion_code(notice_code: str) -> str:
    return {
        "EXCLUDED_BY_PREFERENCE": "pm_structure_constraint",
        "SMILE_ARBITRAGE": "smile_arbitrage",
        "TARGET_REQUIRED": "target_required",
        "UNSUPPORTED_STRUCTURE": "not_applicable_to_view",
        "STRUCTURE_AMBIGUOUS": "not_applicable_to_view",
    }.get(notice_code, "pricing_failed")


def _dedupe(scored: list[_Scored]) -> list[_Scored]:
    """Drop an engine-built candidate identical to one already listed (same family and strikes)."""
    seen, out = set(), []
    for s in scored:
        key = (s.family, tuple(round(k, 10) for k in s.variant.strikes), s.variant.barrier)
        if key in seen and s.origin != "requested":
            continue
        seen.add(key)
        out.append(s)
    return out


# ------------------------------------------------------------------ currencies
#
# The engine counts P&L in the pair's P&L currency (trade.engine_basis); results show amounts in the report
# currency (trade.report_basis). The maths is analytics/pnl_currency.py: premiums are paid today and convert
# at spot, payoffs and marks at the spot level where they are paid, notionals at the strike.


def _default_capital(pair: str) -> Money:
    from knowledge_engine.loader import load_convention_facts

    try:
        d = load_convention_facts(pair).get("default_capital")
    except Exception:  # noqa: BLE001 - no facts: the house default
        d = None
    if d:
        return Money(amount=float(d["amount"]), currency=d["currency"])
    return Money(amount=DEFAULT_CAPITAL, currency=pair[:3])


def _k_ref(variant) -> float:
    """The strike a quote notional converts at: the structure's first (1x, long) leg."""
    return float(variant.strikes[0]) if getattr(variant, "strikes", None) else 1.0


def _rep_value(trade: ResolvedTrade, pct: float, level: float) -> float:
    from analytics.pnl_currency import convert_value
    return convert_value(pct, level, trade.spot, trade.engine_basis, trade.report_basis)


def _rep_pnl(trade: ResolvedTrade, pnl: float, premium: float, level: float) -> float:
    from analytics.pnl_currency import convert_pnl
    return convert_pnl(pnl, premium, level, trade.spot, trade.engine_basis, trade.report_basis)


def _rep_money(trade: ResolvedTrade, pct: float, notional: float) -> Money:
    """A fraction on the report basis × base notional → an amount in the report currency."""
    return Money(amount=notional * unit_amount(pct, trade.spot, trade.report_basis), currency=trade.report_ccy)


def _rep_pct(trade: ResolvedTrade, pct: float, k_ref: float) -> float:
    """A fraction on the report basis → % of the notional as shown in the report currency."""
    return unit_amount(pct, trade.spot, trade.report_basis) / notional_unit(k_ref, trade.report_basis) * 100.0


def _report_breakevens(trade: ResolvedTrade, s: _Scored) -> tuple[float, ...]:
    """Expiry breakevens in the report currency. They move with the currency: the premium is paid at spot,
    the payoff at the expiry level."""
    v = s.variant
    if trade.report_basis == trade.engine_basis:
        return tuple(v.breakevens) if v.breakevens else ((v.breakeven,) if v.breakeven is not None else ())
    from analytics.expiry_breakeven import expiry_breakevens, variant_terms

    terms = (v.resolved_contract.expiry_terms if getattr(v, "resolved_contract", None) is not None
             else variant_terms(s.family, v.strikes, trade.is_call, v.wing_ratio))
    roots, zero_region = expiry_breakevens(
        terms, v.net_premium_pct, barrier=v.barrier if s.family == "european_rko" else None,
        is_call=trade.is_call, digital=s.family == "european_digital", digital_payout=v.payout_ccy,
        quote_spot=trade.spot if trade.report_basis == "quote" else None)
    return tuple(roots) if roots else ()


def _payout_currency(trade: ResolvedTrade, spec: StructureSpec, family: str, notices: list[Notice]) -> str | None:
    """The currency a requested digital pays (None for every other family)."""
    if family != "european_digital":
        if spec.payout_currency is not None:
            raise Unsupported("PAYOUT_CURRENCY", "A payout currency applies to digitals only.")
        return None
    if spec.payout_currency is not None:
        if spec.payout_currency not in (trade.base_ccy, trade.quote_ccy):
            raise Unsupported("PAYOUT_CURRENCY", f"A {trade.pair} digital pays {trade.base_ccy} or "
                                                 f"{trade.quote_ccy}, not {spec.payout_currency}.")
        return spec.payout_currency
    if spec.notional is not None and spec.notional.currency == trade.quote_ccy:
        notices.append(Notice(code="PAYOUT_CURRENCY_ASSUMED", severity="warning", message=(
            f"The digital's notional was given in {trade.quote_ccy}, so it is priced as a digital paying "
            f"{spec.notional.amount:,.0f} {trade.quote_ccy}. That is a different product from one paying "
            f"{trade.base_ccy} (different price and strike); tell the PM, and send payout_currency "
            f"{trade.base_ccy} if they meant that.")))
        return trade.quote_ccy
    return trade.base_ccy


def _currency_statement(pair: str, report_ccy: str, report_basis: str, engine_basis: str, spot: float) -> str:
    base, quote = pair[:3], pair[3:6]
    rank_ccy = quote if engine_basis == "quote" else base
    out = f"Amounts are in {report_ccy}. "
    if report_basis == "quote":
        out += (f"Structures are held on {base} notional; a {quote} notional is the 1x leg's {base} notional × its "
                f"strike, so legs at different strikes show different {quote} notionals. Premiums convert at spot "
                f"({spot:g}); payoffs and scenario P&L are in {quote} at the level where they are paid. Percentages "
                f"are of the {quote} notional. ")
    else:
        out += (f"{quote} premiums convert to {base} at spot ({spot:g}); payoffs and scenario P&L convert at the "
                f"level where they are paid. Percentages are of the {base} notional. ")
    out += f"The ranking counts P&L in {rank_ccy}"
    out += "." if report_ccy == rank_ccy else f" (MacroTool's basis for {pair}); showing {report_ccy} does not re-rank."
    return out


def _structure_currency_note(trade: ResolvedTrade, s: _Scored, legs) -> str | None:
    if trade.report_basis == "base":
        if trade.engine_basis != "base" and s.variant.payout_ccy == "quote":
            return f"Pays a fixed {trade.quote_ccy} amount (the notional × strike); shown in {trade.base_ccy}."
        return None
    k = _k_ref(s.variant)
    words = []
    if s.notional is not None:
        words.append(f"{trade.quote_ccy} notional = {s.notional:,.0f} {trade.base_ccy} × strike {k:g} "
                     f"= {s.notional * k:,.0f} {trade.quote_ccy}")
    multi = [l for l in legs if l.strike is not None and l.notional is not None]
    if len({round(l.strike, 12) for l in multi}) > 1:
        words.append("legs are held on equal " + trade.base_ccy + " notionals (ratio included), so their "
                     + trade.quote_ccy + " notionals differ: "
                     + ", ".join(f"{l.side} {l.ratio:g}× {l.strike:g} = {l.notional.amount:,.0f} {trade.quote_ccy}"
                                 for l in multi))
    if s.family == "european_digital":
        words.append(f"pays a fixed {trade.quote_ccy} amount (the notional)" if s.variant.payout_ccy == "quote"
                     else f"pays a fixed {trade.base_ccy} amount, worth more {trade.quote_ccy} the further spot "
                          f"finishes in the money; shown in {trade.quote_ccy} at the level where it pays")
    words.append(f"premium converts at spot {trade.spot:g}")
    text = "; ".join(words)
    return text[0].upper() + text[1:] + "."
