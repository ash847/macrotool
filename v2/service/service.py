"""MacroTool V2 application service (plan §5): validates requests, resolves context,
enforces ownership and versioning, and calls the engine facade.

Stage 2 scope: ``price_structure`` and ``compare_structures`` are complete.
``prepare_analysis`` is deterministic only — it builds and versions the context,
validates it against the engine and asks the questions the service itself must
ask (missing view, direction conflict). The private elicitation layer (Stage 3)
adds the specialist questions. ``assess_trade`` returns ``unsupported`` until
Stage 3.

The MCP adapter (Stage 4) is a thin translation over these methods; tests call
them directly, so both paths give the same analytical output.
"""

from __future__ import annotations

import uuid
from datetime import date, datetime, timezone
from typing import Callable

from v2 import CONTRACTS_VERSION
from v2.contracts.common import ContextMismatch, ContextRef, Notice, TradeDates, Versions
from v2.contracts.context import (
    AnalysisContext,
    AnalysisInputs,
    Owner,
    PmView,
    pricing_key_for,
)
from v2.contracts.elicitation import AnswerOption, ElicitationState, Question
from v2.contracts.tools import (
    AssessTradeRequest,
    AssessTradeResult,
    Budget,
    CompareStructuresRequest,
    AnswerEffect,
    CompareStructuresResult,
    WouldChange,
    PrepareAnalysisRequest,
    PrepareAnalysisResult,
    PriceStructureRequest,
    PriceStructureResult,
)
from v2.engine.config import ConfigProvider
from v2.engine.facade import EngineFacade, ResolvedTrade, Stamp, Unsupported
from v2.engine.market import MarketData, engine_version

SERVICE_VERSION = "2.0.0-stage2"

# Notice codes that mean "ask the PM", not "cannot be done".
_ASK_CODES = {"DIRECTION_CONFLICT"}


class _Refused(Exception):
    """Selection failed before any analysis: carries the envelope fields to return."""

    def __init__(self, status, notices=(), mismatches=(), context=None):
        self.status, self.notices, self.mismatches, self.context = status, tuple(notices), tuple(mismatches), context


def _rounded(method):
    """Every public result leaves at quoting precision (``service/rounding.py``)."""
    from functools import wraps

    from v2.service.rounding import rounded

    @wraps(method)
    def wrapper(self, *args, **kwargs):
        return rounded(method(self, *args, **kwargs))
    return wrapper


def _common_terms(trade: ResolvedTrade, tail_in_play: bool) -> list[str]:
    terms = []
    if trade.resolved_view is not None and trade.market_fields.get("target_distance_sigma") is not None:
        terms.append("target_distance_sigma")
    if trade.budget is not None and trade.sizing_spec is None:
        terms += ["stop", "sizing_ratio"]
    if tail_in_play:
        terms.append("tails")
    return terms


def _tail_in_play(trade: ResolvedTrade, exclusions=(), notices=()) -> bool:
    return (trade.inputs.objectives.tail_constraint != "none"
            or any(e.reason_code == "pm_tail_constraint" for e in exclusions)
            or any(n.code == "CONFLICTS_WITH_TAIL_CONSTRAINT" for n in notices))


def _price_definitions(trade: ResolvedTrade, evidence, notices) -> dict[str, str]:
    from v2.engine import explain

    terms = _common_terms(trade, _tail_in_play(trade, notices=notices))
    if evidence.rr_at_target is not None:
        terms.insert(1, "rr_at_target")
    if evidence.daily_pnl_vol is not None:
        terms.append("daily_pnl_vol")
    return explain.definitions(terms, trade.inputs.objectives.tail_constraint)


def _selection_rule(req: CompareStructuresRequest, candidates) -> str | None:
    from v2.engine import explain
    from v2.engine.facade import VANILLAS_SHOWN

    if not candidates:
        return None
    return explain.selection_rule(
        include_vanilla=req.include_vanilla, vanillas=VANILLAS_SHOWN,
        alternatives=any(c.origin == "engine_alternative" for c in candidates),
        per_family=req.per_family, families=tuple(req.families), named=bool(req.candidates))


def _compare_definitions(trade: ResolvedTrade, candidates, exclusions, notices) -> dict[str, str]:
    from v2.engine import explain

    terms = _common_terms(trade, _tail_in_play(trade, exclusions, notices))
    if any(c.structure.rr_at_target is not None for c in candidates):
        terms.append("rr_at_target")
    if any(c.origin == "vanilla_reference" for c in candidates):
        terms.append("vanilla_reference")
    if any(c.contributors or c.detractors for c in candidates):
        terms.append("contributions")
    if any(c.equal_risk_rank is not None for c in candidates):
        terms.append("equal_risk_rank")
    if any(c.worst_loss_vs_budget_pct is not None for c in candidates):
        terms.append("worst_scenario_loss")
    if any(c.structure.daily_pnl_vol is not None for c in candidates):
        terms.append("daily_pnl_vol")
    if any(c.quietest_rank is not None for c in candidates):
        terms.append("quietest_rank")
    return explain.definitions(terms, trade.inputs.objectives.tail_constraint)


def wall_clock() -> datetime:
    """The production clock: today is the real date (UTC). Tests pin it (v2/tests/conftest.py)."""
    return datetime.now(timezone.utc)


class MacroToolService:
    def __init__(self, market: MarketData, config: ConfigProvider, store=None, *,
                 clock: Callable[[], datetime] | None = None, new_id: Callable[[str], str] | None = None,
                 elicitation_rules: dict | None = None, assessment_model=None,
                 questions: str = "before_results"):
        """``questions``: "before_results" = prepare_analysis returns the specialist questions whose answer
        would change the top three; "with_results" (founder, 2026-12-09) = prepare_analysis asks none of them,
        and compare_structures lists them (``would_change``) with what each answer does."""
        from v2.service.store import InMemoryStore

        if questions not in ("before_results", "with_results"):
            raise ValueError("questions must be 'before_results' or 'with_results'")
        self.questions = questions
        self._would_change_cache: dict = {}
        self._rules = elicitation_rules
        # None = assessment not configured (no surprise API spend). Production passes
        # v2.private.assessment.AnthropicAssessmentModel().
        self.assessment_model = assessment_model
        self.market = market
        self.config = config
        self.store = store or InMemoryStore()
        self._clock = clock or wall_clock
        self._new_id = new_id or (lambda prefix: f"{prefix}-{uuid.uuid4().hex[:12]}")

    # ------------------------------------------------------------ shared bits

    def _today(self) -> date:
        """Today, the trade date: the clock for tenors and time to expiry. Read once per call. Never the
        market data date (``self.market.ref.as_of``), which only says how old the data is."""
        return self._clock().date()

    def _dates(self, today: date) -> TradeDates:
        return TradeDates(today=today, market_data_date=self.market.ref.as_of)

    def _versions(self, bundle, models=()) -> Versions:
        from v2.private import private_layer_version

        return Versions(service=SERVICE_VERSION, contracts=CONTRACTS_VERSION, engine=engine_version(),
                        engine_config=bundle.version, snapshot_id=self.market.ref.snapshot_id,
                        private_layer=private_layer_version(), models=tuple(models))

    def _select(self, req, caller: Owner, today: date):
        """→ (inputs, stamp, context|None, field_sources). Raises _Refused."""
        ctx = None
        if req.context is not None:
            ctx = self._get(req.context, caller)
            latest = self.store.latest_version(ctx.context_id, caller)
            mismatches = []
            if latest != ctx.version:
                mismatches.append(ContextMismatch(field="version", held=str(latest), restated=str(ctx.version)))
            state = self.store.get_elicitation(ctx.context_id, ctx.version, caller)
            open_blocking = [q for q in (state.questions if state else ()) if q.blocking]
            if open_blocking:
                # Answers create a new version, so a blocking question on THIS version is unanswered.
                raise _Refused("needs_input", [Notice(
                    code="OPEN_BLOCKING_QUESTION", severity="warning",
                    message="This version has an unanswered question the analysis depends on; ask the PM, "
                            "then send the answer to prepare_analysis.",
                    refers_to=tuple(q.question_id for q in open_blocking))], context=ctx)
            if ctx.snapshot.snapshot_id != self.market.ref.snapshot_id:
                raise _Refused("needs_input", [Notice(
                    code="SNAPSHOT_UPDATED", severity="warning",
                    message="Market data has changed since this context was built; call prepare_analysis "
                            "with the context to refresh it before analysing.")], context=ctx)
            if req.inputs is not None:
                mismatches += _diff_inputs(ctx.inputs, req.inputs)
            if req.restatement is not None:
                mismatches += _diff_restatement(ctx.inputs.view, req.restatement)
            if mismatches:
                raise _Refused("needs_input", [Notice(
                    code="CONTEXT_MISMATCH", severity="warning",
                    message="The trade as restated differs from the stored context; nothing was analysed. If the PM stated "
                            "the restated value, send it to prepare_analysis as a change and say so; otherwise "
                            "re-run with the held value.")],
                    mismatches=_one_per_field(mismatches), context=ctx)
            return ctx.inputs, Stamp(ctx.context_id, ctx.version, ctx.pricing_key(today)), ctx, ctx.field_sources
        inputs = req.inputs
        sources = {"view": "host_inline", "objectives": "host_inline", "risk": "host_inline"}
        return inputs, Stamp(None, None, pricing_key_for(self.market.ref.snapshot_id, inputs, today)), None, sources

    def _get(self, ref: ContextRef, caller: Owner) -> AnalysisContext:
        from v2.service.store import ContextNotFound

        try:
            return self.store.get_context(ref.context_id, ref.version, caller)
        except ContextNotFound:
            raise _Refused("failed", [Notice(code="CONTEXT_NOT_FOUND", severity="error",
                                             message="No such analysis context for this user.")])

    def _resolve(self, facade: EngineFacade, inputs: AnalysisInputs, sources) -> ResolvedTrade:
        try:
            return facade.resolve(inputs, sources)
        except Unsupported as e:
            raise _Refused("needs_input" if e.code in _ASK_CODES else "unsupported",
                           [Notice(code=e.code, severity="error", message=e.message)])

    @staticmethod
    def _ctx_fields(ctx, stamp):
        if ctx is not None:
            return dict(context_id=ctx.context_id, context_version=ctx.version)
        return dict(context_id=stamp.context_id if stamp else None,
                    context_version=stamp.context_version if stamp else None)

    # -------------------------------------------------------- price_structure

    @_rounded
    def price_structure(self, req: PriceStructureRequest, caller: Owner) -> PriceStructureResult:
        bundle = self.config.current()
        today = self._today()
        request_id = self._new_id("req")
        stamp = ctx = None
        try:
            inputs, stamp, ctx, sources = self._select(req, caller, today)
            facade = EngineFacade(self.market, bundle, today=today)
            trade = self._resolve(facade, inputs, sources)
            try:
                evidence, _cells, notices = facade.price(trade, req.structure, stamp)
            except Unsupported as e:
                raise _Refused("unsupported", [*trade.notices,
                                               Notice(code=e.code, severity="error", message=e.message)])
            self.store.put_evidence(caller, evidence)
            self.store.put_spec(caller, evidence.evidence_id, req.structure)
            return PriceStructureResult(
                request_id=request_id, status="complete", dates=self._dates(today), versions=self._versions(bundle),
                assumptions=tuple(trade.assumptions), notices=(*trade.notices, *notices),
                resolved_view=trade.resolved_view, sizing_basis=facade.sizing_basis(trade), market=facade.market_evidence(trade, stamp),
                evidence=evidence, definitions=_price_definitions(trade, evidence, notices),
                **self._ctx_fields(ctx, stamp),
            )
        except _Refused as r:
            return PriceStructureResult(
                request_id=request_id, status=r.status, dates=self._dates(today), versions=self._versions(bundle),
                notices=r.notices, mismatches=r.mismatches, **self._ctx_fields(r.context or ctx, stamp),
            )

    # ----------------------------------------------------- compare_structures

    @_rounded
    def compare_structures(self, req: CompareStructuresRequest, caller: Owner) -> CompareStructuresResult:
        bundle = self.config.current()
        today = self._today()
        request_id = self._new_id("req")
        stamp = ctx = None
        try:
            inputs, stamp, ctx, sources = self._select(req, caller, today)
            facade = EngineFacade(self.market, bundle, today=today)
            trade = self._resolve(facade, inputs, sources)
            try:
                scenarios, candidates, exclusions, basis, notices, specs = facade.compare_with_specs(
                    trade, req.candidates, include_vanilla=req.include_vanilla,
                    engine_alternatives=req.engine_alternatives, stamp=stamp,
                    per_family=req.per_family, families=req.families,
                )
            except Unsupported as e:
                raise _Refused("unsupported", [*trade.notices,
                                               Notice(code=e.code, severity="error", message=e.message)])
            for c in candidates:
                self.store.put_evidence(caller, c.structure)
            for evidence_id, spec in specs.items():
                self.store.put_spec(caller, evidence_id, spec)
            self.store.put_evidence(caller, scenarios)
            failed_request = any(n.severity == "error" for n in notices)
            return CompareStructuresResult(
                request_id=request_id, status="partial" if failed_request else "complete",
                dates=self._dates(today), versions=self._versions(bundle), assumptions=tuple(trade.assumptions),
                notices=(*trade.notices, *notices), resolved_view=trade.resolved_view, sizing_basis=facade.sizing_basis(trade),
                market=facade.market_evidence(trade, stamp), scenarios=scenarios,
                scenario_lens=facade.scenario_lens(trade), candidates=tuple(candidates), exclusions=tuple(exclusions), alternatives_basis=basis,
                selection_rule=_selection_rule(req, candidates),
                definitions=_compare_definitions(trade, candidates, exclusions, notices),
                would_change=self._would_change(facade, ctx, trade, bundle, today),
                **self._ctx_fields(ctx, stamp),
            )
        except _Refused as r:
            return CompareStructuresResult(
                request_id=request_id, status=r.status, dates=self._dates(today), versions=self._versions(bundle),
                notices=r.notices, mismatches=r.mismatches, **self._ctx_fields(r.context or ctx, stamp),
            )

    # ---------------------------------------------------------- assess_trade

    @_rounded
    def assess_trade(self, req: AssessTradeRequest, caller: Owner) -> AssessTradeResult:
        from v2.contracts.common import ModelUse
        from v2.contracts.context import assessment_key_for
        from v2.contracts.structures import StructureEvidence
        from v2.private.assessment import Assessor

        bundle = self.config.current()
        today = self._today()
        request_id = self._new_id("req")
        stamp = ctx = None
        empty_budget = Budget(model_calls=0, engine_calls=0, model_call_limit=0, engine_call_limit=0)
        try:
            inputs, stamp, ctx, sources = self._select(req, caller, today)
            if self.assessment_model is None:
                raise _Refused("unsupported", [Notice(code="ASSESSMENT_NOT_CONFIGURED", severity="error",
                                                      message="Specialist assessment is not enabled on this service.")])
            facade = EngineFacade(self.market, bundle, today=today)
            trade = self._resolve(facade, inputs, sources)
            spec, subject_id = req.subject_structure, None
            if req.subject_evidence_id is not None:
                held = self.store.get_evidence(caller, req.subject_evidence_id)
                if not isinstance(held, StructureEvidence):
                    raise _Refused("failed", [Notice(code="EVIDENCE_NOT_FOUND", severity="error",
                                                     message="No priced structure with that evidence ID for this user.")])
                if held.pricing_key != stamp.pricing_key:
                    raise _Refused("needs_input", [Notice(
                        code="EVIDENCE_STALE", severity="warning", refers_to=(held.evidence_id,),
                        message="That structure was priced for a different version of the trade; price it again "
                                "for the current version first.")])
                spec = self.store.get_spec(caller, held.evidence_id)
                subject_id = None if spec is not None else held.evidence_id
            try:
                outcome = Assessor(self.assessment_model).assess(
                    facade, trade, stamp, subject_spec=spec, subject_evidence_id=subject_id,
                    focus=req.focus, engine_calls_so_far=1)
            except Unsupported as e:
                raise _Refused("unsupported", [*trade.notices, Notice(code=e.code, severity="error", message=e.message)])
            for ev in outcome.evidence:
                self.store.put_evidence(caller, ev)
            key = ctx.assessment_key(today) if ctx else assessment_key_for(self.market.ref.snapshot_id, inputs, today)
            models = (ModelUse(role="assessment", model_id=outcome.model_id or self.assessment_model.model_id,
                               calls=outcome.model_calls),)
            return AssessTradeResult(
                request_id=request_id, status="partial" if outcome.partial else "complete",
                dates=self._dates(today), versions=self._versions(bundle, models), assumptions=tuple(trade.assumptions),
                notices=(*trade.notices, *outcome.notices), resolved_view=trade.resolved_view, sizing_basis=facade.sizing_basis(trade),
                market=facade.market_evidence(trade, stamp), assessment_id=self._new_id("as"),
                assessment_key=key, points=tuple(outcome.points), evidence=tuple(outcome.evidence),
                disagrees_with_ranking=outcome.disagrees_with_ranking, budget=outcome.budget,
                **self._ctx_fields(ctx, stamp),
            )
        except _Refused as r:
            return AssessTradeResult(
                request_id=request_id, status=r.status, dates=self._dates(today), versions=self._versions(bundle), notices=r.notices,
                mismatches=r.mismatches, assessment_id=self._new_id("as"), assessment_key="",
                budget=empty_budget, **self._ctx_fields(r.context or ctx, stamp),
            )

    # ------------------------------------------------------- prepare_analysis

    @_rounded
    def prepare_analysis(self, req: PrepareAnalysisRequest, caller: Owner) -> PrepareAnalysisResult:
        bundle = self.config.current()
        today = self._today()
        request_id = self._new_id("req")
        envelope = dict(request_id=request_id, dates=self._dates(today), versions=self._versions(bundle),
                        supported_pairs=self.market.pairs)
        prev = None
        try:
            if req.context is not None:
                prev = self._get(req.context, caller)
            inputs, sources, notices, issue, remember, draft = self._apply_updates(prev, req, caller, today)
        except _Refused as r:
            return PrepareAnalysisResult(status=r.status, readiness="unsupported", notices=r.notices,
                                         context_id=req.context.context_id if req.context else None,
                                         context_version=req.context.version if req.context else None, **envelope)

        facade = EngineFacade(self.market, bundle, today=today)
        new_context, derived = False, None
        if prev is not None and prev.inputs.view is not None and inputs.view is not None \
                and _idea(facade, prev.inputs) is not None and _idea(facade, inputs) is not None \
                and (prev.inputs.view.pair != inputs.view.pair or _idea(facade, prev.inputs) != _idea(facade, inputs)):
            new_context, derived = True, ContextRef(context_id=prev.context_id, version=prev.version)

        unchanged = (prev is not None and not new_context and inputs == prev.inputs and not req.answers
                     and not req.reset and draft == prev.draft_view
                     and prev.snapshot.snapshot_id == self.market.ref.snapshot_id)
        if unchanged:
            ctx = prev
        elif prev is None or new_context:
            ctx = AnalysisContext(
                context_id=self._new_id("ctx"), version=1, derived_from=derived, owner=caller,
                created_at=self._clock(), snapshot=self.market.ref, inputs=inputs, field_sources=sources,
                answers=tuple(req.answers), draft_view=draft,
            )
            self.store.add_context(ctx)
        else:
            ctx = AnalysisContext.model_validate({
                **prev.revise(new_version=self.store.next_version(prev.context_id), created_at=self._clock(),
                              inputs=inputs, answers=(*prev.answers, *req.answers),
                              field_sources=sources, draft_view=draft).model_dump(),
                "snapshot": self.market.ref.model_dump(),
            })
            self.store.add_context(ctx)
            if prev.snapshot.snapshot_id != self.market.ref.snapshot_id:
                notices.append(Notice(code="SNAPSHOT_UPDATED", severity="info",
                                      message="Re-based on the latest market data."))

        for issue_id, option_id in remember:   # only once the answer is part of a stored context
            self.store.put_client_answer(caller, issue_id, option_id, self._clock())

        common = dict(context_id=ctx.context_id, context_version=ctx.version, new_context=new_context,
                      derived_from=derived, **envelope)
        if issue is None:
            try:
                trade = facade.resolve(ctx.inputs, ctx.field_sources)
            except Unsupported as e:
                if e.code == "DIRECTION_CONFLICT":
                    issue = "direction_conflict"
                else:
                    return PrepareAnalysisResult(status="unsupported", readiness="unsupported",
                                                 notices=(*notices, Notice(code=e.code, severity="error",
                                                                           message=e.message)), **common)
        if issue is not None:
            question = _QUESTIONS[issue](ctx)
            self.store.put_elicitation(ElicitationState(context_id=ctx.context_id, version=ctx.version,
                                                        questions=(question,)))
            return PrepareAnalysisResult(status="needs_input", readiness="blocked", notices=tuple(notices),
                                         questions=(question.for_host(),),
                                         unresolved=(question.reason,), **common)

        stamp = Stamp(ctx.context_id, ctx.version, ctx.pricing_key(today))
        defaults = tuple(a for a in trade.assumptions if a.source == "default")

        # Private specialist questions (Stage 3): only those whose answer could change the analysis.
        # In "with_results" mode they come with compare_structures instead (would_change).
        questions = ()
        if self.questions == "before_results":
            from v2.private.elicitation import Elicitor
            run = Elicitor(facade, rules=self.elicitor_rules(), derive=_deriver(ctx.field_sources)).run(
                ctx.inputs, ctx.field_sources, trade, self._closed_issues(ctx))
            questions = tuple(run.questions)
        if questions:
            self.store.put_elicitation(ElicitationState(context_id=ctx.context_id, version=ctx.version,
                                                        questions=questions))
        blocking = any(q.blocking for q in questions)
        readiness = "blocked" if blocking else ("ready_with_defaults" if defaults or questions else "ready")
        return PrepareAnalysisResult(
            status="needs_input" if blocking else "complete", readiness=readiness,
            questions=tuple(q.for_host() for q in questions), unresolved=tuple(q.reason for q in questions),
            assumptions=tuple(trade.assumptions), safe_defaults=defaults,
            notices=(*notices, *trade.notices), resolved_view=trade.resolved_view, sizing_basis=facade.sizing_basis(trade),
            market=facade.market_evidence(trade, stamp), context_summary=_summary(trade), **common,
        )

    def _closed_issues(self, ctx: AnalysisContext) -> set[str]:
        from v2.private.elicitation import question_id
        answered = {a.question_id for a in ctx.answers}
        return {r["issue"] for r in self.elicitor_rules()["rules"] if question_id(r["issue"]) in answered}

    def _would_change(self, facade: EngineFacade, ctx, trade: ResolvedTrade, bundle, today: date):
        """Open questions whose answer would change the engine's top three (with_results mode only). Also
        stored as this version's open questions, so the host can answer them by question id."""
        if self.questions != "with_results" or ctx is None:
            return ()
        from v2.private.elicitation import Elicitor
        closed = self._closed_issues(ctx)
        key = (ctx.pricing_key(today), bundle.version, tuple(sorted(closed)),
               tuple(sorted(ctx.field_sources.items())))
        effects = self._would_change_cache.get(key)
        if effects is None:
            effects = Elicitor(facade, rules=self.elicitor_rules(), derive=_deriver(ctx.field_sources)).effects(
                ctx.inputs, ctx.field_sources, trade, closed)
            if len(self._would_change_cache) > 256:
                self._would_change_cache.clear()
            self._would_change_cache[key] = effects
        if not effects:
            return ()
        held = self.store.get_elicitation(ctx.context_id, ctx.version, ctx.owner)
        keep = tuple(q for q in (held.questions if held else ()) if q.issue not in {e.question.issue for e in effects})
        self.store.put_elicitation(ElicitationState(
            context_id=ctx.context_id, version=ctx.version,
            questions=(*keep, *(e.question.model_copy(update={"priority": i}) for i, e in enumerate(effects, 1)))))
        return tuple(WouldChange(
            question_id=e.question.question_id, wording=e.question.wording, reason=e.question.reason,
            default_if_unanswered=e.question.default_if_unanswered, top_three_now=e.now,
            effects=tuple(AnswerEffect(option_id=o.option_id, label=o.label,
                                       changes_top_three=set(e.by_option[o.option_id]) != set(e.now),
                                       top_three=e.by_option[o.option_id])
                          for o in e.question.options),
        ) for e in effects)

    def elicitor_rules(self) -> dict:
        from v2.private.elicitation import load_rules
        return self._rules if self._rules is not None else load_rules()

    def _apply_updates(self, prev, req: PrepareAnalysisRequest, caller, today: date):
        """Merge partial updates and answers into the previous inputs.

        → (inputs, field_sources, notices, open_issue | None, answers_to_remember, draft_view | None).

        When the pair is first known, or changes, the analysis takes the client's remembered answers for THAT pair
        (rules marked ``remember_answer``); anything the host sends overrides them. An incomplete view (no target
        yet) comes back as draft_view, so the next call carries on from it."""
        base = prev.inputs if prev is not None else AnalysisInputs()
        sources = dict(prev.field_sources) if prev is not None else {}
        notices: list[Notice] = []
        issue = None
        remember: list[tuple[str, str]] = []

        if base.view is not None:
            view = base.view.model_dump()
        elif prev is not None and prev.draft_view is not None:
            view = prev.draft_view.model_dump(exclude_none=True)
        else:
            view = {}
        prev_pair = view.get("pair")
        vc = req.view_change.model_dump(exclude_none=True) if req.view_change else {}
        if "tenor" in vc:   # counted from today, never from the market data date (v2.engine.dates)
            from v2.engine.dates import expiry_from_tenor
            tenor = vc.pop("tenor")
            vc["expiry"], rolled = expiry_from_tenor(today, tenor)
            notices.append(Notice(code="TENOR_RESOLVED", severity="info", message=(
                f"{tenor} from today ({today:%d %b %Y}) is an expiry of {vc['expiry']:%a %d %b %Y}"
                + (", moved off a weekend to the Monday" if rolled else "")
                + ". Say this date to the PM.")))
        if vc.get("stated_direction") == "with_carry":
            side, carry_notice = self._carry_side(vc.get("pair") or view.get("pair"),
                                                  vc.get("expiry") or view.get("expiry"), today)
            notices.append(carry_notice)
            if side is None:          # no pair yet, or no carry to earn: ask, as for any missing direction
                vc.pop("stated_direction")
            else:
                vc["stated_direction"] = side
        if "target" in vc and "stated_direction" not in vc and vc["target"].get("direction"):
            view.pop("stated_direction", None)  # a target that carries its direction replaces the old wording
        view.update(vc)
        for key in vc:
            sources[f"view.{key}"] = "host_inline"
        if any(n.code == "CARRY_DIRECTION" for n in notices):
            sources["view.stated_direction"] = "inferred"

        # Answers to questions asked on the referenced version.
        state = self.store.get_elicitation(prev.context_id, prev.version, caller) if prev is not None else None
        asked = {q.question_id: q for q in (state.questions if state else ())}
        objectives = base.objectives.model_dump()
        risk = base.risk.model_dump()
        sections = {"view": view, "objectives": objectives, "risk": risk}
        for answer in req.answers:
            q = asked.get(answer.question_id)
            if q is None:
                notices.append(Notice(code="UNKNOWN_QUESTION", message=f"No open question '{answer.question_id}'.",
                                      refers_to=(answer.question_id,)))
            elif q.issue == "direction_conflict" and answer.option_id == "keep_level":
                view.pop("stated_direction", None)
                sources["view.stated_direction"] = "pm_confirmed"
            elif q.issue == "direction_conflict" and answer.option_id == "keep_direction" and "target" not in vc:
                issue = "new_target"
            elif answer.option_id is not None:
                rule = next((r for r in self.elicitor_rules()["rules"] if r["issue"] == q.issue), None)
                option = next((o for o in (rule or {}).get("options", []) if o["option_id"] == answer.option_id), None)
                if option is None:
                    raise _Refused("unsupported", [Notice(code="UNKNOWN_OPTION", severity="error",
                                                          message=f"'{answer.option_id}' is not an option of "
                                                                  f"{answer.question_id}.")])
                for section, fields in option["update"].items():
                    sections[section].update(fields)
                    sources.update({f"{section}.{k}": "pm_confirmed" for k in fields})
                if rule.get("remember_answer") and view.get("pair"):
                    remember.append((_remember_key(q.issue, view["pair"]), answer.option_id))

        if view.get("pair") and (prev is None or view["pair"] != prev_pair):
            notices += self._apply_remembered(caller, req, sections, sources, view["pair"], prev_pair)

        new_view = None
        if view:
            if not {"pair", "expiry", "target"} <= set(view):
                issue = issue or "view"
            else:
                try:
                    new_view = PmView.model_validate(view)
                except ValueError as e:
                    raise _Refused("unsupported", [Notice(code="INVALID_VIEW", severity="error", message=str(e))])
        elif prev is None or base.view is None:
            issue = issue or "view"

        if req.reset:
            from v2.contracts.context import Objectives
            defaults = Objectives().model_dump()
            for path in req.reset:
                section, name = path.split(".", 1)
                objectives[name] = defaults[name]
                sources.pop(path, None)
            notices.append(Notice(code="FIELD_RESET", severity="info", message=(
                "Back to MacroTool's default, as if never stated: " + ", ".join(req.reset) + ".")))
        if req.objectives:
            upd = req.objectives.model_dump(exclude_none=True)
            objectives.update(upd)
            sources.update({f"objectives.{k}": "host_inline" for k in upd})
        if req.risk:
            upd = req.risk.model_dump(exclude_none=True, exclude={"clear_distribution"})
            risk.update(upd)
            sources.update({f"risk.{k}": "host_inline" for k in upd})
            if req.risk.clear_distribution:
                risk["distribution"] = None
        notices += _pay_at_target_default(objectives, sources)
        dist = risk.get("distribution")
        if dist and new_view is not None and (dist["pair"], dist["expiry"]) != (new_view.pair, new_view.expiry):
            if req.risk and req.risk.distribution is not None:
                raise _Refused("unsupported", [Notice(
                    code="KELLY_DISTRIBUTION_MISMATCH", severity="error",
                    message="The distribution given is for a different pair or expiry than the view.")])
            risk["distribution"] = None
            notices.append(Notice(
                code="KELLY_DISTRIBUTION_DROPPED", severity="warning",
                message=(f"The stated distribution was for {dist['pair']} expiring {dist['expiry']:%d-%b-%y}; "
                         f"it does not carry over to this trade, so a new one is needed for Kelly sizing."),
            ))
        report = risk.get("report_currency")
        if report and new_view is not None and report not in (new_view.pair[:3], new_view.pair[3:6]):
            if req.risk and req.risk.report_currency is not None:
                raise _Refused("unsupported", [Notice(
                    code="REPORT_CURRENCY", severity="error",
                    message=f"Amounts can be shown in {new_view.pair[:3]} or {new_view.pair[3:6]}, not {report}.")])
            risk["report_currency"] = None
            notices.append(Notice(
                code="REPORT_CURRENCY_DROPPED", severity="info",
                message=(f"Amounts were shown in {report}, which is not a currency of {new_view.pair}; they are "
                         f"back to the pair's default.")))
        try:
            inputs = AnalysisInputs.model_validate({"view": new_view.model_dump() if new_view else None,
                                                    "objectives": objectives, "risk": risk})
        except ValueError as e:
            raise _Refused("unsupported", [Notice(code="INVALID_INPUTS", severity="error", message=str(e))])
        draft = None
        if view and new_view is None:
            from v2.contracts.context import ViewUpdate
            draft = ViewUpdate.model_validate({k: v for k, v in view.items() if v is not None})
        return inputs, sources, notices, issue, remember, draft

    def _carry_side(self, pair: str | None, expiry: date | None, today: date) -> tuple[str | None, Notice]:
        """'A carry trade' with no direction → the side that earns the carry, read from spot and the forward to the
        view's expiry (3 months when there is none yet). → (direction, CARRY_DIRECTION notice), or (None, a notice
        saying what to ask) when there is no pair yet or the forward equals spot."""
        from pricing.forwards import rate_context_for_snapshot

        from v2.engine.dates import expiry_from_tenor
        from v2.engine.facade import carry_direction, direction_in_words
        from v2.service.rounding import level_decimals

        if not pair:
            return None, Notice(code="CARRY_NEEDS_PAIR", severity="warning",
                                message="A carry trade's direction depends on the pair: ask which pair, then send it "
                                        "with stated_direction with_carry.")
        if pair not in self.market.snapshot.currencies:
            raise _Refused("unsupported", [Notice(
                code="UNSUPPORTED_PAIR", severity="error",
                message=f"{pair} is not available. Supported pairs: {', '.join(self.market.pairs)}.")])
        when = expiry or expiry_from_tenor(today, "3m")[0]
        ccy = self.market.snapshot.get(pair)
        spot = ccy.spot
        fwd = rate_context_for_snapshot(ccy, max(1, (when - today).days) / 365.0).forward
        side = carry_direction(fwd, spot)
        if side is None:
            return None, Notice(code="NO_CARRY", severity="warning",
                                message=f"The {pair} forward equals spot, so neither side earns carry: ask the PM "
                                        "which way.")
        places = level_decimals(pair)
        high = pair[3:6] if side == "base_lower" else pair[:3]
        low = pair[:3] if side == "base_lower" else pair[3:6]
        return side, Notice(code="CARRY_DIRECTION", severity="warning", message=(
            f"Carry trade read as {direction_in_words(pair, side)}. The forward to {when:%d %b %Y} "
            f"({fwd:.{places}f}) is {'above' if side == 'base_lower' else 'below'} spot ({spot:.{places}f}), so "
            f"{high} pays the higher rate and holding {high} against {low} earns the carry. Tell the PM this is "
            f"MacroTool's reading of 'carry trade' and let them correct it. If the view is not complete yet, send "
            f"stated_direction {side} with the rest of it."))

    def _apply_remembered(self, caller: Owner, req: PrepareAnalysisRequest, sections: dict, sources: dict,
                          pair: str, prev_pair: str | None) -> list:
        """Fill fields from the client's earlier answers for this pair (rules with remember_answer). Answers are
        kept per pair: a PM who takes open-ended risk on USDJPY may not on USDBRL (founder via Vincent, 15 and
        18 Dec). Skips a rule when the request sets any of its fields (what the host sends now wins) or the PM
        stated it in this conversation. A remembered answer for the previous pair does not carry to the new one."""
        from v2.contracts.context import Objectives, RiskAssumptions
        from v2.private.elicitation.elicitor import _fill_plain
        sent = {f"view.{k}" for k in (req.view_change.model_dump(exclude_none=True) if req.view_change else {})} \
            | {f"objectives.{k}" for k in (req.objectives.model_dump(exclude_none=True) if req.objectives else {})} \
            | {f"risk.{k}" for k in (req.risk.model_dump(exclude_none=True) if req.risk else {})}
        saved = self.store.get_client_answers(caller)
        notices = []
        defaults = {"objectives": Objectives().model_dump(), "risk": RiskAssumptions().model_dump()}
        for rule in self.elicitor_rules()["rules"]:
            if not (rule.get("enabled") and rule.get("remember_answer")):
                continue
            rule_paths = {f"{sec}.{k}" for o in rule.get("options", ()) for sec, fields in o["update"].items()
                          for k in fields}
            if rule_paths & sent or any(sources.get(p) not in (None, "client_profile") for p in rule_paths):
                continue
            carried = [p for p in rule_paths if sources.get(p) == "client_profile"]
            for p in carried:              # the previous pair's remembered answer: not for this pair
                sec, name = p.split(".", 1)
                if sec in defaults:
                    sections[sec][name] = defaults[sec][name]
                sources.pop(p, None)
            saved_answer = saved.get(_remember_key(rule["issue"], pair))
            option = next((o for o in rule.get("options", ()) if saved_answer and o["option_id"] == saved_answer["option_id"]),
                          None)
            if option is None:     # never answered for this pair, or the rule's options changed since: ask again
                if carried:
                    notices.append(Notice(code="CLIENT_PREFERENCE_NOT_CARRIED", severity="info", message=(
                        f"The PM's earlier answer to \"{_fill_plain(rule['wording'])}\" was for {prev_pair}; "
                        f"answers are kept per pair, so it does not apply to {pair}.")))
                continue
            for section, fields in option["update"].items():
                sections[section].update(fields)
            sources.update({f"{sec}.{k}": "client_profile" for sec, fields in option["update"].items() for k in fields})
            notices.append(Notice(
                code="CLIENT_PREFERENCE_APPLIED", severity="warning",
                message=f"Using the PM's earlier answer for {pair} to \"{_fill_plain(rule['wording'])}\": "
                        f"\"{_fill_plain(option['label'])}\". Tell the PM; if it has changed, send the new "
                        f"preference in objectives.",
                refers_to=(f"q-{rule['issue'].replace('_', '-')}",)))
        return notices


def _remember_key(issue: str, pair: str) -> str:
    """Remembered answers are stored per client per pair: 'tail_side|USDBRL'. Answers saved before 2026-12-19 have
    no pair and are no longer read; the PM is asked again, once per pair."""
    return f"{issue}|{pair}"


# --- deterministic questions the service itself asks -----------------------------


def _q_view(ctx) -> Question:
    return Question(
        question_id="q-view", issue="view", priority=1, blocking=True,
        wording="Which currency pair, expiry date and target level (or just the direction) do you have in mind?",
        reason="Nothing can be priced until the pair, expiry and target are known.",
        answer_kind="context_field", context_field="view_change",
        decision_consequence="Defines the trade.",
    )


def _q_direction(ctx) -> Question:
    view = ctx.inputs.view
    return Question(
        question_id="q-direction", issue="direction_conflict", priority=1, blocking=True,
        wording=(f"You said {view.pair} would go {'up' if view.stated_direction == 'base_higher' else 'down'}, "
                 f"but the target is on the other side of today's spot. Which is right?"),
        reason="The direction decides whether calls or puts are used.",
        answer_kind="choice",
        options=(AnswerOption(option_id="keep_level", label="The target level is right"),
                 AnswerOption(option_id="keep_direction", label="The direction is right; I'll give a new target")),
        decision_consequence="Flips every structure between calls and puts.",
    )


def _q_new_target(ctx) -> Question:
    return Question(
        question_id="q-target", issue="new_target", priority=1, blocking=True,
        wording="What target level goes with that direction?",
        reason="The current target contradicts the direction you confirmed.",
        answer_kind="context_field", context_field="view_change.target",
        decision_consequence="Sets the target.",
    )


_QUESTIONS = {"view": _q_view, "direction_conflict": _q_direction, "new_target": _q_new_target}


def _idea(facade: EngineFacade, inputs: AnalysisInputs) -> str | None:
    """The idea's direction (pair + direction = one idea). Forward-relative when resolvable."""
    try:
        return facade.resolve(inputs).direction
    except Unsupported:
        view = inputs.view
        return view.stated_direction or getattr(view.target, "direction", None) if view else None


_STATED = {"pm_confirmed", "pm_stated_in_brief", "host_inline", "client_profile"}


def _deriver(field_sources: dict):
    """What an answer does once applied, beyond its own fields: the defaults _apply_updates derives from it."""
    def derive(inputs: AnalysisInputs, update: dict) -> AnalysisInputs:
        sources = {**field_sources, **{f"{sec}.{k}": "pm_confirmed" for sec, fields in update.items() for k in fields}}
        objectives = inputs.objectives.model_dump()
        _pay_at_target_default(objectives, sources)
        return inputs.model_copy(update={"objectives": type(inputs.objectives).model_validate(objectives)})
    return derive


def _pay_at_target_default(objectives: dict, sources: dict) -> list[Notice]:
    """'It stops at the target' → must pay at the target (founder, 2026-12-09).

    When the PM has said the move ends around the target (participate_beyond_target stated false, e.g. the
    overshoot question answered 'the target is sufficiently aggressive') and nobody has said whether the trade must
    pay at the target, it must: recommending packages that pay nothing at the level the PM thinks spot stops at
    missed the point in testing (USDBRL 5.60: the top four paid nothing at 5.60). Marked 'inferred' so the client
    says so; the PM's own answer always wins, and the default is withdrawn if its reason goes away."""
    stops_there = (sources.get("objectives.participate_beyond_target") in _STATED
                   and not objectives.get("participate_beyond_target"))
    pay_source = sources.get("objectives.pay_at_target")
    if stops_there and pay_source is None:
        objectives["pay_at_target"] = True
        sources["objectives.pay_at_target"] = "inferred"
        return [Notice(code="PAY_AT_TARGET_DEFAULT", severity="info", message=(
            "The PM said the move ends around the target, so MacroTool only recommends structures that make money "
            "if spot finishes at the target. Tell the PM; if they don't need that, send objectives.pay_at_target "
            "false."))]
    if pay_source == "inferred" and not stops_there:
        objectives["pay_at_target"] = False
        del sources["objectives.pay_at_target"]
    return []


def _summary(trade: ResolvedTrade) -> str:
    """The one paragraph the host shows the PM to confirm (D9, founder 2026-12-09): the trade, the dates, any
    restrictions in plain words ("No restrictions." when there are none), then sizing with defaults labelled.
    Objective and trade management are left out: they change nothing today (information model Q1)."""
    from v2.service.rounding import level_decimals

    rv, inputs = trade.resolved_view, trade.inputs
    obj = inputs.objectives
    move = rv.direction_in_words.split(":", 1)[0].removeprefix(rv.pair).strip() or (
        "higher" if rv.direction == "base_higher" else "lower")
    words = rv.direction_in_words.split(": ", 1)[1] if ": " in rv.direction_in_words else ""
    target = (f"to {_quoted_level(rv.target_level, level_decimals(rv.pair))}" if rv.target_level is not None
              else "(no target level)")
    tails = {"lower_spot": "no open tail if spot falls", "higher_spot": "no open tail if spot rises",
             "both": "no open tail on either side", "against_view": "no open tail against the view",
             "with_view": "no open tail with the view"}
    kinds = {"Avoid complex structures": "simple structures only", "Avoid tail-risky structures": "defined loss only",
             "Avoid capped structures": "no capped structures"}
    limits = [kinds[obj.structure_constraint]] if obj.structure_constraint in kinds else []
    limits += [tails[obj.tail_constraint]] if obj.tail_constraint in tails else []
    limits += ["must keep paying if spot runs past the target"] if obj.participate_beyond_target else []
    limits += ["must make money at the target itself"] if obj.pay_at_target else []
    limits += ["mustn't give back gains if spot runs past the target"] if obj.keep_gains_past_target else []
    sizing = ("fractional Kelly on your stated distribution" if trade.sizing_spec is not None
              else f"a fixed loss budget set for {trade.target_rr:.3g}-to-1 reward to risk"
              + {"default": " (the default; ask for a different ratio to change it)", "stated": " (your ratio)",
                 "loss_budget": " (from your loss amount)"}[trade.target_rr_source])
    today = trade.market_fields["today"]
    ndf = {"ndf": f" {rv.pair} is non-deliverable: its NDF is the outright forward.",
           "cash_settled": f" {rv.pair} options are cash-settled in {rv.pair[3:]}."}.get(rv.settlement, "")
    return (f"{rv.pair} {move}" + (f" ({words})" if words else "")
            + f" {target} by {rv.expiry:%d %b %Y} ({rv.horizon_days} days from today, "
            f"{today:%d %b %Y}), priced with {rv.option_side}s against the forward.{ndf} "
            + (f"Restrictions: {'; '.join(limits)}. " if limits else "No restrictions. ")
            + f"Sized to {sizing}, on a linear-equivalent size of {trade.capital_report:,.0f} {trade.report_ccy}"
            + (" (the default; give yours to change it)." if trade.capital_source == "default" else "."))


def _quoted_level(level: float, places: int) -> str:
    """A level as the market quotes it, without padding: at most ``places`` decimals, at least two
    (5.6 → 5.60, 1.1805 → 1.1805, 145 → 145.00). A pair quoted in whole units (BTCUSD) has no decimals,
    and one quoted to one decimal (ETHUSD) keeps that one."""
    text = f"{level:.{places}f}"
    if places < 2:
        return f"{level:,.{places}f}"
    whole, _, frac = text.partition(".")
    frac = frac.rstrip("0")
    return f"{whole}.{frac.ljust(2, '0')}"


# --- mismatch helpers ---------------------------------------------------------------


def _flat(inputs: AnalysisInputs) -> dict[str, object]:
    dump = inputs.model_dump(mode="json")
    out = {}
    for section in ("objectives", "risk"):
        for k, v in dump[section].items():
            out[f"{section}.{k}"] = v
    for k, v in (dump["view"] or {}).items():
        out[f"view.{k}"] = v
    return out


def _diff_inputs(held: AnalysisInputs, restated: AnalysisInputs) -> list[ContextMismatch]:
    a, b = _flat(held), _flat(restated)
    return [ContextMismatch(field=k, held=_txt(a.get(k)), restated=_txt(b.get(k)))
            for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]


def _diff_restatement(view: PmView | None, r) -> list[ContextMismatch]:
    held = view.model_dump(mode="json") if view else {}
    out = []
    for k, v in r.model_dump(mode="json", exclude_none=True).items():
        if held.get(k) != v:
            out.append(ContextMismatch(field=f"view.{k}", held=_txt(held.get(k)), restated=_txt(v)))
    return out


def _one_per_field(mismatches):
    seen, out = set(), []
    for m in mismatches:
        if m.field not in seen:
            seen.add(m.field)
            out.append(m)
    return out


def _txt(v) -> str:
    if v is None:
        return "not set"
    if isinstance(v, dict):
        return ", ".join(f"{k}={_txt(x)}" for k, x in v.items())
    return str(v)
