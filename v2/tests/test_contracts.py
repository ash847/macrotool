"""Stage 1 contract guards: the rules the plan makes structural, not prompt-based."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone

import pytest
from pydantic import ValidationError

from v2.contracts import (
    AnalysisContext,
    AnalysisInputs,
    AssessTradeRequest,
    CompareStructuresRequest,
    ContextRef,
    ElicitationState,
    FigureRef,
    PrepareAnalysisRequest,
    PrepareAnalysisResult,
    PriceStructureRequest,
    Question,
    StructureSpec,
    Versions,
)
from v2.contracts.common import ContextMismatch, Money, Notice
from v2.contracts.context import (
    Objectives,
    ObjectivesUpdate,
    Owner,
    PmView,
    RiskAssumptions,
    RiskUpdate,
    SnapshotRef,
    StatedDistribution,
    TargetLevel,
    TargetMove,
    ViewUpdate,
)
from v2.contracts.elicitation import Answer, AnswerOption
from v2.contracts.structures import PricedLeg, StructureEvidence
from v2.contracts.tools import (
    AssessmentPoint,
    CandidateResult,
    CellPnl,
    CompareStructuresResult,
    ScenarioCell,
    ScenarioSet,
)
from v2.eval.case_schema import Case, PmProfile

NOW = datetime(2026, 11, 19, tzinfo=timezone.utc)
VERSIONS = Versions(service="0", contracts="0.2.0", engine="0", engine_config="cfg", snapshot_id="snap-1")
FEB, MAY = date(2027, 2, 19), date(2027, 5, 19)
TODAY = date(2026, 11, 19)
VIEW = PmView(pair="USDBRL", expiry=FEB, target=TargetLevel(level=5.60))


def _context(**kw) -> AnalysisContext:
    base = dict(
        context_id="ctx-1",
        version=1,
        owner=Owner(tenant_id="t1", user_id="u1"),
        created_at=NOW,
        snapshot=SnapshotRef(snapshot_id="snap-1", as_of=date(2026, 11, 19), source="synthetic", illustrative=True),
        inputs=AnalysisInputs(view=VIEW),
    )
    base.update(kw)
    return AnalysisContext(**base)


def _question(**kw) -> Question:
    base = dict(
        question_id="q1", issue="tail_side", wording="Both sides, or only higher/lower spot?",
        priority=1, reason="Changes which structures are allowed.", blocking=True,
        decision_consequence="SECRET: excludes 1x2 and seagull on the chosen side.",
    )
    base.update(kw)
    return Question(**base)


def _prepare(**kw) -> PrepareAnalysisResult:
    base = dict(request_id="r1", context_id="ctx-1", context_version=1, status="complete",
                versions=VERSIONS, readiness="ready", context_summary="Long USDBRL to 5.60.")
    base.update(kw)
    return PrepareAnalysisResult(**base)


# --- Private fields never reach the host --------------------------------------


def test_host_question_drops_private_fields():
    dumped = _question().for_host().model_dump()
    assert "decision_consequence" not in dumped and "issue" not in dumped
    assert "SECRET" not in json.dumps(dumped)


def test_prepare_result_cannot_carry_internal_question():
    with pytest.raises(ValidationError):
        _prepare(status="needs_input", readiness="blocked", questions=(_question(),))


def test_context_holds_no_private_question_records():
    assert "questions" not in AnalysisContext.model_fields
    state = ElicitationState(context_id="ctx-1", version=1, questions=(_question(),))
    assert "SECRET" in state.model_dump_json()           # private state is separate…
    assert "SECRET" not in _context().model_dump_json()  # …and never inside the context


# --- Elicitation shape -----------------------------------------------------------


def test_at_most_three_questions_per_round():
    qs = tuple(_question(question_id=f"q{i}", priority=i, blocking=False).for_host() for i in range(1, 5))
    with pytest.raises(ValidationError):
        _prepare(readiness="ready_with_defaults", questions=qs)


@pytest.mark.parametrize("readiness, blocking", [("ready", True), ("blocked", False)])
def test_readiness_matches_blocking_questions(readiness, blocking):
    with pytest.raises(ValidationError):
        _prepare(readiness=readiness, questions=(_question(blocking=blocking).for_host(),))


def test_unsupported_and_mismatch_are_expressible_without_questions():
    assert _prepare(readiness="unsupported", status="unsupported", context_summary=None,
                    notices=(Notice(code="UNSUPPORTED_PAIR", message="x", severity="error"),))
    assert _prepare(readiness="mismatch", status="needs_input", context_summary=None,
                    mismatches=(ContextMismatch(field="view.expiry", held="19-Feb-27", restated="19-May-27"),))
    with pytest.raises(ValidationError):
        _prepare(readiness="unsupported", context_summary=None)      # needs an error notice


def test_choice_questions_carry_options_and_typed_answers():
    q = _question(answer_kind="choice", options=(
        AnswerOption(option_id="lower", label="Only if USDBRL falls"),
        AnswerOption(option_id="both", label="Both sides")))
    assert q.for_host().options[0].option_id == "lower"
    with pytest.raises(ValidationError):
        _question(answer_kind="choice")                              # no options
    with pytest.raises(ValidationError):
        Answer(question_id="q1", option_id="lower", answer_text="lower")


def test_blocking_question_has_no_default():
    with pytest.raises(ValidationError):
        _question(default_if_unanswered="assume both").for_host()


def test_new_analysis_needs_brief_or_view():
    with pytest.raises(ValidationError):
        PrepareAnalysisRequest()
    assert PrepareAnalysisRequest(brief="Long USDBRL to 5.60 by Feb")


def test_risk_can_be_set_without_free_text():
    req = PrepareAnalysisRequest(
        context=ContextRef(context_id="ctx-1", version=1),
        risk=RiskUpdate(loss_budget=Money(amount=250_000, currency="USD")),
    )
    assert req.risk.loss_budget.currency == "USD"


def test_updates_are_partial():
    # A follow-up that only changes the objective must not carry a tail-constraint value.
    upd = ObjectivesUpdate(primary_objective="Keep cost low")
    assert upd.model_dump(exclude_none=True) == {"primary_objective": "Keep cost low"}
    with pytest.raises(ValidationError):
        ViewUpdate(expiry=FEB, tenor="3m")


# --- Context versioning ----------------------------------------------------------


def _revise(ctx, new_version, **view_changes):
    view = ctx.inputs.view.model_copy(update=view_changes)
    return ctx.revise(new_version=new_version, created_at=NOW, inputs=ctx.inputs.model_copy(update={"view": view}))


def test_revise_creates_new_version_without_touching_old():
    v1 = _context()
    v2 = _revise(v1, 2, target=TargetLevel(level=5.80))
    assert (v2.context_id, v2.version, v2.parent_version) == ("ctx-1", 2, 1)
    assert v1.inputs.view.target.level == 5.60
    assert v1.pricing_key(TODAY) != v2.pricing_key(TODAY)   # old prices are not current for v2


def test_versions_branch_and_evidence_comes_back():
    v1 = _context()
    v2 = _revise(v1, 2, expiry=MAY)               # "what if May?"
    v3 = v1.revise(new_version=3, created_at=NOW, inputs=v1.inputs)   # "back to February", from v1
    assert v3.parent_version == 1
    assert v3.pricing_key(TODAY) == v1.pricing_key(TODAY) != v2.pricing_key(TODAY)


def test_non_pricing_change_keeps_prices_but_not_assessments():
    v1 = _context()
    v2 = _revise(v1, 2, expected_path="late_move")
    assert v2.pricing_key(TODAY) == v1.pricing_key(TODAY)
    assert v2.assessment_key(TODAY) != v1.assessment_key(TODAY)


def test_pair_change_is_a_new_context_not_a_revision():
    with pytest.raises(ValueError):
        _revise(_context(), 2, pair="USDMXN")


def test_version_tree_is_checked():
    with pytest.raises(ValidationError):
        _context(version=3, parent_version=3)
    with pytest.raises(ValidationError):
        _context(version=2)                       # parent missing
    with pytest.raises(ValueError):
        _context(version=3, parent_version=1).revise(new_version=2, created_at=NOW, inputs=AnalysisInputs(view=VIEW))


def test_context_is_immutable():
    ctx = _context()
    with pytest.raises(ValidationError):
        ctx.version = 5


def test_context_ref_requires_version():
    with pytest.raises(ValidationError):
        ContextRef(context_id="ctx-1")


def test_unknown_fields_rejected():
    with pytest.raises(ValidationError):
        PrepareAnalysisRequest(brief="x", hidden_field=1)


def test_stated_direction_conflict_with_move_target_rejected():
    with pytest.raises(ValidationError):
        PmView(pair="USDBRL", expiry=FEB, stated_direction="base_lower",
               target=TargetMove(pct=5, direction="base_higher"))


# --- Read tools work without the private layer -----------------------------------


def test_price_accepts_inline_inputs_without_context():
    req = PriceStructureRequest(inputs=AnalysisInputs(view=VIEW),
                                structure=StructureSpec(grammar="25Δ vanilla"))
    assert req.context is None


def test_read_tool_needs_some_trade():
    with pytest.raises(ValidationError):
        PriceStructureRequest(structure=StructureSpec(grammar="25Δ vanilla"))
    with pytest.raises(ValidationError):   # a restatement checks a context; it cannot stand alone
        CompareStructuresRequest(restatement={"pair": "USDBRL"})


def test_assess_takes_one_subject():
    with pytest.raises(ValidationError):
        AssessTradeRequest(context=ContextRef(context_id="c", version=1), subject_evidence_id="ev-1",
                           subject_structure=StructureSpec(grammar="25Δ vanilla"))


# --- Kelly rule is structural --------------------------------------------------------


def _dist(pair="USDBRL", expiry=FEB):
    return StatedDistribution(pair=pair, expiry=expiry, levels=(5.0, 5.4, 5.8), probs=(0.3, 0.5, 0.2))


def test_distribution_for_this_trade_is_accepted():
    ctx = _context(inputs=AnalysisInputs(view=VIEW, risk=RiskAssumptions(sizing_method="kelly", distribution=_dist())))
    assert ctx.inputs.risk.distribution is not None


@pytest.mark.parametrize("pair, expiry", [("USDMXN", FEB), ("USDBRL", MAY)])
def test_distribution_for_another_trade_is_rejected(pair, expiry):
    with pytest.raises(ValidationError):
        AnalysisInputs(view=VIEW, risk=RiskAssumptions(sizing_method="kelly", distribution=_dist(pair, expiry)))


def test_changing_expiry_without_dropping_distribution_fails_loudly():
    ctx = _context(inputs=AnalysisInputs(view=VIEW, risk=RiskAssumptions(sizing_method="kelly", distribution=_dist())))
    with pytest.raises(ValidationError):
        _revise(ctx, 2, expiry=MAY)


@pytest.mark.parametrize("probs", [(0.5, 0.5), (0.5, 0.6, -0.1), (0.2, 0.2, 0.2)])
def test_distribution_shape_validated(probs):
    with pytest.raises(ValidationError):
        StatedDistribution(pair="USDBRL", expiry=FEB, levels=(5.0, 5.4, 5.8), probs=probs)


# --- Structures: family + slots; strike vs delta is decided by the field ----------


def test_typed_slots_round_trip():
    spec = StructureSpec(family="1x1.5_spread", slots=(
        {"role": "long", "anchor": {"kind": "delta", "delta": 34}},
        {"role": "short", "anchor": {"kind": "strike", "level": 5.60}},
    ))
    again = StructureSpec.model_validate_json(spec.model_dump_json())
    assert again == spec
    assert again.slots[1].anchor.kind == "strike"


@pytest.mark.parametrize("kw", [
    {},                                                         # neither form
    {"grammar": "25Δ vanilla", "family": "vanilla", "slots": ({"role": "strike", "anchor": {"kind": "atmf"}},)},
    {"family": "vanilla", "slots": ()},                         # no slots
    {"slots": ({"role": "strike", "anchor": {"kind": "atmf"}},)},  # no family
    {"family": "1x1_spread", "slots": ({"role": "long", "anchor": {"kind": "atmf"}},
                                       {"role": "long", "anchor": {"kind": "delta", "delta": 25}})},  # dup role
    {"family": "1x2_spread", "short_ratio": 1.3, "slots": ({"role": "long", "anchor": {"kind": "atmf"}},)},
])
def test_structure_shape_rules(kw):
    with pytest.raises(ValidationError):
        StructureSpec(**kw)


def test_slots_have_no_side_or_option_type():
    # Sides come from the family, call/put from the view: the contract cannot say otherwise.
    with pytest.raises(ValidationError):
        StructureSpec(family="vanilla", slots=({"role": "strike", "side": "short", "anchor": {"kind": "atmf"}},))


@pytest.mark.parametrize("delta", [5, 55])
def test_delta_range(delta):
    with pytest.raises(ValidationError):
        StructureSpec(family="vanilla", slots=({"role": "strike", "anchor": {"kind": "delta", "delta": delta}},))


# --- Assessments: facts cite evidence; figures are never written by a model ---------


def test_fact_without_evidence_rejected():
    with pytest.raises(ValidationError):
        AssessmentPoint(kind="objection", statement="Premium is cheap.", basis="fact")


@pytest.mark.parametrize("text", ["Premium is 2.1% of notional.", "Gain falls away above 5.85.", "Costs 250000."])
def test_written_figures_rejected(text):
    with pytest.raises(ValidationError):
        AssessmentPoint(kind="objection", statement=text, basis="fact", evidence_refs=("ev-1",))


def test_figures_by_placeholder_accepted():
    p = AssessmentPoint(kind="objection", basis="fact",
                        statement="The 1x2 gives back its gain above {fig:0}.",
                        figures=(FigureRef(evidence_id="ev-12", field="breakevens[1]"),))
    assert p.figures[0].evidence_id == "ev-12"
    with pytest.raises(ValidationError):   # placeholder without a figure
        AssessmentPoint(kind="objection", basis="fact", statement="Above {fig:0} and {fig:1}.",
                        figures=(FigureRef(evidence_id="ev-12", field="breakevens[1]"),))


def test_judgment_may_stand_without_evidence():
    assert AssessmentPoint(kind="unresolved_assumption", statement="Path is unknown.", basis="judgment")


def test_alternative_must_be_named():
    with pytest.raises(ValidationError):
        AssessmentPoint(kind="favours_alternative", statement="x", basis="judgment")


# --- Comparison: no hidden ranking -------------------------------------------------


def _evidence(eid="ev-1"):
    return StructureEvidence(
        evidence_id=eid, context_id="ctx-1", context_version=1, pricing_key="k", family="vanilla",
        label="ATMF call", legs=(PricedLeg(role="strike", side="long", ratio=1, option_type="call", strike=5.5,
                                           vol_pct=15.0, delta=50, read_as="ATMF"),),
        premium=Money(amount=1, currency="USD"), premium_pct=2.0, is_zero_cost=False,
        notional=Money(amount=100, currency="USD"), notional_basis="fixed_loss", sizing_note="x",
        payoff_summary="x", max_loss=Money(amount=1, currency="USD"), max_loss_basis="contractual",
        can_lose_beyond_premium=False, lower_spot_tail=False, higher_spot_tail=False,
    )


def _scenarios():
    return ScenarioSet(evidence_id="sc-1", context_id="ctx-1", context_version=1, pricing_key="k", cells=(
        ScenarioCell(cell_id="c1", row="Expiry", column="K", label="Target · Expiry", time_fraction=1,
                     spot=5.6, forward=5.6),))


def _pnl():
    return {"c1": CellPnl(pct=1.0, amount=Money(amount=1, currency="USD"))}


def _compare(*candidates, **kw):
    return CompareStructuresResult(request_id="r", context_id="ctx-1", context_version=1, status="complete",
                                   versions=VERSIONS, scenarios=_scenarios(), candidates=candidates, **kw)


def _cand(rank, origin="requested", pnl=None, eid="ev-1"):
    return CandidateResult(structure=_evidence(eid), pnl_by_cell=_pnl() if pnl is None else pnl,
                           origin=origin, rank=rank)


def test_comparison_is_always_ranked_in_order():
    assert _compare(_cand(1), _cand(2, "vanilla_reference", eid="ev-2"))
    with pytest.raises(ValidationError):
        CandidateResult(structure=_evidence(), pnl_by_cell=_pnl(), origin="requested")   # rank required
    with pytest.raises(ValidationError):
        _compare(_cand(2), _cand(1, "vanilla_reference", eid="ev-2"))                    # out of order
    with pytest.raises(ValidationError):
        _compare(_cand(1), _cand(1, "vanilla_reference", eid="ev-2"))                    # tie


def test_engine_alternatives_need_a_stated_basis():
    with pytest.raises(ValidationError):
        _compare(_cand(1, "engine_alternative"))
    assert _compare(_cand(1, "engine_alternative"), alternatives_basis="Top families by fit for this view.")


def test_candidate_pnl_must_cover_every_cell():
    with pytest.raises(ValidationError):
        _compare(_cand(1, pnl={}))


def test_flexible_ratio_spread():
    spec = StructureSpec(family="ratio_spread", short_ratio=3, slots=(
        {"role": "long", "anchor": {"kind": "atmf"}},
        {"role": "short", "anchor": {"kind": "delta", "delta": 20}},
    ))
    assert spec.short_ratio == 3
    with pytest.raises(ValidationError):   # a ratio spread must say its ratio
        StructureSpec(family="ratio_spread", slots=spec.slots)
    with pytest.raises(ValidationError):   # 1x1 or below is not a ratio spread
        StructureSpec(family="ratio_spread", short_ratio=1, slots=spec.slots)


# --- Eval cases ---------------------------------------------------------------------


def test_fixed_information_case_uses_typed_inputs():
    case = Case(case_id="c1", use="holdout", provenance="founder", track="fixed_information",
                should_invoke_macrotool=True, snapshot_id="snap-1", brief="x",
                complete_inputs=AnalysisInputs(view=VIEW, objectives=Objectives(tail_constraint="lower_spot")))
    assert case.complete_inputs.objectives.tail_constraint == "lower_spot"


def test_interactive_case_needs_truth_inputs():
    with pytest.raises(ValidationError):
        Case(case_id="c1", use="holdout", provenance="founder", track="interactive",
             should_invoke_macrotool=True, snapshot_id="snap-1", brief="x",
             pm_profile=PmProfile(known_facts={}))


# --- Every request model yields a JSON schema (the MCP adapter builds on this) ------


@pytest.mark.parametrize("model", [
    PrepareAnalysisRequest, PriceStructureRequest, CompareStructuresRequest, AssessTradeRequest,
])
def test_request_models_have_json_schema(model):
    schema = model.model_json_schema()
    json.dumps(schema)
    assert schema["type"] == "object"
