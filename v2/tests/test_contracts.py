"""Stage 1 contract guards: the rules the plan makes structural, not prompt-based."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone

import pytest
from pydantic import ValidationError

from v2.contracts import (
    AnalysisContext,
    AssessTradeRequest,
    CompareStructuresRequest,
    PrepareAnalysisRequest,
    PrepareAnalysisResult,
    PriceStructureRequest,
    Question,
    StructureSpec,
    Versions,
)
from v2.contracts.context import Owner, PmView, RiskAssumptions, SnapshotRef, StatedDistribution, TargetLevel
from v2.contracts.tools import AssessmentPoint

NOW = datetime(2026, 11, 19, tzinfo=timezone.utc)
VERSIONS = Versions(service="0", contracts="0.1.0", engine="0", engine_config="cfg", snapshot_id="snap-1")


def _context(**kw) -> AnalysisContext:
    base = dict(
        context_id="ctx-1",
        version=1,
        owner=Owner(tenant_id="t1", user_id="u1"),
        created_at=NOW,
        snapshot=SnapshotRef(snapshot_id="snap-1", as_of=date(2026, 11, 19), source="synthetic", illustrative=True),
        view=PmView(pair="USDBRL", expiry=date(2027, 2, 19), target=TargetLevel(level=5.60)),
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


# --- Private fields never reach the host --------------------------------------


def test_host_question_drops_private_consequence():
    host = _question().for_host()
    assert "decision_consequence" not in host.model_dump()
    assert "SECRET" not in host.model_dump_json()


def test_prepare_result_cannot_carry_internal_question():
    with pytest.raises(ValidationError):
        PrepareAnalysisResult(
            request_id="r1", context_id="ctx-1", context_version=1, status="needs_input",
            versions=VERSIONS, readiness="blocked", questions=(_question(),), context_summary="x",
        )


def test_prepare_result_serialised_has_no_private_text():
    res = PrepareAnalysisResult(
        request_id="r1", context_id="ctx-1", context_version=1, status="needs_input",
        versions=VERSIONS, readiness="blocked", questions=(_question().for_host(),), context_summary="x",
    )
    assert "SECRET" not in res.model_dump_json()


# --- Elicitation shape -----------------------------------------------------------


def test_at_most_three_questions_per_round():
    qs = tuple(_question(question_id=f"q{i}", priority=i, blocking=False).for_host() for i in range(1, 5))
    with pytest.raises(ValidationError):
        PrepareAnalysisResult(
            request_id="r1", context_id="ctx-1", context_version=1, status="complete",
            versions=VERSIONS, readiness="ready_with_defaults", questions=qs, context_summary="x",
        )


@pytest.mark.parametrize("readiness, blocking", [("ready", True), ("blocked", False)])
def test_readiness_matches_blocking_questions(readiness, blocking):
    with pytest.raises(ValidationError):
        PrepareAnalysisResult(
            request_id="r1", context_id="ctx-1", context_version=1, status="complete",
            versions=VERSIONS, readiness=readiness,
            questions=(_question(blocking=blocking).for_host(),), context_summary="x",
        )


def test_new_analysis_needs_brief_or_view():
    with pytest.raises(ValidationError):
        PrepareAnalysisRequest()
    assert PrepareAnalysisRequest(brief="Long USDBRL to 5.60 by Feb")


# --- Context versioning ----------------------------------------------------------


def test_revise_creates_next_version_and_drops_old_evidence():
    v1 = _context(evidence_ids=("ev-1",))
    v2 = v1.revise(created_at=NOW, view=v1.view.model_copy(update={"target": TargetLevel(level=5.80)}))
    assert (v2.context_id, v2.version, v2.parent_version) == ("ctx-1", 2, 1)
    assert v2.view.target.level == 5.80
    assert v2.evidence_ids == ()          # never reuse prices computed under old assumptions
    assert v1.version == 1 and v1.view.target.level == 5.60   # v1 unchanged


def test_revise_cannot_change_identity_or_owner():
    with pytest.raises(ValueError):
        _context().revise(created_at=NOW, owner=Owner(tenant_id="t2", user_id="u2"))


def test_context_is_immutable():
    ctx = _context()
    with pytest.raises(ValidationError):
        ctx.version = 5


def test_version_chain_is_checked():
    with pytest.raises(ValidationError):
        _context(version=3, parent_version=1)


def test_unknown_fields_rejected():
    with pytest.raises(ValidationError):
        PrepareAnalysisRequest(brief="x", hidden_field=1)


# --- Kelly rule is structural --------------------------------------------------------


def _dist(pair="USDBRL", expiry=date(2027, 2, 19)):
    return StatedDistribution(pair=pair, expiry=expiry, bins=(5.0, 5.4, 5.8, 6.2), probs=(0.3, 0.5, 0.2))


def test_distribution_for_this_trade_is_accepted():
    ctx = _context(risk=RiskAssumptions(sizing_method="kelly", distribution=_dist()))
    assert ctx.risk.distribution is not None


@pytest.mark.parametrize("pair, expiry", [("USDMXN", date(2027, 2, 19)), ("USDBRL", date(2027, 5, 19))])
def test_distribution_for_another_trade_is_rejected(pair, expiry):
    with pytest.raises(ValidationError):
        _context(risk=RiskAssumptions(sizing_method="kelly", distribution=_dist(pair, expiry)))


def test_changing_expiry_without_dropping_distribution_fails_loudly():
    ctx = _context(risk=RiskAssumptions(sizing_method="kelly", distribution=_dist()))
    with pytest.raises(ValidationError):
        ctx.revise(created_at=NOW, view=ctx.view.model_copy(update={"expiry": date(2027, 5, 19)}))


@pytest.mark.parametrize("probs", [(0.5, 0.5), (0.5, 0.6, -0.1), (0.2, 0.2, 0.2)])
def test_distribution_shape_validated(probs):
    with pytest.raises(ValidationError):
        StatedDistribution(pair="USDBRL", expiry=date(2027, 2, 19), bins=(5.0, 5.4, 5.8, 6.2), probs=probs)


# --- Structures: strike vs delta is decided by the field ---------------------------


def test_typed_legs_round_trip():
    spec = StructureSpec(family="1x1.5_spread", legs=(
        {"side": "long", "anchor": {"kind": "delta", "delta": 34}},
        {"side": "short", "ratio": 1.5, "anchor": {"kind": "strike", "level": 5.60}},
    ))
    again = StructureSpec.model_validate_json(spec.model_dump_json())
    assert again == spec
    assert again.legs[1].anchor.kind == "strike"


@pytest.mark.parametrize("kw", [
    {},                                                         # neither form
    {"grammar": "25Δ vanilla", "family": "vanilla", "legs": ({"side": "long", "anchor": {"kind": "atmf"}},)},
    {"family": "vanilla", "legs": ()},                          # no legs
    {"legs": ({"side": "long", "anchor": {"kind": "atmf"}},)},  # no family
])
def test_structure_needs_exactly_one_form(kw):
    with pytest.raises(ValidationError):
        StructureSpec(**kw)


@pytest.mark.parametrize("delta", [5, 55])
def test_delta_range(delta):
    with pytest.raises(ValidationError):
        StructureSpec(family="vanilla", legs=({"side": "long", "anchor": {"kind": "delta", "delta": delta}},))


# --- Assessments: facts must cite evidence -------------------------------------------


def test_fact_without_evidence_rejected():
    with pytest.raises(ValidationError):
        AssessmentPoint(kind="objection", statement="Premium is 2.1% of notional.", basis="fact")


def test_judgment_may_stand_without_evidence():
    assert AssessmentPoint(kind="unresolved_assumption", statement="Path is unknown.", basis="judgment")


def test_alternative_must_be_named():
    with pytest.raises(ValidationError):
        AssessmentPoint(kind="favours_alternative", statement="x", basis="judgment")


# --- Every request model yields a JSON schema (the MCP adapter builds on this) ------


@pytest.mark.parametrize("model", [
    PrepareAnalysisRequest, PriceStructureRequest, CompareStructuresRequest, AssessTradeRequest,
])
def test_request_models_have_json_schema(model):
    schema = model.model_json_schema()
    json.dumps(schema)
    assert schema["type"] == "object"
