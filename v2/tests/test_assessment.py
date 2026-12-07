"""assess_trade: bounded, evidence-cited specialist assessment (run on a scripted fake model)."""

from __future__ import annotations

import json
import re
from datetime import date

import pytest

from v2.contracts.common import ContextRef
from v2.contracts.context import Owner, TargetLevel, ViewUpdate
from v2.contracts.structures import StructureSpec
from v2.contracts.tools import AssessTradeRequest, PrepareAnalysisRequest, PriceStructureRequest
from v2.engine.config import LocalConfigProvider
from v2.engine.market import MarketData
from v2.private.assessment import FakeAssessmentModel, ModelRefused, resolve_field
from v2.private.assessment.assessor import PRINCIPLES_PATH
from v2.service import MacroToolService

ME = Owner(tenant_id="fund-a", user_id="pm-1")
FEB, MAY = date(2027, 2, 19), date(2027, 5, 21)
NO_QUESTIONS = {"max_questions_per_round": 3, "rules": []}


@pytest.fixture(scope="module")
def market():
    return MarketData.load()


def _svc(market, replies):
    model = FakeAssessmentModel(list(replies))
    return MacroToolService(market, LocalConfigProvider(), elicitation_rules=NO_QUESTIONS,
                            assessment_model=model), model


def _ctx(svc, expiry=FEB):
    r = svc.prepare_analysis(PrepareAnalysisRequest(
        view_change=ViewUpdate(pair="USDBRL", expiry=expiry, target=TargetLevel(level=5.60))), ME)
    return ContextRef(context_id=r.context_id, version=r.context_version)


def _ids(messages):
    brief = messages[0]["content"]
    subject = re.search(r"SUBJECT TO ASSESS: (ev-\w+)", brief).group(1)
    candidates = re.findall(r"^(ev-\w+)  rank=(\d+)", brief, flags=re.M)
    return subject, {int(rank): ev for ev, rank in candidates}


def _reply(points, disagrees=False):
    return json.dumps({"points": points, "disagrees_with_ranking": disagrees})


def _breakeven_point(system, messages):
    subject, _ = _ids(messages)
    return _reply([{
        "kind": "objection", "basis": "fact",
        "statement": "Most of the cheapness comes from the extra calls sold; above {fig:0} the trade starts losing.",
        "figures": [{"evidence_id": subject, "field": "breakevens[0]"}],
        "evidence_refs": [], "alternative_ref": None,
    }])


def test_a_valid_point_is_rendered_from_the_evidence(market):
    svc, model = _svc(market, [_breakeven_point])
    ref = _ctx(svc)
    r = svc.assess_trade(AssessTradeRequest(context=ref, subject_structure=StructureSpec(grammar="1x2 25d/10d"),
                                            focus="Is this too cheap to be true?"), ME)
    assert r.status == "complete", r.notices
    point = r.points[0]
    subject = next(e for e in r.evidence if e.evidence_id == point.figures[0].evidence_id)
    assert point.rendered == point.statement.replace("{fig:0}", f"{subject.breakevens[0]:.4f}")
    assert (r.budget.model_calls, r.budget.engine_calls) == (1, 2)
    assert r.versions.models[0].role == "assessment" and r.versions.models[0].calls == 1
    assert r.versions.private_layer.startswith("pl-") and r.assessment_key
    assert "Is this too cheap to be true?" in model.calls[0]["messages"][0]["content"]


def test_a_written_number_is_sent_back_for_repair(market):
    bad = _reply([{"kind": "objection", "basis": "judgment", "statement": "Above 6.50 it loses money.",
                   "figures": [], "evidence_refs": [], "alternative_ref": None}])
    svc, model = _svc(market, [bad, _breakeven_point])
    r = svc.assess_trade(AssessTradeRequest(context=_ctx(svc), subject_structure=StructureSpec(grammar="1x2 25d/10d")), ME)
    assert r.status == "complete" and r.budget.model_calls == 2
    assert "failed the checks" in model.calls[1]["messages"][-1]["content"]
    assert len(r.points) == 1 and r.points[0].figures


def test_points_that_still_fail_are_dropped_and_the_result_is_partial(market):
    def unknown_field(system, messages):
        subject, _ = _ids(messages)
        return _reply([{"kind": "objection", "basis": "fact", "statement": "The vega is {fig:0}.",
                        "figures": [{"evidence_id": subject, "field": "vega"}],
                        "evidence_refs": [], "alternative_ref": None}])
    svc, _ = _svc(market, [unknown_field, unknown_field])
    r = svc.assess_trade(AssessTradeRequest(context=_ctx(svc), subject_structure=StructureSpec(grammar="1x2 25d/10d")), ME)
    assert r.status == "partial" and r.points == ()
    assert "ASSESSMENT_POINTS_DROPPED" in {n.code for n in r.notices}


def test_disagreeing_requires_naming_the_alternative(market):
    def disagree(system, messages):
        _, ranks = _ids(messages)
        alt = ranks[2]
        return _reply([{"kind": "favours_alternative", "basis": "judgment",
                        "statement": "The runner-up keeps the upside open if the move overshoots.",
                        "figures": [], "evidence_refs": [], "alternative_ref": alt}], disagrees=True)
    svc, _ = _svc(market, [disagree])
    r = svc.assess_trade(AssessTradeRequest(context=_ctx(svc)), ME)
    assert r.status == "complete" and r.disagrees_with_ranking
    assert r.points[0].alternative_ref in {e.evidence_id for e in r.evidence}

    svc, _ = _svc(market, [_reply([], disagrees=True), _reply([], disagrees=True)])
    r = svc.assess_trade(AssessTradeRequest(context=_ctx(svc)), ME)
    assert not r.disagrees_with_ranking and r.status == "partial"


def test_assessing_a_previously_priced_structure(market):
    svc, model = _svc(market, [_breakeven_point])
    ref = _ctx(svc)
    priced = svc.price_structure(PriceStructureRequest(context=ref, structure=StructureSpec(grammar="1x3 25d/10d")), ME)
    r = svc.assess_trade(AssessTradeRequest(context=ref, subject_evidence_id=priced.evidence.evidence_id), ME)
    assert r.status == "complete"
    subject, _ = _ids(model.calls[0]["messages"])
    assert subject == priced.evidence.evidence_id


def test_evidence_from_an_earlier_version_is_refused(market):
    from v2.contracts.tools import PrepareAnalysisRequest as P

    svc, _ = _svc(market, [_breakeven_point])
    ref = _ctx(svc)
    priced = svc.price_structure(PriceStructureRequest(context=ref, structure=StructureSpec(grammar="vanilla 25d")), ME)
    v2 = svc.prepare_analysis(P(context=ref, view_change=ViewUpdate(expiry=MAY)), ME)
    r = svc.assess_trade(AssessTradeRequest(context=ContextRef(context_id=v2.context_id, version=v2.context_version),
                                            subject_evidence_id=priced.evidence.evidence_id), ME)
    assert r.status == "needs_input" and r.notices[0].code == "EVIDENCE_STALE"


def test_a_refusal_is_reported_not_hidden(market):
    svc, _ = _svc(market, [ModelRefused("general_harms")])
    r = svc.assess_trade(AssessTradeRequest(context=_ctx(svc)), ME)
    assert r.status == "partial" and "ASSESSMENT_DECLINED" in {n.code for n in r.notices}


def test_a_model_error_is_reported_not_raised(market):
    """Live dry run 2026-12-01: model-call errors surfaced as a bare MCP tool error with no reason."""
    svc, _ = _svc(market, [RuntimeError("API said no")])
    r = svc.assess_trade(AssessTradeRequest(context=_ctx(svc)), ME)
    err = next(n for n in r.notices if n.code == "ASSESSMENT_MODEL_ERROR")
    assert r.status == "partial" and "RuntimeError: API said no" in err.message


def test_a_failed_repair_keeps_the_valid_first_pass(market):
    bad_then_error = [lambda s, m: json.dumps({"disagrees_with_ranking": False, "points": [
        {"kind": "objection", "basis": "fact", "statement": "Bad {fig:0}.",
         "figures": [{"evidence_id": "ev-nope", "field": "x"}], "evidence_refs": [], "alternative_ref": None}]}),
        RuntimeError("timeout")]
    svc, _ = _svc(market, bad_then_error)
    r = svc.assess_trade(AssessTradeRequest(context=_ctx(svc)), ME)
    assert r.status == "partial" and "correction step failed" not in r.notices[-1].message  # first pass had no valid point
    assert "ASSESSMENT_MODEL_ERROR" in {n.code for n in r.notices}


def test_not_configured_means_no_model_call(market):
    svc = MacroToolService(market, LocalConfigProvider(), elicitation_rules=NO_QUESTIONS)
    r = svc.assess_trade(AssessTradeRequest(context=_ctx(svc)), ME)
    assert r.status == "unsupported" and r.notices[0].code == "ASSESSMENT_NOT_CONFIGURED"


def test_principles_never_reach_the_host(market):
    svc, model = _svc(market, [_breakeven_point])
    r = svc.assess_trade(AssessTradeRequest(context=_ctx(svc), subject_structure=StructureSpec(grammar="1x2 25d/10d")), ME)
    from v2.private import strip_placeholder_marker
    assert strip_placeholder_marker(PRINCIPLES_PATH.read_text(encoding="utf-8"))[:200] in model.calls[0]["system"]  # the model sees them
    assert "MACROTOOL-PLACEHOLDER" not in model.calls[0]["system"]
    text = r.model_dump_json()
    for line in PRINCIPLES_PATH.read_text(encoding="utf-8").splitlines():
        if len(line) > 40:
            assert line not in text


def _premium_point(field, verb):
    def reply(system, messages):
        subject, _ = _ids(messages)
        return _reply([{"kind": "objection", "basis": "fact", "statement": f"You {verb} {{fig:0}} up front.",
                        "figures": [{"evidence_id": subject, "field": field}],
                        "evidence_refs": [], "alternative_ref": None}])
    return reply


def test_premium_prints_as_paid_or_received_never_signed(market):
    # The 1x2 25d/10d on this view is a debit: "pays" cites premium_paid_pct.
    svc, model = _svc(market, [_premium_point("premium_paid_pct", "pay")])
    r = svc.assess_trade(AssessTradeRequest(context=_ctx(svc), subject_structure=StructureSpec(grammar="1x2 25d/10d")), ME)
    subject = next(e for e in r.evidence if e.evidence_id == r.points[0].figures[0].evidence_id)
    assert subject.premium_pct > 0
    assert r.points[0].rendered == f"You pay {subject.premium_pct:.2f}% up front."
    brief = model.calls[0]["messages"][0]["content"]
    assert "premium_pct =" not in brief.replace("premium_paid_pct =", "").replace("premium_received_pct =", "")

    # Calling the same debit a credit cites a field it doesn't have, and the repair note says which it has.
    svc, model = _svc(market, [_premium_point("premium_received_pct", "take in"),
                               _premium_point("premium_paid_pct", "pay")])
    r = svc.assess_trade(AssessTradeRequest(context=_ctx(svc), subject_structure=StructureSpec(grammar="1x2 25d/10d")), ME)
    assert r.status == "complete" and r.budget.model_calls == 2
    assert "this figure goes the other way: cite premium_paid_pct" in model.calls[1]["messages"][-1]["content"]

    # The signed field is gone, so citing it is also sent back, with the name to use.
    svc, model = _svc(market, [_premium_point("premium_pct", "pay"), _premium_point("premium_paid_pct", "pay")])
    r = svc.assess_trade(AssessTradeRequest(context=_ctx(svc), subject_structure=StructureSpec(grammar="1x2 25d/10d")), ME)
    assert r.budget.model_calls == 2 and r.points[0].rendered.startswith("You pay ")
    assert "split by direction: cite premium_paid_pct" in model.calls[1]["messages"][-1]["content"]


def test_signed_figures_split_by_direction():
    from v2.private.assessment.assessor import _split_pnl, _with_premium_direction as d
    usd = lambda a: {"amount": a, "currency": "USD"}  # noqa: E731
    assert d({"premium_pct": 0.49, "premium": usd(18137.0), "is_zero_cost": False}) == \
        {"premium_paid_pct": 0.49, "premium_paid": usd(18137.0), "is_zero_cost": False}
    assert d({"premium_pct": -0.15, "premium": usd(-5000.0), "is_zero_cost": False}) == \
        {"premium_received_pct": 0.15, "premium_received": usd(5000.0), "is_zero_cost": False}
    assert d({"premium_pct": 0.001, "premium": usd(10.0), "is_zero_cost": True}) == {"is_zero_cost": True}
    assert d({"target_pnl": usd(-18137.0)}) == {"target_loss": usd(18137.0)}
    assert d({"target_pnl": usd(4765.0)}) == {"target_gain": usd(4765.0)}
    assert _split_pnl({"pct": -0.3, "amount": usd(-1325.0)}) == {"loss_pct": 0.3, "loss": usd(1325.0)}
    assert _split_pnl({"pct": 0.03, "amount": None}) == {"gain_pct": 0.03}


def _loss_point(field, verb="lose"):
    def reply(system, messages):
        subject, _ = _ids(messages)
        return _reply([{"kind": "objection", "basis": "fact", "statement": f"At target you {verb} {{fig:0}}.",
                        "figures": [{"evidence_id": subject, "field": field}],
                        "evidence_refs": [], "alternative_ref": None}])
    return reply


def test_losses_and_amounts_print_positive_with_currency(market):
    # The 1x2 25d/10d expires worthless at the 5.60 target: a loss of the premium.
    svc, model = _svc(market, [_loss_point("target_loss.amount")])
    r = svc.assess_trade(AssessTradeRequest(context=_ctx(svc), subject_structure=StructureSpec(grammar="1x2 25d/10d")), ME)
    subject = next(e for e in r.evidence if e.evidence_id == r.points[0].figures[0].evidence_id)
    assert subject.target_pnl.amount < 0
    assert r.points[0].rendered == f"At target you lose {abs(subject.target_pnl.amount):,.0f} USD."
    brief = model.calls[0]["messages"][0]["content"]
    assert "target_loss.amount =" in brief and "target_pnl" not in brief
    assert "Expiry|K loss" in brief and "=-" not in brief

    # Calling that loss a gain is sent back with the right name.
    svc, model = _svc(market, [_loss_point("target_gain.amount", "make"), _loss_point("target_loss.amount")])
    r = svc.assess_trade(AssessTradeRequest(context=_ctx(svc), subject_structure=StructureSpec(grammar="1x2 25d/10d")), ME)
    assert r.status == "complete" and r.budget.model_calls == 2
    assert "this figure goes the other way: cite target_loss.amount" in model.calls[1]["messages"][-1]["content"]

    # A scenario loss as a % and in money; the old signed cell field gets a hint.
    svc, model = _svc(market, [_loss_point("pnl_by_cell[Expiry|K].pct"), _loss_point("pnl_by_cell[Expiry|K].loss.amount")])
    r = svc.assess_trade(AssessTradeRequest(context=_ctx(svc), subject_structure=StructureSpec(grammar="1x2 25d/10d")), ME)
    assert "split by direction: cite pnl_by_cell[Expiry|K].loss_pct" in model.calls[1]["messages"][-1]["content"]
    assert re.fullmatch(r"At target you lose [\d,]+ USD\.", r.points[0].rendered)
    assert "-" not in r.points[0].rendered


def test_levels_print_at_quoting_precision():
    from v2.private.assessment.assessor import _fmt
    assert _fmt("legs[0].strike", 5.769, "USDBRL") == "5.7690"
    assert _fmt("breakevens[1]", 6.254931, "USDBRL") == "6.2549"
    assert _fmt("spot", 1.085012, "EURUSD") == "1.0850"
    assert _fmt("barrier", 162.3456, "USDJPY") == "162.35"
    assert _fmt("target_level", 5.6, "USDBRL") == "5.6000"
    assert _fmt("premium_paid_pct", 0.4912, "USDBRL") == "0.49%"


def test_claude_request_shape():
    """The real model class sends the intended settings (checked on a stub client, no API call)."""
    from types import SimpleNamespace as NS

    from v2.private.assessment import AnthropicAssessmentModel

    sent = {}

    def create(**kw):
        sent.update(kw)
        return NS(stop_reason="end_turn", model="claude-opus-5-5", usage=None,
                  content=[NS(type="thinking", thinking="..."), NS(type="text", text='{"points": []}')])

    client = NS(messages=NS(create=create))
    reply = AnthropicAssessmentModel(client=client).generate("sys", [{"role": "user", "content": "x"}], {"type": "object"})
    assert reply.text == '{"points": []}'
    assert sent["model"] == "claude-opus-5-5"
    assert sent["thinking"] == {"type": "adaptive"}
    assert sent["output_config"]["effort"] == "high"
    assert sent["output_config"]["format"]["type"] == "json_schema"
    assert sent["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert sent["extra_body"] == {"fallbacks": "default"}


def test_field_paths():
    rec = {"breakevens": [1.5, 2.5], "legs": [{"strike": 5.7}], "pnl_by_cell": {"Expiry|K": {"pct": 1.2}},
           "notional": {"amount": 10.0}}
    assert resolve_field(rec, "breakevens[1]") == 2.5
    assert resolve_field(rec, "legs[0].strike") == 5.7
    assert resolve_field(rec, "pnl_by_cell[Expiry|K].pct") == 1.2
    assert resolve_field(rec, "notional.amount") == 10.0
    for bad in ("vega", "breakevens[5]", "legs[0]strike", "legs[0].strike!", ".notional", ""):
        with pytest.raises((KeyError, IndexError)):
            resolve_field(rec, bad)
