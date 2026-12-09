"""The host harness, driven by a scripted fake Claude over the real MCP server and service (no API spend)."""

from __future__ import annotations

import itertools
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("mcp")

from v2.contracts.context import Owner  # noqa: E402
from v2.engine.config import LocalConfigProvider  # noqa: E402
from v2.engine.market import MarketData  # noqa: E402
from v2.eval.guard import DRY_RUN_LABEL, authorise_run  # noqa: E402
from v2.eval.host_harness import (  # noqa: E402
    DONE,
    HostHarness,
    Usage,
    check_cases,
    load_cases,
    main,
    render_markdown,
    write_record,
)
from v2.mcp_adapter.server import build_server  # noqa: E402
from v2.private.assessment import FakeAssessmentModel  # noqa: E402
from v2.service import MacroToolService  # noqa: E402

CASES = Path(__file__).resolve().parents[1] / "eval" / "dry_run" / "cases.json"
ME = Owner(tenant_id="harness", user_id="pm")
BRL = {"pair": "USDBRL", "expiry": "2027-02-19", "target": {"kind": "level", "level": 5.60}}


@pytest.fixture(scope="module")
def market():
    return MarketData.load()


def _usage(i=100, o=50):
    return NS(input_tokens=i, output_tokens=o, cache_creation_input_tokens=0, cache_read_input_tokens=0)


def _text(t):
    return NS(content=[NS(type="text", text=t)], stop_reason="end_turn", usage=_usage())


def _tool(name, request, n=[0]):
    n[0] += 1
    return NS(content=[NS(type="thinking", thinking="…", signature="sig"),
                       NS(type="tool_use", id=f"tu-{n[0]}", name=name, input={"request": request})],
              stop_reason="tool_use", usage=_usage())


def _last_result(messages) -> dict:
    for m in reversed(messages):
        if m["role"] == "user" and isinstance(m["content"], list):
            return json.loads(m["content"][0]["content"])
    raise AssertionError("no tool result yet")


def _ref(r):
    return {"context_id": r["context_id"], "version": r["context_version"]}


class FakeClient:
    """Host steps are callables(messages) → response; PM replies are strings, in order."""

    def __init__(self, host_steps, pm_replies, pm_model="pm-model"):
        self.host_steps, self.pm_replies, self.pm_model = list(host_steps), list(pm_replies), pm_model
        self.calls = []
        self.messages = self

    def create(self, **kw):
        self.calls.append(kw)
        if kw["model"] == self.pm_model:
            return _text(self.pm_replies.pop(0))
        return self.host_steps.pop(0)(kw["messages"])


def _assess_reply(system, messages):
    subject = re.search(r"SUBJECT TO ASSESS: (ev-\w+)", messages[0]["content"]).group(1)
    return json.dumps({"disagrees_with_ranking": False, "points": [{
        "kind": "objection", "basis": "fact", "statement": "It starts losing above {fig:0}.",
        "figures": [{"evidence_id": subject, "field": "breakevens[0]"}], "evidence_refs": [], "alternative_ref": None}]})


def _service(market, model=None):
    counter = itertools.count(1)
    return MacroToolService(market, LocalConfigProvider(), clock=lambda: datetime(2026, 9, 16, tzinfo=timezone.utc),
                            new_id=lambda p: f"{p}-{next(counter)}", assessment_model=model)


def _brl_script():
    state = {}

    def remember(m):
        state["ref"] = _ref(_last_result(m))
        return state["ref"]

    host = [
        lambda m: _tool("prepare_analysis", {"brief": "USDBRL to 5.60", "view_change": BRL}),
        lambda m: (remember(m), _text("Would you accept open-ended risk if USDBRL falls?"))[1],
        lambda m: _tool("prepare_analysis", {"context": state["ref"],
                                             "answers": [{"question_id": "q-tail-side", "option_id": "short_downside_only"}]}),
        lambda m: _tool("compare_structures", {"context": remember(m), "engine_alternatives": 3}),
        lambda m: _text("Here is the comparison."),
        lambda m: _tool("prepare_analysis", {"context": state["ref"], "view_change": {"expiry": "2027-05-21"}}),
        lambda m: _tool("compare_structures", {"context": remember(m), "engine_alternatives": 3}),
        lambda m: _text("May version compared."),
        lambda m: _text("The top pick holds up when spot does nothing; the third needs the move."),
        lambda m: _tool("compare_structures", {"context": state["ref"], "engine_alternatives": 3, "candidates": [
            {"grammar": "1x2 5.45/5.60"}]}),
        lambda m: _text("Your 1x2 is ranked against the rest."),
        lambda m: _tool("assess_trade", {"context": state["ref"]}),
        lambda m: _text("Critique: it starts losing above the breakeven."),
    ]
    pm = ["Not if it falls; upside is fine.", DONE, DONE, DONE, DONE, DONE]
    return host, pm


def test_full_case_runs_end_to_end(market):
    case = next(c for c in load_cases(CASES) if c.case_id == "dummy-brl-interactive")
    host, pm = _brl_script()
    client = FakeClient(host, pm)
    assess_usage = Usage()
    server = build_server(_service(market, FakeAssessmentModel([_assess_reply])), profile="full", owner=ME,
                          assessment=True)   # harness plumbing kept for when the critique returns
    rec = HostHarness(server, client=client, profile="full", host_model="host-model", pm_model="pm-model",
                      assessment_usage=assess_usage).run_case(case)

    f = rec.facts()
    assert f["stopped"] is None and f["tool_errors"] == 0, rec.events
    assert f["tool_sequence"] == ["prepare_analysis", "prepare_analysis", "compare_structures",
                                  "prepare_analysis", "compare_structures", "compare_structures", "assess_trade"]
    assert "q-tail-side" in f["questions_returned"] and f["answers_sent"]
    assert f["compared"] and f["assessed"] and f["follow_up_sent"]
    assert not {"failed", "unsupported"} & set(f["statuses"]), f["statuses"]
    assert rec.usage["host"].calls == 13 and rec.usage["pm"].calls == 6

    host_call = next(c for c in client.calls if c["model"] == "host-model")
    assert {t["name"] for t in host_call["tools"]} == {"prepare_analysis", "price_structure",
                                                       "compare_structures", "assess_trade"}
    assert "MacroTool is an FX options structuring service" in host_call["system"][0]["text"]
    assert host_call["thinking"] == {"type": "adaptive"}
    # One cache breakpoint on the newest block; the stored history itself carries none.
    later = [c for c in client.calls if c["model"] == "host-model"][3]
    marks = [b for m in later["messages"] if isinstance(m["content"], list) for b in m["content"] if "cache_control" in b]
    assert len(marks) == 1 and "cache_control" in later["messages"][-1]["content"][-1]
    assert not any("cache_control" in json.dumps(e) for e in rec.events)
    # The scripted follow-ups reached the host verbatim, in order.
    pm_lines = [e["text"] for e in rec.events if e["role"] == "pm"]
    assert pm_lines[0] == case.brief and all(f.message in pm_lines for f in case.follow_ups)
    # The PM simulator saw the conversation and its profile, never the case's expected answers.
    pm_call = next(c for c in client.calls if c["model"] == "pm-model")
    assert "open-ended loss if USDBRL falls" in pm_call["system"]
    assert "must_ask" not in pm_call["system"] and "Changes the top pick" not in pm_call["system"]


def test_transcript_files(market, tmp_path):
    case = next(c for c in load_cases(CASES) if c.case_id == "dummy-brl-interactive")
    host, pm = _brl_script()
    server = build_server(_service(market, FakeAssessmentModel([_assess_reply])), profile="full", owner=ME,
                          assessment=True)   # harness plumbing kept for when the critique returns
    rec = HostHarness(server, client=FakeClient(host, pm), profile="full", host_model="host-model",
                      pm_model="pm-model").run_case(case)
    auth = authorise_run(dry_run=True)
    meta = {"host_model": "host-model", "pm_model": "pm-model", "assessment_model": "fake", "run_id": "t"}
    write_record(rec, auth, tmp_path, meta, prices={"host-model": {"input": 1.0, "output": 2.0}})
    doc = json.loads((tmp_path / f"{case.case_id}.json").read_text(encoding="utf-8"))
    assert doc["authorisation"]["kind"] == "dry_run" and doc["facts"]["assessed"]
    md = (tmp_path / f"{case.case_id}.md").read_text(encoding="utf-8")
    assert DRY_RUN_LABEL in md and "🔧 `compare_structures` → **complete**" in md
    assert "| host | 13 | 1300 | 650 |" in md and "0.0026" in md   # 1300·1 + 650·2 per MTok


def test_a_looping_host_is_stopped(market):
    case = next(c for c in load_cases(CASES) if c.case_id == "dummy-jpy-fixed")
    loop = [lambda m: _tool("prepare_analysis", {"brief": "USDJPY to 150"})] * 20
    server = build_server(_service(market), profile="public", owner=ME)
    rec = HostHarness(server, client=FakeClient(loop, []), profile="public", host_model="h", pm_model="pm-model",
                      max_host_calls_per_turn=4).run_case(case)
    assert rec.stopped == "too many tool calls in one turn" and len(rec.tools()) == 4


def test_a_bad_tool_call_is_reported_to_the_host(market):
    case = next(c for c in load_cases(CASES) if c.case_id == "dummy-jpy-fixed")
    host = [lambda m: _tool("prepare_analysis", {}), lambda m: _text("Sorry, let me retry.")]
    server = build_server(_service(market), profile="public", owner=ME)
    client = FakeClient(host, [DONE])
    rec = HostHarness(server, client=client, profile="public", host_model="h", pm_model="pm-model").run_case(case)
    assert rec.facts()["tool_errors"] == 1
    sent = next(b for m in client.calls[1]["messages"] if m["role"] == "user" and isinstance(m["content"], list)
                for b in m["content"] if b.get("type") == "tool_result")
    assert sent["is_error"] and "a new analysis needs a brief or a view" in sent["content"]


def test_dummy_and_holdout_rules():
    cases = load_cases(CASES)
    assert all(c.dummy for c in cases)
    with pytest.raises(SystemExit, match="Dummy cases run only as dry runs"):
        check_cases(cases, authorise_run(_placeholders=()))
    holdout = cases[0].model_copy(update={"use": "holdout", "dummy": False})
    with pytest.raises(SystemExit, match="never spent on dry runs"):
        check_cases([holdout], authorise_run(dry_run=True))


def test_without_yes_nothing_is_spent(capsys, monkeypatch):
    import anthropic
    monkeypatch.setattr(anthropic, "Anthropic", lambda *a, **k: pytest.fail("no client without --yes"))
    assert main(["--cases", str(CASES), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "DRY RUN" in out and "Plan only" in out and "dummy-brl-interactive" in out


def test_evaluation_on_placeholders_is_refused():
    from v2.eval.guard import PlaceholderMaterial
    with pytest.raises(PlaceholderMaterial):
        main(["--cases", str(CASES)])


def test_markdown_without_prices_leaves_cost_blank():
    from v2.eval.host_harness import CaseRecord
    rec = CaseRecord(case_id="x", profile="public", usage={"host": Usage(calls=1, input_tokens=10, output_tokens=5)})
    md = render_markdown(rec, authorise_run(dry_run=True), {"host_model": "h", "pm_model": "p"}, None)
    assert "| host | 1 | 10 | 5 | 0 | 0 |  |" in md


def test_server_sends_the_information_model_unless_told_not_to(market):
    from v2.eval.host_harness import information_model_text

    text = information_model_text()
    assert text.startswith("# What MacroTool needs to know") and "<!--" not in text
    default = HostHarness(build_server(_service(market), profile="public", owner=ME), client=FakeClient([], []),
                          profile="public", host_model="h", pm_model="p")
    assert default.system.count(text) == 1 and default.system.endswith(text + "\n</mcp_server>")
    bare = build_server(_service(market), profile="public", owner=ME, information_model=False)
    assert text not in HostHarness(bare, client=FakeClient([], []), profile="public", host_model="h",
                                   pm_model="p").system
    # The harness can still add it to a server built without it, once.
    added = HostHarness(bare, client=FakeClient([], []), profile="public", host_model="h", pm_model="p",
                        information_model=True)
    assert added.system.count(text) == 1
