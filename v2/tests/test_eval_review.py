"""Scenario cases, diagnostic runs, grade files and the review page (stand-in models, no API spend)."""

from __future__ import annotations

import itertools
import json
import threading
import urllib.error
import urllib.request
from datetime import datetime, timezone
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("mcp")

from v2.contracts.context import Owner  # noqa: E402
from v2.engine.config import LocalConfigProvider  # noqa: E402
from v2.engine.market import MarketData  # noqa: E402
from v2.eval.grades import GradeError, findings, list_conversations, load_grades, load_rubric, save_grade, validate  # noqa: E402
from v2.eval.guard import DIAGNOSTIC_LABEL, authorise_run  # noqa: E402
from v2.eval.host_harness import DONE, SCENARIO_PM_SYSTEM, HostHarness, main, write_conversation  # noqa: E402
from v2.eval.review import make_handler, md_to_html  # noqa: E402
from v2.eval.scenario_case import CASES_DIR, load_case, load_cases  # noqa: E402
from v2.mcp_adapter.server import build_server  # noqa: E402
from v2.service import MacroToolService  # noqa: E402

ME = Owner(tenant_id="harness", user_id="pm")
RUBRIC = load_rubric()


# --------------------------------------------------------------------------- cases


def test_the_five_cases_load():
    cases = load_cases()
    assert [c.case_id for c in cases] == ["001-brl-pays-at-target", "002-cnh-carry-grind", "003-eurhuf-vague-4x",
                                          "004-jpy-vanillas-only", "005-jpy-own-butterfly"]
    for c in cases:
        assert c.brief and not c.brief.startswith('"'), c.case_id
        assert c.use == "development"
        assert c.pm_scenario.startswith("## Who you are"), c.case_id
    by_id = {c.case_id: c for c in cases}
    assert by_id["001-brl-pays-at-target"].brief.startswith("I think $brl will go to 4.80")
    assert by_id["003-eurhuf-vague-4x"].max_pm_messages == 7
    assert by_id["001-brl-pays-at-target"].not_applicable == ("A1", "A2")
    assert by_id["005-jpy-own-butterfly"].not_applicable == ()


def test_the_pm_never_sees_the_grading_guide():
    for c in load_cases():
        prompt = SCENARIO_PM_SYSTEM.format(scenario=c.pm_scenario, done=DONE)
        assert "Red flags" not in prompt and "Acceptable top picks" not in prompt and "Must-ask" not in prompt
        assert "simulated PM" not in prompt and "Status:" not in prompt


def test_an_unknown_case_is_refused():
    with pytest.raises(SystemExit):
        load_cases(CASES_DIR, ["999-nope"])


# --------------------------------------------------------------------------- the conversation


def _usage():
    return NS(input_tokens=10, output_tokens=5, cache_creation_input_tokens=0, cache_read_input_tokens=0)


def _text(t):
    return NS(content=[NS(type="text", text=t)], stop_reason="end_turn", usage=_usage())


def _tool(name, request, n=[0]):
    n[0] += 1
    return NS(content=[NS(type="tool_use", id=f"tu-{n[0]}", name=name, input={"request": request})],
              stop_reason="tool_use", usage=_usage())


class FakeClient:
    def __init__(self, host, pm):
        self.host, self.pm, self.calls = list(host), list(pm), []
        self.messages = self

    def create(self, **kw):
        self.calls.append(kw)
        if kw["model"] == "pm-model":
            return _text(self.pm.pop(0))
        return self.host.pop(0)


def _harness(client):
    counter = itertools.count(1)
    service = MacroToolService(MarketData.load(), LocalConfigProvider(),
                               clock=lambda: datetime(2026, 12, 14, tzinfo=timezone.utc),
                               new_id=lambda p: f"{p}-{next(counter)}")
    return HostHarness(build_server(service, profile="full", owner=ME), client=client, profile="full",
                       host_model="host-model", pm_model="pm-model")


def _brl_view():
    return {"pair": "USDBRL", "stated_direction": "base_lower", "expiry": "2027-03-15",
            "target": {"kind": "level", "level": 4.80}}


def test_a_scenario_conversation_runs_and_is_saved(tmp_path):
    case = load_case(CASES_DIR / "001-brl-pays-at-target")
    client = FakeClient(
        host=[_tool("prepare_analysis", {"brief": case.brief, "view_change": _brl_view()}),
              _text("Is 4.80 roughly where it stops?"),
              _text("Noted: the trade must pay at 4.80.")],
        pm=["I think the target is sufficiently aggressive.", DONE])
    rec = _harness(client).run_scenario(case)

    assert [e["role"] for e in rec.events] == ["pm", "tool", "host", "pm", "host"]
    assert rec.events[0]["text"] == case.brief
    pm_call = next(c for c in client.calls if c["model"] == "pm-model")
    assert "sufficiently aggressive" in pm_call["system"] and "Red flags" not in pm_call["system"]

    folder = write_conversation(rec, case, authorise_run(diagnostic=True), tmp_path / "run1",
                                {"host_model": "host-model", "pm_model": "pm-model", "commit": "abc"}, None, 1)
    assert folder.name == "001-brl-pays-at-target-r1"
    assert {p.name for p in folder.iterdir()} == {"record.json", "transcript.md", "scenario.md", "grading.md"}
    record = json.loads((folder / "record.json").read_text(encoding="utf-8"))
    assert record["authorisation"]["kind"] == "diagnostic" and record["repeat"] == 1
    assert (folder / "grading.md").read_text(encoding="utf-8") == case.grading_md
    assert DIAGNOSTIC_LABEL in (folder / "transcript.md").read_text(encoding="utf-8")


def test_the_pm_message_limit_ends_the_conversation():
    case = load_case(CASES_DIR / "001-brl-pays-at-target")
    limit = case.max_pm_messages
    client = FakeClient(host=[_text(f"reply {i}") for i in range(limit)], pm=["more?"] * limit)
    rec = _harness(client).run_scenario(case)
    assert sum(e["role"] == "pm" for e in rec.events) == limit
    assert rec.events[-1]["role"] == "stop"


def test_diagnostic_runs_are_allowed_on_placeholders_and_labelled():
    auth = authorise_run(diagnostic=True, _placeholders=[("x.md", "seed")])
    assert auth.kind == "diagnostic" and auth.label == DIAGNOSTIC_LABEL and auth.placeholders
    with pytest.raises(ValueError):
        authorise_run(dry_run=True, diagnostic=True)


def test_the_plan_is_printed_and_nothing_is_spent(capsys, monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "anthropic", None)   # importing it would fail
    assert main(["--scenarios", "--diagnostic", "--case", "001-brl-pays-at-target"]) == 0
    out = capsys.readouterr().out
    assert "DIAGNOSTIC" in out and "1 case(s) × 2" in out and "Plan only" in out


# --------------------------------------------------------------------------- grades


def _grade(**over):
    g = {"grader": "ash", "critical_failures": {"CF4": {"failed": True, "note": "1x2 shown after no tails"}},
         "scores": {"E1": {"score": 4, "reason": ""}, "R1": {"score": 1, "reason": "#1 pays nothing at 4.80",
                                                             "capability": "2"},
                    "A1": {"score": "n/a"}},
         "note": "ok"}
    g.update(over)
    return g


def test_a_grade_is_checked_against_the_rubric():
    clean = validate(_grade(), RUBRIC)
    assert clean["rubric_version"] == RUBRIC["version"] and clean["scores"]["A1"]["score"] == "n/a"
    assert clean["scores"]["E1"]["capability"] == "1"
    f = findings(clean, RUBRIC)
    assert {x["id"] for x in f} == {"CF4", "R1"}

    with pytest.raises(GradeError, match="below the bar"):
        validate(_grade(scores={"X1": {"score": 2, "reason": ""}}), RUBRIC)
    with pytest.raises(GradeError, match="not a criterion"):
        validate(_grade(scores={"Z9": {"score": 2, "reason": "x"}}), RUBRIC)
    with pytest.raises(GradeError, match="say what happened"):
        validate(_grade(critical_failures={"CF1": {"failed": True}}), RUBRIC)
    with pytest.raises(GradeError, match="grader"):
        validate(_grade(grader="../etc"), RUBRIC)
    with pytest.raises(GradeError, match="0–4"):
        validate(_grade(scores={"E1": {"score": 7}}), RUBRIC)


def _fake_conversation(root: Path) -> Path:
    case = load_case(CASES_DIR / "001-brl-pays-at-target")
    folder = root / "20261214T000000Z-full-diag" / "001-brl-pays-at-target-r1"
    folder.mkdir(parents=True)
    (folder / "record.json").write_text(json.dumps({
        "case_id": case.case_id, "repeat": 1, "title": case.title, "authorisation": {"kind": "diagnostic"},
        "meta": {"host_model": "h", "pm_model": "p"}, "facts": {}, "seconds": 1.0,
        "events": [{"role": "pm", "text": case.brief}, {"role": "host", "text": "**Hello** <script>x</script>"}]}),
        encoding="utf-8")
    (folder / "scenario.md").write_text(case.scenario_md, encoding="utf-8")
    (folder / "grading.md").write_text(case.grading_md, encoding="utf-8")
    return folder


def test_grades_are_stored_one_file_per_grader(tmp_path):
    folder = _fake_conversation(tmp_path)
    save_grade(folder, _grade(), RUBRIC)
    save_grade(folder, _grade(grader="vincent"), RUBRIC)
    assert sorted(load_grades(folder)) == ["ash", "vincent"]
    assert list_conversations(tmp_path)[0]["graders"] == ["ash", "vincent"]


# --------------------------------------------------------------------------- the page


@pytest.fixture()
def server(tmp_path):
    _fake_conversation(tmp_path)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(tmp_path))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", tmp_path
    httpd.shutdown()


def _get(url):
    with urllib.request.urlopen(url) as r:
        return r.read().decode()


def _post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_the_review_page_shows_and_saves(server):
    base, root = server
    index = _get(base + "/")
    assert "USDBRL lower to 4.80" in index and "/c/20261214T000000Z-full-diag/001-brl-pays-at-target-r1" in index

    page = _get(base + "/c/20261214T000000Z-full-diag/001-brl-pays-at-target-r1?grader=vincent")
    assert "<strong>Hello</strong>" in page and "<script>x</script>" not in page        # Claude's text is escaped
    assert "Who you are" in page and "Acceptable top picks" in page                   # scenario + guide shown
    assert "CF11" in page and "E1 · Asks what matters" in page
    assert "value='n/a' checked" in page                                               # A1/A2 preset to n/a

    status, out = _post(base + "/c/20261214T000000Z-full-diag/001-brl-pays-at-target-r1/grade", _grade(grader="vincent"))
    assert status == 200 and out["grader"] == "vincent"
    assert (root / "20261214T000000Z-full-diag" / "001-brl-pays-at-target-r1" / "grades" / "vincent.json").exists()
    assert "All scores (1)" in _get(base + "/c/20261214T000000Z-full-diag/001-brl-pays-at-target-r1")

    status, out = _post(base + "/c/20261214T000000Z-full-diag/001-brl-pays-at-target-r1/grade",
                        _grade(scores={"X1": {"score": 1, "reason": ""}}))
    assert status == 400 and "below the bar" in out["error"]


def test_the_page_refuses_paths_outside_its_folder(server):
    base, _ = server
    for path in ("/c/..%2F..%2Fetc/passwd", "/c/x/y", "/c/20261214T000000Z-full-diag/..%2F.."):
        with pytest.raises(urllib.error.HTTPError) as e:
            _get(base + path)
        assert e.value.code == 404
    status, _ = _post(base + "/c/..%2F/x/grade", _grade())
    assert status == 404


def test_markdown_subset():
    out = md_to_html("## Title\n\n- **a** and `b`\n  - nested\n- c\n\n| x | y |\n|---|---|\n| 1 | 2 |\n\n> quote\n\n<b>raw</b>")
    assert "<h3>Title</h3>" in out and "<strong>a</strong>" in out and "<code>b</code>" in out
    assert out.count("<ul>") == 2 and "<td>1</td>" in out and "<blockquote>" in out
    assert "&lt;b&gt;raw&lt;/b&gt;" in out


def test_a_live_conversation_shows_a_real_pm():
    from v2.eval.review import conversation_html
    events = [{"role": "pm", "text": "usdbrl to 4.80 in 3m"}]
    assert "PM (simulated)" in conversation_html({"authorisation": {"kind": "diagnostic"}, "events": events})
    live = conversation_html({"authorisation": {"kind": "live"}, "events": events})
    assert "<div class='who'>PM</div>" in live and "simulated" not in live


# --------------------------------------------------------------------------- sharing through git


import subprocess  # noqa: E402

from v2.eval.review import GitProblem, load_new, share_scores  # noqa: E402


def _sh(cwd, *args):
    return subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True).stdout


@pytest.fixture()
def two_copies(tmp_path):
    """A shared remote and two clones of it (the founder's and Vincent's), with one conversation committed."""
    remote = tmp_path / "remote.git"
    _sh(tmp_path, "init", "-q", "--bare", "-b", "main", str(remote))
    a = tmp_path / "ash"
    _sh(tmp_path, "clone", "-q", str(remote), str(a))
    for who, repo in (("ash", a),):
        _sh(repo, "config", "user.name", who); _sh(repo, "config", "user.email", f"{who}@example.com")
    _sh(a, "checkout", "-q", "-b", "main")
    root_a = a / "v2" / "eval" / "conversations"
    _fake_conversation(root_a)
    _sh(a, "add", "-A"); _sh(a, "commit", "-q", "-m", "conversation"); _sh(a, "push", "-q", "-u", "origin", "main")
    v = tmp_path / "vincent"
    _sh(tmp_path, "clone", "-q", str(remote), str(v))
    _sh(v, "config", "user.name", "vincent"); _sh(v, "config", "user.email", "vincent@example.com")
    return a, root_a, v, v / "v2" / "eval" / "conversations"


def _conv(root):
    return root / "20261214T000000Z-full-diag" / "001-brl-pays-at-target-r1"


def test_share_pushes_only_my_scores_and_load_brings_them(two_copies):
    a, root_a, v, root_v = two_copies
    save_grade(_conv(root_a), _grade(), RUBRIC)
    (a / "unrelated.txt").write_text("not mine to push", encoding="utf-8")       # other work in the folder
    msg = share_scores(root_a, "ash")
    assert msg.startswith("Shared: 1 conversation")
    assert "unrelated.txt" not in _sh(a, "show", "--name-only", "HEAD")
    assert _sh(a, "status", "--porcelain").strip() == "?? unrelated.txt"
    assert share_scores(root_a, "ash").startswith("Nothing new to share")

    message, changed = load_new(root_v)
    assert changed and (_conv(root_v) / "grades" / "ash.json").exists()
    assert load_new(root_v) == ("Already up to date.", False)


def test_share_combines_with_newer_scores_from_someone_else(two_copies):
    a, root_a, v, root_v = two_copies
    save_grade(_conv(root_a), _grade(), RUBRIC)
    share_scores(root_a, "ash")
    save_grade(_conv(root_v), _grade(grader="vincent"), RUBRIC)      # Vincent hasn't loaded ash's scores yet
    assert share_scores(root_v, "vincent").startswith("Shared")
    load_new(root_a)
    assert sorted(load_grades(_conv(root_a))) == ["ash", "vincent"]


def test_share_never_pushes_other_unpushed_work(two_copies):
    a, root_a, *_ = two_copies
    (a / "work.txt").write_text("x", encoding="utf-8")
    _sh(a, "add", "work.txt"); _sh(a, "commit", "-q", "-m", "other work")
    save_grade(_conv(root_a), _grade(), RUBRIC)
    assert "committed but not pushed" in share_scores(root_a, "ash")
    assert _sh(a, "rev-list", "--count", "@{u}..HEAD").strip() == "2"


def test_share_works_when_git_has_no_name_or_email(two_copies, tmp_path, monkeypatch):
    """Vincent's git may never have been given a name or email: sharing still commits, rebases and pushes,
    under the grader's name, without changing his git settings."""
    a, root_a, v, root_v = two_copies
    _sh(v, "config", "--unset", "user.name"); _sh(v, "config", "--unset", "user.email")
    empty = tmp_path / "empty-gitconfig"; empty.write_text("", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(empty))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for var in ("GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL", "GIT_COMMITTER_NAME", "GIT_COMMITTER_EMAIL", "EMAIL"):
        monkeypatch.delenv(var, raising=False)
    save_grade(_conv(root_a), _grade(), RUBRIC)
    share_scores(root_a, "ash")                                    # upstream moves on, so Vincent's share rebases
    save_grade(_conv(root_v), _grade(grader="vincent"), RUBRIC)
    assert share_scores(root_v, "vincent").startswith("Shared")
    assert _sh(v, "log", "-1", "--format=%an <%ae> / %cn <%ce>").strip() == (
        "vincent <vincent@macrotool-eval.invalid> / vincent <vincent@macrotool-eval.invalid>")
    assert subprocess.run(["git", "-C", str(v), "config", "user.name"], capture_output=True).returncode != 0


def test_sharing_outside_a_repo_says_so(tmp_path):
    folder = _fake_conversation(tmp_path)
    save_grade(folder, _grade(), RUBRIC)
    with pytest.raises(GitProblem, match="isn't in a git repository"):
        share_scores(tmp_path, "ash")


def test_other_websites_cannot_post(server):
    base, _ = server
    req = urllib.request.Request(base + "/load", data=b"{}", headers={"Content-Type": "application/json",
                                                                      "Origin": "https://evil.example"})
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req)
    assert e.value.code == 403
    assert "Share my scores" in _get(base + "/") and "Load new" in _get(base + "/")
