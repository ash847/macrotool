"""The review page: read a conversation next to the scenario that generated it, and score it.

    .venv/bin/python -m v2.eval.review            # http://127.0.0.1:8765
    .venv/bin/python -m v2.eval.review --dir <folder of runs> --port 8766

A small local web page (standard library only, bound to 127.0.0.1). For each conversation it shows:

* the conversation, with every MacroTool call and its result;
* the scenario and the grading guide, as they were when the conversation ran;
* a score form for one grader (critical failures, 0–4 per criterion with reasons, capability tags);
* every grader's scores side by side (the founder, Vincent, later the model grader).

Saving writes ``grades/<grader>.json`` next to the conversation (``v2/eval/grades.py``). Grades are files in the
repo, so they are committed and pushed like any other change. Not part of the Streamlit app.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from v2.eval.grades import (  # noqa: E402
    CONVERSATIONS_DIR,
    GRADER_NAME,
    GradeError,
    conversation_dir,
    findings,
    list_conversations,
    load_grades,
    load_rubric,
    save_grade,
)

KNOWN_GRADERS = ("ash", "vincent")
esc = html.escape


# --------------------------------------------------------------------------- markdown (the subset the cases use)


def _inline(text: str) -> str:
    t = esc(text, quote=False)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<em>\1</em>", t)
    t = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", r"\1", t)   # links: text only, never followed from the page
    return t


def md_to_html(md: str) -> str:
    lines = md.replace("\r\n", "\n").split("\n")
    out: list[str] = []
    para: list[str] = []
    lists: list[tuple[int, str]] = []    # (indent, "ul"|"ol")
    i = 0

    def flush_para():
        if para:
            out.append("<p>" + _inline(" ".join(para)) + "</p>")
            para.clear()

    def close_lists(to_indent: int = -1):
        while lists and lists[-1][0] > to_indent:
            out.append(f"</li></{lists.pop()[1]}>")

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith("```"):
            flush_para(); close_lists()
            block = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                block.append(lines[i]); i += 1
            out.append("<pre><code>" + esc("\n".join(block)) + "</code></pre>")
        elif not stripped:
            flush_para()
            if lists and not (i + 1 < len(lines) and re.match(r"\s*([-*]|\d+\.)\s", lines[i + 1])):
                close_lists()
        elif m := re.match(r"(#{1,4})\s+(.*)", stripped):
            flush_para(); close_lists()
            level = min(len(m.group(1)) + 1, 5)
            out.append(f"<h{level}>{_inline(m.group(2))}</h{level}>")
        elif stripped.startswith("|") and i + 1 < len(lines) and re.match(r"\s*\|[\s:|-]+\|\s*$", lines[i + 1]):
            flush_para(); close_lists()
            head = [c.strip() for c in stripped.strip("|").split("|")]
            rows = []
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")]); i += 1
            out.append("<table><thead><tr>" + "".join(f"<th>{_inline(h)}</th>" for h in head) + "</tr></thead><tbody>"
                       + "".join("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in r) + "</tr>" for r in rows)
                       + "</tbody></table>")
            continue
        elif stripped.startswith(">"):
            flush_para(); close_lists()
            quote_lines = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                quote_lines.append(lines[i].strip()[1:].strip()); i += 1
            out.append("<blockquote>" + md_to_html("\n".join(quote_lines)) + "</blockquote>")
            continue
        elif m := re.match(r"(\s*)([-*]|\d+\.)\s+(.*)", line):
            flush_para()
            indent, kind = len(m.group(1)), ("ol" if m.group(2)[0].isdigit() else "ul")
            if lists and indent < lists[-1][0]:
                close_lists(indent)
            if not lists or indent > lists[-1][0]:
                out.append(f"<{kind}><li>")
                lists.append((indent, kind))
            else:
                out.append("</li><li>")
            out.append(_inline(m.group(3)))
        elif lists and line.startswith(" "):
            out.append(" " + _inline(stripped))       # continuation of a list item
        else:
            close_lists()
            para.append(stripped)
        i += 1
    flush_para(); close_lists()
    return "\n".join(out)


# --------------------------------------------------------------------------- sharing through git
#
# "Share my scores" commits and pushes only the current grader's grade files. "Load new" pulls (fast-forward only),
# bringing new conversations, cases and other graders' scores. Neither touches anything else in the working tree,
# and Share never pushes other local commits: if the branch has unpushed work of its own, it commits the scores and
# stops, saying so.


class GitProblem(RuntimeError):
    pass


def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    try:
        res = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=90)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise GitProblem(f"git didn't run: {e}") from e
    if check and res.returncode != 0:
        raise GitProblem((res.stderr or res.stdout).strip().splitlines()[-1] if (res.stderr or res.stdout).strip()
                         else f"git {args[0]} failed")
    return res


def repo_of(root: Path) -> Path:
    res = _git(root if root.exists() else root.parent, "rev-parse", "--show-toplevel", check=False)
    if res.returncode != 0:
        raise GitProblem("This folder isn't in a git repository, so there's nothing to share or load.")
    return Path(res.stdout.strip())


def _upstream(repo: Path) -> str:
    res = _git(repo, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}", check=False)
    if res.returncode != 0:
        raise GitProblem("This branch has no upstream to push to or pull from.")
    return res.stdout.strip()


def _conversation_count(root: Path) -> int:
    return sum(1 for _ in root.glob("*/*/record.json")) if root.exists() else 0


def _identity(repo: Path, grader: str) -> list:
    """`-c` options naming the grader when this computer's git has no name or email set.

    Sharing makes a commit (and may rebase it), which git refuses without an identity. The fallback applies
    to those commands only; nothing is written to the person's git settings."""
    opts = []
    if not _git(repo, "config", "user.name", check=False).stdout.strip():
        opts += ["-c", f"user.name={grader}"]
    if not _git(repo, "config", "user.email", check=False).stdout.strip():
        opts += ["-c", f"user.email={grader}@macrotool-eval.invalid"]
    return opts


def share_scores(root: Path, grader: str) -> str:
    if not GRADER_NAME.match(grader):
        raise GitProblem("Pick who you're scoring as first.")
    repo = repo_of(root)
    _upstream(repo)
    rel = root.resolve().relative_to(repo.resolve()).as_posix()
    spec = f":(glob){rel}/*/*/grades/{grader}.json"
    _git(repo, "add", "--", spec)
    staged = _git(repo, "diff", "--cached", "--name-only", "--", spec).stdout.split()
    if not staged:
        return f"Nothing new to share: every score saved as {grader} is already shared."
    who = _identity(repo, grader)
    _git(repo, *who, "commit", "-q", "-m", f"Scores from {grader} ({len(staged)} conversation(s))", "--", spec)
    _git(repo, "fetch", "-q")
    others = int(_git(repo, "rev-list", "--count", "@{u}..HEAD~1").stdout.strip() or 0)
    if others:
        return (f"Your scores are committed but not pushed: this branch also has {others} other unpushed "
                "commit(s), and this button only pushes scores. Push when you're ready, or ask Claude.")
    if int(_git(repo, "rev-list", "--count", "HEAD..@{u}").stdout.strip() or 0):
        res = _git(repo, *who, "pull", "-q", "--rebase", "--autostash", check=False)
        if res.returncode != 0:
            _git(repo, "rebase", "--abort", check=False)
            raise GitProblem("Your scores are committed, but couldn't be combined with the latest changes. "
                             "Ask Claude to sort it out.")
    res = _git(repo, "push", "-q", check=False)
    if res.returncode != 0:
        raise GitProblem("Your scores are committed but the push failed: " + (res.stderr.strip().splitlines() or ["?"])[-1])
    return f"Shared: {len(staged)} conversation(s) scored as {grader} are pushed."


def load_new(root: Path) -> tuple[str, bool]:
    repo = repo_of(root)
    _upstream(repo)
    before_head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    before = _conversation_count(root)
    res = _git(repo, "pull", "-q", "--ff-only", check=False)
    if res.returncode != 0:
        raise GitProblem("Couldn't load: this copy has its own unshared commits or changes in the way. "
                         "Ask Claude to sort it out.")
    if _git(repo, "rev-parse", "HEAD").stdout.strip() == before_head:
        return "Already up to date.", False
    new = _conversation_count(root) - before
    return (f"Loaded: {new} new conversation(s), plus any new cases and scores." if new > 0
            else "Loaded the latest cases and scores; no new conversations."), True


ACTIONS_HTML = ("<span class='actions'><button id='act-load' class='ghost'>Load new</button>"
                "<button id='act-share' class='ghost'>Share my scores</button><span id='act-msg'></span></span>")

ACTIONS_JS = """
const actWho = () => new URLSearchParams(location.search).get('grader') || localStorage.getItem('grader') || 'ash';
const actMsg = (ok, text) => { const m = document.getElementById('act-msg'); m.className = ok ? 'msgok' : 'msgbad'; m.textContent = text; };
document.getElementById('act-share').textContent = 'Share my scores (' + actWho() + ')';
async function actPost(path, body) {
  const res = await fetch(path, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body || {})});
  return [res.ok, await res.json()];
}
document.getElementById('act-share').onclick = async () => {
  if (!confirm('Commit and push the scores saved as "' + actWho() + '"? Nothing else is pushed.')) return;
  actMsg(true, 'Sharing…');
  const [ok, out] = await actPost('/share', {grader: actWho()});
  actMsg(ok, ok ? out.message : out.error);
};
document.getElementById('act-load').onclick = async () => {
  actMsg(true, 'Loading…');
  const [ok, out] = await actPost('/load');
  actMsg(ok, ok ? out.message : out.error);
  if (ok && out.changed) setTimeout(() => location.reload(), 1200);
};
"""


# --------------------------------------------------------------------------- pages


CSS = """
:root { --ink:#1d2433; --muted:#667085; --line:#e4e7ec; --bg:#f7f8fa; --pm:#eef4ff; --claude:#fff; --tool:#f2f4f7;
        --bad:#b42318; --badbg:#fef3f2; --ok:#027a48; --accent:#2e5bba; }
* { box-sizing: border-box; }
body { margin:0; font:14px/1.5 -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; color:var(--ink); background:var(--bg); }
a { color:var(--accent); text-decoration:none; } a:hover { text-decoration:underline; }
header { padding:12px 20px; background:#fff; border-bottom:1px solid var(--line); display:flex; gap:16px; align-items:baseline; flex-wrap:wrap; }
header h1 { font-size:17px; margin:0; } header .meta { color:var(--muted); font-size:12.5px; }
header .actions { margin-left:auto; display:flex; gap:8px; align-items:center; font-size:12.5px; }
button.ghost { background:#fff; border:1px solid var(--line); border-radius:8px; padding:4px 10px; font:inherit; cursor:pointer; }
button.ghost:hover { border-color:var(--accent); color:var(--accent); }
.banner { background:#fffaeb; border-bottom:1px solid #fedf89; padding:6px 20px; font-size:12.5px; color:#93370d; }
.wrap { display:grid; grid-template-columns: minmax(0,1.25fr) minmax(380px,1fr); gap:0; height: calc(100vh - 92px); }
.col { overflow:auto; padding:16px 20px 60px; }
.col.left { border-right:1px solid var(--line); }
.msg { border:1px solid var(--line); border-radius:10px; padding:10px 14px; margin:0 0 12px; }
.msg .who { font-size:11.5px; font-weight:600; text-transform:uppercase; letter-spacing:.04em; color:var(--muted); margin-bottom:4px; }
.msg.pm { background:var(--pm); margin-right:12%; } .msg.claude { background:var(--claude); }
.msg.stop { background:transparent; border-style:dashed; color:var(--muted); font-style:italic; }
.msg p:first-child { margin-top:0; } .msg p:last-child { margin-bottom:0; }
details.tool { background:var(--tool); border:1px solid var(--line); border-radius:8px; margin:0 0 12px 24px; font-size:12.5px; }
details.tool summary { cursor:pointer; padding:6px 10px; }
details.tool.err summary { color:var(--bad); }
details.tool pre { margin:0; padding:8px 10px; white-space:pre-wrap; word-break:break-word; max-height:360px; overflow:auto; border-top:1px solid var(--line); background:#fff; }
.k { color:var(--muted); font-size:11.5px; padding:6px 10px 0; }
table { border-collapse:collapse; margin:8px 0; font-size:13px; } th, td { border:1px solid var(--line); padding:4px 8px; text-align:left; vertical-align:top; }
th { background:#f9fafb; }
code { background:#f2f4f7; padding:0 3px; border-radius:3px; font-size:12.5px; }
pre code { background:none; padding:0; }
blockquote { margin:6px 0; padding:2px 12px; border-left:3px solid var(--line); color:#475467; }
.tabs { display:flex; gap:4px; border-bottom:1px solid var(--line); margin-bottom:12px; position:sticky; top:-16px; background:var(--bg); padding-top:4px; z-index:2; }
.tabs button { border:1px solid var(--line); border-bottom:none; background:#fff; padding:6px 12px; border-radius:8px 8px 0 0; cursor:pointer; font:inherit; color:var(--muted); }
.tabs button.on { color:var(--ink); font-weight:600; background:var(--bg); }
.pane { display:none; } .pane.on { display:block; }
.doc h2 { font-size:16px; } .doc h3 { font-size:14.5px; margin:16px 0 4px; }
.cf { display:grid; grid-template-columns: 22px 1fr; gap:2px 6px; padding:4px 0; border-bottom:1px solid var(--line); }
.cf label { font-weight:500; } .cf .d { grid-column:2; color:var(--muted); font-size:12px; }
.cf input[type=text] { grid-column:2; display:none; }
.cf.failed { background:var(--badbg); } .cf.failed input[type=text] { display:block; }
.crit { border:1px solid var(--line); border-radius:8px; padding:8px 10px; margin:0 0 8px; background:#fff; }
.crit .top { display:flex; justify-content:space-between; gap:8px; align-items:baseline; }
.crit .name { font-weight:600; } .crit .cap { color:var(--muted); font-size:11.5px; }
.crit .anch { font-size:12px; color:var(--muted); margin:2px 0 6px; }
.scores { display:flex; gap:4px; flex-wrap:wrap; }
.scores label { border:1px solid var(--line); border-radius:6px; padding:2px 9px; cursor:pointer; user-select:none; }
.scores input { display:none; } .scores input:checked + span { font-weight:700; }
.scores label:has(input:checked) { background:var(--accent); color:#fff; border-color:var(--accent); }
.crit.below { border-color:#fda29b; background:var(--badbg); }
.crit textarea, .crit select, .note textarea { width:100%; font:inherit; margin-top:6px; border:1px solid var(--line); border-radius:6px; padding:4px 6px; }
.crit textarea { min-height:34px; }
.crit .extra { display:none; } .crit.below .extra, .crit.hasreason .extra { display:block; }
.bar { position:sticky; bottom:-60px; background:var(--bg); padding:10px 0; display:flex; gap:10px; align-items:center; }
.bar button { background:var(--accent); color:#fff; border:none; border-radius:8px; padding:8px 18px; font:inherit; font-weight:600; cursor:pointer; }
.msgok { color:var(--ok); } .msgbad { color:var(--bad); }
.grader { display:flex; gap:8px; align-items:center; margin-bottom:10px; }
.grader select, .grader input { font:inherit; padding:3px 6px; }
.cmp td.below { background:var(--badbg); } .cmp td.na { color:var(--muted); }
.list { padding:20px; max-width:1100px; }
.list td.g { white-space:nowrap; }
.pill { display:inline-block; padding:0 7px; border-radius:10px; font-size:11.5px; background:#ecfdf3; color:var(--ok); margin-right:4px; }
.pill.no { background:#f2f4f7; color:var(--muted); }
.facts { font-size:12px; color:var(--muted); }
"""


def _page(title: str, body: str, script: str = "", actions: bool = True) -> bytes:
    if actions:
        body, script = body.replace("</header>", ACTIONS_HTML + "</header>", 1), ACTIONS_JS + script
    return (f"<!doctype html><html><head><meta charset='utf-8'><title>{esc(title)}</title>"
            f"<style>{CSS}</style></head><body>{body}<script>{script}</script></body></html>").encode()


def index_page(root: Path) -> bytes:
    convs = list_conversations(root)
    if not convs:
        body = ("<header><h1>MacroTool · conversation review</h1></header><div class='list'>"
                f"<p>No conversations yet in <code>{esc(str(root))}</code>. Generate some with "
                "<code>python -m v2.eval.host_harness --scenarios --diagnostic --yes</code>.</p></div>")
        return _page("Conversation review", body)
    graders = sorted({g for c in convs for g in c["graders"]} | set(KNOWN_GRADERS))
    rows = []
    for c in convs:
        pills = "".join(f"<span class='pill{'' if g in c['graders'] else ' no'}'>{esc(g)}</span>" for g in graders)
        href = f"/c/{quote(c['run'])}/{quote(c['conversation'])}"
        rows.append(f"<tr><td>{esc(c['run'])}</td><td><a href='{href}'>{esc(c['title'])}</a></td>"
                    f"<td>#{c['repeat'] or ''}</td><td>{esc(c['label'] or '')}</td><td class='g'>{pills}</td></tr>")
    body = ("<header><h1>MacroTool · conversation review</h1>"
            f"<span class='meta'>{len(convs)} conversation(s) · {esc(str(root))}</span></header>"
            "<div class='list'><table><thead><tr><th>Run</th><th>Case</th><th>Run of case</th><th>Kind</th>"
            "<th>Graded by</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>")
    return _page("Conversation review", body)


def _pretty(text: str) -> str:
    try:
        return json.dumps(json.loads(text), indent=2, ensure_ascii=False)
    except (json.JSONDecodeError, TypeError):
        return text


def conversation_html(record: dict) -> str:
    out = []
    pm = "PM" if (record.get("authorisation") or {}).get("kind") == "live" else "PM (simulated)"
    for e in record["events"]:
        if e["role"] == "pm":
            out.append(f"<div class='msg pm'><div class='who'>{pm}</div>{md_to_html(e['text'])}</div>")
        elif e["role"] == "host":
            out.append(f"<div class='msg claude'><div class='who'>Claude</div>{md_to_html(e['text'])}</div>")
        elif e["role"] == "stop":
            out.append(f"<div class='msg stop'>{esc(e['text'])}</div>")
        elif e["role"] == "tool":
            state = "ERROR" if e["is_error"] else (e.get("status") or "")
            notes = f" · {esc(', '.join(e['notices']))}" if e.get("notices") else ""
            req = json.dumps(e["input"].get("request", e["input"]), indent=2, ensure_ascii=False)
            out.append(f"<details class='tool{' err' if e['is_error'] else ''}'><summary>🔧 MacroTool · "
                       f"<b>{esc(e['name'])}</b> → {esc(state)} ({e['seconds']} s){notes}</summary>"
                       f"<div class='k'>Request</div><pre>{esc(req)}</pre>"
                       f"<div class='k'>Result</div><pre>{esc(_pretty(e['result_text']))}</pre></details>")
    if record.get("facts", {}).get("stopped"):
        out.append(f"<div class='msg stop'>Stopped early: {esc(record['facts']['stopped'])}</div>")
    return "\n".join(out)


def _score_form(rubric: dict, mine: dict, not_applicable: set[str]) -> str:
    caps = rubric["capabilities"]
    cfs = mine.get("critical_failures", {})
    parts = ["<h3>Critical failures</h3><p class='facts'>Any one fails the conversation, whatever the scores.</p>"]
    for c in rubric["critical_failures"]:
        v = cfs.get(c["id"], {})
        on = " checked" if v.get("failed") else ""
        parts.append(f"<div class='cf{' failed' if on else ''}' data-cf='{c['id']}'><input type='checkbox' id='cf-{c['id']}'{on}>"
                     f"<label for='cf-{c['id']}'>{c['id']} · {esc(c['name'])}</label><div class='d'>{esc(c['detail'])}</div>"
                     f"<input type='text' placeholder='What happened (quote it)' value='{esc(v.get('note', ''))}'></div>")
    parts.append(f"<h3>Scores</h3><p class='facts'>0–4 against the anchors. Below {rubric['bar']} is a finding: "
                 "say why, and tag the capability it belongs to (it can differ from the criterion's own).</p>")
    current = None
    for c in rubric["criteria"]:
        if c["capability"] != current:
            current = c["capability"]
            parts.append(f"<h3>{esc(caps[current])}</h3>")
        v = mine.get("scores", {}).get(c["id"], {})
        score = v.get("score", "n/a" if c["id"] in not_applicable and not v else None)
        buttons = "".join(
            f"<label><input type='radio' name='s-{c['id']}' value='{s}'{' checked' if score == s else ''}><span>{s}</span></label>"
            for s in (0, 1, 2, 3, 4, "n/a"))
        cap_opts = "".join(f"<option value='{k}'{' selected' if (v.get('capability') or c['capability']) == k else ''}>"
                           f"{esc(n)}</option>" for k, n in caps.items())
        cls = " below" if isinstance(score, int) and score < rubric["bar"] else ""
        cls += " hasreason" if v.get("reason") else ""
        parts.append(
            f"<div class='crit{cls}' data-crit='{c['id']}' data-cap='{c['capability']}'>"
            f"<div class='top'><span class='name'>{c['id']} · {esc(c['name'])}</span></div>"
            f"<div class='anch'>0: {esc(c['zero'])} · 4: {esc(c['four'])}</div>"
            f"<div class='scores'>{buttons}</div>"
            f"<div class='extra'><textarea placeholder='Why (quote the conversation or the MacroTool result)'>"
            f"{esc(v.get('reason', ''))}</textarea>"
            f"<select title='Capability this finding belongs to'>{cap_opts}</select></div></div>")
    parts.append(f"<div class='note'><h3>Overall note</h3><textarea rows='3'>{esc(mine.get('note', ''))}</textarea></div>")
    return "".join(parts)


def _compare_table(rubric: dict, grades: dict[str, dict]) -> str:
    if not grades:
        return "<p>No scores yet.</p>"
    names = list(grades)
    head = "".join(f"<th>{esc(n)}</th>" for n in names)
    rows = []
    for c in rubric["critical_failures"]:
        cells = []
        for n in names:
            v = grades[n].get("critical_failures", {}).get(c["id"], {})
            cells.append(f"<td class='below' title='{esc(v.get('note', ''))}'>FAIL</td>" if v.get("failed") else "<td></td>")
        if any("FAIL" in x for x in cells):
            rows.append(f"<tr><td>{c['id']} {esc(c['name'])}</td>{''.join(cells)}</tr>")
    for c in rubric["criteria"]:
        cells = []
        for n in names:
            v = grades[n].get("scores", {}).get(c["id"], {})
            s = v.get("score")
            if s is None:
                cells.append("<td class='na'>–</td>")
            elif s == "n/a":
                cells.append("<td class='na'>n/a</td>")
            else:
                cls = " class='below'" if s < rubric["bar"] else ""
                cells.append(f"<td{cls} title='{esc(v.get('reason', ''))}'>{s}</td>")
        rows.append(f"<tr><td>{c['id']} {esc(c['name'])}</td>{''.join(cells)}</tr>")
    table = f"<table class='cmp'><thead><tr><th></th>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"
    notes = []
    for n in names:
        fs = findings(grades[n], rubric)
        items = "".join(f"<li><b>{esc(f['id'])}</b> ({esc(rubric['capabilities'].get(f['capability'] or '', 'critical'))}): "
                        f"{esc(f['note'])}</li>" for f in fs) or "<li>None.</li>"
        note = f"<p><i>{esc(grades[n]['note'])}</i></p>" if grades[n].get("note") else ""
        notes.append(f"<h3>{esc(n)} · findings</h3><ul>{items}</ul>{note}"
                     f"<p class='facts'>Graded {esc(grades[n].get('graded_at', ''))} · rubric {esc(grades[n].get('rubric_version', ''))}</p>")
    return table + "<p class='facts'>Hover a score for its reason.</p>" + "".join(notes)


def _not_applicable(grading_md: str) -> set[str]:
    from v2.eval.scenario_case import _not_applicable as parse
    return set(parse(grading_md))


def conversation_page(folder: Path, run: str, conv: str, grader: str, rubric: dict) -> bytes:
    record = json.loads((folder / "record.json").read_text(encoding="utf-8"))
    scenario = (folder / "scenario.md").read_text(encoding="utf-8") if (folder / "scenario.md").exists() else ""
    grading = (folder / "grading.md").read_text(encoding="utf-8") if (folder / "grading.md").exists() else ""
    grades = load_grades(folder)
    mine = grades.get(grader, {})
    meta = record.get("meta", {})
    auth = record.get("authorisation", {})
    cost = record.get("cost_usd")
    facts = (f"{run} · run #{record.get('repeat', '')} · Claude {esc(str(meta.get('host_model')))} · PM "
             f"{esc(str(meta.get('pm_model')))} · MacroTool {esc(str(meta.get('commit') or auth.get('private_layer', '')))} · "
             f"{record.get('seconds')} s" + (f" · ${cost:.2f}" if isinstance(cost, (int, float)) else ""))
    label = {"diagnostic": "Diagnostic run: MacroTool as shipped, scored to find what to fix.",
             "dry_run": "Dry run on placeholder material: tests the harness only, not a result.",
             "live": "Live conversation: a real PM talking to Claude with MacroTool. No scenario; the grading guide was written afterwards.",
             "preview": "PREVIEW: stand-in models wrote both sides of this conversation. It shows the page, not MacroTool."}
    banner = label.get(record.get("preview") and "preview" or auth.get("kind"), "")
    graders = sorted(set(KNOWN_GRADERS) | set(grades))
    opts = "".join(f"<option{' selected' if g == grader else ''}>{esc(g)}</option>" for g in graders)
    body = (
        f"<header><h1><a href='/'>Review</a> · {esc(record.get('title', record['case_id']))}</h1>"
        f"<span class='meta'>{facts}</span></header>"
        + (f"<div class='banner'>{esc(banner)}</div>" if banner else "")
        + "<div class='wrap'><div class='col left'>" + conversation_html(record) + "</div>"
        "<div class='col right'><div class='tabs'>"
        "<button data-t='score' class='on'>Score</button><button data-t='scenario'>Scenario</button>"
        "<button data-t='guide'>Grading guide</button>"
        f"<button data-t='all'>All scores ({len(grades)})</button></div>"
        "<div class='pane on' id='p-score'>"
        f"<div class='grader'>Scoring as <select id='grader'>{opts}<option value='__other'>someone else…</option></select>"
        + (f"<span class='facts'>saved {esc(mine.get('graded_at', ''))}</span>" if mine else
           "<span class='facts'>not scored yet</span>") + "</div>"
        + _score_form(rubric, mine, _not_applicable(grading))
        + "<div class='bar'><button id='save'>Save scores</button><span id='msg'></span></div></div>"
        f"<div class='pane doc' id='p-scenario'>{md_to_html(scenario) or '<p>No scenario saved with this run.</p>'}</div>"
        f"<div class='pane doc' id='p-guide'>{md_to_html(grading) or '<p>No grading guide saved with this run.</p>'}</div>"
        f"<div class='pane' id='p-all'>{_compare_table(rubric, grades)}</div>"
        "</div></div>")
    script = f"""
const BAR = {rubric['bar']}, URL_SAVE = {json.dumps(f'/c/{quote(run)}/{quote(conv)}/grade')}, GRADER = {json.dumps(grader)};
document.querySelectorAll('.tabs button').forEach(b => b.onclick = () => {{
  document.querySelectorAll('.tabs button').forEach(x => x.classList.toggle('on', x === b));
  document.querySelectorAll('.pane').forEach(p => p.classList.toggle('on', p.id === 'p-' + b.dataset.t));
}});
document.getElementById('grader').onchange = e => {{
  let g = e.target.value;
  if (g === '__other') {{ g = (prompt('Your name, short and lowercase (e.g. vincent):') || '').trim().toLowerCase(); }}
  if (g) {{ localStorage.setItem('grader', g); location.search = '?grader=' + encodeURIComponent(g); }}
}};
document.querySelectorAll('.cf input[type=checkbox]').forEach(c => c.onchange = () => c.parentElement.classList.toggle('failed', c.checked));
document.querySelectorAll('.crit').forEach(el => el.querySelectorAll('input[type=radio]').forEach(r => r.onchange = () => {{
  const v = r.value; el.classList.toggle('below', v !== 'n/a' && +v < BAR);
}}));
document.getElementById('save').onclick = async () => {{
  const grade = {{grader: GRADER, critical_failures: {{}}, scores: {{}}, note: document.querySelector('.note textarea').value}};
  document.querySelectorAll('.cf').forEach(el => {{
    const on = el.querySelector('input[type=checkbox]').checked, note = el.querySelector('input[type=text]').value;
    if (on || note) grade.critical_failures[el.dataset.cf] = {{failed: on, note}};
  }});
  document.querySelectorAll('.crit').forEach(el => {{
    const r = el.querySelector('input[type=radio]:checked');
    const reason = el.querySelector('textarea').value;
    if (!r && !reason) return;
    const s = r ? (r.value === 'n/a' ? 'n/a' : +r.value) : null;
    grade.scores[el.dataset.crit] = {{score: s, reason, capability: el.querySelector('select').value}};
  }});
  const msg = document.getElementById('msg');
  const res = await fetch(URL_SAVE, {{method: 'POST', headers: {{'Content-Type': 'application/json'}}, body: JSON.stringify(grade)}});
  const out = await res.json();
  msg.className = res.ok ? 'msgok' : 'msgbad';
  msg.textContent = res.ok ? 'Saved as ' + out.grader + '. Commit and push to share.' : out.error;
}};
if (!new URLSearchParams(location.search).get('grader') && localStorage.getItem('grader') && localStorage.getItem('grader') !== GRADER)
  location.search = '?grader=' + encodeURIComponent(localStorage.getItem('grader'));
"""
    return _page(f"Review · {record.get('title', conv)}", body, script)


# --------------------------------------------------------------------------- server


def make_handler(root: Path):
    rubric_cache = {}

    def rubric():
        rubric_cache["r"] = load_rubric()     # re-read each time: edits to rubric.json show on refresh
        return rubric_cache["r"]

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, kind: str = "text/html; charset=utf-8"):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj: dict):
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self):  # noqa: N802
            url = urlparse(self.path)
            parts = [p for p in url.path.split("/") if p]
            try:
                if not parts:
                    return self._send(200, index_page(root))
                if len(parts) == 3 and parts[0] == "c":
                    grader = (parse_qs(url.query).get("grader") or ["ash"])[0].strip().lower()
                    if not GRADER_NAME.match(grader):
                        grader = "ash"
                    folder = conversation_dir(root, parts[1], parts[2])
                    return self._send(200, conversation_page(folder, parts[1], parts[2], grader, rubric()))
            except FileNotFoundError as e:
                return self._send(404, _page("Not found", actions=False, body=f"<div class='list'><p>{esc(str(e))}</p><a href='/'>Back</a></div>"))
            return self._send(404, _page("Not found", "<div class='list'><a href='/'>Back</a></div>", actions=False))

        def _local_request(self) -> bool:
            """Only this page may post: refuse requests sent from other websites (they can reach 127.0.0.1 too)."""
            host = (self.headers.get("Host") or "").split(":")[0]
            origin = self.headers.get("Origin")
            local = {"127.0.0.1", "localhost"}
            return host in local and (origin is None or urlparse(origin).hostname in local)

        def do_POST(self):  # noqa: N802
            if not self._local_request():
                return self._json(403, {"error": "refused: not from the review page"})
            parts = [p for p in urlparse(self.path).path.split("/") if p]
            if parts in (["share"], ["load"]):
                try:
                    length = int(self.headers.get("Content-Length", 0))
                    body = json.loads(self.rfile.read(min(length, 10_000)) or b"{}")
                    if parts == ["share"]:
                        return self._json(200, {"message": share_scores(root, str(body.get("grader", "")).strip().lower())})
                    message, changed = load_new(root)
                    return self._json(200, {"message": message, "changed": changed})
                except GitProblem as e:
                    return self._json(409, {"error": str(e)})
                except json.JSONDecodeError:
                    return self._json(400, {"error": "bad request"})
            if not (len(parts) == 4 and parts[0] == "c" and parts[3] == "grade"):
                return self._json(404, {"error": "not found"})
            try:
                folder = conversation_dir(root, parts[1], parts[2])
                length = int(self.headers.get("Content-Length", 0))
                if length > 200_000:
                    return self._json(413, {"error": "too large"})
                grade = json.loads(self.rfile.read(length) or b"{}")
                saved = save_grade(folder, grade, rubric())
                return self._json(200, {"grader": saved["grader"]})
            except FileNotFoundError as e:
                return self._json(404, {"error": str(e)})
            except (GradeError, json.JSONDecodeError) as e:
                return self._json(400, {"error": str(e)})

        def log_message(self, fmt, *args):  # quiet
            pass

    return Handler


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=CONVERSATIONS_DIR, help="Folder of runs (default v2/eval/conversations)")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args(argv)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(args.dir))
    print(f"Review page: http://127.0.0.1:{args.port}  ({args.dir})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
