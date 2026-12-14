"""Grades: one file per grader per conversation, stored next to the conversation.

    v2/eval/conversations/<run>/<case>-r<n>/
        record.json      the conversation (harness)
        transcript.md    readable copy
        scenario.md      the scenario that generated it, as it was at run time
        grading.md       the grading guide, as it was at run time
        grades/<grader>.json   e.g. ash.json, vincent.json, model-opus-5-5.json

A grade file holds the critical failures, a 0–4 score (or "n/a") per criterion with a reason, and a capability
tag for every finding. The rubric itself (criteria, bar, critical failures) is ``rubric.json``.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
RUBRIC_PATH = EVAL_DIR / "rubric.json"
CONVERSATIONS_DIR = EVAL_DIR / "conversations"
GRADER_NAME = re.compile(r"^[a-z][a-z0-9-]{0,39}$")
RUN_OR_CASE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")


class GradeError(ValueError):
    """A grade file that doesn't fit the rubric."""


def load_rubric(path: Path = RUBRIC_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def validate(grade: dict, rubric: dict) -> dict:
    """Checks a grade against the rubric and returns a clean copy. Raises GradeError with every problem found."""
    problems: list[str] = []
    grader = str(grade.get("grader", "")).strip().lower()
    if not GRADER_NAME.match(grader):
        problems.append("grader: a short lowercase name, e.g. 'ash' or 'vincent'")
    cf_ids = {c["id"] for c in rubric["critical_failures"]}
    criteria = {c["id"]: c for c in rubric["criteria"]}
    caps = set(rubric["capabilities"])

    cfs = {}
    for cid, v in (grade.get("critical_failures") or {}).items():
        if cid not in cf_ids:
            problems.append(f"{cid}: not a critical failure in the rubric")
            continue
        failed = bool(v.get("failed"))
        note = str(v.get("note", "")).strip()
        if failed and not note:
            problems.append(f"{cid}: say what happened")
        cfs[cid] = {"failed": failed, "note": note}

    scores = {}
    for cid, v in (grade.get("scores") or {}).items():
        if cid not in criteria:
            problems.append(f"{cid}: not a criterion in the rubric")
            continue
        score = v.get("score")
        if score in ("n/a", None, ""):
            score = "n/a" if score == "n/a" else None
        elif not (isinstance(score, int) and 0 <= score <= 4):
            problems.append(f"{cid}: score must be 0–4 or n/a")
            continue
        reason = str(v.get("reason", "")).strip()
        capability = str(v.get("capability") or criteria[cid]["capability"])
        if capability not in caps:
            problems.append(f"{cid}: capability must be one of {', '.join(sorted(caps))}")
        if isinstance(score, int) and score < rubric["bar"] and not reason:
            problems.append(f"{cid}: below the bar ({rubric['bar']}), so give a reason")
        scores[cid] = {"score": score, "reason": reason, "capability": capability}

    if problems:
        raise GradeError("; ".join(problems))
    return {"grader": grader, "rubric_version": rubric["version"],
            "graded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "critical_failures": cfs, "scores": scores, "note": str(grade.get("note", "")).strip()}


def findings(grade: dict, rubric: dict) -> list[dict]:
    """Every critical failure and every score below the bar, tagged to a capability."""
    out = [{"id": cid, "kind": "critical_failure", "capability": None, "note": v["note"]}
           for cid, v in grade.get("critical_failures", {}).items() if v["failed"]]
    out += [{"id": cid, "kind": "below_bar", "score": v["score"], "capability": v["capability"], "note": v["reason"]}
            for cid, v in grade.get("scores", {}).items()
            if isinstance(v["score"], int) and v["score"] < rubric["bar"]]
    return out


# --------------------------------------------------------------------------- storage


def conversation_dir(root: Path, run: str, conv: str) -> Path:
    if not (RUN_OR_CASE.match(run) and RUN_OR_CASE.match(conv)):
        raise FileNotFoundError("bad conversation reference")
    folder = (root / run / conv).resolve()
    if root.resolve() not in folder.parents or not (folder / "record.json").exists():
        raise FileNotFoundError(f"no conversation {run}/{conv}")
    return folder


def list_conversations(root: Path = CONVERSATIONS_DIR) -> list[dict]:
    """Newest run first; for each conversation, who has graded it."""
    if not root.exists():
        return []
    out = []
    for run in sorted((p for p in root.iterdir() if p.is_dir()), reverse=True):
        for conv in sorted(p for p in run.iterdir() if (p / "record.json").exists()):
            record = json.loads((conv / "record.json").read_text(encoding="utf-8"))
            out.append({"run": run.name, "conversation": conv.name, "case_id": record.get("case_id"),
                        "title": record.get("title", record.get("case_id")), "repeat": record.get("repeat"),
                        "label": (record.get("authorisation") or {}).get("kind"),
                        "graders": sorted(p.stem for p in (conv / "grades").glob("*.json"))})
    return out


def load_grades(folder: Path) -> dict[str, dict]:
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted((folder / "grades").glob("*.json"))}


def save_grade(folder: Path, grade: dict, rubric: dict) -> dict:
    clean = validate(grade, rubric)
    (folder / "grades").mkdir(exist_ok=True)
    (folder / "grades" / f"{clean['grader']}.json").write_text(json.dumps(clean, indent=2) + "\n", encoding="utf-8")
    return clean
