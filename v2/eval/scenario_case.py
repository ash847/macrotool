"""Evaluation cases as the founder writes them: one folder per case, two markdown files.

* ``scenario.md`` is what the simulated PM plays from. Only the part from its first ``## `` heading on is given to
  the PM model (the status lines above it are for people).
* ``grading.md`` is for graders only. The harness never reads it into a prompt; it is copied next to each
  conversation so the review page shows the guide the conversation was graded against.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

CASES_DIR = Path(__file__).resolve().parent / "cases"
DEFAULT_MAX_PM_MESSAGES = 6


@dataclass(frozen=True)
class ScenarioCase:
    case_id: str
    folder: Path
    title: str
    scenario_md: str
    grading_md: str
    brief: str
    max_pm_messages: int
    use: str                       # "development" | "holdout"
    not_applicable: tuple[str, ...]  # criteria the grading guide says don't apply

    @property
    def pm_scenario(self) -> str:
        """The scenario as the simulated PM sees it: from the first section heading on."""
        i = self.scenario_md.find("\n## ")
        return self.scenario_md[i + 1:] if i >= 0 else self.scenario_md


def _section(md: str, heading: str) -> str:
    m = re.search(rf"^## {re.escape(heading)}\s*\n(.*?)(?=^## |\Z)", md, re.S | re.M)
    return m.group(1).strip() if m else ""


def _brief(md: str) -> str:
    text = _section(md, "Opening message")
    m = re.fullmatch(r'["“](.*)["”]', text, re.S)
    return " ".join((m.group(1) if m else text).split())


def _max_pm_messages(md: str) -> int:
    m = re.search(r"after (\d+) of your messages", _section(md, "When to stop"))
    return int(m.group(1)) if m else DEFAULT_MAX_PM_MESSAGES


def _not_applicable(grading_md: str) -> tuple[str, ...]:
    m = re.search(r"Criteria that apply:\*\*[^\n]*?([A-Z]\d(?:[–-][A-Z]\d)?(?:,\s*[A-Z]\d(?:[–-][A-Z]\d)?)*) don't\s+apply",
                  grading_md)
    if not m:
        return ()
    out: list[str] = []
    for part in re.split(r",\s*", m.group(1)):
        ends = re.split(r"[–-]", part)
        if len(ends) == 2 and ends[0][0] == ends[1][0]:
            out += [f"{ends[0][0]}{n}" for n in range(int(ends[0][1:]), int(ends[1][1:]) + 1)]
        else:
            out.append(part)
    return tuple(out)


def load_case(folder: Path) -> ScenarioCase:
    scenario = (folder / "scenario.md").read_text(encoding="utf-8")
    grading = (folder / "grading.md").read_text(encoding="utf-8")
    title = re.sub(r"\s*·\s*Scenario:\s*", " · ", scenario.splitlines()[0].lstrip("# ").strip())
    use = "holdout" if re.search(r"\*\*Use:\*\*\s*holdout", scenario + grading, re.I) else "development"
    brief = _brief(scenario)
    if not brief:
        raise ValueError(f"{folder.name}: scenario.md has no '## Opening message'")
    return ScenarioCase(case_id=folder.name, folder=folder, title=title, scenario_md=scenario, grading_md=grading,
                        brief=brief, max_pm_messages=_max_pm_messages(scenario), use=use,
                        not_applicable=_not_applicable(grading))


def load_cases(root: Path = CASES_DIR, only: list[str] | None = None) -> list[ScenarioCase]:
    folders = sorted(p for p in root.iterdir() if p.is_dir() and (p / "scenario.md").exists())
    cases = [load_case(f) for f in folders]
    if only:
        missing = set(only) - {c.case_id for c in cases}
        if missing:
            raise SystemExit(f"No such case(s): {', '.join(sorted(missing))}")
        cases = [c for c in cases if c.case_id in only]
    return cases
