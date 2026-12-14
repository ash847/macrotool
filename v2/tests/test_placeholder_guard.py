"""Nothing can be evaluated on placeholder material, and every result shows when it is placeholder."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from v2.eval.guard import DRY_RUN_LABEL, PlaceholderMaterial, authorise_run
from v2.private import placeholder_files, private_layer_version, strip_placeholder_marker

EVAL_DIR = Path(__file__).resolve().parents[1] / "eval"
NOT_RUNNERS = {"__init__.py", "guard.py", "case_schema.py", "scenario_case.py", "grades.py", "review.py"}


def test_markers_are_found_in_markdown_and_json(tmp_path):
    (tmp_path / "cases").mkdir()
    (tmp_path / "cases" / "c1.md").write_text("# Case\n<!-- MACROTOOL-PLACEHOLDER: dummy for plumbing -->\nbody\n", encoding="utf-8")
    (tmp_path / "cases" / "c2.md").write_text("# Real case\nMentions `MACROTOOL-PLACEHOLDER:` inline, which is not a marker.\n", encoding="utf-8")
    (tmp_path / "rules.json").write_text('{"_placeholder": "awaiting review", "rules": []}', encoding="utf-8")
    (tmp_path / "other.json").write_text('{"rules": []}', encoding="utf-8")
    (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")
    assert placeholder_files(tmp_path) == (("cases/c1.md", "dummy for plumbing"), ("rules.json", "awaiting review"))


def test_todays_seed_material_is_marked():
    files = dict(placeholder_files())
    assert "assessment/principles.md" in files
    assert "elicitation/rules.json" not in files   # founder signed off 2026-12-03


def test_results_carry_the_placeholder_suffix():
    assert private_layer_version().startswith("pl-")
    assert private_layer_version().endswith("-placeholder") == bool(placeholder_files())


def test_marker_line_is_stripped_before_reaching_a_model():
    text = "# P\n\n<!-- MACROTOOL-PLACEHOLDER: seed -->\n\n1. Point\n"
    assert strip_placeholder_marker(text) == "# P\n\n1. Point\n"


def test_evaluation_is_refused_on_placeholders_and_names_the_files():
    with pytest.raises(PlaceholderMaterial) as e:
        authorise_run(_placeholders=(("assessment/principles.md", "seed list"),))
    assert "v2/private/assessment/principles.md: seed list" in str(e.value)
    assert e.value.files == (("assessment/principles.md", "seed list"),)


def test_dry_run_is_allowed_and_labelled():
    run = authorise_run(dry_run=True, _placeholders=(("x.md", "dummy"),))
    assert run.kind == "dry_run" and run.label == DRY_RUN_LABEL and run.placeholders


def test_real_evaluation_when_nothing_is_placeholder():
    run = authorise_run(_placeholders=())
    assert run.kind == "evaluation" and run.label is None


def test_todays_repo_refuses_evaluation():
    with pytest.raises(PlaceholderMaterial):
        authorise_run()


def test_every_eval_runner_goes_through_the_guard():
    """Any new module in v2/eval (a runner, a harness) must call authorise_run."""
    for path in EVAL_DIR.glob("*.py"):
        if path.name in NOT_RUNNERS:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        calls = {n.func.id if isinstance(n.func, ast.Name) else getattr(n.func, "attr", None)
                 for n in ast.walk(tree) if isinstance(n, ast.Call)}
        assert "authorise_run" in calls, f"{path.name} must start with v2.eval.guard.authorise_run()"
