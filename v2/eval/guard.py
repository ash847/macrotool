"""The gate every evaluation run goes through.

An evaluation compares plain Claude with Claude + MacroTool. If MacroTool's
private layer is still placeholder material (seed principles, engineering-drafted
rules, dummy cases), that comparison measures nothing real, while looking like a
result. So:

* ``authorise_run()`` refuses to start an evaluation while any private file
  carries a placeholder marker (see ``v2.private``), and names the files.
* ``authorise_run(dry_run=True)`` lets the harness itself be tested on
  placeholders. The returned record says ``dry_run`` and every report built
  from it must carry that label; it is never a result.
* ``authorise_run(diagnostic=True)`` runs MacroTool as it ships, to find what to fix
  (``v2/docs/eval_spec.md``). It makes no claim about the private layer, so
  placeholders don't block it; they are recorded, and every report carries the
  diagnostic label.

Every runner in ``v2/eval`` must start with ``authorise_run`` (a test checks).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

from v2.private import placeholder_files, private_layer_version

DRY_RUN_LABEL = "DRY RUN on placeholder material: tests the harness only, not a result."
DIAGNOSTIC_LABEL = ("DIAGNOSTIC RUN: MacroTool as shipped, scored to find what to fix. "
                    "Not a measure of the private layer.")


class PlaceholderMaterial(RuntimeError):
    """An evaluation was started while the private layer still holds placeholders."""

    def __init__(self, files: tuple[tuple[str, str], ...]):
        self.files = files
        listing = "\n".join(f"  - v2/private/{path}: {why}" for path, why in files)
        super().__init__(
            "Evaluation refused: the private layer still contains placeholder material, so the "
            "result would not measure MacroTool's real judgment.\n" + listing
            + "\nReplace or sign off each file (delete its marker), or start a dry run to test the harness."
        )


@dataclass(frozen=True)
class RunAuthorisation:
    kind: Literal["evaluation", "dry_run", "diagnostic"]
    private_layer: str
    placeholders: tuple[tuple[str, str], ...]
    authorised_at: str

    @property
    def label(self) -> str | None:
        """Text every report from this run must show; None for a real evaluation."""
        return {"dry_run": DRY_RUN_LABEL, "diagnostic": DIAGNOSTIC_LABEL}.get(self.kind)


def authorise_run(*, dry_run: bool = False, diagnostic: bool = False, _placeholders=None) -> RunAuthorisation:
    if dry_run and diagnostic:
        raise ValueError("A run is a dry run or a diagnostic run, not both.")
    found = placeholder_files() if _placeholders is None else tuple(_placeholders)
    if found and not (dry_run or diagnostic):
        raise PlaceholderMaterial(found)
    return RunAuthorisation(
        kind="dry_run" if dry_run else "diagnostic" if diagnostic else "evaluation",
        private_layer=private_layer_version(),
        placeholders=found,
        authorised_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
