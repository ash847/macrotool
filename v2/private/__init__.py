"""PRIVATE layer: specialist elicitation and assessment.

Nothing in this package is ever sent to a host or shipped in a connector. Its
outputs reach the host only through public contract models (``HostQuestion``,
``AssessmentPoint``), which carry no rule text, decision consequences or
casebook material.

Placeholder material
--------------------
Some private files are stand-ins until the founder supplies or signs off the
real thing (seed principles, engineering-drafted question rules, dummy cases
for testing the plumbing). Each one carries a marker:

* Markdown: a line ``<!-- MACROTOOL-PLACEHOLDER: <why> -->``
* JSON: a top-level key ``"_placeholder": "<why>"``

Deleting the marker is the sign-off. While any marker remains, the private
layer version ends in ``-placeholder`` (so every result shows it) and an
evaluation run refuses to start (``v2.eval.guard``).
"""

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

_PRIVATE_ROOT = Path(__file__).parent
_MD_MARKER = re.compile(r"^\s*<!--\s*MACROTOOL-PLACEHOLDER:\s*(.*?)\s*-->\s*$", re.M)


def _material_files(root: Path):
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in {".json", ".md", ".py"})


def strip_placeholder_marker(text: str) -> str:
    """Markdown text without its marker line, for passing private material to a model."""
    return _MD_MARKER.sub("", text).replace("\n\n\n", "\n\n")


def placeholder_files(root: Path | None = None) -> tuple[tuple[str, str], ...]:
    """(relative path, reason) for every private file still marked as a placeholder."""
    root = root or _PRIVATE_ROOT
    found = []
    for path in _material_files(root):
        rel = path.relative_to(root).as_posix()
        if path.suffix == ".md":
            m = _MD_MARKER.search(path.read_text(encoding="utf-8"))
            if m:
                found.append((rel, m.group(1) or "placeholder"))
        elif path.suffix == ".json":
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict) and data.get("_placeholder"):
                found.append((rel, str(data["_placeholder"])))
    return tuple(found)


@lru_cache(maxsize=1)
def private_layer_version() -> str:
    """Hash of every private rule, principle, prompt and case file: the private release in effect.

    Ends in ``-placeholder`` while any private file is still a marked stand-in.
    """
    h = hashlib.sha256()
    for path in _material_files(_PRIVATE_ROOT):
        h.update(path.relative_to(_PRIVATE_ROOT).as_posix().encode())
        h.update(path.read_bytes())
    suffix = "-placeholder" if placeholder_files() else ""
    return "pl-" + h.hexdigest()[:12] + suffix
