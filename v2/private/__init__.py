"""PRIVATE layer: specialist elicitation and assessment.

Nothing in this package is ever sent to a host or shipped in a connector. Its
outputs reach the host only through public contract models (``HostQuestion``,
``AssessmentPoint``), which carry no rule text, decision consequences or
casebook material.
"""

import hashlib
from functools import lru_cache
from pathlib import Path

_PRIVATE_ROOT = Path(__file__).parent


@lru_cache(maxsize=1)
def private_layer_version() -> str:
    """Hash of every private rule, principle, prompt and case file: the private release in effect."""
    h = hashlib.sha256()
    for path in sorted(p for p in _PRIVATE_ROOT.rglob("*") if p.is_file() and p.suffix in {".json", ".md", ".py"}):
        h.update(path.relative_to(_PRIVATE_ROOT).as_posix().encode())
        h.update(path.read_bytes())
    return "pl-" + h.hexdigest()[:12]
