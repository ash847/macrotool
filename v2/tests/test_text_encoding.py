"""Every text file V2 reads or writes names UTF-8 (2026-12-07).

Windows reads text as cp1252 unless told otherwise, so the σ, Δ, ½ and '·' in the guidance, question rules and
explanation wording reached Claude garbled on a tester's machine ('Ïƒ'). Python only defaults to UTF-8 everywhere
from 3.15.
"""

from __future__ import annotations

import ast
from pathlib import Path

V2 = Path(__file__).resolve().parents[1]
TEXT_IO = {"open", "read_text", "write_text"}


def _calls_without_encoding(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
        if name not in TEXT_IO or any(k.arg == "encoding" for k in node.keywords):
            continue
        mode = next((a for a in node.args[1:2] if isinstance(a, ast.Constant)), None)
        if name == "open" and mode is not None and "b" in str(mode.value):
            continue                                    # binary mode has no encoding
        yield f"{path.relative_to(V2)}:{node.lineno} {name}()"


def test_every_text_read_and_write_names_utf8():
    offenders = [hit for p in sorted(V2.rglob("*.py")) if "runs" not in p.parts for hit in _calls_without_encoding(p)]
    assert not offenders, "name encoding='utf-8':\n" + "\n".join(offenders)
