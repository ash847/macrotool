"""The market snapshot V2 analyses against, and the engine version."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from data.schema import MarketSnapshot
from data.snapshot_loader import _DEFAULT_SNAPSHOT_PATH

from v2.contracts.context import SnapshotRef

_REPO_ROOT = Path(__file__).resolve().parents[2]
_ENGINE_PACKAGES = ("analytics", "pricing", "knowledge_engine", "data", "config")


@dataclass(frozen=True)
class MarketData:
    snapshot: MarketSnapshot
    ref: SnapshotRef

    @property
    def pairs(self) -> tuple[str, ...]:
        return tuple(sorted(self.snapshot.currencies))

    @classmethod
    def load(cls, path: str | Path | None = None) -> "MarketData":
        """Load a snapshot file. Its ID is a hash of the file, so identical data → identical ID."""
        p = Path(path) if path is not None else _DEFAULT_SNAPSHOT_PATH
        raw = p.read_bytes()
        snapshot = MarketSnapshot.model_validate_json(raw)
        synthetic = "synthetic" in (snapshot.data_note or "").lower()
        ref = SnapshotRef(
            snapshot_id="snap-" + hashlib.sha256(raw).hexdigest()[:12],
            as_of=snapshot.snapshot_date,
            source="synthetic" if synthetic else f"file:{p.name}",
            illustrative=True,  # no authorised live data source yet (plan §4)
        )
        return cls(snapshot, ref)


@lru_cache(maxsize=1)
def engine_version() -> str:
    """Hash of the engine source. Same version + same config + same inputs → same numbers."""
    h = hashlib.sha256()
    for pkg in _ENGINE_PACKAGES:
        for path in sorted((_REPO_ROOT / pkg).rglob("*.py")):
            if "tests" in path.parts:
                continue
            h.update(path.relative_to(_REPO_ROOT).as_posix().encode())
            h.update(path.read_bytes())
    return "eng-" + h.hexdigest()[:16]
