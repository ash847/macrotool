"""Engine config for V2 (decision D8): Supabase, global weights only, every result pinned.

Everything here lives in V2. No shared engine or app file is changed.

* V2 reads the three remote configs (affinity scores, scenario weights, context
  commentary) from Supabase ``config_history`` itself, with its own client.
* The configs are frozen into a ``ConfigBundle`` with a version hash, recorded
  in ``Versions.engine_config`` and kept in a ``BundleStore`` for replay.
* ``pinned_config(bundle)`` runs engine calls against that bundle by loading it
  into the engine's own config caches, under a process-wide lock, and restoring
  the previous cache state afterwards. Because the caches are filled, the
  engine's lazy fallback imports of the Streamlit app's Supabase helpers
  (``knowledge_engine/loader.py``, ``scenario_weighter.py``) never run in V2.

The lock serialises engine calls within one V2 process. That is fine for the
pilot; a multi-worker service runs one process per worker.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULTS_DIR = _REPO_ROOT / "knowledge" / "defaults"
_FACTS_DIR = _REPO_ROOT / "knowledge" / "facts"

AFFINITY_KEY = "affinity_scores"
SCENARIO_WEIGHTS_KEY = "scenario_definitions"
COMMENTARY_KEY = "context_commentary"
REMOTE_KEYS = (AFFINITY_KEY, SCENARIO_WEIGHTS_KEY, COMMENTARY_KEY)

Fetch = Callable[[str], "tuple[dict | None, str]"]


def fetch_latest(client, key: str) -> tuple[dict | None, str]:
    """Newest ``config_history`` row for ``key`` (the same query the app uses)."""
    if client is None:
        return None, "unavailable"
    try:
        result = (
            client.table("config_history")
            .select("value")
            .eq("key", key)
            .order("saved_at", desc=True)
            .limit(1)
            .execute()
        )
        data = result.data[0].get("value") if result.data else None
        return (data if data else None), ("supabase" if data else "missing")
    except Exception:
        return None, "error"


@dataclass(frozen=True)
class ConfigBundle:
    """Every tunable config the engine reads, frozen together under one hash.

    ``remote`` holds the resolved remote-backed configs; ``local_digest`` covers
    every other JSON file under ``knowledge/`` (variant menus, profiles, facts).
    """

    remote: dict[str, dict]
    sources: dict[str, str] = field(default_factory=dict)
    local_digest: str = ""

    @property
    def version(self) -> str:
        return "cfg-" + _digest({"remote": self.remote, "local": self.local_digest})[:16]

    def to_json(self) -> str:
        return json.dumps({"remote": self.remote, "sources": self.sources, "local_digest": self.local_digest},
                          sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_json(cls, text: str) -> "ConfigBundle":
        raw = json.loads(text)
        return cls(remote=raw["remote"], sources=raw.get("sources", {}), local_digest=raw.get("local_digest", ""))


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def local_knowledge_digest() -> str:
    h = hashlib.sha256()
    for path in sorted([*_DEFAULTS_DIR.glob("*.json"), *_FACTS_DIR.glob("*.json")]):
        h.update(path.relative_to(_REPO_ROOT).as_posix().encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def resolve_bundle(fetch: Fetch) -> ConfigBundle:
    """Resolve each remote config exactly as the engine's loaders would (global profile only)."""
    from knowledge_engine.loader import _merge_affinity
    from knowledge_engine.scenario_weighter import _migrate_config_shape

    remote, sources = {}, {}
    for key in REMOTE_KEYS:
        try:
            data, label = fetch(key)
        except Exception:
            data, label = None, "error"
        with open(_DEFAULTS_DIR / f"{key}.json", encoding="utf-8") as f:
            local = json.load(f)
        if key == AFFINITY_KEY:
            remote[key] = _merge_affinity(local, data) if data else local
        elif key == SCENARIO_WEIGHTS_KEY:
            remote[key] = _migrate_config_shape(data if data else local)
        else:
            remote[key] = data if data else local
        sources[key] = "supabase" if data else f"local ({label})"
    return ConfigBundle(remote=remote, sources=sources, local_digest=local_knowledge_digest())


# --- pinning ----------------------------------------------------------------------

_ENGINE_LOCK = threading.RLock()


@contextmanager
def pinned_config(bundle: ConfigBundle) -> Iterator[ConfigBundle]:
    """Run engine calls against ``bundle`` only, then put the engine's caches back."""
    from knowledge_engine import loader, scenario_weighter as sw

    with _ENGINE_LOCK:
        saved = (
            loader._affinity_cache,
            dict(sw._weights_cache),
            dict(sw._weights_source),
            sw._commentary_cache,
        )
        try:
            loader._affinity_cache = bundle.remote[AFFINITY_KEY]
            sw._weights_cache.clear()
            sw._weights_source.clear()
            sw._weights_cache[SCENARIO_WEIGHTS_KEY] = bundle.remote[SCENARIO_WEIGHTS_KEY]
            sw._weights_source[SCENARIO_WEIGHTS_KEY] = f"pinned {bundle.version}"
            sw._commentary_cache = bundle.remote[COMMENTARY_KEY]
            yield bundle
        finally:
            loader._affinity_cache = saved[0]
            sw._weights_cache.clear()
            sw._weights_cache.update(saved[1])
            sw._weights_source.clear()
            sw._weights_source.update(saved[2])
            sw._commentary_cache = saved[3]


# --- providers ----------------------------------------------------------------------


class ConfigProvider:
    def current(self) -> ConfigBundle:  # pragma: no cover - interface
        raise NotImplementedError


class LocalConfigProvider(ConfigProvider):
    """Local JSON only. For tests and offline runs."""

    def __init__(self):
        self._bundle = resolve_bundle(lambda key: (None, "unavailable"))

    def current(self) -> ConfigBundle:
        return self._bundle


class PinnedConfigProvider(ConfigProvider):
    """A fixed bundle, e.g. loaded from a BundleStore to replay an evaluation."""

    def __init__(self, bundle: ConfigBundle):
        self._bundle = bundle

    def current(self) -> ConfigBundle:
        return self._bundle


class SupabaseConfigProvider(ConfigProvider):
    """Latest GLOBAL configs from Supabase, re-read at most every ``ttl_s``.

    Personal weight profiles are never read (D8). If Supabase is unreachable,
    each config falls back to local JSON and ``sources`` says so; the version
    then differs, so it is never mistaken for the Supabase one.
    """

    def __init__(self, client, *, ttl_s: float = 60.0, store: "BundleStore | None" = None):
        self._client, self._ttl, self._store = client, ttl_s, store
        self._lock = threading.Lock()
        self._bundle: ConfigBundle | None = None
        self._at = 0.0

    def current(self) -> ConfigBundle:
        with self._lock:
            if self._bundle is None or time.monotonic() - self._at > self._ttl:
                self._bundle = resolve_bundle(lambda key: fetch_latest(self._client, key))
                self._at = time.monotonic()
                if self._store is not None:
                    self._store.save(self._bundle)
            return self._bundle

    @classmethod
    def from_env(cls, **kwargs) -> "SupabaseConfigProvider":
        from supabase import create_client

        url, key = os.environ.get("SUPABASE_URL", ""), os.environ.get("SUPABASE_SERVICE_KEY", "")
        if not url or not key:
            raise RuntimeError("SUPABASE_URL and SUPABASE_SERVICE_KEY are required for Supabase config")
        return cls(create_client(url, key), **kwargs)


class BundleStore:
    """Bundles on disk by version: ``<dir>/<version>.json``. Write-once."""

    def __init__(self, directory: str | Path):
        self._dir = Path(directory)
        self._dir.mkdir(parents=True, exist_ok=True)

    def save(self, bundle: ConfigBundle) -> str:
        path = self._dir / f"{bundle.version}.json"
        if not path.exists():
            path.write_text(bundle.to_json(), encoding="utf-8")
        return bundle.version

    def load(self, version: str) -> ConfigBundle:
        bundle = ConfigBundle.from_json((self._dir / f"{version}.json").read_text(encoding="utf-8"))
        if bundle.version != version:
            raise ValueError(f"stored bundle {version} does not hash to its own version")
        return bundle
