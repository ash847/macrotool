"""D8: V2 reads engine config from Supabase (global only), pins it per request and can replay it.

All of this lives in v2/engine/config.py; no engine or app file is changed."""

from __future__ import annotations

import copy
import json
import threading

import pytest

from knowledge_engine import loader, scenario_weighter
from knowledge_engine.loader import load_affinity_scores
from knowledge_engine.scenario_weighter import load_context_commentary, load_scenario_weights_config

from v2.engine.config import (
    BundleStore,
    ConfigBundle,
    LocalConfigProvider,
    PinnedConfigProvider,
    SupabaseConfigProvider,
    fetch_latest,
    pinned_config,
)


class _FakeQuery:
    def __init__(self, rows, log):
        self._rows, self._log, self._key = rows, log, None

    def select(self, *_):
        return self

    def eq(self, column, value):
        assert column == "key"
        self._key = value
        self._log.append(value)
        return self

    def order(self, *_a, **_k):
        return self

    def limit(self, _n):
        return self

    def execute(self):
        value = self._rows.get(self._key)
        return type("R", (), {"data": [{"value": value}] if value is not None else []})()


class FakeSupabase:
    """Just enough of the Supabase client for ``config_history`` reads."""

    def __init__(self, rows):
        self.rows, self.keys_read = rows, []

    def table(self, name):
        assert name == "config_history"
        return _FakeQuery(self.rows, self.keys_read)


@pytest.fixture
def local():
    return LocalConfigProvider().current()


def test_supabase_provider_reads_global_keys_only(local):
    weights = copy.deepcopy(local.remote["scenario_definitions"])
    weights["base_weightings"].insert(0, {"id": "remote_regime", "when": [], "multipliers": {"Expiry|K": 3.0}})
    client = FakeSupabase({"scenario_definitions": weights,
                           "scenario_definitions::pm@fund.com": {"baseline": 9.0}})
    bundle = SupabaseConfigProvider(client).current()
    assert set(client.keys_read) == {"affinity_scores", "scenario_definitions", "context_commentary"}
    assert bundle.sources["scenario_definitions"] == "supabase"
    assert bundle.sources["affinity_scores"].startswith("local")
    assert bundle.remote["scenario_definitions"]["base_weightings"][0]["id"] == "remote_regime"
    assert bundle.version != local.version


def test_supabase_outage_falls_back_to_local_with_a_visible_source(local):
    class Broken:
        def table(self, _):
            raise ConnectionError("down")

    bundle = SupabaseConfigProvider(Broken()).current()
    assert all(src == "local (error)" for src in bundle.sources.values())
    assert bundle.remote == local.remote and bundle.version == local.version


def test_provider_caches_within_ttl():
    client = FakeSupabase({})
    provider = SupabaseConfigProvider(client, ttl_s=3600)
    provider.current()
    provider.current()
    assert len(client.keys_read) == 3


def test_bundle_store_replays_a_version(tmp_path, local):
    store = BundleStore(tmp_path)
    version = store.save(local)
    replayed = store.load(version)
    assert replayed.version == version and replayed.remote == local.remote
    assert PinnedConfigProvider(replayed).current().version == version


def test_bundle_store_detects_a_tampered_file(tmp_path, local):
    store = BundleStore(tmp_path)
    version = store.save(local)
    path = tmp_path / f"{version}.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["remote"]["affinity_scores"]["tampered"] = True
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        store.load(version)


def test_pin_overrides_every_remote_loader_and_restores_the_caches(local):
    remote = copy.deepcopy(local.remote)
    for key in remote:
        remote[key]["marker"] = "pinned"
    bundle = ConfigBundle(remote=remote, local_digest=local.local_digest)
    before = (loader._affinity_cache, dict(scenario_weighter._weights_cache),
              dict(scenario_weighter._weights_source), scenario_weighter._commentary_cache)
    with pinned_config(bundle):
        assert load_affinity_scores()["marker"] == "pinned"
        assert load_scenario_weights_config()["marker"] == "pinned"
        assert load_context_commentary()["marker"] == "pinned"
    after = (loader._affinity_cache, dict(scenario_weighter._weights_cache),
             dict(scenario_weighter._weights_source), scenario_weighter._commentary_cache)
    assert after == before


def test_concurrent_pins_never_see_each_other(local):
    """The pin holds a lock, so engine calls from two requests never interleave."""
    errors = []

    def run(tag):
        remote = copy.deepcopy(local.remote)
        remote["affinity_scores"]["marker"] = tag
        bundle = ConfigBundle(remote=remote, local_digest=local.local_digest)
        for _ in range(50):
            with pinned_config(bundle):
                for _ in range(5):
                    if load_affinity_scores()["marker"] != tag:
                        errors.append(tag)

    threads = [threading.Thread(target=run, args=(t,)) for t in ("a", "b", "c")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors


def test_fetch_latest_handles_missing_client_and_rows():
    assert fetch_latest(None, "affinity_scores") == (None, "unavailable")
    assert fetch_latest(FakeSupabase({}), "affinity_scores") == (None, "missing")
    assert fetch_latest(FakeSupabase({"affinity_scores": {"a": 1}}), "affinity_scores") == ({"a": 1}, "supabase")
