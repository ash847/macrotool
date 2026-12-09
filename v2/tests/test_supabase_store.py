"""The hosted server's Supabase store (founder 2026-12-09), on a fake PostgREST client."""

from __future__ import annotations

import itertools
from datetime import date, datetime, timezone

import pytest

from v2.contracts.common import ContextRef
from v2.contracts.context import Owner, TargetLevel, ViewUpdate
from v2.contracts.elicitation import Answer
from v2.contracts.tools import CompareStructuresRequest, PrepareAnalysisRequest
from v2.engine.config import LocalConfigProvider
from v2.engine.market import MarketData
from v2.service import MacroToolService
from v2.service.store import ContextNotFound
from v2.service.supabase_store import SupabaseStore
from v2.tests.fake_supabase import DuplicateKey, FakeSupabase

ME = Owner(tenant_id="fund.com", user_id="pm@fund.com")
OTHER = Owner(tenant_id="fund.com", user_id="pm2@fund.com")
BRL = ViewUpdate(pair="USDBRL", expiry=date(2027, 2, 19), target=TargetLevel(level=5.60))
_ids = itertools.count(1)


@pytest.fixture(scope="module")
def market():
    return MarketData.load()


def _svc(market, db):
    return MacroToolService(market, LocalConfigProvider(), SupabaseStore(db), questions="with_results",
                            new_id=lambda p: f"{p}-{next(_ids)}")


def _ref(r):
    return ContextRef(context_id=r.context_id, version=r.context_version)


def test_a_conversation_survives_a_restart(market):
    db = FakeSupabase()
    svc = _svc(market, db)
    r = svc.prepare_analysis(PrepareAnalysisRequest(view_change=BRL), ME)
    c = svc.compare_structures(CompareStructuresRequest(context=_ref(r), engine_alternatives=3), ME)
    assert "q-tail-side" in {w.question_id for w in c.would_change}

    after = _svc(market, db)                                   # a redeploy: new process, same database
    c2 = after.compare_structures(CompareStructuresRequest(context=_ref(r), engine_alternatives=3), ME)
    assert c2.status == "complete" and [x.structure.label for x in c2.candidates] == \
        [x.structure.label for x in c.candidates]
    r2 = after.prepare_analysis(PrepareAnalysisRequest(
        context=_ref(r), answers=[Answer(question_id="q-tail-side", option_id="no_short_options")]), ME)
    assert r2.status == "complete" and r2.context_version == 2
    assert "UNKNOWN_QUESTION" not in {n.code for n in r2.notices}     # the open question came back from the database

    again = _svc(market, db)                                   # and the remembered answer too
    r3 = again.prepare_analysis(PrepareAnalysisRequest(view_change=BRL), ME)
    assert "CLIENT_PREFERENCE_APPLIED" in {n.code for n in r3.notices}


def test_another_user_cannot_read_it(market):
    db = FakeSupabase()
    svc = _svc(market, db)
    r = svc.prepare_analysis(PrepareAnalysisRequest(view_change=BRL), ME)
    other = _svc(market, db)
    c = other.compare_structures(CompareStructuresRequest(context=_ref(r)), OTHER)
    assert c.status == "failed" and {n.code for n in c.notices} == {"CONTEXT_NOT_FOUND"}
    with pytest.raises(ContextNotFound):
        SupabaseStore(db).latest_version(r.context_id, OTHER)
    assert SupabaseStore(db).get_client_answers(OTHER) == {}


def test_versions_are_immutable(market):
    db = FakeSupabase()
    svc = _svc(market, db)
    r = svc.prepare_analysis(PrepareAnalysisRequest(view_change=BRL), ME)
    ctx = svc.store.get_context(r.context_id, r.context_version, ME)
    with pytest.raises(DuplicateKey):
        SupabaseStore(db).add_context(ctx)


def test_rows_carry_the_owner_for_filtering(market):
    db = FakeSupabase()
    _svc(market, db).prepare_analysis(PrepareAnalysisRequest(view_change=BRL), ME)
    row = db.tables["v2_contexts"][0]
    assert (row["tenant_id"], row["user_id"]) == ("fund.com", "pm@fund.com") and row["body"]["context_id"]
