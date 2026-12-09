"""The persistent store for the hosted server (founder 2026-12-09: Supabase tables). Same methods as ``InMemoryStore``.

What is persisted: analysis contexts (immutable versions), the open questions on each version, and remembered
answers. Writes go straight to Supabase and are cached in memory, so reads in a running server cost nothing and a
restart or redeploy loses nothing. Evidence records and the structure specs behind them stay in memory only: the
only reader is ``assess_trade`` (off for the MVP), and the call log keeps every result for review.

Ownership: the server writes with the service key, which bypasses row-level security, so every read here checks
tenant + user itself (``can_read``); a context owned by someone else reads exactly like a missing one.

Tables: ``v2/db/v2_hosted.sql``.
"""

from __future__ import annotations

import threading
from datetime import datetime

from pydantic import BaseModel

from v2.contracts.context import AnalysisContext, Owner
from v2.contracts.elicitation import ElicitationState
from v2.service.store import ContextNotFound, InMemoryStore, can_read

CONTEXTS, ELICITATION, ANSWERS = "v2_contexts", "v2_elicitation", "v2_client_answers"


class SupabaseStore:
    def __init__(self, client):
        """``client``: a supabase-py client (or anything with the same ``table(...)`` query builder)."""
        self._db = client
        self._lock = threading.Lock()
        self._contexts: dict[tuple[str, int], AnalysisContext] = {}
        self._latest: dict[str, int] = {}
        self._elicitation: dict[tuple[str, int], ElicitationState | None] = {}
        self._answers: dict[tuple[str, str], dict[str, dict]] = {}
        self._memory = InMemoryStore()   # evidence and specs only

    @classmethod
    def from_env(cls) -> "SupabaseStore":
        import os

        from supabase import create_client

        url, key = os.environ.get("SUPABASE_URL", ""), os.environ.get("SUPABASE_SERVICE_KEY", "")
        if not url or not key:
            raise RuntimeError("SUPABASE_URL and SUPABASE_SERVICE_KEY are required for the Supabase store")
        return cls(create_client(url, key))

    # --- contexts -----------------------------------------------------------

    def add_context(self, ctx: AnalysisContext) -> None:
        key = (ctx.context_id, ctx.version)
        if ctx.version > 1:
            parent = self._load_context(ctx.context_id, ctx.parent_version)
            if parent is None or parent.owner != ctx.owner:
                raise ValueError("a new version must branch from an existing version with the same owner")
        o = ctx.owner
        # insert, not upsert: versions are immutable, so a clash on (context_id, version) is an error
        self._db.table(CONTEXTS).insert({
            "context_id": ctx.context_id, "version": ctx.version, "tenant_id": o.tenant_id, "user_id": o.user_id,
            "conversation_id": o.conversation_id, "body": ctx.model_dump(mode="json")}).execute()
        with self._lock:
            self._contexts[key] = ctx
            self._latest[ctx.context_id] = max(self._latest.get(ctx.context_id, 0), ctx.version)

    def next_version(self, context_id: str) -> int:
        return self._max_version(context_id) + 1

    def get_context(self, context_id: str, version: int, caller: Owner) -> AnalysisContext:
        ctx = self._load_context(context_id, version)
        if ctx is None or not can_read(ctx.owner, caller):
            raise ContextNotFound(f"{context_id} v{version}")
        return ctx

    def latest_version(self, context_id: str, caller: Owner) -> int:
        version = self._max_version(context_id)
        if version == 0:
            raise ContextNotFound(context_id)
        self.get_context(context_id, version, caller)  # ownership check
        return version

    def _load_context(self, context_id: str, version: int | None) -> AnalysisContext | None:
        if version is None:
            return None
        key = (context_id, version)
        if key in self._contexts:
            return self._contexts[key]
        rows = (self._db.table(CONTEXTS).select("body").eq("context_id", context_id).eq("version", version)
                .limit(1).execute().data)
        if not rows:
            return None
        ctx = AnalysisContext.model_validate(rows[0]["body"])
        with self._lock:
            self._contexts[key] = ctx
        return ctx

    def _max_version(self, context_id: str) -> int:
        # Always asked of the database: another process (a second machine, a restart) may have added a version.
        rows = (self._db.table(CONTEXTS).select("version").eq("context_id", context_id)
                .order("version", desc=True).limit(1).execute().data)
        version = rows[0]["version"] if rows else 0
        with self._lock:
            self._latest[context_id] = max(self._latest.get(context_id, 0), version)
            return self._latest[context_id]

    # --- private question records -----------------------------------------

    def put_elicitation(self, state: ElicitationState) -> None:
        ctx = self._load_context(state.context_id, state.version)
        if ctx is None:
            raise ValueError(f"no context {state.context_id} v{state.version} for these questions")
        self._db.table(ELICITATION).upsert({
            "context_id": state.context_id, "version": state.version, "tenant_id": ctx.owner.tenant_id,
            "user_id": ctx.owner.user_id, "body": state.model_dump(mode="json"),
            "updated_at": datetime.now().astimezone().isoformat()}).execute()
        with self._lock:
            self._elicitation[(state.context_id, state.version)] = state

    def get_elicitation(self, context_id: str, version: int, caller: Owner) -> ElicitationState | None:
        self.get_context(context_id, version, caller)
        key = (context_id, version)
        if key not in self._elicitation:
            rows = (self._db.table(ELICITATION).select("body").eq("context_id", context_id).eq("version", version)
                    .limit(1).execute().data)
            with self._lock:
                self._elicitation[key] = ElicitationState.model_validate(rows[0]["body"]) if rows else None
        return self._elicitation[key]

    # --- evidence (memory only; see the module note) --------------------------

    def put_evidence(self, caller: Owner, record: BaseModel) -> None:
        self._memory.put_evidence(caller, record)

    def get_evidence(self, caller: Owner, evidence_id: str) -> BaseModel | None:
        return self._memory.get_evidence(caller, evidence_id)

    def put_spec(self, caller: Owner, evidence_id: str, spec: BaseModel) -> None:
        self._memory.put_spec(caller, evidence_id, spec)

    def get_spec(self, caller: Owner, evidence_id: str) -> BaseModel | None:
        return self._memory.get_spec(caller, evidence_id)

    # --- client profile: remembered answers -----------------------------------

    def put_client_answer(self, caller: Owner, issue: str, option_id: str, answered_at) -> None:
        when = answered_at.isoformat() if hasattr(answered_at, "isoformat") else str(answered_at)
        self._db.table(ANSWERS).upsert({"tenant_id": caller.tenant_id, "user_id": caller.user_id, "issue": issue,
                                        "option_id": option_id, "answered_at": when}).execute()
        with self._lock:
            self._answers.setdefault((caller.tenant_id, caller.user_id), {})[issue] = {
                "option_id": option_id, "answered_at": answered_at}

    def get_client_answers(self, caller: Owner) -> dict[str, dict]:
        key = (caller.tenant_id, caller.user_id)
        if key not in self._answers:
            rows = (self._db.table(ANSWERS).select("issue,option_id,answered_at").eq("tenant_id", caller.tenant_id)
                    .eq("user_id", caller.user_id).execute().data)
            with self._lock:
                self._answers[key] = {r["issue"]: {"option_id": r["option_id"], "answered_at": r["answered_at"]}
                                      for r in rows}
        return dict(self._answers[key])
