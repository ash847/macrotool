"""Context, private question and evidence storage, with ownership enforced on every read.

Contexts are immutable versions keyed by ``(context_id, version)``. Private
question records (``ElicitationState``) and evidence are stored beside them,
never inside them. Every read takes the caller's ``Owner``; a context owned by
someone else is reported exactly like a missing one, so IDs reveal nothing.

``InMemoryStore`` is the Stage 2 implementation (and the test double). A
persistent store implements the same methods.
"""

from __future__ import annotations

import threading

from pydantic import BaseModel

from v2.contracts.context import AnalysisContext, Owner
from v2.contracts.elicitation import ElicitationState


class ContextNotFound(LookupError):
    """No such context version for this owner (missing and not-yours look the same)."""


def can_read(record_owner: Owner, caller: Owner) -> bool:
    if (record_owner.tenant_id, record_owner.user_id) != (caller.tenant_id, caller.user_id):
        return False
    # A context tied to a host conversation is readable only from that conversation.
    return record_owner.conversation_id is None or record_owner.conversation_id == caller.conversation_id


class InMemoryStore:
    def __init__(self):
        self._lock = threading.Lock()
        self._contexts: dict[tuple[str, int], AnalysisContext] = {}
        self._latest: dict[str, int] = {}
        self._elicitation: dict[tuple[str, int], ElicitationState] = {}
        self._evidence: dict[tuple[str, str, str], BaseModel] = {}
        self._specs: dict[tuple[str, str, str], BaseModel] = {}
        self._client_answers: dict[tuple[str, str], dict[str, dict]] = {}

    # --- contexts -----------------------------------------------------------

    def add_context(self, ctx: AnalysisContext) -> None:
        with self._lock:
            key = (ctx.context_id, ctx.version)
            if key in self._contexts:
                raise ValueError(f"context {key} already exists; versions are immutable")
            if ctx.version > 1:
                parent = self._contexts.get((ctx.context_id, ctx.parent_version))
                if parent is None or parent.owner != ctx.owner:
                    raise ValueError("a new version must branch from an existing version with the same owner")
            self._contexts[key] = ctx
            self._latest[ctx.context_id] = max(self._latest.get(ctx.context_id, 0), ctx.version)

    def next_version(self, context_id: str) -> int:
        with self._lock:
            return self._latest.get(context_id, 0) + 1

    def get_context(self, context_id: str, version: int, caller: Owner) -> AnalysisContext:
        ctx = self._contexts.get((context_id, version))
        if ctx is None or not can_read(ctx.owner, caller):
            raise ContextNotFound(f"{context_id} v{version}")
        return ctx

    def latest_version(self, context_id: str, caller: Owner) -> int:
        version = self._latest.get(context_id)
        if version is None:
            raise ContextNotFound(context_id)
        self.get_context(context_id, version, caller)  # ownership check
        return version

    # --- private question records -----------------------------------------

    def put_elicitation(self, state: ElicitationState) -> None:
        with self._lock:
            self._elicitation[(state.context_id, state.version)] = state

    def get_elicitation(self, context_id: str, version: int, caller: Owner) -> ElicitationState | None:
        self.get_context(context_id, version, caller)
        return self._elicitation.get((context_id, version))

    # --- evidence -----------------------------------------------------------

    def put_evidence(self, caller: Owner, record: BaseModel) -> None:
        with self._lock:
            self._evidence[(caller.tenant_id, caller.user_id, record.evidence_id)] = record

    def get_evidence(self, caller: Owner, evidence_id: str) -> BaseModel | None:
        return self._evidence.get((caller.tenant_id, caller.user_id, evidence_id))

    def put_spec(self, caller: Owner, evidence_id: str, spec: BaseModel) -> None:
        """The StructureSpec that produced a requested structure's evidence (to re-assess it later)."""
        with self._lock:
            self._specs[(caller.tenant_id, caller.user_id, evidence_id)] = spec

    def get_spec(self, caller: Owner, evidence_id: str) -> BaseModel | None:
        return self._specs.get((caller.tenant_id, caller.user_id, evidence_id))

    # --- client profile: remembered answers -----------------------------------
    # Keyed by client (tenant + user), NOT by conversation: the point is to carry an
    # answer into the client's later conversations. Private, like question records.

    def put_client_answer(self, caller: Owner, issue: str, option_id: str, answered_at) -> None:
        with self._lock:
            self._client_answers.setdefault((caller.tenant_id, caller.user_id), {})[issue] = {
                "option_id": option_id, "answered_at": answered_at}

    def get_client_answers(self, caller: Owner) -> dict[str, dict]:
        return dict(self._client_answers.get((caller.tenant_id, caller.user_id), {}))
