"""A small in-memory stand-in for the supabase-py query builder: enough for SupabaseStore and the call log.
Primary keys match v2/db/v2_hosted.sql, so an insert that clashes fails as it would in Postgres."""

from __future__ import annotations

import copy
import json

PRIMARY_KEYS = {"v2_contexts": ("context_id", "version"), "v2_elicitation": ("context_id", "version"),
                "v2_client_answers": ("tenant_id", "user_id", "issue")}


class DuplicateKey(Exception):
    pass


class _Result:
    def __init__(self, data):
        self.data = data


class _Query:
    def __init__(self, db, table):
        self.db, self.table = db, table
        self.op, self.row, self.cols, self.filters, self.order_by, self.n = None, None, None, [], None, None

    def insert(self, row):
        self.op, self.row = "insert", row
        return self

    def upsert(self, row):
        self.op, self.row = "upsert", row
        return self

    def select(self, cols="*"):
        self.op, self.cols = "select", cols
        return self

    def eq(self, col, value):
        self.filters.append((col, value))
        return self

    def order(self, col, desc=False):
        self.order_by = (col, desc)
        return self

    def limit(self, n):
        self.n = n
        return self

    def execute(self):
        rows = self.db.tables.setdefault(self.table, [])
        self.db.calls.append((self.table, self.op))
        if self.op in ("insert", "upsert"):
            row = json.loads(json.dumps(self.row, default=str))   # what JSON over the wire would keep
            pk = PRIMARY_KEYS.get(self.table)
            if pk:
                clash = [r for r in rows if all(r[k] == row[k] for k in pk)]
                if clash and self.op == "insert":
                    raise DuplicateKey(f"{self.table} {tuple(row[k] for k in pk)}")
                for r in clash:
                    rows.remove(r)
            rows.append(row)
            return _Result([copy.deepcopy(row)])
        out = [r for r in rows if all(r.get(c) == v for c, v in self.filters)]
        if self.order_by:
            out.sort(key=lambda r: r[self.order_by[0]], reverse=self.order_by[1])
        if self.n is not None:
            out = out[: self.n]
        if self.cols and self.cols != "*":
            keep = [c.strip() for c in self.cols.split(",")]
            out = [{c: r.get(c) for c in keep} for r in out]
        return _Result(copy.deepcopy(out))


class FakeSupabase:
    def __init__(self):
        self.tables: dict[str, list[dict]] = {}
        self.calls: list[tuple[str, str]] = []

    def table(self, name):
        return _Query(self, name)
