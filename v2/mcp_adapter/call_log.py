"""Every tool call, logged for the founder to review (founder 2026-12-09: full calls, tied to the tester's email).

One row per call in ``v2_call_log`` (``v2/db/v2_hosted.sql``): who, which tool, status, seconds, the request and
the result as sent, and the error if the call failed. Writes run on a background thread so a slow or failing
database never delays or breaks a tool call (fail-open). Testers must be told their trades are logged.
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ThreadPoolExecutor

from v2.contracts.context import Owner

TABLE = "v2_call_log"


class CallLog:
    def __init__(self, client, *, server: str | None = None):
        self._db = client
        self._server = server or os.environ.get("MACROTOOL_V2_RELEASE") or os.environ.get("FLY_IMAGE_REF")
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="call-log")

    @classmethod
    def from_env(cls) -> "CallLog":
        from supabase import create_client

        url, key = os.environ.get("SUPABASE_URL", ""), os.environ.get("SUPABASE_SERVICE_KEY", "")
        if not url or not key:
            raise RuntimeError("SUPABASE_URL and SUPABASE_SERVICE_KEY are required for the call log")
        return cls(create_client(url, key))

    def record(self, *, owner: Owner, tool: str, seconds: float, request=None, result=None,
               error: str | None = None) -> None:
        row = {
            "tenant_id": owner.tenant_id, "user_id": owner.user_id, "tool": tool,
            "status": getattr(result, "status", None) if error is None else "error",
            "seconds": round(seconds, 3), "request": _json(request), "result": _json(result),
            "error": error, "server": self._server,
        }
        self._pool.submit(self._write, row)

    def _write(self, row: dict) -> None:
        try:
            self._db.table(TABLE).insert(row).execute()
        except Exception as e:  # noqa: BLE001 — logging must never fail a call
            print(f"[macrotool-v2] call log write failed: {type(e).__name__}", file=sys.stderr)

    def flush(self) -> None:
        """Wait for pending writes (tests, shutdown)."""
        self._pool.submit(lambda: None).result()


def _json(model):
    if model is None:
        return None
    if hasattr(model, "model_dump"):
        return model.model_dump(mode="json", exclude_none=True)
    return model
