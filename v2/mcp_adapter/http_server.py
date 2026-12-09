"""The hosted MacroTool V2 server: MCP over streamable HTTP, behind sign-in (founder 2026-12-09: host now, Fly.io).

    python -m v2.mcp_adapter.http_server            # listens on $PORT (default 8080), all interfaces

Each call runs as the signed-in tester (email; tenant = email domain), contexts and remembered answers persist in
Supabase, and every call is logged. Settings: ``v2/mcp_adapter/auth.py`` (sign-in), SUPABASE_URL +
SUPABASE_SERVICE_KEY (storage, call log, config), MACROTOOL_V2_PROFILE (default "full").

For a local check without a sign-in vendor or Supabase: MACROTOOL_V2_DEV_NO_AUTH=1 (every call runs as
MACROTOOL_V2_USER) and MACROTOOL_V2_STORE=memory. The dev switch refuses to run when FLY_APP_NAME is set, so it can
never be left on in the hosted copy.
"""

from __future__ import annotations

import os
import sys

from starlette.requests import Request
from starlette.responses import JSONResponse

from v2.mcp_adapter.server import build_server, build_service, default_owner, load_secrets


def build_app():
    load_secrets(os.environ.get("MACROTOOL_V2_SECRETS"))
    profile = os.environ.get("MACROTOOL_V2_PROFILE", "full")
    dev = os.environ.get("MACROTOOL_V2_DEV_NO_AUTH") == "1"
    if dev and os.environ.get("FLY_APP_NAME"):
        raise RuntimeError("MACROTOOL_V2_DEV_NO_AUTH is for local checks only; it is refused on Fly")

    if os.environ.get("MACROTOOL_V2_STORE") == "memory":
        store, log = None, None
        print("[macrotool-v2] in-memory store, no call log (local check)", file=sys.stderr)
    else:
        from v2.mcp_adapter.call_log import CallLog
        from v2.service.supabase_store import SupabaseStore
        store, log = SupabaseStore.from_env(), CallLog.from_env()

    if dev:
        server = build_server(build_service(profile, store=store), profile=profile, owner=default_owner(),
                              call_log=log)
    else:
        from v2.mcp_adapter.auth import JwtVerifier, auth_settings
        server = build_server(build_service(profile, store=store), profile=profile, call_log=log,
                              owner_from_token=True, token_verifier=JwtVerifier.from_env(), auth=auth_settings())

    @server.custom_route("/healthz", methods=["GET"], include_in_schema=False)
    async def healthz(_: Request):
        return JSONResponse({"ok": True})

    # Fly terminates TLS and forwards to the machine; the Host header is the public name, so the SDK's localhost-only
    # DNS-rebinding guard (meant for servers on a desktop) does not apply here.
    return server.streamable_http_app(host="0.0.0.0", stateless_http=True, json_response=True)


def main():
    import uvicorn

    uvicorn.run(build_app(), host="0.0.0.0", port=int(os.environ.get("PORT", "8080")), proxy_headers=True,
                forwarded_allow_ips="*", log_level="info")


if __name__ == "__main__":
    main()
