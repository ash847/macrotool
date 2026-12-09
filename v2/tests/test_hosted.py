"""The hosted server (founder 2026-12-09): sign-in tokens, the allow-list, per-tester ownership, the call log, and a
whole MCP exchange over HTTP. A locally generated RSA key stands in for the sign-in vendor; a fake Supabase client
stands in for the database."""

from __future__ import annotations

import time

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from starlette.testclient import TestClient

from v2.mcp_adapter.auth import AllowList, JwtVerifier, owner_for_email
from v2.mcp_adapter.call_log import CallLog
from v2.tests.fake_supabase import FakeSupabase

ISSUER = "https://auth.example.test"
AUD = "https://macrotool-v2.example.test/mcp"
KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
OTHER_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)


class _Jwks:
    def get_signing_key_from_jwt(self, token):
        return type("K", (), {"key": KEY.public_key()})()


def _token(email="pm@fund.com", *, key=KEY, iss=ISSUER, aud=AUD, exp_in=600, claim="email"):
    claims = {"iss": iss, "aud": aud, "sub": "user_1", "exp": int(time.time()) + exp_in, claim: email}
    return jwt.encode(claims, key, algorithm="RS256", headers={"kid": "k1"})


def _verifier(allowed="pm@fund.com,@desk.com", **kw):
    return JwtVerifier(issuer=ISSUER, audience=AUD, allowed=AllowList.parse(allowed), jwk_client=_Jwks(), **kw)


def test_a_good_token_from_an_allowed_email_signs_in():
    t = _verifier().verify(_token())
    assert t is not None and t.claims["email"] == "pm@fund.com"
    assert _verifier().verify(_token("Anyone@Desk.com")).claims["email"] == "anyone@desk.com"


@pytest.mark.parametrize("token", [
    _token("stranger@fund.com"),                 # not on the allow-list
    _token(key=OTHER_KEY),                       # not signed by the vendor
    _token(iss="https://evil.example.test"),     # someone else's tokens
    _token(aud="https://other-app.test"),        # issued for another app
    _token(exp_in=-60),                          # expired
    _token(claim="not_email"),                   # no email in it
    "not-a-token",
])
def test_everything_else_is_refused(token):
    assert _verifier().verify(token) is None


def test_an_empty_allow_list_lets_nobody_in():
    assert _verifier(allowed="").verify(_token()) is None


def test_owner_is_email_and_domain():
    o = owner_for_email("PM@Fund.com")
    assert (o.tenant_id, o.user_id) == ("fund.com", "pm@fund.com")


# --- the whole exchange over HTTP -------------------------------------------------

BRL = {"pair": "USDBRL", "expiry": "2027-02-19", "target": {"kind": "level", "level": 5.60}}
HEADERS = {"accept": "application/json, text/event-stream", "content-type": "application/json",
           "mcp-protocol-version": "2025-06-18"}


@pytest.fixture(scope="module")
def hosted():
    from mcp.server.auth.settings import AuthSettings

    from v2.mcp_adapter.server import build_server, build_service
    from v2.service.supabase_store import SupabaseStore

    db = FakeSupabase()
    log = CallLog(db, server="test")
    server = build_server(build_service("full", store=SupabaseStore(db)), call_log=log, owner_from_token=True,
                          token_verifier=_verifier(),
                          auth=AuthSettings(issuer_url=ISSUER, resource_server_url=AUD, validate_token_resource=False))
    app = server.streamable_http_app(host="0.0.0.0", stateless_http=True, json_response=True)
    with TestClient(app, base_url="https://macrotool-v2.example.test") as client:
        yield client, db, log


def _rpc(client, method, params, token=None, rid=1):
    headers = dict(HEADERS)
    if token:
        headers["authorization"] = f"Bearer {token}"
    return client.post("/mcp", headers=headers, json={"jsonrpc": "2.0", "id": rid, "method": method, "params": params})


def test_no_token_is_told_where_to_sign_in(hosted):
    client, _, _ = hosted
    r = _rpc(client, "tools/list", {})
    assert r.status_code == 401 and "resource_metadata" in r.headers.get("www-authenticate", "")
    meta = client.get("/.well-known/oauth-protected-resource/mcp")
    assert meta.status_code == 200 and ISSUER in str(meta.json()["authorization_servers"])


def test_a_signed_in_tester_gets_a_trade_and_it_is_logged_as_theirs(hosted):
    client, db, log = hosted
    tok = _token()
    assert _rpc(client, "tools/list", {}, tok).status_code == 200
    r = _rpc(client, "tools/call", {"name": "prepare_analysis", "arguments": {"request": {"view_change": BRL}}}, tok)
    body = r.json()["result"]
    assert r.status_code == 200 and not body.get("isError"), body
    ctx = body["structuredContent"]
    assert ctx["status"] == "complete"
    row = next(x for x in db.tables["v2_contexts"] if x["context_id"] == ctx["context_id"])
    assert (row["tenant_id"], row["user_id"]) == ("fund.com", "pm@fund.com")

    ref = {"context_id": ctx["context_id"], "version": ctx["context_version"]}
    other = _rpc(client, "tools/call", {"name": "compare_structures",
                                        "arguments": {"request": {"context": ref}}}, _token("someone@desk.com"))
    assert other.json()["result"]["structuredContent"]["status"] == "failed"   # not theirs: reads as missing

    log.flush()
    calls = [(x["user_id"], x["tool"], x["status"]) for x in db.tables["v2_call_log"]]
    assert ("pm@fund.com", "prepare_analysis", "complete") in calls
    assert ("someone@desk.com", "compare_structures", "failed") in calls
    mine = next(x for x in db.tables["v2_call_log"] if x["tool"] == "prepare_analysis")
    assert mine["request"]["view_change"]["pair"] == "USDBRL" and mine["result"]["context_id"] == ctx["context_id"]


def test_the_call_log_never_breaks_a_call():
    class Broken:
        def table(self, _):
            raise RuntimeError("database down")
    log = CallLog(Broken(), server="test")
    log.record(owner=owner_for_email("pm@fund.com"), tool="x", seconds=0.1)
    log.flush()


def test_an_auth0_shaped_token_signs_in():
    # Founder 2026-12-09: Auth0 tenant. Its issuer ends in "/", the email is a namespaced claim set by a post-login
    # Action, and "aud" is a list (the API plus /userinfo) when the openid scope is asked for.
    iss = "https://macrotool-v2.eu.auth0.com/"
    claims = {"iss": iss, "aud": [AUD, iss + "userinfo"], "sub": "email|abc", "exp": int(time.time()) + 600,
              "scope": "openid email", "azp": "dcr-client", "https://macrotool/email": "PM@Fund.com"}
    token = jwt.encode(claims, KEY, algorithm="RS256", headers={"kid": "k1"})
    v = JwtVerifier(issuer=iss, audience=AUD, allowed=AllowList.parse("pm@fund.com"), jwk_client=_Jwks(),
                    email_claim="https://macrotool/email")
    t = v.verify(token)
    assert t is not None and t.claims["email"] == "pm@fund.com" and t.client_id == "dcr-client"
    assert JwtVerifier(issuer=iss.rstrip("/"), audience=AUD, allowed=AllowList.parse("pm@fund.com"),
                       jwk_client=_Jwks(), email_claim="https://macrotool/email").verify(token) is None


def test_the_advertised_issuer_keeps_auth0s_trailing_slash(monkeypatch):
    from v2.mcp_adapter.auth import auth_settings
    monkeypatch.setenv("MACROTOOL_V2_AUTH_ISSUER", "https://macrotool-v2.eu.auth0.com/")
    monkeypatch.setenv("MACROTOOL_V2_PUBLIC_URL", "https://macrotool-v2.fly.dev")
    a = auth_settings()
    assert str(a.issuer_url) == "https://macrotool-v2.eu.auth0.com/"
    assert str(a.resource_server_url) == "https://macrotool-v2.fly.dev/mcp"
