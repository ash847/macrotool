"""Sign-in for the hosted server (founder 2026-12-09: a sign-in vendor; identity = email, tenant = email domain).

The server is an OAuth *resource server*: the vendor (Auth0 for MacroTool V2, a tenant of its own; any OAuth vendor issuing JWTs works) signs the tester in and
issues a signed access token (a JWT). Claude sends it on every request; this module checks it against the vendor's
published keys (JWKS), its issuer and (when set) its audience, reads the tester's email from it, and refuses anyone
not on the allow-list. No passwords or vendor secrets live here: only public keys are fetched.

Settings (environment / Fly secrets):
  MACROTOOL_V2_AUTH_ISSUER     the vendor's issuer URL, exactly as in its tokens' "iss"
  MACROTOOL_V2_AUTH_JWKS_URL   where the vendor publishes its signing keys (default: <issuer>/.well-known/jwks.json,
                               or read from <issuer>/.well-known/openid-configuration when that exists)
  MACROTOOL_V2_AUTH_AUDIENCE   the token audience to require (recommended; unset = not checked)
  MACROTOOL_V2_EMAIL_CLAIM     the claim holding the email (default "email"; vendors may need it added to the
                               access token; on Auth0, a post-login Action sets "https://macrotool/email")
  MACROTOOL_V2_ALLOWED_EMAILS  comma-separated emails and/or "@domain.com" entries; empty = nobody gets in
  MACROTOOL_V2_PUBLIC_URL      the server's public address, e.g. https://macrotool-v2.fly.dev
"""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass

import jwt
from mcp.server.auth.provider import AccessToken

from v2.contracts.context import Owner


class NotSignedIn(PermissionError):
    """A hosted call arrived without a verified sign-in."""


@dataclass(frozen=True)
class AllowList:
    emails: frozenset[str]
    domains: frozenset[str]

    @classmethod
    def parse(cls, text: str) -> "AllowList":
        items = {x.strip().lower() for x in (text or "").split(",") if x.strip()}
        return cls(emails=frozenset(x for x in items if not x.startswith("@")),
                   domains=frozenset(x[1:] for x in items if x.startswith("@")))

    def allows(self, email: str) -> bool:
        email = email.lower()
        return email in self.emails or email.rpartition("@")[2] in self.domains

    def __bool__(self) -> bool:
        return bool(self.emails or self.domains)


def owner_for_email(email: str) -> Owner:
    email = email.strip().lower()
    return Owner(tenant_id=email.rpartition("@")[2], user_id=email)


class JwtVerifier:
    """The SDK's ``TokenVerifier``: a verified, allow-listed token → ``AccessToken`` carrying the email; else None
    (the SDK then answers 401 and Claude re-runs sign-in)."""

    def __init__(self, *, issuer: str, allowed: AllowList, jwks_url: str | None = None, audience: str | None = None,
                 email_claim: str = "email", resource: str | None = None, jwk_client=None):
        self.issuer = issuer
        self.allowed = allowed
        self.audience = audience or None
        self.email_claim = email_claim
        self.resource = resource
        self._jwks = jwk_client or jwt.PyJWKClient(jwks_url or _jwks_url(issuer), cache_keys=True, lifespan=3600)

    @classmethod
    def from_env(cls) -> "JwtVerifier":
        issuer = os.environ.get("MACROTOOL_V2_AUTH_ISSUER", "")
        if not issuer:
            raise RuntimeError("MACROTOOL_V2_AUTH_ISSUER is required for the hosted server")
        return cls(issuer=issuer, allowed=AllowList.parse(os.environ.get("MACROTOOL_V2_ALLOWED_EMAILS", "")),
                   jwks_url=os.environ.get("MACROTOOL_V2_AUTH_JWKS_URL") or None,
                   audience=os.environ.get("MACROTOOL_V2_AUTH_AUDIENCE") or None,
                   email_claim=os.environ.get("MACROTOOL_V2_EMAIL_CLAIM", "email"),
                   resource=mcp_url())

    async def verify_token(self, token: str) -> AccessToken | None:
        return await asyncio.to_thread(self.verify, token)

    def verify(self, token: str) -> AccessToken | None:
        try:
            key = self._jwks.get_signing_key_from_jwt(token).key
            claims = jwt.decode(token, key, algorithms=["RS256", "ES256", "PS256"], issuer=self.issuer,
                                audience=self.audience, options={"verify_aud": self.audience is not None,
                                                                 "require": ["exp", "iss"]})
        except Exception:  # noqa: BLE001 — any failure is "not signed in"; never echo the token
            return None
        email = claims.get(self.email_claim)
        if not isinstance(email, str) or "@" not in email or not self.allowed.allows(email):
            return None
        scopes = claims.get("scope") or claims.get("scp") or ""
        return AccessToken(token=token, client_id=str(claims.get("azp") or claims.get("client_id") or claims["iss"]),
                           scopes=scopes.split() if isinstance(scopes, str) else list(scopes),
                           expires_at=claims.get("exp"), subject=claims.get("sub"), resource=self.resource,
                           claims={"iss": claims["iss"], "email": email.lower()})


def owner_from_access_token() -> Owner:
    """The signed-in caller of the current request (hosted server only)."""
    from mcp.server.auth.middleware.auth_context import get_access_token

    token = get_access_token()
    email = (token.claims or {}).get("email") if token is not None else None
    if not email:
        raise NotSignedIn("MacroTool needs you to sign in again.")
    return owner_for_email(email)


def public_url() -> str:
    url = os.environ.get("MACROTOOL_V2_PUBLIC_URL", "").rstrip("/")
    if not url:
        raise RuntimeError("MACROTOOL_V2_PUBLIC_URL is required for the hosted server")
    return url


def mcp_url() -> str | None:
    return public_url() + "/mcp" if os.environ.get("MACROTOOL_V2_PUBLIC_URL") else None


def auth_settings():
    """What the server advertises to Claude: which sign-in service issues its tokens, and its own address."""
    from mcp.server.auth.settings import AuthSettings

    return AuthSettings(issuer_url=os.environ["MACROTOOL_V2_AUTH_ISSUER"], resource_server_url=mcp_url(),
                        validate_token_resource=False)   # JwtVerifier checks the audience itself


def _jwks_url(issuer: str) -> str:
    import httpx

    base = issuer.rstrip("/")
    try:
        doc = httpx.get(base + "/.well-known/openid-configuration", timeout=10).json()
        if isinstance(doc, dict) and doc.get("jwks_uri"):
            return doc["jwks_uri"]
    except Exception:  # noqa: BLE001
        pass
    return base + "/.well-known/jwks.json"
