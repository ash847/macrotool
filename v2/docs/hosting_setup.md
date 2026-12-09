# Hosting MacroTool V2: founder setup

The hosted server is the same MacroTool V2 that runs in Claude Desktop, reachable at a web address, behind sign-in.
Testers add it to Claude as a custom connector. The code is ready (2026-12-09). These steps are yours, because they
create accounts or handle keys, and Claude never does either. Do them in order. About an hour in total.

What runs where:

| Piece | Where | Who sets it up |
|---|---|---|
| Server (always on, London) | Fly.io, app `macrotool-v2` | you: account, secrets, deploy |
| Sign-in | Auth0 tenant `dev-jwepurehvph0ojv5` (fidantic.com Auth0 account), email code | done 2026-12-09 |
| Saved analyses, remembered answers, call log | your existing Supabase project, 4 new `v2_` tables | you: run one SQL file |
| Market data | the fixed 16 Sep 2026 snapshot, inside the server | nothing to do |

## 1. Supabase tables (5 minutes)

1. Open your Supabase project, then **SQL Editor**, then **New query**.
2. Paste the whole of `v2/db/v2_hosted.sql` and run it. It is safe to run again.
3. Check that **Table Editor** now shows `v2_contexts`, `v2_elicitation`, `v2_client_answers` and `v2_call_log`.
   - Each one has row-level security on and no policies, so the anon or publishable key sees nothing.
   - The server uses the service key, server-side only.

## 2. Sign-in: a new Auth0 tenant (25 minutes) — DONE 2026-12-09

**Where it lives.** The tenant is in the Auth0 account signed in with the **fidantic.com** email, *not* a gmail
address. Sign in to Auth0 with the fidantic.com login to manage it. The Streamlit app's own tenant is separate and
was not touched.

| Setting | Value |
|---|---|
| Tenant domain | `dev-jwepurehvph0ojv5.us.auth0.com` (US region) |
| Issuer | `https://dev-jwepurehvph0ojv5.us.auth0.com/` (with the trailing slash) |
| Signing keys | `https://dev-jwepurehvph0ojv5.us.auth0.com/.well-known/jwks.json`, RS256 |
| Audience (API identifier) | `https://macrotool-v2.fly.dev/mcp` |
| Email claim | `https://macrotool/email` (set by the post-login Action, verified emails only) |
| Sign-in method | passwordless email, **6-digit code** (not a link), available to all applications |
| Authentication Profile | **Identifier First** (was "Identifier + Password"; see below) |
| Dynamic client registration | on (`/oidc/register`) |
| API access for third-party apps | "Default Permissions for third-party applications": User-delegated Access to All. Client Access: Unauthorized |

Checked from outside on 2026-12-09: the issuer and key addresses match the tenant's published metadata.

**First connection failed, then fixed (2026-12-09).** Connecting from Claude showed Auth0's generic "Oops!, something
went wrong" page. Auth0's log (Monitoring, then Logs) had a Failed Login for the client `Claude` with *no connections
enabled for the client*, even though the email connection was already domain level. The cause was the tenant's
Authentication Profile, "Identifier + Password", which offers nothing when the only connection is passwordless.
Switching it to **Identifier First** (Authentication, then Authentication Profile; Auth0 warns that custom prompts
are reset, and this tenant had none) fixed it. Claude connected at 21:47 UTC.

**Open before more than a handful of testers:**

- **Email sender.** The tenant still uses Auth0's built-in test sender, which is for testing only and has a low
  limit. Set up your own provider under **Branding**, then **Email Provider**.
- **Open registration.** With dynamic registration on, anyone can register an app in this tenant. That's harmless
  for the beta: only allow-listed emails get past the server. Auth0 recommends Client ID Metadata Documents (CIMD)
  instead for production; the toggle is on the same Advanced page. Check that Claude supports CIMD before switching.

The steps below are what was done, kept for reference or a rebuild.

The Streamlit app already signs testers in with an Auth0 magic link. V2 uses Auth0 too (founder, 2026-12-09), on a
**separate tenant**. MCP needs a few tenant-wide settings: dynamic client registration, a default audience, and a
sign-in method open to every application. A tenant of its own keeps those away from the live app's login. Testers
sign in once more, with the same email.

Claude's custom connectors sign people in with OAuth. Claude registers itself with Auth0 the first time someone
connects, sends the tester to Auth0 for the magic link, and then calls MacroTool with the token Auth0 issues. The
server checks that token against Auth0's published keys and reads the tester's email from it.

Auth0's menu names change from time to time. Their "Auth0 for MCP" guide is the reference if a name below doesn't
match.

1. **Create the tenant.** In the Auth0 dashboard, open the tenant menu (top left), then **Create tenant**. Call it
   e.g. `macrotool-v2`, in the EU region. Note its domain, e.g. `macrotool-v2.eu.auth0.com`.
2. **Magic link.**
   - Go to **Authentication**, then **Passwordless**, and turn on **Email**. Choose **Magic link**, as in the app's
     tenant.
   - Then turn on the setting that makes this connection available to all applications ("domain level" /
     "Promote connection to domain level"). Claude's client is created automatically, so it can't be ticked in by
     hand.
   - Under **Authentication**, then **Authentication Profile**, choose **Identifier First**. The default,
     "Identifier + Password", makes Auth0 refuse Claude with "no connections enabled for the client".
3. **Dynamic client registration.** Under **Settings**, then **Advanced**, turn on **OIDC Dynamic Application
   Registration**.
4. **The API (the audience).**
   - Go to **Applications**, then **APIs**, then **Create API**. Name it `MacroTool V2`. The identifier is
     `https://macrotool-v2.fly.dev/mcp`, and the signing algorithm is RS256.
   - Then go to **Settings**, then **General**, then **API Authorization Settings**, and set **Default Audience** to
     that same identifier. Without it, Auth0 hands Claude a token the server can't check, and sign-in loops.
   - If your tenant offers a **resource parameter compatibility** setting (Settings, then Advanced), turn that on as
     well.
5. **Email in the token.**
   - Go to **Actions**, then **Library**, then **Create Action**, then **Build from scratch**. Name it
     `Email in access token`, with the trigger **Login / Post Login**.
   - Make the body:

     ```js
     exports.onExecutePostLogin = async (event, api) => {
       if (event.user.email && event.user.email_verified) {
         api.accessToken.setCustomClaim("https://macrotool/email", event.user.email);
       }
     };
     ```

   - **Deploy** it, then add it to the **Post Login** flow (**Actions**, then **Triggers**, then **post-login**) and
     **Apply**.
6. **Claude's callback addresses.** Claude registers these itself. If Auth0 ever asks for allowed callback URLs,
   they are `https://claude.ai/api/mcp/auth_callback` and `https://claude.com/api/mcp/auth_callback`.
7. **Email sender.** Auth0's built-in email sender is for testing only and has a low limit. If magic links stop
   arriving, set up the same email provider the app's tenant uses (**Branding**, then **Email Provider**).

Write down two things. Neither is a secret.

- **The issuer:** `https://<tenant domain>/`, *with* the trailing slash (Auth0 tokens carry it). For this tenant:
  `https://dev-jwepurehvph0ojv5.us.auth0.com/`.
- **The audience:** `https://macrotool-v2.fly.dev/mcp`.

## 3. Fly.io (20 minutes)

1. Create a Fly.io account and add a payment card. One always-on `shared-cpu-1x`, 1 GB machine costs a few
   dollars a month.
2. Install flyctl and sign in, in your own terminal:

   ```bash
   brew install flyctl
   ```

   ```bash
   fly auth login
   ```

3. Create the app, from the repository root (`agentic-workflow`):

   ```bash
   fly apps create macrotool-v2
   ```

   If the name is taken, pick another. Then change `app` and `MACROTOOL_V2_PUBLIC_URL` in `v2/deploy/fly.toml` to
   match, use the new address as the Auth0 API identifier and the audience, and tell Claude, so it is committed.

4. Set the secrets in your own terminal. **Don't paste keys into any chat.** Type them where shown; `fly secrets set`
   sends them straight to Fly.

   ```bash
   fly secrets set -a macrotool-v2 SUPABASE_URL="https://<project>.supabase.co" SUPABASE_SERVICE_KEY="<service_role key>"
   ```

   ```bash
   fly secrets set -a macrotool-v2 MACROTOOL_V2_AUTH_ISSUER="https://dev-jwepurehvph0ojv5.us.auth0.com/" MACROTOOL_V2_AUTH_AUDIENCE="https://macrotool-v2.fly.dev/mcp" MACROTOOL_V2_EMAIL_CLAIM="https://macrotool/email" MACROTOOL_V2_ALLOWED_EMAILS="you@fidantic.com,vincent@<domain>"
   ```

   None of these four is a secret; they are set as secrets only to keep them out of the repository. The server
   finds Auth0's signing keys from the issuer.

   The allow-list takes emails and whole domains. `@fund.com` lets anyone at fund.com in, and an empty list lets
   nobody in. To change it later, run `fly secrets set` again; the server restarts with the new list.

   The service key is the `service_role` key, the same as `SUPABASE_SERVICE_KEY` in the app's Streamlit secrets.
   Not the publishable or anon key, which gets a 401.

5. Deploy from the repository root. It deploys the **committed** code only.

   ```bash
   v2/deploy/deploy.sh
   ```

   The script uploads only the folders the server needs (`--dry-run` lists them). The app's `.streamlit/secrets.toml`
   and `.env` are never sent.

6. Check it's up:

   ```bash
   curl https://macrotool-v2.fly.dev/healthz
   ```

   That should print `{"ok":true}`. Then check that `https://macrotool-v2.fly.dev/.well-known/oauth-protected-resource/mcp`
   names your issuer.

## 4. Add it to Claude and try it (10 minutes)

1. In Claude, go to **Settings**, then **Connectors**, then **Add custom connector**.
   - Name: `MacroTool`.
   - URL: `https://macrotool-v2.fly.dev/mcp`.
   - On a Team or Enterprise plan, an owner adds it once for the organisation, and members then click **Connect**.
2. Click **Connect**, sign in with an allow-listed email, and approve.
3. In a new chat, ask for a trade, e.g. "USDBRL higher to 5.60 by Feb, what should I do?"
4. In Supabase, check that `v2_call_log` has rows with your email.

If sign-in loops or the tools don't appear, the server's log says why:

```bash
fly logs -a macrotool-v2
```

The usual causes:

- the email isn't on the allow-list, or isn't in the token;
- the issuer doesn't match the token's `iss` exactly (a trailing slash counts);
- the audience doesn't match.

## 5. After that

- **Updates:** commit, then run `v2/deploy/deploy.sh` again. Analyses and remembered answers survive deploys; they
  live in Supabase.
- **Adding a tester:** add their email to `MACROTOOL_V2_ALLOWED_EMAILS` and send them `v2/docs/tester_guide.md`.
- **Reading the log:** `v2_call_log` in Supabase has one row per call: email, tool, status, seconds, request, result.
- **Local development is unchanged:** Claude Desktop still runs the local copy in `~/macrotool-v2`.
- **Local check of the HTTP server without sign-in:** set `MACROTOOL_V2_DEV_NO_AUTH=1` and
  `MACROTOOL_V2_STORE=memory`, then run `python -m v2.mcp_adapter.http_server`. The no-sign-in switch refuses to
  start on Fly.
