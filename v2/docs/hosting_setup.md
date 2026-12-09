# Hosting MacroTool V2: founder setup

The hosted server is the same MacroTool V2 that runs in Claude Desktop, reachable at a web address, behind sign-in.
Testers add it to Claude as a custom connector. The code is ready (2026-12-09). These steps are yours, because they
create accounts or handle keys, and Claude never does either. Do them in order. About an hour in total.

What runs where:

| Piece | Where | Who sets it up |
|---|---|---|
| Server (always on, London) | Fly.io, app `macrotool-v2` | you: account, secrets, deploy |
| Sign-in | a sign-in vendor (recommended: WorkOS AuthKit) | you: account, settings |
| Saved analyses, remembered answers, call log | your existing Supabase project, 4 new `v2_` tables | you: run one SQL file |
| Market data | the fixed 16 Sep 2026 snapshot, inside the server | nothing to do |

## 1. Supabase tables (5 minutes)

1. Open your Supabase project, then **SQL Editor**, then **New query**.
2. Paste the whole of `v2/db/v2_hosted.sql` and run it. It is safe to run again.
3. Check that **Table Editor** now shows `v2_contexts`, `v2_elicitation`, `v2_client_answers` and `v2_call_log`.
   - Each one has row-level security on and no policies, so the anon or publishable key sees nothing.
   - The server uses the service key, server-side only.

## 2. Sign-in vendor (20 minutes)

Claude's custom connectors sign people in with OAuth. The vendor must do four things:

1. **Dynamic client registration.** Claude registers itself as a client the first time someone connects.
2. **Issue signed JWT access tokens,** checkable against a published key set (JWKS).
3. **Put the user's email in the access token** (a claim called `email`, or tell the server the claim's name).
4. **Allow Claude's callback addresses** as redirect URIs: `https://claude.ai/api/mcp/auth_callback` and `https://claude.com/api/mcp/auth_callback`.

**WorkOS AuthKit** is the recommendation: it has an MCP guide and supports all four. Menu names below may differ
slightly; the vendor's own "MCP server" guide is the reference.

1. Create a WorkOS account and an environment, and turn on **AuthKit**.
2. Turn on **Dynamic Client Registration** (in the AuthKit / Applications configuration).
3. Add the email to access tokens with a **JWT template**, giving the token a claim `email` = the user's email.
4. Choose the sign-in methods testers will use (email code, Google, Microsoft).
5. Write down two things. Neither is a secret.
   - The **issuer**: the AuthKit domain, e.g. `https://<your-subdomain>.authkit.app`. It must match the `iss` in
     tokens exactly.
   - The **JWKS address**, if the dashboard shows one. If you leave it out, the server finds it from the issuer.
6. If the vendor stamps an **audience** on access tokens, note it too. Setting it means tokens issued for your other
   apps on the same vendor account are refused here.

Auth0 or Stytch work the same way: turn on dynamic registration, add an email claim to access tokens (Auth0: a
post-login Action), and note the issuer.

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
   match, and tell Claude, so it is committed.

4. Set the secrets in your own terminal. **Don't paste keys into any chat.** Type them where shown; `fly secrets set`
   sends them straight to Fly.

   ```bash
   fly secrets set -a macrotool-v2 SUPABASE_URL="https://<project>.supabase.co" SUPABASE_SERVICE_KEY="<service_role key>"
   ```

   ```bash
   fly secrets set -a macrotool-v2 MACROTOOL_V2_AUTH_ISSUER="https://<your-subdomain>.authkit.app" MACROTOOL_V2_ALLOWED_EMAILS="you@fidantic.com,vincent@<domain>"
   ```

   Optional ones, only if step 2 gave you these:

   - `MACROTOOL_V2_AUTH_AUDIENCE="<audience>"`
   - `MACROTOOL_V2_AUTH_JWKS_URL="<jwks address>"`
   - `MACROTOOL_V2_EMAIL_CLAIM="<claim name>"` (only if it isn't `email`)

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
