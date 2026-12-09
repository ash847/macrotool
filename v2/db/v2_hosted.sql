-- MacroTool V2, hosted server: storage and call log. Run once in the Supabase SQL editor (founder approved
-- 2026-12-09). Safe to re-run. The server writes with the service key, which bypasses row-level security; RLS is
-- switched on with no policies, so the anon/publishable key can read nothing. The server filters every read on
-- tenant_id + user_id itself (v2/service/supabase_store.py).

-- Analysis contexts: immutable versions.
create table if not exists v2_contexts (
  context_id      text        not null,
  version         integer     not null,
  tenant_id       text        not null,
  user_id         text        not null,
  conversation_id text,
  body            jsonb       not null,   -- AnalysisContext, JSON
  created_at      timestamptz not null default now(),
  primary key (context_id, version)
);
create index if not exists v2_contexts_owner on v2_contexts (tenant_id, user_id);

-- Open questions per context version (private: never sent to the client as stored).
create table if not exists v2_elicitation (
  context_id  text        not null,
  version     integer     not null,
  tenant_id   text        not null,
  user_id     text        not null,
  body        jsonb       not null,       -- ElicitationState, JSON
  updated_at  timestamptz not null default now(),
  primary key (context_id, version)
);

-- Remembered answers, per client (not per conversation).
create table if not exists v2_client_answers (
  tenant_id   text        not null,
  user_id     text        not null,
  issue       text        not null,
  option_id   text        not null,
  answered_at timestamptz not null,
  primary key (tenant_id, user_id, issue)
);

-- Every tool call: request, result, timing (founder: full calls; testers are told their trades are logged).
create table if not exists v2_call_log (
  id          bigint generated always as identity primary key,
  called_at   timestamptz not null default now(),
  tenant_id   text,
  user_id     text,
  tool        text        not null,
  status      text,
  seconds     double precision,
  request     jsonb,
  result      jsonb,
  error       text,
  server      text                        -- server version / commit
);
create index if not exists v2_call_log_user on v2_call_log (user_id, called_at desc);

alter table v2_contexts       enable row level security;
alter table v2_elicitation    enable row level security;
alter table v2_client_answers enable row level security;
alter table v2_call_log       enable row level security;
