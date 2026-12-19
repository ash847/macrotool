# MacroTool — Developer Reference

EM FX trade structuring & sizing tool for macro fund PMs. The target architecture is conversational: PM inputs a view in plain English and the tool recommends structures with sizing, entry/exit params, or critiques a PM-supplied structure. The current Streamlit Trade View screen is running a structured silent path while the deterministic pipes are being tested, so the visible UI does not currently depend on live LLM narration.

## Running the project

```bash
.venv/bin/streamlit run interface/app.py   # UI
.venv/bin/python demo.py                   # full pipeline without LLM
.venv/bin/python demo.py --pair USDTRY --direction base_higher --horizon 60
.venv/bin/python -m pytest                 # 477 tests (1 pre-existing scorer failure)
```

Python 3.13. Venv at `.venv/`. Requires `ANTHROPIC_API_KEY` (sidebar or secrets).

## Architecture — strict layer separation

```
data/           Pydantic models for market snapshots (spot, forwards, vols, df curves)
analytics/      Pure quant computation — MarketState, distributions, no IO
pricing/        Black-Scholes, forwards interpolation, scenario matrices
knowledge/      JSON knowledge base (facts + tunable defaults)
knowledge_engine/  Rule engine — scorer, sizing, critique, conventions
config/         Layered config system with session override support
conversation/   LLM state machine + prompt assembly + tracing (legacy INTAKE path)
agentic/        Tool-calling Agent loop — system prompt, 2 tools, standard pack + render
workspace/      Saved conversations + trade ideas — models, identity rule, store seam, resume/refresh
db/             SQL to run once in Supabase (workspace_schema.sql)
interface/      Streamlit app (Trade View / Agent / Kelly / Batch), charts, Supabase logger
```

**The single most important rule: LLM narrates only. All numbers are pre-computed by the engine before the LLM is called.** The LLM sees structured text blocks, never raw data objects.

## JSON vs Python

**JSON (`knowledge/`)** holds anything a domain expert should be able to tune without Python:
- `knowledge/facts/{pair}.json` — immutable per-pair conventions (settlement, fixing, instrument type). Never overridden at runtime.
- `knowledge/defaults/affinity_scores.json` — structure scoring: gates, per-bucket scores, thresholds. The main tuning surface.
- `knowledge/defaults/structure_profiles.json` — display names, overlay_only flag, major_risk text.
- `knowledge/defaults/sizing_defaults.json` — Kelly fractions, vol-regime adjustments, tranche schedules, TP rules.
- `knowledge/defaults/critique_defaults.json` — evaluation dimensions for PM structure critique.
- `knowledge/defaults/ui_labels.json` — plain-English labels, tooltips and the Agent's audience rules (see "Look, feel and wording" below).

**Python** handles all computation, type safety, and orchestration. JSON files are loaded via `knowledge_engine/loader.py` (lru_cache — process restart needed to pick up local edits; Streamlit Cloud redeploy clears cache automatically).

Affinity scores can also be fetched from Supabase (remote config) and fall back to local JSON.

## Conversation flow

State machine in `conversation/flow.py`:

```
INTAKE → DONE (recommend mode, 3 API calls combined)
INTAKE → DONE (critique mode, 3 API calls combined)
DONE   → DONE (follow-up Q&A, unlimited)
```

**INTAKE always makes exactly 3 API calls**, all sent with messages ending in the user turn (never assistant):
1. View extraction — LLM emits `[VIEW: {...}]` tag
2. Validation — market context, carry story, vol regime
3. Structure rec (recommend) or Critique (critique mode)

All three responses are concatenated and recorded as a single assistant message. This is intentional — it prevents message history from ending with an assistant turn.

This remains the intended conversation architecture. The current Streamlit Trade View page can also bypass `flow.advance()` and submit structured inputs directly into `_run_engines()` while we test the deterministic pipeline with the LLM path kept silent on that screen.

**After INTAKE**, the engine has already run:
- `compute_market_state()` → `MarketState`
- `score_structures()` → `StructureSelectionResult`
- `compute_sizing()` → `SizingOutput`
- `compute_flat_vol_distribution()`, `compute_smile_distribution()` (best-effort, non-fatal)
- `evaluate_structure()` (critique mode only)

## Agent page (agentic layer)

The **Agent** nav page is the live LLM path (the legacy INTAKE state machine above is dormant on the visible UI). It's a provider-neutral **tool-calling loop** in `agentic/`:

- `agent_flow.py` — `AgentFlow.advance(user_msg)` runs up to `max_rounds=6` API calls. Each call sends the static `SYSTEM_PROMPT` + `TOOL_SCHEMAS` + the growing message history; the model emits tool calls (Python runs them, the result is appended as a `tool_result`) or returns narration text (ends the turn).
- `agent_llm.py` — the `ToolLLM` seam (`AnthropicToolLLM` + `FakeToolLLM` for no-API tests). Default model **`claude-sonnet-4-6`**, `MAX_TOKENS=9000` (raised from 2048 alongside `_TOP_N=5` below — 5 structures at this PM base's usual table+prose+advantages/drawbacks depth was pushing observed replies close to the old cap; input side is a non-issue, a rendered pack with 5 structures is only ~2K tokens against a 200K window).
- `tools.py` — exactly **two tools**: `run_standard_pack` (Tier-1: LLM supplies the *view*, Python runs `build_pack`) and `price_structure` (Tier-2: prices one PM-named structure against the frozen pack; refuses if no pack yet).
- `standard_pack.py: build_pack()` → `StandardPack`; `render.py: render_pack()` projects it to **labelled text** (VIEW, MARKET CONTEXT, CONTEXT GUIDANCE, RECOMMENDED STRUCTURES with per-leg breakdown + driver split, SIZING stop). The LLM narrates over this text and never sees raw objects. `render.py: _TOP_N = 5` — the pack computes every eligible structure (no fixed count, whatever clears the affinity gates for that market state) but only the top-N by PnL score are rendered in full; the rest are collapsed into a bare count ("+N more considered") with identities withheld unless the PM names one and it's priced via `price_structure`.

**Iron rule (system prompt):** the LLM orchestrates and narrates; **every number it states must come verbatim from a tool result.** Today's guardrails baked into the prompt + render: it does **not** volunteer the engine `risk (engine)` line unless asked (fetched via `price_structure`); it may relay the `CONTEXT GUIDANCE` block + per-structure `drivers:` split to explain *why* a regime favours a structure but **never** overrides the engine's ranked pick. The Agent path currently uses **global** scenario weights (per-user profile not yet threaded into `build_pack`'s caller).

**Sizing-regime lock (system prompt + pack).** The pack prints a `SIZING REGIME:` line — `FIXED-LOSS` or `KELLY` — reflecting the PM's active sizing choice, threaded UI→agent via `AgentSession.sizing_method` / `kelly_lambda` / `kelly_probs` / `kelly_bins` → `build_pack(..., sizing_method=, kelly_*=)`. `build_pack` builds a `SizingSpec` when the regime is Kelly + a distribution is present and sizes the whole pack (recommendations, notionals, per-structure `f*`) under it via the comparator's `sizing_spec` seam. The LLM is **locked to the stated regime**: use only that regime's framing/numbers, never introduce or compare the other. This **reverses the earlier "never state a Kelly number" rule** — under KELLY the agent MAY state the bankroll W, λ, per-structure full-Kelly `f*`, and sized notional (λ·f*·W), but ONLY the exact `Kelly f* = …` values the pack prints (never computed/averaged). Under FIXED-LOSS there is no Kelly number to state. `PricedVariant.kelly_fraction` carries `x*` (= notional/W, a leverage multiple) per variant (populated in `_size_variants_kelly`). **Displayed as a "Kelly risk" column = full-Kelly CAPITAL AT RISK = `f*·max_loss_pct` (pre-λ, a share of W ≤ 100% by the ruin barrier for debit)** — the intuitive Kelly figure — with the raw `f*` notional multiple in the column-header tooltip (`_KELLY_RISK_HELP`; st.dataframe has no per-cell hover) and the agent's `Kelly:` line. Raw `f*` runs large (20/80/280…) because it is inversely proportional to the structure's premium %, so it is context, never called "the Kelly fraction". Guard: `tests/test_agent_sizing_regime.py`.

## Saved conversations (`workspace/`)

PMs can reopen past Agent conversations and carry on. **Phase 1 = option A: one conversation, one *active* idea** — the last view the PM ran a pack on. It labels the chat (auto-title, e.g. `USDJPY ↑ 162.35 · 18-Dec-26`, unless the PM renamed it). The active idea can change mid-chat (BRL ↓ → JPY ↑ → the chat is now "JPY ↑"); there is no memory across ideas and the agent never context-switches on its own. New chats are explicit (sidebar **＋ New conversation**).

- **`ViewSpec` stores an absolute target level + expiry date**, never `horizon_days`/`magnitude_pct`. Re-evaluation rebuilds the view with `horizon = expiry − snapshot_date` and passes `target_level` to `run_standard_pack`, so magnitude is re-derived off *that day's* forward. **The clock is the snapshot date, not wall-clock** — a static snapshot reproduces the same trade exactly.
- **Identity rule** (`identity.classify_view_change`): an idea = **pair + direction**. Target / expiry / mode / PM-pref changes (and new data or engine output for the same view) → new `IdeaVersion` of the same idea. Returning to a pair+direction in the same chat reuses its idea.
- **Tables** (`db/workspace_schema.sql`, run once in Supabase): `trade_ideas`, `idea_versions`, `conversations` (`active_idea_id`), `conversation_ideas` (every idea a chat touched — unused by the UI now; it is the join option C needs, so C is a UI change, not a migration), `conversation_turns` (per exchange: display text + the **exact provider messages** as JSON — the replay source). Every table carries `user_email`; **`workspace/store.py` filters every read on it** (the app writes with the service key, which bypasses RLS — that filter is the privacy guard). RLS is on with no policies (anon key sees nothing).
- **Store seam:** `SupabaseStore` / `InMemoryStore`. The UI falls back to in-memory (chats last the browser session, with a caption) if Supabase or the tables are missing — never crashes the chat. `InMemoryStore` mirrors the SQL foreign keys so tests catch write-ordering bugs; writes go idea → version → conversation → link → turn (`ConversationService._persist`).
- **Resume** (`ConversationService.resume`): replay stored messages verbatim, then rebuild the active idea's pack on the **current** snapshot via the real `run_standard_pack` path (so `price_structure` works immediately). If the rebuilt render ≠ the last saved one → *stale*: banner, and the next question first runs `refresh`, which injects a synthetic tool turn whose result starts **`REFRESHED — active trade: …`** (system prompt: it supersedes every earlier pack, any pair). Unchanged → nothing is added ("No new market data since last evaluation"). Expired ideas and targets now through the forward surface a note instead. Failed exchanges persist display text but no provider messages, so replayed history is never half a tool loop.
- **Per-chat settings** (`workspace/settings.py: ChatSettings`, `interface/agent_settings_ui.py`): each chat has its own sizing method, λ, R:R and PM preferences (the merged Trade View menu) + its own stated distributions (`{curve_key: {probs, bins}}`) — stored on `conversations.settings` / `.distributions` (`db/workspace_schema_002_chat_settings.sql`; if those columns are missing the store saves without them and `settings_persist=False`). **Only capital W is global.** New chats inherit the last-used chat's settings; Trade View keeps its own (the Agent no longer follows Trade View). A Kelly chat sizes the active trade under Kelly only if a distribution exists for its pair + expiry — otherwise fixed-loss + flag; switching trades mid-chat picks the matching distribution (or falls back), switching back restores it. The strip = one-line summary ("Kelly selected — no distribution for USDJPY 24-May-26 → fixed-loss" etc.) + a "✎ Sizing & preferences" editor (distribution inputs for the active trade reuse `render_kelly_elicitation(key_prefix=…, write_session=False, seed_curve=…)`); **Apply** → `ConversationService.apply_settings` re-runs the active trade and injects a `SETTINGS UPDATED — …` pack turn (system prompt: supersedes earlier figures) + a `settings` turn. `resume(conv_id, make_session(conv))` builds the session from the chat's settings.
- **Background turns** (`interface/agent_job.py`): each Agent turn (`flow.advance` + `record_exchange` + telemetry) runs in a **daemon thread**, never inline. Streamlit stops a script run at its next `st.*` call when the user clicks elsewhere, so an inline turn lost its reply (shown nowhere, saved nowhere, yet already in the model's history). The page only *waits* (a placeholder loop — each update is an interruptible `st` call) and `_finalize_agent_jobs` applies the result on the next Agent render. Jobs are keyed by conversation id; seq numbers (turn + telemetry) are reserved at submit. The thread must not call `st` (no script context). Refresh/⋯ are disabled while a turn runs. Guard: `tests/test_agent_job.py`.
- **UI:** sidebar **Previous conversations** list on **every page** (click → opens on Agent; highlighted only while on Agent; list cached per open-chat state + 60s TTL since Trade View reruns constantly). The nav button reads **"New Chat"** and always starts a fresh chat (page id stays `"Agent"`). Header (title, as-of date, ↻ Refresh, ⋯ rename/archive) + `?chat=<id>` deep link. Archive is a soft delete. Existing `chat_turns` telemetry is unchanged (separate purpose); the Trade View "Ask about this trade" chat is **not** saved yet (would be `surface="trade_view"`).
- Guard: `tests/test_workspace.py` (spec round-trip, identity rule, serialisation of SDK blocks, store privacy, active-idea tracking, resume/refresh/stale/expired, SupabaseStore via a fake PostgREST client).

## Direction convention

Always relative to the **base currency (ccy1)**:
- `"base_higher"` = base appreciates (USD up for USD* pairs; GBP up for GBPUSD; EUR up for EURPLN)
- `"base_lower"` = base depreciates

This convention runs through `TradeView`, `MarketState`, `with_carry`, stop levels, and delta labels.

## Carry and with_carry

`c = ln(fwd/spot) / (σ√T)` — normalised carry.

`with_carry = (c > 0) == (direction == "base_lower")`

**This formula is correct and intentional — do not change it.** Rationale:
- When `c > 0` (fwd > spot): the high-yield currency is the term (quote) currency. Carry trade = long term / short base = `base_lower`. So `base_lower` is with-carry when `c > 0`.
- When `c < 0` (fwd < spot): the high-yield currency is the base. Carry trade = long base = `base_higher`. So `base_higher` is with-carry when `c < 0`.
- Example: USDBRL has `c > 0` (BRL rates >> USD). Long BRL (`base_lower`) = with-carry ✓
- Example: GBPUSD has `c < 0` (GBP rates > USD). Long GBP (`base_higher`) = with-carry ✓

## Affinity scoring system

Replaces the old flat rules engine. Two steps per structure:

1. **Gates** — hard filters. Fail a gate → structure is ineligible regardless of score.
   - `target_z_abs_min/max` — minimum/maximum σ distance of target **from spot** (`target_z_spot`).

2. **Scoring** — sum affinity scores across 5 dimensions:
   - `target_z_abs` — how far the target is from **spot** (no_target / near / moderate / extended / far). Buckets `[0.5, 1.25, 1.75]` are σ-from-spot and manually tunable.
   - `carry_regime` — 0 / 1 / 2 based on |c| vs thresholds in JSON
   - `atmfsratio` — payout ratio of carry-capturing spread (low / medium / high). None when carry_regime=0.
   - `carry_alignment` — compound dimension: `with_{atm_bucket}` or `counter_{atm_bucket}`. Captures the interaction between carry direction and carry magnitude.
   - `structure_constraint` — PM preference gate/penalty (5th dimension).

**Two `target_z` fields on `MarketState` — distinct anchors for distinct purposes:**
- `target_z_spot = ln(target/spot)/(σ√T)` — **spot-anchored**, used by the scoring/selection layer. The "how far is the PM's target from where we are now" question.
- `target_z = ln(target/fwd)/(σ√T)` — **forward-anchored**, used by construction (put/call direction, variant eligibility gates in `structure_pricer`). Identity: `target_z = target_z_spot − c`.
- `put_call` is always derived from the forward (`"Call" if target > fwd`). **Never use `target_z_spot` for construction or option direction.**

All thresholds and scores are in `knowledge/defaults/affinity_scores.json`. Tunable without Python changes. Carry regime thresholds are also loaded from this file — no hardcoded defaults.

Primary structures (overlay_only=False) are capped at max_primary (default 3). Overlays ranked separately.

**1x2x1 butterfly (`1x2x1_spread`).** A separate scored family that mirrors the `1x2_spread` variant menu: for each 1x2 (long 1× K1, short 2× K2) it adds a long wing at **K3 = 2·K2 − K1** (equidistant), capping the 1x2's open tail so **max loss = net premium paid**. Priced in `_1x2x1` (`structure_pricer`) + a scenario-MtM branch (`scenario_pricer`) + the product model (`build_structure`/`price`, K3 derived at price time — covered by `test_product_model_parity`). Its affinity entry clones the 1x2's scores but **scores 0 (not −5) on `Avoid tail-risky structures`** and is **hard-gated only by `Avoid complex structures`** (3 legs) — i.e. it's the tail-safe alternative the engine can still pick when the naked 1x2 is excluded. Shown *in addition to* the 1x2, not replacing it. **Tie-break nudge:** the 1x2x1's `target_z_abs` buckets each carry a uniform `+0.01` over the 1x2's, so its total is always exactly `1x2 + 0.01` — ranking it **just above** the naked 1x2 (and the rest of the exact-tie cluster) so it surfaces within the top-N cut rather than being dropped one rank below the 1x2. All affinity atoms are multiples of 0.1, so `0.01` never overtakes a genuinely higher-scored family. Guard: `tests/test_1x2x1.py`.

## Scenario grid — spot-anchored

`analytics/scenario_generator.py` builds a deterministic grid. The grid is **spot-centred**: the "no-move" column `S` holds spot unchanged, and σ-offset columns (`−½σ`, `−1σ`) are measured from spot. `scenario_fwd` is derived per-cell via CIP (`scenario_spot · e^{(r_d−r_f)·τ}`) and decays toward spot at expiry — it is used for MtM pricing only.

**Two anchors, deliberately separated:**
- **Spot** anchors the grid geometry (where scenarios sit, what "no move" means).
- **Forward** anchors pricing and construction (Black-76 MtM, `direction = sign(K/F)`).

Column set: `[S, t%→K, K−½σ, K, K+½σ, −½σ, −1σ, Δvol]`. `S` = spot unchanged (displayed as "No move" in the UI). `K−½σ`/`K`/`K+½σ` are **target-anchored** (`K±½σ = K·e^{±direction·½σ_t}`): `K−½σ` = half a sigma *short* of the target in the view's direction (a partial move that undershoots), `K+½σ` = overshoot. `t%→K` tracks progress spot→K with progress fraction `p = elapsed/T` (so 25%T→0.25, 50%T→0.50, early row→14/365 ÷ T).

Rows: `[2w, 25%T, 50%T, Expiry]`. The early **2w** row (was `1w`) only appears for tenors `> 6 weeks` (`valid_grid_rows`) and now exposes the **full directional move set** (same columns as the interim rows) so the "fast move" path — reaching/overshooting the target inside two weeks — is visible rather than greyed out. `−½σ`/`−1σ` stay spot-anchored adverse cells.

**Per-row roll-down forward:** the `S` cell's `scenario_fwd` gives the carry-derived forward at each time checkpoint. It decays toward spot at expiry and is surfaced in the UI row headers (`25%T · fwd 41.2`) so the carry tailwind remains visible without being the grid's centre.

**Direction** (`direction = sign(K/F)`) stays forward-relative so up-weighted "favourable" cells align with where the forward-constructed structure actually profits. On a carry-cross target (target between spot and forward), a put structure's adverse cells sit above the forward — this is P&L-correct, not a bug.

Config: `knowledge/defaults/scenario_definitions.json` (`_grid_cols`, `scenario_column_descriptions`, per-cell multipliers). JSON is the re-tune surface; Python handles computation.

## Rate context and df curves

`pricing/forwards.py: rate_context_for_snapshot()` builds `RateContext` for any pair:
- Identifies base currency from `pair[:3]`
- Reads `r_f` (base rate) from the appropriate df curve: `usd_df_curve` (USD base), `eur_df_curve` (EUR base), `gbp_df_curve` (GBP base)
- Derives `r_d` (quote rate) via CIP from the forward

To add a new base currency: add a `{ccy}_df_curve` field to `CurrencySnapshot` in `data/schema.py` and a branch in `rate_context_for_snapshot`.

NDF outrights already embed the full interest rate differential — use them as-is for CIP derivation. No additional fixing-lag adjustment needed.

## Supported pairs

Every pair in `data/market_snapshot.json` is wired (the table lists the original eight plus crypto) — engine, Trade View, Batch, Kelly, and the Agent. There is no separate pair allowlist: every surface derives its pair list from the live snapshot (`snapshot.currencies.keys()` in the UI; `session.snapshot.currencies` in `agentic/tools.py`, injected into the Agent's system prompt per-session via `build_system_prompt()` in `agentic/agent_flow.py`). `knowledge_engine/loader.py` derives its supported set from whichever `knowledge/facts/{pair}.json` files exist. **Adding a pair means adding its snapshot entry + a `knowledge/facts/{pair}.json` (including a `deliverable` or `ndf` settlement block) — nothing else to wire.**

| Pair | Type | Base DF curve | Character |
|------|------|--------------|-----------|
| USDBRL | NDF | usd_df_curve | High carry, topside skew |
| USDTRY | NDF | usd_df_curve | Very high carry, strong topside skew |
| EURPLN | Deliverable | eur_df_curve | Moderate carry, symmetric skew |
| GBPUSD | Deliverable | gbp_df_curve | Low carry (G10), mild negative skew |
| EURUSD | Deliverable | eur_df_curve | Deepest G10 liquidity, near-symmetric skew |
| USDJPY | Deliverable | usd_df_curve | Classic carry trade, downside (JPY-call) skew |
| USDMXN | Deliverable | usd_df_curve | High carry EM, strong topside skew |
| USDCNH | Deliverable | usd_df_curve | PBOC-managed, low vol, mild topside skew |
| BTCUSD | Cash-settled (USD) | none: quote USD curve, coin rate implied from the forward | Ranks in USD; Deribit vols, ATM at the forward, 1W–9M |
| ETHUSD | Cash-settled (USD) | as BTCUSD | As BTCUSD |

`rate_context_for_snapshot` (`pricing/forwards.py`) picks the base-ccy df curve generically from `pair[:3]` (EUR → `eur_df_curve`, GBP → `gbp_df_curve`, else `usd_df_curve`), so a new pair needs no code change there as long as its base currency is USD, EUR, or GBP — see "To add a new base currency" above for anything beyond those three.

## P&L currency and the other currency of the pair (`analytics/pnl_currency.py`)

Every `*_pct` is a fraction of BASE notional. `MarketState.pnl_basis` ("base" default, or "quote") sets which currency P&L is **counted** in for ranking, sizing and Kelly; it comes from `pnl_currency` in `knowledge/facts/{pair}.json` (absent → base, so every FX pair is unchanged; BTCUSD/ETHUSD = USD). Under "quote", a value paid when spot is L is counted at `L/S0` instead of 1: scenario MtM `raw/S0` (not `raw/S_cell`), payoff at target `×target/S0`, breakevens solve `payoff_quote = premium·S0`, Kelly `π = DF_d·payoff·S/S0 − prem`. The premium (paid at spot) is the same fraction in both. `score_ccy = N·score_pct` still holds; `*_ccy` amounts are quote ÷ S0. **Conversion rules (desk):** notionals at the STRIKE (EUR 10m at 1.15 = USD 11.5m; multi-leg structures are held on equal base notional, so legs show different quote notionals), premiums at spot, payoffs/marks at the level where they are paid. V2 shows amounts in either currency (`risk.report_currency`); display never re-ranks. A **quote-paying digital** (`payout_ccy="quote"` on the variant) pays K quote per unit base notional — a different product, priced as `K·digital(K)/S0`. Pairs with no base-ccy curve (BTC, ETH) anchor on the quote curve and imply the base rate from the forward (`rate_context_for_snapshot`). Guards: `tests/test_pnl_currency.py`, `v2/tests/test_report_currency.py`.

## Option pricing and smile vol

`analytics/structure_pricer.py: price_variants()` prices every structure variant
in Black-76 and quotes premium/payoff as a fraction of base-ccy (USD) notional.

**Premium basis (load-bearing invariant):** `black76(F,K,T,σ,DF_d) / spot == DF_f × (forward_value / forward)`. Black-76 returns a premium in *quote* ccy discounted at the *quote* rate `r_d`; dividing by **spot** (not forward) collapses that into the *base* rate `r_f`, so the displayed `net_premium_pct` is base-ccy-notional %, effectively USD-discounted. This is correct and intended. The buggy basis (quote-discounted value ÷ forward) lands ~one quote-DF away. `tests/test_premium_basis.py` pins this on a high-carry TRY-like market — do not "fix" the `/spot` to `/fwd`.

**Pluggable vol surface (`analytics/vol_surface.py`):** all vanilla pricing depends on a `VolSurface` Protocol — `vol_at_strike(K, F, horizon_days)` and `vol_at_delta(delta, horizon_days)`.
- `SmileInterpolator` is the cubic-spline build method; its resolution/interpolation knobs (`pillars`, `call_deltas`, `tenor_days`, `bc_type`, `delta_clip`) are constructor params with the legacy values as defaults.
- `FlatSurface(atm_vol)` is the degenerate surface — one ATM vol everywhere — so the flat path is just a surface, not a separate branch. Pricing against it is byte-for-byte identical to the legacy scalar-vol path.
- `build_vol_surface(ccy, method="cubic_spline", **params)` is the only construction site. Add a new build method (e.g. `"sabr"`) by adding a class that satisfies the Protocol plus a branch here — no call-site changes.

**Where the smile applies (every vanilla, inception → completion):**
- **Entry pricing** — `price_variants(..., smile=<surface>)`: leg-based structures (`vanilla`, `1x1_spread`, `1x1.5_spread`, `1x2_spread`, `1x2x1_spread`, `seagull`) price each leg at its own vol (delta legs `vol_at_delta`, strike legs `vol_at_strike`). A `_VolModel` wrapper hides the branch.
- **European package entry** (`european_digital`, `european_rko`) — also smile-aware at entry via a strike→vol seam (`vol_fn`, a plain `Callable[[float], float]` so the `pricing/` layer stays free of any `analytics` dependency). `european_rko`'s two vanilla legs price at their own strike vol; the **digital** (standalone and the strip inside `european_rko`) prices at the skew-consistent value `DF·N(d2(σ(K))) − vega·σ′(K)` for calls (`+vega·σ′` for puts), i.e. the strike-derivative of the call including the skew-slope term. `σ′(K)` is a central difference on `vol_fn`; `vega` is `black76_vega`. `european_digital`'s strike-solving bisection runs against the smile digital. A flat/`None` surface collapses `vol_fn` and `σ′→0`, reproducing the legacy flat price byte-for-byte. Guards: `tests/test_pricing.py` (analytic route-2 formula via a synthetic linear smile + call/put parity), `tests/test_vol_surface_refactor.py` (flat-identical + smile-moves for both packages).
- **atmfsratio** — `compute_market_state(..., surface=<surface>)`: the ATM-fwd / ATM-spot legs (vanillas on the high-carry ccy) price at `vol_at_strike`. `MarketState.surface` carries the surface downstream.
- **Scenario MtM** — `price_scenarios(..., surface=<surface>)` and the max-loss helper `_today_package_value_pct`: vanilla legs reprice under a **sticky-delta** smile — the scenario's ATM vol level plus `smile_skew_spread(K, scenario_fwd, tau)`, i.e. each fixed strike is re-deltaed at the scenario forward. Anchoring to the scenario vol keeps the existing term-structure / ±vol-shock plumbing intact.
- The surface is built once in `conversation/flow.py: _run_engines()` via `build_vol_surface(self.ccy)` (falls back to `None`/flat on an incomplete surface), stored on `MarketState.surface`, and reused by `comparator.build_comparator_inputs(..., smile=...)` and `interface/structure_eval.py` (both the variants table and the scenario-evaluation table).

**Still flat by design:** the path-dependent `rko` and `european_digital_rko` entry pricers (both currently gated via `enabled: false` in `structure_profiles.json`), and **all scenario-MtM legs** for the digital / RKO / european-RKO family — barrier/binary *scenario* skew consistency is out of scope. Guards: `tests/test_smile_pricing.py` (entry), `tests/test_vol_surface_refactor.py` (atmfsratio + scenario, flat-byte-identical and smile-moves-vanilla / digital-scenario-stays-flat).

**Digital smile-arbitrage guard (shipped):** `digital_call`/`digital_put` raise `SmileArbitrageError` (in `pricing/digital.py`) when the smile-implied digital escapes `[0, DF]` — the signature of a local butterfly arbitrage (negative risk-neutral density), typically cubic-spline overshoot in the extrapolated wings. `price_variants(..., warnings=[...])` catches it, drops the affected `european_digital`/`european_rko` variant, and records a note; `interface/structure_eval.py` renders a banner at the top of the Structure variants section. This is a *consumer-side* tripwire on the digital path, not a surface validator — it only fires where a digital is actually priced and in-range `[0,DF]` is necessary-not-sufficient, so it misses arbs that only corrupt vanillas/spreads, mild local butterflies, and all calendar arbs.

**European digital settlement — base-ccy cash-or-nothing (recommendation/treatment layer):** as a *recommended structure* the European digital pays a **fixed 1 unit of base ccy** (e.g. USD) if it finishes ITM, so its premium is a base-ccy % and its **payoff-at-target is exactly 100%** (not the old `spot/target`, which printed e.g. 110% on a TRY-strengthening target). `analytics/structure_pricer.py: _digital` builds this from the asset-or-nothing identity — `AON_call = call(K) + K·digital_call(payout=1)`, `AON_put = K·digital_put(payout=1) − put(K)`, then `/spot` — so it reprices in base-ccy terms while **reusing the unchanged quote-cash `digital_call/put` primitive** (and thus the smile correction + arb guard). `scenario_pricer.py` marks the digital on the same USD-cash basis (ITM ⇒ 100% of notional). **`european_rko` is unaffected:** its decomposition strip still uses the quote-cash (ccy2 / TRY) digital with `payout=1.0`, exactly as the `(H−K)` quote-cash step requires — the currency change is *only* at the `european_digital` structure level, never in `pricing/`. The strike-solving bisection brackets symmetrically **around the forward** (`K ∈ [F·e^{−4σ√T}, F·e^{+4σ√T}]`), not spot, so on high-carry pairs (fwd far from spot) the 10/20/30% strikes that legitimately sit between spot and the forward — downside *to the forward* — are reachable instead of railing to a spot-anchored bound. Guards: `tests/test_pricing.py` (base-ccy payoff/premium `DF_f·N(d1)` identity; deep-carry put + inverted-carry call assert distinct strikes at 10/20/30%).

### Roadmap / wishlist

- **Arbitrage-free vol surface via SSVI (deferred — `build_vol_surface(method="ssvi")`).** Replace the cubic-spline-in-delta surface with an SSVI parametrization, calibrated to the 5 delta pillars per tenor.
  - *What it gives us:* a globally arbitrage-free surface by construction (no butterfly, no calendar), so digitals are always in `[0, DF]` and the smile-arb guard above becomes a belt-and-braces backstop rather than something that fires. Proactive, whole-surface correctness — covers vanillas/spreads and calendar, which the guard does not. Add behind the existing `build_vol_surface(method=...)` seam → zero call-site changes.
  - *Trade-offs:* (1) **calibration is the hard part** — with only 5 quotes/tenor, raw 5-param SVI overfits, so use SSVI (θ(T) + φ(θ) + ρ); nonlinear solve that can fail to converge, needs robust seeds/fallback and the no-arb inequalities enforced during the fit, plus a delta→log-moneyness conversion. (2) **Full-surface reprice** — SSVI *smooths* rather than interpolating exactly, so it no longer reprices each broker pillar to the quote, and it moves **every** smile-based number in the tool (atmfsratio, all spread legs, scenario MtM), demanding broad re-validation and PM sign-off on "we no longer hit the 25Δ quote exactly." (3) keep a slim build-time no-arb assertion on the calibrated SSVI params.
  - *Decision (this session):* hold off. The shipped guard is sufficient for the highest-value slice (skew-sensitive digitals). Before committing to SSVI, do the one-afternoon empirical scan of how often / at what strikes the live spline actually violates no-arb — that sizes the prize and sets fit tolerances.
- **Generalize the pricing seam to a `PricingContext` (deferred).** The European-package work threads a `vol_fn` callable through individual pricer signatures. The longer-term ergonomic refactor is to pass one cohesive context object (or lean on `MarketState`) instead of N loose scalars + surface, across all pricers. Low-stakes (pure ergonomics, feature already works); no deadline.
- **Barrier / touch products: one-touch / no-touch, knock-out, knock-in, RKO (deferred, scoped 2026-12-14; not scheduled).**
  - *Today:* `pricing/rko.py` (Haug closed form, flat vol) and `pricing/digital_rko.py` exist, but `rko` has no `structure_pricer` dispatch branch, is `enabled: false` and `POLICY_DISABLED` (`agentic/family_registry.py`). No one-touch pricer. KO/KI fall out of the same Haug terms + in-out parity (KI = vanilla − KO).
  - *The real work is the path, not the formulas:* the scenario grid values each cell independently (no "was the barrier touched on the way?"), and Kelly sizes off a **terminal** PM distribution. Both must be solved before any barrier family is credible. Per-family wiring otherwise follows the 1x2x1 footprint (structure_pricer, scenario_pricer, product model, payoffs, breakevens, trade_economics, payoff_risk/profile, scorer, render, structure_eval, the four JSONs, tests) plus an explicit risk declaration (`construction_risk.leg_risk` can't infer a barrier) and barrier syntax in `agentic/structure_request.py`.
  - *Vol model — decision: no vanna-volga.* Flat vol misprices RKOs/touches (large vanna), so a smile model is required. **Local vol is the chosen route; mixed (LSV) only if LV prices prove too far from dealer runs.**
  - *Local vol constraints:* (1) **needs an arbitrage-free surface → SSVI (above) is a hard prerequisite** — Dupire on the current cubic spline gives negative/NaN local variance where it overshoots; SSVI moves every smile number in the tool and needs PM sign-off. (2) Only 4 tenors (1M/3M/6M/1Y) × 5 pillars — sub-1M and between-tenor time structure is interpolation, not market. (3) Pricer = 1D Crank-Nicolson PDE (numpy, ~5–20 ms/solve); the barrier is a boundary condition, so one solver covers KO/KI/RKO/OT/NT. (4) A forward (Fokker-Planck) solve with an absorbing barrier gives exact survival probability per scenario cell — this replaces any Brownian-bridge shortcut; each Δvol column needs its own solve → cache per snapshot. (5) Pure LV is known to misprice touches/RKOs vs dealer quotes (forward smile too flat). (6) Inconsistent with vanilla scenario MtM (sticky-delta) unless vanillas also move onto the PDE — accept-and-flag or migrate.
  - *Mixed / LSV constraints (≈2× LV):* Heston-type SV calibration per pair; the **mixing weight can't be calibrated** without barrier/touch quotes (none in the snapshot) → a JSON judgment param; leverage-function calibration (2D Fokker-Planck or particle method — hardest numerics in the project); 2D PDE pricing ~100–1000 ms/solve → precompute per snapshot or add numba; the Δvol scenario column becomes ambiguous (spot variance vs long-run level vs whole surface).
  - *Other open decisions:* Kelly for barriers (phase 1: fall back to fixed-loss + flag, like "no distribution"; alternative: per-bin survival under the market's path model — mixes PM terminal view with market path dynamics, must be stated); monitoring convention per pair (continuous vs daily + Broadie-Glasserman-Kou correction; NDF fixing source for BRL/TRY) and one-touch payment (pay-at-hit vs pay-at-expiry, currency — base-ccy pay-at-expiry would match `european_digital`) in `knowledge/facts/{pair}.json`; affinity rows + barrier-distance gates; "Avoid complex structures" exclusion / possible new "avoid path-dependent" preference; reconcile with V2's "always ERKO never RKO" rule (`agentic-workflow`).
  - *Suggested order when picked up:* SSVI → local vol + 1D PDE + scenario survival → RKO (pricer exists) → one-touch → KO/KI.

### Agent / commentary roadmap (deferred)

- **Agent config parity with Trade View — FIX AFTER KELLY INTEGRATION (separate worktree).** The Agent's `run_standard_pack` calls `build_pack` with GLOBAL scenario weights (no `user_email`), the session's *default* PM preferences (Balanced / Standard hold / No restriction), and the session `target_rr`. Trade View / Batch use the logged-in user's **personal weights profile** and the **PM-preference widgets**, so their `score_ccy` rankings can differ from the Agent's for the same trade. Accepted for now; thread `user_email` + PM prefs (+ aligned `target_rr`) through `run_standard_pack` once the Kelly integration work lands so all surfaces rank identically. (Note marked at the `build_pack` call in `agentic/tools.py`.)
- **Agent now orders recommendations by `score_ccy` (scenario-weighted P&L), not affinity rank** — matching the Trade View Structure Evaluation order and the pack's own "best … by scenario-weighted P&L" label, and no longer dropping a high-`score_ccy` family that happens to sit low on affinity rank. (`_recommend_ranked` sorts `out` by `score_ccy` and renumbers display rank.)
- **Larger / richer agent prompt with caching + an adherence eval.** The system prompt is ~1.7K tokens (≈1.5% of context) — huge headroom, but adherence does not scale with length. Prefer pushing situational knowledge into **tool results** (the model relays those verbatim) over a bigger always-on prompt; add Anthropic **prompt caching** on the static system+tools block; bump to **Opus** if behavioural complexity grows; stand up a `FakeToolLLM`-based adherence eval before materially enlarging the prompt.
- **Commentary → scoring is descriptive only (by design).** The context commentary verbalizes the scenario-weighting lens but does **not** drive selection. If we later want a regime's stated philosophy to actually bias selection, that's the affinity-scores / scenario-weights layer — a separate change. Sync between weights and text is a manual discipline (co-located editor + the weight-totals readout are the aids); a future *staleness flag* (multipliers changed but commentary didn't) is optional.
- **Dormant contexts.** Several base-weighting contexts never fire under first-match ordering (`carry_capture`, `carry_momentum_extended`, `directional_with_carry`, `speculative_far`) or have no matching market state in the snapshot (`vol_dominated`, `high_vol`, `speculative_near`). Making them reachable is an ordering/conditions change in `scenario_definitions`, not new code.

## Logging and observability

- **Langfuse** — one trace per session, one generation per LLM call (step names: `INTAKE_view_extraction`, `INTAKE_validation`, `INTAKE_structure_rec`, `INTAKE_critique`, `DONE`). No-op safe if keys not set.
- **Supabase** — split client model in `interface/supabase_logger.py`:
  - anon key for `queries` / `feedback` inserts
  - service key for engine config reads and admin-only reads/writes
- Both are initialised from Streamlit secrets injected into `os.environ` before session state init.
- **Tester-rollout logging (all in `supabase_logger.py`, fail-open + no-op when unconfigured):**
  - `chat_turns` — one row per chat turn (Agent tab + in-context trade chat), with `tool_trace` (the engine ground truth), `pair`, `view_json`. Logged via `_log_chat_exchange` after each `advance()`.
  - `app_errors` — `debug_log.log_error` now mirrors to Supabase (`log_app_error`) as well as the ephemeral `logs/session.log`, so failures testers hit are visible remotely.
  - `reactions` — passive 👍/👎 (record-once per target) with one-tap reason chips on 👎 (`_render_reaction`), on the recommendation (per trade) and each chat reply.
  - A per-visit `st.session_state.session_id` (UUID) is stitched onto every insert (incl. `queries`/`feedback`) so chat/errors/reactions join to the engine runs. `_insert_with_optional` drops `session_id`/`user_email` and retries if those columns aren't migrated yet.
  - **Migration:** `db/migrations_tester_logging.sql` — run in Supabase (creates the 3 tables + the optional `session_id` columns on `queries`/`feedback`). The app degrades gracefully until it's run.

## Key invariants

- **Messages must end in a user turn** before any API call. Never bypass `flow.advance()`.
- **Generator must be fully consumed** before calling `advance()` again — state updates happen at exhaustion.
- **Distributions are non-blocking** — if they fail, the conversation continues without them.
- **carry_regime 0 → atmfsratio is None** — do not compute carry-capturing spread premiums in noisy regimes.
- **Vol surface delta labels are always relative to the base currency.**
- **Deltas follow the pair's premium convention.** Where the premium is paid in the base currency (USD/EM, USDJPY, EURPLN, EURHUF) deltas are premium-adjusted forward deltas, `(K/F)·N(d2)` for a call; where it is paid in the quote currency (EURUSD, GBPUSD, crypto in USD) they are plain `N(d1)`. Flag: `options.premium_included_in_delta` in facts (a test ties it to `premium_currency == base`). The surface owns it (`SmileInterpolator.premium_adjusted`): broker pillars are placed at their adjusted strikes (ATM = adjusted delta-neutral straddle, `K = F·e^(−σ²T/2)`), `vol_at_delta` reads adjusted deltas, `atm_vol` is the ATM pillar (never `vol_at_delta(0.5)`), and every delta leg resolves through `strike_resolver.strike_from_delta(..., premium_adjusted=)`. The adjusted call delta peaks below 1, so a call delta has two strikes: the higher (out-of-the-money) one is taken and a delta above the peak is refused. The spline coordinate stays the unadjusted `N(d1)`. A flat (`smile=None`) model stays unadjusted. Guard: `tests/test_premium_adjusted_delta.py`.
- **`target_rr` must be cleared in `reset()`** alongside all other view state.
- **Scoring tuple type is `float`** — affinity scores use fractional values.
- **`target_z_spot` drives scoring; `target_z` (forward) drives construction.** Never swap them. `put_call` and variant eligibility (`min_target_z` in `structure_pricer`) always use the forward-anchored `target_z`. The scorer's `target_z_abs` bucket and gates read `target_z_spot`.
- **Scenario grid is spot-centred; pricing is still forward-anchored.** The `S` (no-move) cell = spot unchanged; `scenario_fwd` is derived per-cell for MtM. `direction` is forward-relative (`sign(K/F)`). Do not re-anchor MtM pricing to spot.
- **Kelly widget values must be re-read from `st.session_state` after rendering.** This prevents Streamlit `+/-` edits from updating the visible input while leaving charts / edge / Kelly on stale values.
- **Kelly baseline reseeding must only happen on real context changes.** Re-seed on source-mode switch, pair/tenor change, or Trade Rec selection change; do not re-seed on ordinary reruns.

## Sizing methods — fixed loss vs Kelly (`feature/kelly-sizing`)

Variants can be sized two ways, toggled in Trade View (`SizingSpec` in `analytics/sizing.py`,
carried on `flow.sizing_spec`; default `fixed_loss` ⇒ unchanged behaviour):

**Kelly distribution rule (hard): Kelly sizes a trade ONLY against a distribution the PM explicitly stated for THAT trade (pair + expiry date). No stated distribution → the trade is sized FIXED-LOSS and flagged — never a synthesised edge.** There is no conviction/target-implied curve anywhere (`view_implied_distribution` / `kelly_conviction` removed). `market_distribution(spot, fwd, vol, T)` (lognormal at the forward) is only the elicitation's starting point; an **unedited** elicitation counts as *not stated*. Distributions are keyed `curve_key(pair, expiry) = "PAIR|YYYY-MM-DD"` — the **expiry date, not horizon days**, so a saved view stays attached as time passes; `curve_for_trade(curves, pair, expiry)` is the only lookup. `SizingSpec.kelly_fallback` / `StandardPack.kelly_fallback` mark "Kelly selected, no distribution → fixed-loss": Trade View shows `KELLY_FALLBACK_MSG`; the agent pack's `SIZING REGIME: FIXED-LOSS — the PM selected KELLY, but has NOT set up a distribution for PAIR DD-Mon-YY` line (system-prompt exception to the regime lock) makes the model lead with it and ask the PM to set one up. The Trade View elicitation also renders on the results screen. The agent's `run_standard_pack` passes the regime (+ `user_email` for personal weights) to `build_pack`; Tier-2 `price_structure` sizes with the pack's `sizing_spec`. The legacy `compute_sizing` conviction "Kelly fraction" is not user-facing. Guards: `tests/test_kelly_ui_helpers.py`, `tests/test_agent_sizing_regime.py`, `tests/test_kelly_ranking_stability.py`.

- **Fixed loss** — every variant scaled to the same max loss (`loss_budget = LINEAR_NOTIONAL ×
  stop%`, R:R-derived). Today's behaviour.
- **Kelly** — each variant sized to its growth-optimal bet under the PM's distribution:
  `N = min(λ · x* · W, cap)`, where `x* = argmax_x Σ p·ln(1 + x·π)` over the **per-notional**
  P&L `π = DF·payoff − net_premium` (`kelly_fraction_per_notional`). The per-notional basis
  (not the premium-basis `(payoff−cost)/cost` of `kelly_v2/kelly.py`) generalises to
  spreads/zero-cost/net-credit and the ruin bound caps tail leverage — superseding the deferred
  "size on scenario worst-case loss" fix.

**Load-bearing invariant:** `score_ccy = structure_notional · score_pct`, and `score_ccy` ranks
variants everywhere — so the sizing method only changes `structure_notional`; the scenario
scoring machinery is untouched. The fractional-Kelly `λ` is a pure multiplier, so the **ranking
is invariant to λ** except where the 10× notional cap binds asymmetrically (the only flip
driver; guarded by `tests/test_kelly_ranking_stability.py`).

- **Payoff bridge** lives in `analytics/payoffs.py` (engine layer, pure); `kelly_v2/pricing.py`
  re-exports it. european_digital is base-ccy cash-or-nothing (1.0 ITM), `1x2x1_spread` added.
- **Distribution source:** sizing uses the PM's distribution (Kelly), scoring uses the
  scenario-grid weights — two deliberate lenses. The Trade-View default seeds a **view-implied**
  lognormal (`view_implied_distribution`, blended fwd→target by conviction, adjustable bins).
- **CLI:** `kelly_demo.py --pair USDTRY --magnitude 6 --lambda 0.5` prints fixed vs Kelly
  notionals side by side. Agent path stays fixed-loss (its no-Kelly-number guardrail intact).

## Kelly screen

`interface/kelly_v2/` now supports two user entry modes:

- `Standalone` — choose a supported pair and tenor from the live snapshot, then elicit a subjective distribution for a single vanilla option.
- `From Trade Rec` — if the current session already has a live `Trade View` recommendation, surface up to 20 concrete recommended variants (the first `TRADE_REC_DROPDOWN_LIMIT` of the Trade View `selector_result.shortlist`, in the same order) in a dropdown and size the selected trade.

Implementation notes:

- The Trade Rec linkage must stay variant-level, not family-level, because Kelly needs a fully specified payoff.
- The payoff bridge in `interface/kelly_v2/pricing.py` should stay consistent with the structure pricer’s base-ccy payoff conventions, especially for digitals, seagulls, and zero-cost structures. **Note:** the European digital is now a base-ccy cash-or-nothing structure (fixed base-ccy payout, payoff-at-target 100%) — any Kelly digital payoff must match this, not the old `spot/target` basis. (`interface/kelly_v2/` is not present on every branch.)

## Batch page

`interface/batch_view.py` (admin nav) runs many trades through the deterministic engine at once, grouped per trade. **Input is a JSON file, `interface/batch_trades.json` — not an on-screen field.** Format: `{"batches": [{"name": "...", "trades": ["<tenor> <pair> <target-level>", ...]}]}` (dict-form and legacy single-`trades`/bare-list still parse as one "Batch"). Each trade is `"<tenor> <pair> <target>"` (tenor `m`/`w`/`y`; direction inferred from target vs the horizon forward); constraints are defaults, R:R 3.0, no LLM pack.

- **Select-then-run:** a batch picker + "Run batch" button; **nothing runs until pressed** (no auto-run on panel select). Results are cached **per batch name** in session state, and each trade is priced/scored **once** (`_compute_batch_evals`) so pivot toggles / expander clicks don't re-price.
- Per trade it shows the same analytics as Trade View: the **Structure variants** table (with a **Scenario P&L** column — context-weighted base-ccy P&L per variant, from the eval) and the full **Structure Evaluation** (incl. "About this context" + driver glossary). Plus a **cross-trade pivot** (one row per trade×variant with the P&L-driver decomposition, `_build_pivot_rows`).
- Streamlit `st.dataframe` gotchas handled here: a `key_prefix` gives every table a unique key (same context table can repeat across trades → would otherwise collide), and a content-fit `height` avoids the inner-scrollbar wheel-trap (`_show_df` omits `height` when None — newer Streamlit rejects `height=None`).
- Any snapshot pair is accepted; one bad trade can't kill the batch (per-trade try/except). `batch_trades.json` also ships "Context — …" batches, each 6 trades verified to fire a given scenario-weighting context.

## Config system

Three layers merged at session start: base defaults (JSON) → user profile → session overrides (in-memory).

Session overrides are triggered by `[PREF_CHANGE: {"field_path": ..., "value": ...}]` tags emitted by the LLM. The override detector parses these, validates against an allowlist, and re-resolves config. Overrides are ephemeral — they don't persist across sessions.

### Per-user scenario-weights profiles

Scenario weights (`scenario_definitions`) can be **forked per user** for a select few, so PMs can iterate on their own weighting and surface differences of opinion. Admin-managed via the **Profile** picker on the Scenario Weightings page.

- **Gating:** the `personal_weights_emails` secret allowlists who may have a personal profile. The check lives in `interface/security.py:can_have_personal_weights` and is enforced **inside the loader** (single source of truth) — a de-allowlisted user reverts to global immediately even if a personal row lingers.
- **Storage:** same `config_history` table, composite key. Global keeps `"scenario_definitions"`; a personal profile uses `f"scenario_definitions::{email}"` (`interface/supabase_logger.py:personal_weights_key`). No schema change; versioned/audited like any other config.
- **Resolution** (`knowledge_engine/scenario_weighter.py:load_scenario_weights_config(user_email)`): personal (allowlisted + non-sentinel config) → global → local JSON.
- **Revert to global:** writes a sentinel personal row `{"_inherit_global": true}`; the loader treats it as "behave as global" (reversible — Save again to re-fork). The UI exposes a "Revert this user to global" button.
- **Cache:** `_weights_cache`/`_weights_source` are **keyed by resolved profile key**, not a single global. This is load-bearing — Streamlit Cloud runs one process for all sessions, so an unkeyed cache would bleed one user's weights to another. `clear_scenario_weights_cache(profile_key=None)` clears all or one.
- **Threading:** `user_email` flows interface → engine via `flow.user_email` (set before `_run_engines`) and the `user_email=` param on `compute_family_weights`, `build_comparator_inputs`, and `build_recommendation_pack`. Trade View and Batch use the logged-in user's profile; the Agent path defaults to global for now (param plumbed through `build_pack`). Default `None` everywhere → global, so all existing callers are unchanged. Guard: `tests/test_personal_weights.py`.

### Context commentary & P&L-driver decomposition

Each base-weighting context has a `commentary` (`{market_behavior, trade_guidance}`) — the **verbal spec of that context's scoring philosophy** (mirrors both the affinity scores and the scenario weights). It is **GLOBAL — shared across all profiles, not per-account** — stored in its **own** config (`knowledge/defaults/context_commentary.json` locally; config_history key `context_commentary` in Supabase), decoupled from the per-user weights so it stays singular. Loaders: `scenario_weighter.get_context_commentary(ctx_id)`, `get_driver_glossary()`, `load_context_commentary()` / `clear_context_commentary_cache()` (single global cache, no per-profile keying). Edited co-located with the grid (Scenario Weightings → Base scenario grid tab) via its **own "Save commentary (global)"** button, separate from the per-profile grid Save, and clearly labelled global.

The commentary is the **lens** (which scenarios this regime privileges — the scenario-weighting layer only, *not* affinity gating); the **numbers** are the already-computed `driver_contribs(score)` split (Carry/Directional/Adverse/Vega — relabelled *decay / directional / adverse / vega* for users). `DRIVER_BUCKETS` + `driver_contribs` live in `knowledge_engine/scenario_scorer.py` (re-exported from `interface/structure_eval.py` for the UI). The agent pack (`agentic/render.py:render_pack`) carries a `CONTEXT GUIDANCE` block + a per-structure `drivers:` line so the LLM joins lens + numbers to explain *why* a regime favours a structure — **without** overriding the engine's ranked pick (system-prompt rule). Trade View / Batch surface the same as "About this context" + "What the P&L drivers mean" expanders. Guard: `tests/test_context_commentary.py`.

## Look, feel and wording

**Audience:** quantitative PMs who are comfortable with σ, vol, forwards and probability but new to FX-options structuring. Keep the rigour one click away, never a tutorial up front: lead with plain labels, put the market shorthand in a tooltip, and let the Agent explain on demand.

- **One wording file.** `knowledge/defaults/ui_labels.json` holds every on-screen label (`label`), the market term it stands for (`term`) and a one-line `tip`. The UI reads it via `knowledge_engine/ui_labels.py` (`label()`, `tip()`, `carry_vs_vol_label()`), and the **Agent's system prompt builds its AUDIENCE AND STYLE + TERMS glossary from the same entries** (`agentic/agent_flow.py: build_system_prompt`), so the screen and the chat use the same words. Edit wording there, not in Python. The Agent's pack lines (`agentic/render.py`) and tables (`agentic/shortlist.py`) use the same labels. Adding a `UL.label("x")` call? Add `"x"` to `USED_KEYS` in `tests/test_ui_labels.py`.
- **Trade View market state** is a five-card headline row (spot, forward, implied vol, target distance from forward, loss budget — or bankroll under Kelly) plus a collapsed **More market detail** expander. Tester tables carry tooltips on their column headers.
- **Explain on demand:** "Ask about this trade" has one-click chips (*Why this ranking? / What's the main risk? / How is this sized? / What do the terms mean?*) that go through the same Agent as typed questions.
- **Theme:** `.streamlit/config.toml` is self-contained ("Soft Light": navy on pale, 0.75rem corners, Figtree). **Do not make it point at a theme file** — a missing `base = "<file>"` stops Streamlit from starting at all. Spacing and card styling that the theme can't express is `interface/look.css`, injected by `interface/look.py` (`MACROTOOL_LOOK_CSS` overrides the file; empty string turns it off). Fonts load from Google Fonts; if blocked the app falls back to a system sans.
- **Design previews:** `./design_looks.sh start` runs the real app locally (dev login bypass, no Supabase secrets); `compare` also runs the alternative looks in `themes/*.toml` (navy_light, graphite_dark, editorial_light) from temp config folders on :8502+. Theme edits need `restart`; Python/CSS edits hot-reload.
- Streamlit quirk: `theme.headingFont` in `"<name>:<url>"` form is silently ignored in this version; only plain family names (`serif`, `sans-serif`) take effect for headings.

## Deployment

GitHub: `ash847/macrotool` (private). Streamlit Community Cloud auto-redeploys on push to `main`. The `feature/security-hardening` branch deploys a separate app instance.

### Required Streamlit secrets

```toml
ANTHROPIC_API_KEY = "..."
SUPABASE_URL = "..."
SUPABASE_ANON_KEY = "..."
SUPABASE_SERVICE_KEY = "..."
admin_emails = ["name@fund.com"]
personal_weights_emails = ["pm1@fund.com"]   # optional: users allowed a personal scenario-weights profile

[auth]
redirect_uri  = "https://<app-slug>.streamlit.app/~/+/oauth2callback"
cookie_secret = "<64-char hex string — run: openssl rand -hex 32>"

[auth.google]
client_id            = "<from Google Cloud Console>"
client_secret        = "<from Google Cloud Console>"
server_metadata_url  = "https://accounts.google.com/.well-known/openid-configuration"
```

The Google OAuth app (Cloud Console → APIs & Services → Credentials) must have the exact `redirect_uri` above registered as an Authorised Redirect URI.

### Auth architecture notes

- `[auth]` holds shared config (`redirect_uri`, `cookie_secret`). Provider-specific keys go under `[auth.google]`. Mixing them causes "missing keys" errors.
- The redirect URI for Community Cloud is `/~/+/oauth2callback`, **not** `/oauth2callback`. Wrong path → persistent `MismatchingStateError`.
- `cookie_secret` is used only to sign the provider JWT token and the final identity cookie. OAuth state lives in server-side memory (`_STARLETTE_AUTH_CACHE`), not in a cookie — so changing `cookie_secret` does not fix state-mismatch errors.
- `st.login("google")` must match the subsection name `[auth.google]`. Calling `st.login()` (no argument) uses the flat `[auth]` default-provider format instead.
- authlib ≥ 1.6.6 has a known regression that breaks `st.login()`. Pin to `authlib==1.6.5` in `pyproject.toml`.

### Operational notes

- App auth is fail-closed. If the `[auth]` block is missing or incomplete, `interface/security.py` stops the app at startup with a config error.
- Adding or removing an admin: edit `admin_emails` in Streamlit Cloud secrets and restart the app.
- **Python source changes require a `pyproject.toml` version bump** to trigger Streamlit Cloud package reinstall. JSON file changes deploy immediately.
- **After changing `pyproject.toml` dependencies, run `uv lock`** and commit the updated `uv.lock`. Community Cloud may use the lockfile; a stale lockfile overrides `pyproject.toml` pins.
- `SUPABASE_SERVICE_KEY` now backs app writes (`queries`, `feedback`) as well as engine/admin operations. `SUPABASE_ANON_KEY` is retained only for direct REST smoke tests and Security Advisor validation.

## PM preference roadmap

1. **UI capture first** ✅ — PM preference inputs were first added on the intake form.
   - `Primary objective`: `Balanced`, `Keep cost low`, `Hold up if the path is slow/noisy`, `Keep risk clean`
   - `Structure constraint`: `No restriction`, `Avoid capped structures`, `Avoid complex structures`, `Avoid tail-risky structures`
   - `Trade management style`: `Standard hold`, `May monetise early`, `Need defendable mark-to-market`
   - Note: "Keep upside if I'm very right" removed — redundant with "Avoid capped structures".

2. **Selection plumbing** ✅ — `Structure constraint` wired into affinity scoring as a 5th dimension.
   - `structure_constraint` field added to every structure in `affinity_scores.json`.
   - Bucket = the preference string directly (no numeric conversion needed).
   - Default scores: 0 = compatible, −5 = penalised (strong soft preference, but not a hard guarantee by itself).
   - Editable via **Structure Constraint** tab in the Structure Selection page.
   - `score_structures(market_state, structure_constraint=...)` — defaults to "No restriction" so all existing callers are unchanged.
   - `flow.structure_constraint` set from `pref_structure_constraint` session state before each engine run.
   - Additional hard gates now enforce the strongest exclusions directly in Python:
     - `Avoid complex structures` excludes `seagull`, `rko`, `european_rko`, `european_digital_rko`
     - `Avoid tail-risky structures` excludes `seagull`, `1x2_spread`

3. **Context plumbing** ✅ — `Primary objective` and `Trade management style` are routed into context selection.
   - 5 preference-aware contexts at the top of `scenario_weights.json`: `classic_carry`, `cheap_carry`, `conservative_carry`, `delta_carry`, `big_move`. First-match selection — exactly one context fires per trade.
   - New supported fields in conditions: `primary_objective`, `trade_management`. New `in` operator accepts a list of allowed values (used for enum prefs, e.g. `primary_objective in ["Balanced", "Hold up if the path is slow/noisy"]`).
   - `compute_family_weights(ms, primary_objective="Balanced", trade_management="Standard hold")` — defaults preserve existing behaviour.
   - `flow.primary_objective` / `flow.trade_management` set from session state before each engine run, alongside `flow.structure_constraint`.
   - All 5 new contexts ship with empty `adjustments: {}` — they fire and surface in the UI but don't yet bend weights. Tune via the Context weights tab.
   - Old market-state-only contexts are retained as fallbacks for cases the 5 don't cover (counter-carry, carry=0, no-target, edge tenors). The three that required `with_carry=true` (`carry_capture`, `directional_with_carry`, `carry_momentum_extended`) are unreachable for typical preferences and remain dormant.
   - Trade View shows weighted P&L for each structure both **(baseline)** (1/8 each) and **(context)** (after the active context's adjustments) so the deviation is visible per structure.

Design intent:
- `Balanced` / `No restriction` / `Standard hold` remain the defaults — current behaviour unchanged when no PM preference is chosen.
- Selection-layer constraints live alongside `affinity_scores.json`.
- Context/evaluation-layer preferences will live alongside `scenario_weights.json`.

## Known Issues

- Structure Evaluation variant expander headers are still partially markdown/styling-sensitive in Streamlit. `$` amounts do not render reliably in the header and some fragments still pick up red text styling. Preferred fix: keep expander titles plain (variant + strikes + maybe notional) and move weighted P&L summary to the first line inside the expander body.
- **Net-credit sizing uses premium, not a true max loss.** `_size_variant` (`analytics/structure_pricer.py`) sizes net-credit structures by fixing the 1x-leg notional at `10× linear_notional` and positive-premium structures by `min(loss_budget/max_loss_pct, 10× linear_notional)`. For short-optionality structures `max_loss_pct = abs(net_premium)` understates the real (short-leg) tail loss, so the displayed `max_loss_ccy` is the premium magnitude, not the actual worst case. The cap bounds the notional but doesn't fix the risk *measure*. Proper fix (deferred): size every structure on the scenario-grid worst-case loss (the framework already trusted as "a better judge of loss") — reduces to ≈premium for long-only debit structures and naturally handles zero/negative premium. Decide the tail-censoring question (grid stops ~±1σ; naked tails extend beyond) — accept a confidence-bounded loss or anchor to a defined deep-adverse cell.
- **Construction risk is derived from the legs (fixed).** `can_lose_beyond_premium` and the directional tails used to come only from exact-term lookup against `structure_variants.json`, so any off-menu construction (an unusual delta, or any strike request) was "unknown" and refused under no-tails. Now `analytics/construction_risk.py: leg_risk` reads them from the priced legs — a side has a tail when the package is net short notional beyond its outermost strike on that side; it can lose beyond premium if it has a tail or its expiry payoff dips below zero between strikes. `price_variants` (`_construction_loss`) and `tail_policy.assign_variant_tails` use it for menu and requested constructions alike; the catalog declaration, where one matches, is a **cross-check** (`reconcile`: disagreement → unknown + a warning, never a silent pick). Guard: `tests/test_construction_risk_policy.py` (incl. every menu construction × pair × direction agreeing with the catalog).
- **Structure requests: a bare number is a strike.** In the `price_structure` grammar (`agentic/structure_request.py`) deltas must be marked (`25Δ` / `25d` / `25 delta`, 10Δ–50Δ); anything else numeric is an absolute strike, priced at its own strike vol (`structure_pricer._variant_leg`). Every result opens with a `LEG INPUTS:` line stating each reading, which the agent relays. Strikes > 5σ√T from the forward and reversed spread legs are refused, not reinterpreted. Any tool exception becomes an `is_error` tool result (`agentic/tools.py: dispatch`), so a failure can't leave an unanswered `tool_use` in the history.
