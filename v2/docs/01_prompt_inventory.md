# Stage 1 — Inventory of the current agent prompt

Source: `_SYSTEM_PROMPT_TEMPLATE` in `agentic/agent_flow.py`, plus the material appended by `build_system_prompt` (approved language from `load_agent_vocabulary()`, audience rules and glossary from `knowledge/defaults/ui_labels.json`).

**Status: draft for founder review.** The classification below is a proposal. The founder decides each "Private?" line (see `03_stage1_decisions.md`, decision D1).

## Where each piece goes

| Destination | Meaning |
|---|---|
| **Public guidance** | Shipped to the host in the integration skill / tool descriptions. Conventions and how to read responses. Assume competitors can read it. |
| **Private elicitation** | Server-side rules or prompts that decide which questions to ask. Never sent to the host. |
| **Private assessment** | Server-side principles used to critique and compare. Never sent to the host. |
| **Engine** | Deterministic Python. Should not depend on a model following a sentence. |
| **Contract** | Enforced by the shape of requests and results (IDs, versions, enums), so no prompt rule is needed. |
| **Obsolete** | Specific to the Streamlit agent tab or the old tool set. Not carried into V2. |

The biggest single change: a lot of today's prompt exists to stop the model from mixing up stale packs, ranks and preferences. In V2 most of that becomes **Contract** — versioned context and explicit IDs make the mistake impossible rather than discouraged.

## Classification

| # | Current prompt material | Proposed destination | Notes |
|---|---|---|---|
| 1 | Iron rule: never compute, interpolate or invent a number; every number verbatim from a tool result | **Public guidance** + applies to private layer | Also enforced in the private layer: assessments cite numbers by evidence ID only. |
| 2 | Direction convention (`base_higher` / `base_lower`, relative to ccy1) | **Public guidance** + **Contract** (enum) | |
| 3 | Target level vs magnitude; never guess direction from a level; % moves default to spot | **Public guidance** + **Contract** | V2 view schema makes target level, % move and pure direction three distinct shapes. |
| 4 | Structure grammar: bare number = strike; deltas marked Δ; copy PM's numbers; preserve ratios | **Public guidance** + **Contract** | V2 takes a family plus typed slots, each with an anchor (`strike` / `delta` / `atmf` / …), so the strike-vs-delta ambiguity is resolved by the field, not by a sentence. Grammar strings stay accepted as a convenience. |
| 5 | European digital is base-ccy cash-or-nothing; quote target net P&L, not "100%" | **Public guidance** | |
| 6 | Amounts carry the real currency code, never "base ccy" | **Public guidance** + **Contract** | Every money field in V2 carries `currency`. |
| 7 | Payoff geometry: relay the PAYOFF line, never author geometry, breakevens, debit/credit | **Public guidance** | Engine already authors it (`knowledge_engine/payoff_profile.py`). |
| 8 | Leg ratios and per-leg deltas: relay, never assume 1×1×1 | **Public guidance** + **Contract** | Legs are structured fields in V2. |
| 9 | Scenario driver shares are relative influences, not probabilities or returns; keep signs and N/A reasons | **Public guidance** | Plan requires model-based scores to be kept apart from probabilities. |
| 10 | Fixed-loss: loss budget is a sizing amount, not a guaranteed max loss; disclaimer text | **Public guidance** + **Engine** | Engine supplies the figures; the disclaimer wording is public. |
| 11 | Kelly: only exact pack values; proxy ≠ contractual loss; fallback when no distribution | **Engine** (rule) + **Public guidance** (how to read) | The Kelly distribution rule is enforced in the engine/service, not trusted to the model. |
| 12 | Forward is a pricing reference, not a forecast; distance from forward ≠ probability | **Public guidance** | General derivatives literacy. Cheap protection against the commonest host mistake. |
| 13 | Vol term structure is cross-sectional; an ATM vol alone does not mean "cheap" | **Public guidance** | Same reasoning as #12. |
| 14 | Unverified references: don't guess what the PM meant, ask | **Public guidance** | Host behaviour. |
| 15 | Carry WITH / COUNTER framing: use the engine's statement, apply it consistently | **Engine** (the fact) + **Private assessment** (what it implies for structure choice) | Public guidance keeps only "use the stated alignment". The *implications* are expertise. |
| 16 | Path: target + horizon does not specify a path; don't invent slow/fast | **Private elicitation** | A natural priority question ("how do you expect it to get there?"). |
| 17 | Directional tails: "avoid tails" is ambiguous → ask which side; "wings" may mean option legs | **Private elicitation** | Good first rule for the elicitation experiment: a known ambiguity with a known consequence. |
| 18 | Tail and capped-upside filter definitions (verified finite max loss; capped = vanilla only) | **Engine** + **Public guidance** (definitions only) | Already enforced in `knowledge_engine/tail_policy.py`. |
| 19 | Context guidance, findings, "what separated the top pick": synthesise into a desk view | **Private assessment** | This is the core of the judgment layer. |
| 20 | Never reveal scenario weights, scores, formulas or internal regime labels | **Contract** | V2 results simply don't contain them. A prompt rule is then a backstop, not the guard. |
| 21 | Normalised contribution shares and fit % are approved public output | **Contract** | `CandidateResult.contributors` / `detractors`, on every candidate (`fit_pct` dropped 2026-12-08, founder: one ranking, by P&L) (comparisons are always ranked, D11). |
| 22 | "Do not ask the PM for a dollar budget" | **Changes in V2 — founder decision** | V2 plans to size "from explicit risk assumptions", which may mean asking for a risk budget. See D5. |
| 23 | REFRESHED / SETTINGS UPDATED supersede earlier packs | **Contract** | Replaced by context versions: every result names the version it used. |
| 24 | Shortlist references, stale ranks, "never reuse an old reference" | **Contract** | Replaced by `context_id` + version + evidence IDs. |
| 25 | Tail preference persists until changed | **Contract** | Lives in the analysis context. |
| 26 | Routing rules 1–7 (which old tool to call when) | **Obsolete** → rewritten as **Public guidance** for the four V2 tools | |
| 27 | `[[MARKET_COMMENTARY]]` / `[[TRADE_NOTES]]` / `[[SHORTLIST]]` delimiters, word limits, table placement | **Obsolete** | Streamlit layout. The host decides presentation. |
| 28 | `inspect_recommendations` dashboards, layouts, display options | **Obsolete** | V2 returns structured data; the host renders. |
| 29 | "Set up a distribution in the sizing settings above the chat" | **Obsolete** → replaced by an elicitation question | In V2, a missing distribution under Kelly is a question MacroTool can ask. |
| 30 | Supported pairs injected into the prompt | **Contract** | Returned by the service (capabilities / `prepare_analysis` readiness). |
| 31 | "ABOUT THE ENGINE" high-level description | **Public guidance** | Already written at a safe altitude. |
| 32 | Tone (desk language, no filler, don't presume beliefs) | **Public guidance** (light) | Host owns style; keep only "don't presume what the PM believes". |
| 33 | Approved language, audience rules, glossary (`ui_labels.json`, agent vocabulary) | **Public guidance** | Review for anything that reveals method before publishing. |

## What this means for the private layer

From the current prompt, the private layer starts with very little: items 15, 16, 17 and 19. That is expected. The current prompt is mostly guardrails for a narrator; it was never asked to decide what to ask. Most of the private elicitation and assessment material has to come from the founder's casebook (Stage 3), not from this prompt.
