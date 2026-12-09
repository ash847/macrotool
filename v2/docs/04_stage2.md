# Stage 2: Engine facade, pricing and comparison

**Gate: numerical parity and reproducibility. Status: met.**

**No file the Streamlit app runs is changed.** Every Stage 2 change is under `v2/`. The engine, `agentic/`, `interface/` and the app's config are exactly as committed.

## What now works

The application service (`v2/service/`) answers `price_structure` and `compare_structures` end to end, through an engine facade (`v2/engine/`).

- **Price** any supported structure for a view, in typed form (family + slots) or as a grammar string. A 1x3 is `ratio_spread` with `short_ratio: 3`.
  - Each result includes legs, how each input was read, premium, notional and its basis, breakevens, payoff geometry, target P&L, maximum loss and its basis, and tails.
  - When the view has a target, it also includes P&L in every scenario cell.
  - The 1x2x1 butterfly is accepted in typed form. The agent's grammar does not list it, so grammar text cannot ask for it.
- **Compare** the PM's structures with the best vanilla and the engine's top families. All of them use the same scenarios and weights and are ranked 1..n by scenario-weighted P&L. The result also lists exclusions with public reason codes and states how the alternatives were picked.
- **Without the private layer:** both tools accept the trade inline, so configuration C runs. A comparison by context and the same trade sent inline give identical numbers (tested).
- **Context:** `prepare_analysis` builds and versions the context and applies partial updates.
  - It enforces the identity rule: a pair or direction change starts a new context.
  - It drops a Kelly distribution that no longer matches the trade, and says so.
  - It asks the questions the service itself must ask: the view when it is missing, and the direction when it conflicts with the target. The specialist questions come in Stage 3.
  - `assess_trade` returns `unsupported` until Stage 3.
- **Safety checks:**
  - A restatement or inline trade that disagrees with the stored context returns `mismatches` and nothing is analysed.
  - A reference to an older version once a newer one exists is reported, not used.
  - Another user, or another conversation, sees "not found".

## How V2 uses the engine without touching it

| Need | How |
|---|---|
| Pricing, scoring, sizing | Engine modules (`analytics/`, `pricing/`, `knowledge_engine/`), called as they are |
| The agent's pack, pricing, grammar, family registry, scenario evidence | Imported **read-only** from five `agentic/` modules that import only engine code. V2 may import nothing else from `agentic/` (enforced by test) |
| Pricing and comparing **without** building a ranked pack (plan §3) | `v2/engine/pack_steps.py` repeats the few pack steps it needs (market setup, loss budget, Kelly spec, scenario grid and weights, gate reasons, pricing one structure), calling the same engine functions. Parity tests catch any drift from the agent |
| Supabase config (D8), global weights only | `v2/engine/config.py` reads `config_history` with V2's own client and freezes the three remote configs into a versioned bundle. Each engine call runs with the bundle loaded into the engine's config caches, under a lock, and the caches are restored afterwards |

**Why loading the caches works.** The engine's loaders check their caches before anything else. The only code that reaches into the app (`knowledge_engine/loader.py` and `scenario_weighter.py` lazily importing the app's Supabase helpers) sits behind those caches, so in V2 it never runs.

A test pins that known set of engine-to-app imports, so a new one would be noticed. A fresh-process run of price and compare confirms no app module is ever loaded.

**The cost.** The lock means engine calls in one V2 process run one at a time. That is fine for a pilot; a busier service runs several worker processes.

```
result.versions.engine_config = "cfg-c4436cc43ac3e6dd"   # replay: BundleStore(dir).load("cfg-c4436cc43ac3e6dd")
```

## Parity (`v2/tests/test_engine_parity.py`)

| Check | Result |
|---|---|
| Engine alternatives vs the agent's ranked pack: same families, same order, same constructions, premiums, notionals and cell P&L, and the same weighted P&L to 1e-9 | 5 views (USDBRL call and put, EURUSD, USDJPY, USDTRY) |
| A PM-named structure vs the agent's `price_structure` + `evaluate_custom` | 5 structures × 3 views |
| Typed slots vs the same grammar string | identical |
| Kelly sizing (stated distribution) vs the agent's Kelly pack | identical f* and notionals |
| Gate reasons vs the agent's scorer eligibility | identical families, 5 views × 3 preferences |
| 1x2x1 in typed form vs the engine's butterfly menu | identical premium; wing = 2·short − long |
| Same inputs, config and engine on fresh objects | byte-identical output, including evidence IDs |

Every result records `engine` (a hash of the engine source), `engine_config` (a hash of the full config bundle) and `snapshot_id` (a hash of the snapshot file).

## Contract changes (0.2.0 → 0.3.0)

| Change | Why |
|---|---|
| Kelly distribution is `levels` + `probs` (probability mass at each spot level), not bin edges | That is the engine's format; edges would need an interpolation choice nobody made |
| Scenario cell `vol_shocks` (a tuple) replaces `vol_shift_pts` | The vol cell tries a shock up and a shock down and keeps the worse |
| `notional`, `premium` and cell `amount` can be empty, with basis `unsized` | A direction-only view has no target, so there is no loss budget to size to |
| A stated direction conflicts only when the target is on the other side of **spot** | A target between spot and the forward is a normal carry case. It is priced against the forward and flagged `TARGET_BETWEEN_SPOT_AND_FORWARD`, as the agent does |

## Defaults the service applies (visible as assumptions)

- **Capital:** 100,000,000 of the base currency (raised from 1m on 2026-12-08) when none is given. Sizing is linear in capital, so rankings do not change with it. Every result carries `sizing_basis` (capital, stated or default, the method applied, the loss budget, and a one-line statement), and the context summary names the capital. A stated capital stays with the context and any context derived from it; given in the quote currency (or one a snapshot pair links to the base), it is converted at snapshot spot.
- **Loss budget:** a stated loss budget sets the stop exactly (the engine's budget is capital × stop distance). Otherwise the reward:risk of 3 sets it.
- **Vanilla reference:** the best-scoring vanilla from the engine's curated menu (ATMF to 10Δ), not a fixed ATM option, so the comparison is not against a straw man.

## Not done in Stage 2

- No persistent store: contexts last the process. `InMemoryStore` has the persistent store's interface.
- No MCP adapter (Stage 4) and no private layer (Stage 3).
- Some engine labels pass through as they are, e.g. `1x3.0 spread 25Δ/10Δ`, and a 1x3's maximum loss shows as `unknown` (the engine's own classification). Changing either would mean editing shared code, so both are left as they are.
- If the agent's calculation modules change for the app, V2 picks the change up. The parity tests show whether the two still agree.
