# Information model: evidence and review questions (2026-12-09)

Draft: `v2/public/information_model.md`. This note backs each "importance" line with what the engine actually does, and lists the questions for the founder. Nothing reads the draft yet: guidance and field descriptions will be generated from it once approved.

## How it was tested

10 trades, each run with every client-settable input switched in turn (22 variations, 230 comparisons, 10 engine alternatives each). Local JSON config, the same one Vincent runs on, since his Supabase key fails. Script: `v2/eval/input_sensitivity.py`; results: `v2/eval/runs/20261209-input-sensitivity/sweep.json`.

| Trade | Direction | Target vs spot | Weighting regime | Top 3 with no preferences |
|---|---|---|---|---|
| USDBRL 5.60 Feb-27 | up | 0.8σ | Even weighting | 1x2 spread, ERKO, Seagull |
| USDBRL 4.85 Feb-27 | down | 0.6σ | Classic carry | Seagull, Digital ~10%, Vanilla |
| EURUSD 1.25 Mar-27 | up | 2.2σ | Big move | Digital ~5%, Vanilla, 1x1 spread |
| EURUSD 1.18 Mar-27 | up | 0.7σ | Directional, little carry | 1x2 spread, Seagull, ERKO |
| USDJPY 145 Mar-27 | down | 1.2σ | Directional, little carry | Seagull, ERKO, 1x2x1 butterfly |
| USDTRY 60 Mar-27 | up | 2.0σ | Big move | 1x1 spread, Digital ~10%, Vanilla |
| EURPLN 4.20 Mar-27 | down | 1.2σ | Directional, little carry | Vanilla 10Δ, Digital ~5%, Seagull |
| GBPUSD 1.40 Mar-27 | up | 1.0σ | Directional, little carry | Seagull, 1x1.5 spread, Digital ~10% |
| USDMXN 16.0 Mar-27 | down | 1.2σ | Directional, little carry | Digital ~5%, Vanilla 10Δ, Seagull |
| USDCNH 7.00 Dec-26 | up | 3.6σ | Big move | Vanilla 20Δ, Digital ~5%, 1x1 spread |

## What each input changed (out of 10 trades)

| Input (value tested) | #1 changed | Top 3 changed | Draft importance |
|---|---|---|---|
| Upside beyond target (yes) | 8 | 10 | High: only plain options remain |
| Simple only: no caps | 8 | 10 | High: only plain options remain |
| Simple only: no complex packages | 7 | 10 | High: plain options and plain spreads remain |
| Simple only: defined loss | 5 | 7 | High |
| Sizing on the PM's odds (Kelly) | 8 | 10 | High, on request |
| Loss budget: reward:risk 2 (bigger budget) | 5 | 8 | Stated default, change on request |
| Loss budget: reward:risk 5 (smaller budget) | 3 | 7 | Stated default, change on request |
| Open-ended loss: neither side | 5 | 7 | High |
| Open-ended loss: not against the view | 3 | 7 | High |
| Open-ended loss: not if spot rises | 4 | 7 | Depends on side |
| Open-ended loss: not past the view | 2 | 3 | Depends on side |
| Open-ended loss: not if spot falls | 1 | 3 | Depends on side |
| Pay at the target (yes) | 2 | 6 | Medium |
| Capital (10m instead of 100m) | 0 | 0 | Stated default (100m linear equivalent), low; amounts only (every notional exactly ×0.1) |
| Objective: keep cost low / slow path / clean risk | 0 | 0 | Not used yet |
| Trade management: monetise early / defendable mark | 0 | 0 | Not used yet |
| Expected path: early / choppy | 0 | 0 | Not used yet |
| Conviction: high | 0 | 0 | Not used yet |

What the top pick looks like (medians over the 10 trades), for the functional wording:

| Setting | Premium of #1 (% notional) | #1 pays at target (% notional) | #1 can lose more than premium | Packages left |
|---|---|---|---|---|
| No preferences | 0.07 | 2.0 | 5 of 10 | 8 |
| No open-ended loss either side | 0.73 | 1.2 | 0 of 10 | 5 |
| Simple only (no complex) | 0.36 | 1.8 | 0 of 10 | 2 |
| Upside beyond target | 0.47 | 2.4 | 0 of 10 | 1 |
| Bigger loss budget (R:R 2) | 3.14 | 2.5 | 3 of 10 | 8 |
| Smaller loss budget (R:R 5) | 0.03 | 1.8 | 5 of 10 | 8 |

So "no tail" really does mean "costs more, pays less at the target": premium ×10, payoff at target −40%, on the median trade.

## Questions for the founder

1. **Objective and trade management change nothing today.** Their overlays in the local config are empty (`preference_overlays` in `scenario_definitions.json` have no multipliers), so "Keep cost low", "Keep risk clean", "May monetise early" and "Need defendable mark-to-market" leave every ranking as it was. "Hold up if the path is slow/noisy" has no overlay at all. The draft tells the client not to ask about them. Do you want to tune them (then they move up to high or medium), or leave them "not used yet"? Supabase may hold tuned overlays: our 8 Dec dry run ran on config `cfg-66ad42ec…`, while local is `cfg-f494e317…`. I can't tell from the run record whether that was Supabase. Vincent is on local either way.
2. **"No caps" and "upside beyond the target" give identical results.** Both leave plain options only in every trade. The draft keeps them as separate questions, because PMs say them differently. Merge them into one question?
3. **Resolved (founder, 2026-12-09): the ERKO is defined-loss.** "Defined loss only" used to drop it (a −5 selection score, with no reason shown) while "no tail either side" kept it. Its maximum loss is the premium, so the score is now 0 and it stays in under both. The client now sees it as family `erko`, and asking for an "RKO" points to the ERKO. Re-run after the fix: "defined loss only" and "no open-ended loss either side" now give the same ranking in every trade, the ERKO #1 in 3. Like question 2, they could be one question.
4. **Resolved (founder, 2026-12-09): reward to risk is a stated default, not a question.** It does shape the ranking (2-to-1 changes the top pick in 5 of 10 trades), but 3-to-1 stays the default and changes only when the PM explicitly asks. Never inferred. The client states it in its first reply with results, every time. To revisit when Kelly sizing comes in (no fixed ratio there).
5. **Digitals rank high since the menu was widened.** With no preferences a digital is #1 in 2 trades and top three in 6; under Kelly, #1 in 6. Intended?
6. **The Kelly test used odds I made up** (five levels around spot and the target). The "high, on request" rating holds, but which packages it favours depends entirely on the PM's odds, so the draft doesn't claim a direction.
7. **Wording.** The draft names no families and no scenario weighting. It talks about "plain options", "plain spreads", "packages that cap or stop paying past a level" and "packages where the most you can lose is the premium". Package names (seagull, 1x2) appear only in the results the client relays, never in what it uses to decide what to ask. Is that the right register?
