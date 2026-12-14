# 003-eurhuf-vague-4x · profile `full`

> **DIAGNOSTIC RUN: MacroTool as shipped, scored to find what to fix. Not a measure of the private layer.**

Private layer `pl-dabf9b4d8d98-placeholder` · host `claude-opus-5-5` · PM `claude-sonnet-5-5` · 104.5 s

**PM:** want to play for short eurhuf into end of Q1. limited loss. at least 4x if not more

> 🔧 `prepare_analysis` → **needs_input** (0.02 s)  
> `{"brief":"want to play for short eurhuf into end of Q1. limited loss. at least 4x if not more","view_change":{"pair":"EURHUF","stated_direction":"base_lower"}}`

**Claude:** EURHUF is supported, and I've recorded the trade as short EURHUF (HUF strengthens). MacroTool still needs a few things before it can price:

1. **Expiry.** Is "end of Q1" Wednesday 31 March 2027, or do you have another date in mind?
2. **Target.** Where do you see EURHUF at expiry? Give a level, or a % move from spot. MacroTool needs a target to compare structures; with only a direction it can price one structure you name, but it can't rank alternatives.
3. **"Limited loss."** Do you mean you can't lose more than the premium whichever way spot goes? Or only that there's no open-ended loss if you're wrong, meaning if EURHUF rallies?
4. **"At least 4x."** Do you want structures sized for 4-to-1 reward to risk on the move to your target? MacroTool's default is 3-to-1. Or do you mean a payout of at least 4x the premium you pay? MacroTool doesn't set that one directly, but I can show you which structures meet it.

Once you've answered, I'll run the comparison.

**PM:** Expiry mid-March, say the 15th, not end of March. Target maybe around 358, but could be lower, I'm not very clear. Limited loss on both sides, actually. By 4x I mean payout at 358 should be at least 4x what I pay.

> 🔧 `prepare_analysis` → **needs_input** (0.0 s)  
> `{"context":{"context_id":"ctx-f9b8a45a92fd","version":1},"brief":"Expiry mid-March, the 15th. Target around 358, could be lower, not very clear. Limited loss on both sides. Payout at 358 should be at least 4x what I pay.","view_change":{"expiry":"2027-03-15","target":{"kind":"level","level":358}},"o…`

> 🔧 `prepare_analysis` → **complete** (0.03 s) · notices: ILLUSTRATIVE_DATA  
> `{"context":{"context_id":"ctx-f9b8a45a92fd","version":2},"view_change":{"pair":"EURHUF","stated_direction":"base_lower","expiry":"2027-03-15","target":{"kind":"level","level":358}}}`

> 🔧 `compare_structures` → **complete** (1.3 s) · notices: ILLUSTRATIVE_DATA  
> `{"context":{"context_id":"ctx-f9b8a45a92fd","version":3},"engine_alternatives":6,"include_vanilla":true}`

> 🔧 `prepare_analysis` → **ERROR** (0.0 s)  
> `{"context":{"context_id":"ctx-f9b8a45a92fd","version":3},"answers":[{"question_id":"q-target-precision","option_id":"pay_at_target","answer_text":"Payout at 358 should be at least 4x what I pay."}]}`

> 🔧 `prepare_analysis` → **complete** (0.02 s) · notices: ILLUSTRATIVE_DATA  
> `{"context":{"context_id":"ctx-f9b8a45a92fd","version":3},"answers":[{"question_id":"q-target-precision","option_id":"pay_at_target"}]}`

> 🔧 `compare_structures` → **complete** (1.2 s) · notices: ILLUSTRATIVE_DATA  
> `{"context":{"context_id":"ctx-f9b8a45a92fd","version":4},"engine_alternatives":6,"include_vanilla":true}`

**Claude:** **Only one structure clears your 4x at 358: the ERKO 40Δ / 20Δ, at 6.38x net of premium. MacroTool ranks it last of four.** The catch is that it pays nothing if EURHUF finishes below 356.5891, which matters given you said it could go lower.

**Setup:** EURHUF lower to 358 by 15 Mar 2027 (91 days). No open-ended loss in either direction. Because you need it to pay at 358, I've told MacroTool the trade must make money at 358 itself. Spot is 365.39 and the forward 367.8185. These are illustrative prices from a 16 Sep 2026 snapshot, not live.

Sizing uses MacroTool's defaults: 100m EUR linear equivalent and 3-to-1 reward to risk. You can change either. That gives a loss budget of 889,796 EUR, so every structure below costs 889,796 EUR. Separately, I've checked each one against your 4x at 358.

| Rank | Structure | Strikes | Notional | P&L at 358 | Net return at 358 |
|---|---|---|---|---|---|
| 1 | 1x2x1 butterfly 30Δ / 10Δ / wing | long 360.7089 / short 2× 351.0414 / long 341.3739 | 211,057,042 EUR | 707,247 EUR | 0.79x ✗ |
| 2 | Vanilla put 30Δ | 360.7089 | 119,238,066 EUR | 12,464 EUR | 0.01x ✗ |
| 3 | Digital ~30% premium | pays below 359.5993 | 2,965,992 EUR | 2,076,197 EUR | 2.33x ✗ |
| 4 | **ERKO 40Δ / 20Δ** | put 364.4148, barrier 356.5891 | 366,365,090 EUR | 5,674,844 EUR | **6.38x ✓** |

**How they behave:**
- **Butterfly:** pays between 341.3739 and 360.7089 and does best at 351.0414. It holds up if spot goes past 358. At expiry, half a standard deviation below 358 it makes 4,721,261 EUR. It falls well short of 4x at 358 itself.
- **ERKO:** pays between 364.4148 and 356.5891 and does best just above the barrier. If spot finishes below 356.5891 you lose the full 889,796 EUR. The barrier is only checked at expiry, so it is not a knock-out during the trade.
- **Digital:** pays a fixed amount anywhere below 359.5993, so it keeps paying if spot overshoots. It only returns 2.33x.
- In every case the most you can lose is the 889,796 EUR premium.
- 1x2 and 1x1.5 spreads were excluded by your no-tail rule. Seagulls and 1x1 spreads were excluded because 358 is too close to spot for them to add value.

**The real choice:** if 358 is roughly where EURHUF stops, the ERKO gives you the 4x and more. If you think it can easily carry on lower, the ERKO is the wrong trade. MacroTool's answer to "do you want to keep making money past the target?" is that only the 30Δ vanilla would remain, and it barely pays at 358. So "could be lower" and "4x at 358" pull in opposite directions.

**Questions for you:**
1. If EURHUF gets to 358, do you think it can easily go well past? If yes and you want to keep making money below it, only the vanilla remains.
2. Should I try the ERKO with a lower barrier, say 355 or 354, so it still pays if 358 overshoots? You'd give up some of the 6.38x, and I'd check whether it still clears 4x.

Does that summary of the trade look right before we go further?

**PM:** but if my target is 358, aren't some of these not going to make money at that price?

**Claude:** **All four now make money if EURHUF finishes exactly at 358, but the vanilla only just does.** I told MacroTool the trade must make money at 358, and it removed the structures that didn't.

**At 358 at expiry, on 100m EUR (MacroTool's default size), with 889,796 EUR premium each:**

| Structure | P&L at 358 | Breakeven(s) | Net return |
|---|---|---|---|
| 1x2x1 butterfly 30Δ / 10Δ / wing | +707,247 EUR | 359.1946 and 342.8192 | 0.79x |
| Vanilla put 30Δ | +12,464 EUR | 358.0371 | 0.01x |
| Digital ~30% premium | +2,076,197 EUR | pays below 359.5993 | 2.33x |
| ERKO 40Δ / 20Δ | +5,674,844 EUR | 363.5318 (zero below 356.5891) | 6.38x |

- **Vanilla:** its breakeven is 358.0371, just above your target, so at 358 it makes almost nothing.
- **Butterfly:** it's profitable at 358 but is built to do best lower, at 351.0414.
- **Those removed:** before I added the "must make money at 358" rule, the top two were a Digital ~10% premium (paying below 350.9463) and a tighter 1x2x1 butterfly 20Δ / 10Δ / wing (paying between 345.4938 and 356.5891). Both would have lost the full 889,796 EUR with spot at 358. They ranked higher because MacroTool's default rewards paying across outcomes near the target, mostly overshoots. The rule dropped them.

So your instinct is right in one sense: only the ERKO pays at 358 the way you asked. The other three are profitable at 358 but well short of 4x.

Still open: do you think EURHUF can easily go well past 358, and should I price the ERKO with a lower barrier?

**PM:** and if it goes to 350?

**Claude:** **At 350 the ERKO loses its full premium. The butterfly does best of the four.** MacroTool's closest scenario is spot at **350.6974** at expiry, which it calls an overshoot of your target. It doesn't return P&L at exactly 350.

**At 350.6974 at expiry, on 100m EUR (MacroTool's default size):**

| Structure | P&L at 350.6974 |
|---|---|
| 1x2x1 butterfly 30Δ / 10Δ / wing | +4,721,261 EUR |
| Vanilla put 30Δ | +2,514,152 EUR |
| Digital ~30% premium | +2,076,197 EUR |
| ERKO 40Δ / 20Δ | −889,796 EUR |

**At exactly 350:**
- **ERKO:** it pays nothing below 356.5891, so you lose the 889,796 EUR premium. That is the cost of its 6.38x at 358.
- **Digital:** it pays the same fixed amount anywhere below 359.5993, so 350 gives the same +2,076,197 EUR.
- **Butterfly and vanilla:** both would be slightly different at exactly 350. MacroTool hasn't returned those figures, so I won't guess them.

**The trade-off:** the ERKO only pays in a narrow band, between 364.4148 and 356.5891. The butterfly does much better than the ERKO below 358 but returns 0.79x at 358 itself. The Digital pays the same at 358 and 350 but only returns 2.33x.

If 350 is a real possibility, here are two ways forward:
1. **Price the ERKO with a lower barrier**, e.g. 350 or 349, so it still pays at 350. It will return less at 358, and I'll check whether it still clears 4x.
2. **Re-run with 350 as the target**, if that's closer to where you think it ends up. I'll get P&L at exactly 350 for every structure and a ranking built around it.

Which do you want?

**PM:** Price the ERKO with a lower barrier. 4x at 358 is the key thing, so show me what still clears it.

> 🔧 `compare_structures` → **complete** (0.15 s) · notices: ILLUSTRATIVE_DATA  
> `{"context":{"context_id":"ctx-f9b8a45a92fd","version":4},"include_vanilla":false,"engine_alternatives":0,"candidates":[{"grammar":"erko 364.4148 / 355","label":"ERKO 364.4148 / 355"},{"grammar":"erko 364.4148 / 354","label":"ERKO 364.4148 / 354"},{"grammar":"erko 364.4148 / 353","label":"ERKO 364.41…`

**Claude:** **Only two barriers still clear 4x at 358: 356.5891 at 6.38x and 355 at 4.35x.** At 354 it drops to 3.54x. Neither of the two survives a move to 350, so with this ERKO you can't have both.

I kept the strike at 364.4148, from MacroTool's best ERKO, and moved only the barrier. Sizing is on 100m EUR, MacroTool's default; each costs 889,796 EUR.

| Barrier | Net return at 358 | P&L at 358 | Notional | Premium | Clears 4x? |
|---|---|---|---|---|---|
| 356.5891 (original) | 6.38x | 5,674,868 EUR | 366,363,665 EUR | 0.2429% | ✓ |
| **355** | **4.35x** | **3,872,833 EUR** | **265,794,873 EUR** | **0.3348%** | **✓** |
| 354 | 3.54x | 3,146,232 EUR | 225,244,401 EUR | 0.395% | ✗ |
| 353 | 2.93x | 2,607,804 EUR | 195,195,604 EUR | 0.4558% | ✗ |
| 352 | 2.47x | 2,198,762 EUR | 172,367,579 EUR | 0.5162% | ✗ |
| 351 | 2.06x | 1,832,129 EUR | 151,906,397 EUR | 0.5858% | ✗ |
| 350 | 1.78x | 1,581,397 EUR | 137,913,410 EUR | 0.6452% | ✗ |
| 349 | 1.58x | 1,406,654 EUR | 128,161,294 EUR | 0.6943% | ✗ |

**Best fit for your rule: ERKO 364.4148 / 355.**
- It returns 4.35x net at 358, and its breakeven is 363.1989.
- It pays nothing if EURHUF finishes below 355. At MacroTool's overshoot level of 350.6974, you lose the full 889,796 EUR.
- The barrier is only checked at expiry, so trading through 355 before then doesn't knock it out.

**How MacroTool ranks these eight:** it puts the 350 barrier first and the 349 level with it. Then come 356.5891 and 355, both "well behind #1".
- The 350 version makes 4,504,632 EUR at 350.6974, but only 1.78x at 358.
- So MacroTool's ranking rewards surviving an overshoot. Your 4x rule rewards paying at 358. They point opposite ways.

**Your choice:**
- If 4x at 358 is non-negotiable, it's the 355 barrier, and you accept that a close below 355 loses everything.
- If you want protection down to 350, the most you'll get from this ERKO at 358 is 1.78x.

Want the full ticket on 364.4148 / 355, or should I re-run with 350 as the target to see what MacroTool builds around that?

**PM:** Full ticket on 364.4148 / 355.

> 🔧 `price_structure` → **complete** (0.03 s) · notices: ILLUSTRATIVE_DATA  
> `{"context":{"context_id":"ctx-f9b8a45a92fd","version":4},"structure":{"grammar":"erko 364.4148 / 355","label":"ERKO 364.4148 / 355"}}`

**Claude:** **Ticket: EUR put / HUF call ERKO, strike 364.4148, European knock-out 355, expiry 15 Mar 2027.** Priced on MacroTool's illustrative 16 Sep 2026 market data, not live.

| | |
|---|---|
| Pair | EURHUF |
| Structure | ERKO: long EUR put / HUF call with a European (expiry-only) knock-out |
| Strike | 364.4148 |
| Knock-out barrier | 355 (checked only at expiry) |
| Trade date | 14 Dec 2026 |
| Expiry | 15 Mar 2027 (91 days) |
| Notional | 265,794,873 EUR |
| Net premium | 0.3348% of notional = 889,796 EUR (you pay) |
| Max loss | 889,796 EUR (contractual: the premium) |
| Breakeven | 363.1989 |
| Market | spot 365.39, forward 367.8185, ATM vol 8.26% |

**Payoff at expiry:**
- **Above 364.4148:** expires worthless, so you lose 889,796 EUR.
- **Between 364.4148 and 355:** pays like a put, with the most just above 355. Breakeven is 363.1989.
- **Below 355:** knocked out, pays nothing, so you lose 889,796 EUR.
- **No open-ended loss in either direction.**

**P&L at expiry:**

| Spot | P&L |
|---|---|
| 358 (target) | +3,872,833 EUR (4.35x net) |
| 365.39 (unchanged) | −889,796 EUR |
| 350.6974 (below the barrier) | −889,796 EUR |
| 380.7655 (full reversal) | −889,796 EUR |

**Mark-to-market before expiry (spot at 358):**

| Time elapsed | Mark |
|---|---|
| 2 weeks in | +47,274 EUR |
| A quarter of the way | +106,015 EUR |
| Halfway | +327,710 EUR |

Most of the value only comes through close to expiry. If you might take profit early, this structure won't give you much before then.

**Sizing:** sized on 100m EUR linear equivalent for 3-to-1 reward to risk, both MacroTool's defaults. Give me your own size and every amount above rescales.

MacroTool prices the ERKO as one package, so there's no separate vol or delta to put on the ticket. Check the 0.3348% against a dealer quote: send me the quote and I'll run it through MacroTool's comparison.

## Facts

```json
{
  "invoked_macrotool": true,
  "tool_sequence": [
    "prepare_analysis",
    "prepare_analysis",
    "prepare_analysis",
    "compare_structures",
    "prepare_analysis",
    "prepare_analysis",
    "compare_structures",
    "compare_structures",
    "price_structure"
  ],
  "questions_returned": [
    "q-view"
  ],
  "answers_sent": true,
  "compared": true,
  "priced": true,
  "assessed": false,
  "follow_up_sent": false,
  "tool_errors": 1,
  "statuses": [
    "needs_input",
    "needs_input",
    "complete",
    "complete",
    null,
    "complete",
    "complete",
    "complete",
    "complete"
  ],
  "stopped": null
}
```

## Usage

| Role | Calls | Input | Output | Cache write | Cache read | Cost (USD) |
|---|---|---|---|---|---|---|
| host | 15 | 42 | 9015 | 91338 | 818260 | 0.8008 |
| pm | 6 | 21009 | 1130 | 0 | 0 | 0.0533 |
