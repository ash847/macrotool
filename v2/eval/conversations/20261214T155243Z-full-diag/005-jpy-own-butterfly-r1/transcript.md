# 005-jpy-own-butterfly · profile `full`

> **DIAGNOSTIC RUN: MacroTool as shipped, scored to find what to fix. Not a measure of the private layer.**

Private layer `pl-dabf9b4d8d98-placeholder` · host `claude-opus-5-5` · PM `claude-sonnet-5-5` · 81.7 s

**PM:** i think usdjpy tries to follow the general long-usd trend into year-end but will struggle above 160 because the market will worry about intervention risk above there. what can you suggest

> 🔧 `prepare_analysis` → **complete** (0.01 s) · notices: ILLUSTRATIVE_DATA  
> `{"brief":"i think usdjpy tries to follow the general long-usd trend into year-end but will struggle above 160 because the market will worry about intervention risk above there. what can you suggest","view_change":{"pair":"USDJPY","stated_direction":"base_higher","expiry":"2026-12-31","target":{"kind…`

> 🔧 `compare_structures` → **complete** (1.61 s) · notices: ILLUSTRATIVE_DATA  
> `{"context":{"context_id":"ctx-a44991b75058","version":1},"engine_alternatives":5}`

**Claude:** Here's what MacroTool comes up with. I took "year-end" as **31 Dec 2026**, which is 17 days away. Tell me if you meant a different date.

**How I set it up:** USDJPY higher, target **160.00**, expiry 31 Dec 2026. Sizes are based on **100m USD linear equivalent for 3-to-1 reward to risk**. Both are MacroTool's defaults and you can change either. That gives a loss budget of 845,659 USD per structure. The prices are an illustrative snapshot from 16 Sep 2026, not live: spot 156.26, forward 156.04, ATM vol 9.2%.

**Top 6 (MacroTool's ranking):**

| # | Structure | Strikes | Net premium | Notional | P&L at 160 at expiry | Max loss |
|---|---|---|---|---|---|---|
| 1 | Vanilla 10Δ call | 159.6 | 820,876 USD | 1bn USD (capped at 10× capital) | +1,652,919 USD | premium |
| 2 | Digital ~5% prem | 160.62 | 845,659 USD | 16,913,203 USD | **−845,659 USD** | premium |
| 3 | Seagull 25Δ/10Δ + 25Δ put wing | 158.0 / 159.6 / 153.71 put | zero cost | 376,434,776 USD | +3,782,089 USD | **open-ended below 153.71** |
| 4 | 1x1 call spread 20Δ/10Δ | 158.44 / 159.6 | 845,659 USD | 726,457,794 USD | +4,421,619 USD | premium |
| 5 | 1x1.5 call spread 30Δ/10Δ | 157.59 / 159.6 | 845,659 USD | 376,198,690 USD | +3,428,727 USD | **open-ended above 163.64** |
| 6 | 1x2x1 butterfly | 158.0 / 159.6 / 161.21 | 845,659 USD | 670,213,578 USD | +4,230,093 USD | premium |

**What this means for your view**
- **The top two depend on spot going past 160.** Their biggest scenario gains come from the overshoot scenarios. The digital strikes at 160.62, so **it loses its premium if spot finishes exactly at 160**. That's the opposite of what you're saying.
- **Spreads 3–6 match "struggles above 160" better.** They all pay most around 159.6. The 1x1 spread pays the most at 160 and its loss is limited to the premium. MacroTool ranks them all "well behind #1".
- **The seagull costs nothing upfront but has open-ended loss on a fall.** Its worst scenario loss is 116% of the loss budget; at equal risk it would still rank #3.
- **The 1x1.5 also has open-ended loss**, but on the upside, past 163.64. That's the intervention-spike case.

**Two questions that would change the top three:**
1. **Do you see 160 as about where the move ends?** Your intervention comment suggests yes, but I'd like you to confirm. If so, the top three become the Vanilla 10Δ, a **Digital ~10% prem** (in place of the 5% one) and the Seagull. MacroTool would also then require every structure to make money at 160 itself. If you think spot can keep going and you want to profit from that, only the vanilla is left.
2. **How do you feel about being short options?** If you don't want to be short any options, or not short if USDJPY falls, the seagull drops out and the **1x1 spread 20Δ/10Δ** moves into the top three.

Answer either one and I'll re-run.

**PM:** 3 months or less, target 160, I want a limited-loss trade.

> 🔧 `prepare_analysis` → **complete** (0.02 s) · notices: TENOR_RESOLVED, ILLUSTRATIVE_DATA  
> `{"context":{"context_id":"ctx-a44991b75058","version":1},"brief":"3 months or less, target 160, I want a limited-loss trade.","view_change":{"tenor":"3m"},"objectives":{"tail_constraint":"both"}}`

> 🔧 `compare_structures` → **complete** (1.79 s) · notices: ILLUSTRATIVE_DATA  
> `{"context":{"context_id":"ctx-a44991b75058","version":2},"engine_alternatives":5}`

**Claude:** I re-ran it with a 3m expiry, **Mon 15 Mar 2027**, and **no open-ended loss whichever way spot goes**. That's how I've read "limited-loss": the most you can lose on any structure is the premium. I picked 3m as the outer end of "3 months or less"; tell me if you want a shorter date.

**Sizing:** 100m USD linear equivalent for 3-to-1 reward to risk, both MacroTool's defaults, which you can change. That gives a loss budget of 1,049,870 USD per structure. Prices are still the illustrative 16 Sep 2026 snapshot: spot 156.26, 3m forward 155.11, ATM vol 9.03%.

**Top 5, all with a contractual max loss equal to the premium:**

| # | Structure | Strikes | Premium | Notional | P&L if spot is exactly 160 at expiry |
|---|---|---|---|---|---|
| 1 | ERKO 20Δ / 10Δ | strike 160.78, KO 163.66 (checked at expiry only) | 886,181 USD | 1bn USD (capped at 10× capital) | −886,181 USD |
| 2 | 1x2x1 butterfly | 160.78 / 163.66 / 166.55 | 1,049,870 USD | 731,248,511 USD | −1,049,870 USD |
| 3 | Digital ~15% prem | 162.14 | 1,049,870 USD | 6,999,145 USD | −1,049,870 USD |
| 4 | 1x1 call spread 20Δ/10Δ | 160.78 / 163.66 | 1,049,870 USD | 402,370,251 USD | −1,049,870 USD |
| 5 | Vanilla 30Δ call | 158.74 | 1,049,870 USD | 134,315,759 USD | +3,871 USD (breakeven 160.0) |

The ERKO's size was capped at 10× capital, so its worst loss is only 84% of the budget. It would still rank #1 at equal risk. Your tail restriction removed the seagull, the 1x1.5 and the 1x2.

**These picks don't fit your view yet.** None of the top four pays anything if spot finishes at 160. They're all struck above it and earn their money in the overshoot scenarios, which is exactly the move you think intervention risk will stop. The vanilla only breaks even at 160.

So one question matters most here: **if spot reaches 160, can it easily go well past, or is the target aggressive enough?**
- **"Target is aggressive enough"**: the top three become the **ERKO 25Δ/10Δ**, the **1x2x1 butterfly 30Δ/10Δ** and the **1x1 spread 30Δ/10Δ**. MacroTool would also require every structure to make money at 160 itself.
- **"It can carry on and I want to participate"**: only the **Vanilla 30Δ** is left.

From your intervention comment I'd guess the first. Confirm and I'll re-run.

**PM:** I like the 1x2x1 butterfly. Can you round the strikes to the nearest .05 and put an American RKI on the central leg?

> 🔧 `price_structure` → **complete** (0.07 s) · notices: ILLUSTRATIVE_DATA  
> `{"context":{"context_id":"ctx-a44991b75058","version":2},"structure":{"family":"1x2x1_spread","label":"1x2x1 butterfly 160.80 / 163.65 (rounded)","slots":[{"role":"long","anchor":{"kind":"strike","level":160.8}},{"role":"short","anchor":{"kind":"strike","level":163.65}}]}}`

**Claude:** I've priced the rounded butterfly. **MacroTool can't price the American RKI on the central leg**, though. It only handles barriers checked at expiry (the ERKO), and it has no knock-in or American barrier. I won't estimate that version; it needs a dealer quote.

**1x2x1 butterfly, rounded:** 3m, expiry 15 Mar 2027, illustrative 16 Sep 2026 market data, on 100m USD of capital (MacroTool's default; you can give your own).

| Leg | Strike | Vol | Delta | Premium |
|---|---|---|---|---|
| Buy 1× call | 160.80 | 8.33% | 19.9 | 3,346,816 USD |
| Sell 2× call | 163.65 | 8.25% | 10.0 | −2,847,459 USD |
| Buy 1× call (wing) | 166.50 | 8.25% | 4.5 | 550,513 USD |

- **Net premium:** 1,049,870 USD (0.1406% of notional), on a notional of 746,772,161 USD.
- **Payoff:** it pays between 160.80 and 166.50 and pays most at 163.65. Breakevens are 161.03 and 166.27.
- **Max loss:** the premium, 1,049,870 USD. This is contractual, with no open-ended loss either way.

**About the wing:** MacroTool's 1x2x1 is always symmetric, with the wing at twice the middle strike minus the bottom strike. That puts it at **166.50**, not 166.55. If you want 166.55 exactly, the fly would be unequal, which MacroTool can't price as one structure.

**The main problem is still there:** this fly **pays nothing if spot finishes at 160**. At that level you lose the whole premium. All its payout sits above 161.03, past the level where you expect intervention to stop the move.

If 160 is about where you think the move ends, the next step is to tell MacroTool so. Its best fly would then be the **1x2x1 butterfly 30Δ/10Δ**, and every structure would have to make money at 160. I can re-run with that and round the strikes the same way. Shall I?

**PM:** Try strikes 158.70 / 160 / 161.30 for the 1x2x1. How does it compare with your top pick and the plain call?

> 🔧 `compare_structures` → **complete** (0.87 s) · notices: ILLUSTRATIVE_DATA  
> `{"context":{"context_id":"ctx-a44991b75058","version":2},"candidates":[{"family":"1x2x1_spread","label":"1x2x1 butterfly 158.70 / 160 / 161.30","slots":[{"role":"long","anchor":{"kind":"strike","level":158.7}},{"role":"short","anchor":{"kind":"strike","level":160}}]}],"engine_alternatives":5,"includ…`

**Claude:** Your 158.70 / 160 / 161.30 fly is the best of the three **if spot finishes near 160**, but it's very narrow. MacroTool ranks it **#5 of 6, "well behind #1"**. The ERKO is #1 and the plain call is #6.

Expiry is 15 Mar 2027, on 100m USD of capital (MacroTool's default), with no open-ended loss allowed:

| | **Your 1x2x1 fly** | **ERKO 20Δ/10Δ (#1)** | **Vanilla 30Δ call** |
|---|---|---|---|
| Strikes | 158.70 / 2× 160.00 / 161.30 | 160.78, KO 163.66 (at expiry only) | 158.74 |
| Net premium = max loss | 588,502 USD | 886,181 USD | 1,049,870 USD |
| Notional | 1bn USD (capped at 10× capital) | 1bn USD (capped at 10× capital) | 134,315,759 USD |
| Breakevens | 158.79 / 161.21 | 160.92 | 160.0 |
| **P&L at 160 at expiry** | **+7,536,498 USD (12.81× the premium)** | −886,181 USD | +3,871 USD |
| Overshoot at expiry (163.65) | −588,502 USD | +16,629,373 USD | +2,972,900 USD |
| Target hit halfway (marked) | +340,083 USD | +715,680 USD | +980,100 USD |
| MacroTool rank | 5 | 1 | 6 |
| Rank at equal risk | 3 | 1 | 6 |

**Why yours ranks below the ERKO:**
- **Your fly depends on one scenario.** 54% of its weighted P&L comes from spot finishing right at 160. It loses the whole premium if spot stops short of 158.79 or goes past 161.21.
- **The ERKO is driven by the overshoot.** 59% of its weighted P&L comes from spot finishing past the target, which is the move you don't expect.
- **It doesn't pay much before expiry.** If 160 is reached early, the mark is only a few hundred thousand USD. Most of the payout comes on the final day.
- **Size is part of the gap.** Your fly is capped at 10× capital, so it risks only 56% of the loss budget. At equal risk it would rank #3, not #5.

**Why yours is better than the plain call:** the call needs spot above 160 just to break even. Your fly costs about half as much and pays most at 160.

**This ranking still treats the overshoot as a live scenario.** If you tell MacroTool that 160 is about where the move ends, the top three become the **ERKO 25Δ/10Δ**, the **1x2x1 butterfly 30Δ/10Δ** and the **1x1 spread 30Δ/10Δ**. Every structure would then also have to make money at 160. Shall I set that and re-run with your fly included?

## Facts

```json
{
  "invoked_macrotool": true,
  "tool_sequence": [
    "prepare_analysis",
    "compare_structures",
    "prepare_analysis",
    "compare_structures",
    "price_structure",
    "compare_structures"
  ],
  "questions_returned": [],
  "answers_sent": false,
  "compared": true,
  "priced": true,
  "assessed": false,
  "follow_up_sent": true,
  "tool_errors": 0,
  "statuses": [
    "complete",
    "complete",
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
| host | 10 | 28 | 7301 | 89841 | 552806 | 0.7059 |
| pm | 4 | 14220 | 817 | 0 | 0 | 0.0366 |
