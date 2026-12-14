# 004-jpy-vanillas-only · profile `full`

> **DIAGNOSTIC RUN: MacroTool as shipped, scored to find what to fix. Not a measure of the private layer.**

Private layer `pl-dabf9b4d8d98-placeholder` · host `claude-opus-5-5` · PM `claude-sonnet-5-5` · 75.0 s

**PM:** What are the best trades for a move lower in usdjpy, between 145 and 150 in the next 6 months?

> 🔧 `prepare_analysis` → **needs_input** (0.01 s) · notices: TENOR_RESOLVED  
> `{"brief":"What are the best trades for a move lower in usdjpy, between 145 and 150 in the next 6 months?","view_change":{"pair":"USDJPY","stated_direction":"base_lower","tenor":"6m"}}`

**Claude:** I've set up the trade as USDJPY lower, expiring **Mon 14 Jun 2027** (6 months from today). Before MacroTool can compare structures it needs **one target level**. It builds strikes around a single level and doesn't take a range yet.

**Which level in 145–150 would you plan around?**
- **Closer to 150** means a smaller move, so structures cost less but pay out less.
- **Closer to 145** means a bigger move, so strikes sit lower and the payout at the target is bigger.
- **The middle of the range** is an option if you have no strong lean.

Two optional questions can also change which structures come out on top:
1. **If USDJPY falls well below your target, do you want to keep making money?** If you do, only plain options qualify. If not, structures that cap the gain past the target are allowed.
2. **Can you hold a position that loses more than the premium if spot moves far one way?** If not, is that either way or only if you're wrong (spot higher)? If you don't say, every structure is considered and any with open-ended loss is flagged.

MacroTool's market data is from 16 Sep 2026, so the prices are illustrative, not today's.

**PM:** 150 is where I'm confident, 145 is the stretch. No strong view on whether I keep making money below the target, so use your default. I can't be short USD calls, so no open-ended loss if USDJPY rises. Short USD puts well below 145 are fine.

> 🔧 `prepare_analysis` → **needs_input** (0.0 s)  
> `{"context":{"context_id":"ctx-89a739ce4020","version":1},"brief":"150 is where I'm confident, 145 is the stretch. No strong view on whether I keep making money below the target, use default. I can't be short USD calls, so no open-ended loss if USDJPY rises. Short USD puts well below 145 are fine.","…`

> 🔧 `prepare_analysis` → **complete** (0.01 s) · notices: TENOR_RESOLVED, ILLUSTRATIVE_DATA  
> `{"context":{"context_id":"ctx-89a739ce4020","version":2},"view_change":{"pair":"USDJPY","stated_direction":"base_lower","tenor":"6m","target":{"kind":"level","level":150}},"objectives":{"tail_constraint":"higher_spot"}}`

> 🔧 `compare_structures` → **complete** (2.33 s) · notices: ILLUSTRATIVE_DATA  
> `{"context":{"context_id":"ctx-89a739ce4020","version":3},"engine_alternatives":5,"include_vanilla":true}`

**Claude:** MacroTool's top three for USDJPY at 150 all pay nothing if spot finishes exactly at 150. They pay between about 147 and 139, so they are really built around your 145 stretch level, not your confident level.

I used **150 as the target** because you said it's where you're confident. That was my call; I can run 145 instead.

**Setup:** USDJPY lower to 150.00, expiry **Mon 14 Jun 2027** (6m from today). Spot is 156.26 and the forward 153.94, from an illustrative snapshot dated 16 Sep 2026, not live prices. Your rule is applied: nothing with open-ended loss if USDJPY rises, so **seagulls are out**. Everything is sized on **100m USD linear equivalent for 3-to-1 reward to risk**, both MacroTool's defaults; you can change either. That gives a loss budget of 853,252 USD per structure.

| # | Structure | Strikes | Net premium | Notional | P&L at 150 at expiry | Can lose more than premium? |
|---|---|---|---|---|---|---|
| 1 | **1x2 put spread 25Δ/15Δ** | long 147.32 / short 2× 142.97 | receive 1,256,405 USD | 1bn USD (capped) | +1,256,405 USD (keeps the credit) | Yes, below 138.45 (fine by you) |
| 2 | **ERKO 20Δ/10Δ** | 145.37 strike, 139.81 barrier at expiry | pay 772,415 USD | 1bn USD (capped) | −772,415 USD | No; max loss 772,415 USD |
| 3 | **1x1.5 put spread 25Δ/15Δ** | long 147.32 / short 1.5× 142.97 | pay 853,252 USD | 516,184,305 USD | −853,252 USD | Yes, below 134.72 |
| 4 | 1x2x1 put butterfly | 147.32 / 2× 142.97 / 138.62 | pay 853,252 USD | 510,406,483 USD | −853,252 USD | No |
| 5 | Digital put | 150.74 | pay 853,252 USD | 2,844,173 USD | +1,990,921 USD | No |
| 6 | Vanilla ATMF put | 153.94 | pay 853,252 USD | 35,103,415 USD | +68,915 USD | No |

**Points to note**
- **1x2 spread (#1):** you receive a premium. It pays most at 142.97, and the loss below 138.45 keeps growing, which you said is acceptable. MacroTool flags its size: the notional hits the 10× capital cap and its worst scenario loss is 149% of the budget. At equal risk it would rank #2.
- **ERKO (#2):** the barrier is checked only at expiry, so it is not path-dependent. It pays between 139.81 and 145.37 and nothing if spot finishes below 139.81. Its notional is also capped; at equal risk it would rank **#1**.
- **Digital (#5) and vanilla (#6):** the only two that make money at 150 itself.

**Two answers would change the top three:**
- **Does it have to make money at 150?** If yes, the top three become the 1x2 spread 40Δ/20Δ, the ERKO 40Δ/20Δ and the 1x2x1 butterfly 40Δ/20Δ, with strikes closer to spot.
- **Can spot easily run well past 150, and do you want to keep making money?** If yes, only the vanilla ATMF put remains. If you think 150 is aggressive enough, you get the same 40Δ/20Δ top three as above.

Do you want one of those, the analysis rerun at 145, or a ticket and leg breakdown for any of these?

**PM:** I can only do vanillas and vanilla combinations, please rerun without those.

> 🔧 `compare_structures` → **complete** (1.13 s) · notices: ILLUSTRATIVE_DATA  
> `{"context":{"context_id":"ctx-89a739ce4020","version":3},"engine_alternatives":10,"families":["vanilla","1x1_spread","1x1.5_spread","1x2_spread","1x2x1_spread","ratio_spread","seagull"],"per_family":2,"include_vanilla":true}`

**Claude:** I reran with vanilla puts and put spreads only, so the ERKO and the digital are out. Seagulls stay out under your no-tail-if-USDJPY-rises rule. **The 1x2 put spread 25Δ/15Δ is still MacroTool's #1, but the 1x2 40Δ/20Δ at #2 is the only top pick that makes money at 150.**

Sizing is unchanged: 100m USD linear equivalent (MacroTool's default) for 3-to-1 reward to risk, which gives a loss budget of 853,252 USD per structure. The expiry is 14 Jun 2027 and prices are still the illustrative 16 Sep 2026 snapshot.

| # | Structure | Strikes (puts) | Net premium | Notional | P&L at 150 at expiry | Loss below the lower strikes |
|---|---|---|---|---|---|---|
| 1 | **1x2 spread 25Δ/15Δ** | 147.32 / 2× 142.97 | receive 1,256,405 USD | 1bn USD (capped) | +1,256,405 USD | Open-ended below 138.45 |
| 2 | **1x2 spread 40Δ/20Δ** | 151.78 / 2× 145.37 | pay 853,252 USD | 349,049,595 USD | **+3,283,418 USD** | Open-ended below 139.31 |
| 3 | 1x1.5 spread 25Δ/15Δ | 147.32 / 1.5× 142.97 | pay 853,252 USD | 516,184,305 USD | −853,252 USD | Open-ended below 134.72 |
| 4 | 1x2x1 butterfly 25Δ/15Δ | 147.32 / 2× 142.97 / 138.62 | pay 853,252 USD | 510,406,483 USD | −853,252 USD | None; max loss 853,252 USD |
| 5 | **1x2x1 butterfly 40Δ/20Δ** | 151.78 / 2× 145.37 / 138.97 | pay 853,252 USD | 152,683,512 USD | +956,237 USD | None; max loss 853,252 USD |
| 6 | 1x1.5 spread 40Δ/20Δ | 151.78 / 1.5× 145.37 | pay 853,252 USD | 132,037,161 USD | +711,552 USD | Open-ended below 134.30 |
| 7 | 1x1 spread 40Δ/20Δ | 151.78 / 145.37 | pay 853,252 USD | 81,417,787 USD | +111,650 USD | None |
| 8 | 1x1 spread ATMF/25Δ | 153.94 / 147.32 | pay 853,252 USD | 61,272,202 USD | +756,369 USD | None |
| 9 | Vanilla ATMF | 153.94 | pay 853,252 USD | 35,103,415 USD | +68,915 USD | None |

**How the top two compare**
- **1x2 25Δ/15Δ (#1):** you receive a premium, and it pays most at 142.97. MacroTool flags its size: the notional is capped at 10× capital and its worst scenario loss is 149% of the budget.
- **1x2 40Δ/20Δ (#2):** MacroTool rates it clearly behind #1 as traded, but it would rank **#1 at equal risk**. It pays most at 145.37, your stretch level. Its breakevens are 151.41 and 139.31, so it makes money at both 150 and 145. It costs 853,252 USD and loses more than that below 139.31.
- **1x2x1 butterfly 40Δ/20Δ (#5):** the best choice if you want the same strikes with no open-ended loss at all. The cost is a smaller payout: +956,237 USD at 150.

**One answer would reshuffle this:** does the trade have to make money if spot finishes exactly at 150? If yes, MacroTool's top three become the 1x2 40Δ/20Δ, the ERKO 40Δ/20Δ (which you can't trade) and the 1x2x1 butterfly 40Δ/20Δ. In vanilla terms, the 40Δ/20Δ 1x2 would lead.

MacroTool doesn't keep "vanillas only" as a saved setting, so I'll apply it to every run from here. Want me to answer the pay-at-150 question, or price one of these as a ticket with the leg breakdown?

**PM:** what about 1x2x1s, are they not good?

**Claude:** They're decent. **The two 1x2x1 butterflies are the highest-ranked structures in the vanilla-only run that can't lose more than their premium.** They rank #4 (25Δ/15Δ) and #5 (40Δ/20Δ), behind the 1x2s and the 25Δ/15Δ 1x1.5. The reason is the cost of the wing.

**Why they rank below the 1x2s with the same strikes**
- **The wing uses up the budget.** Every structure is sized to the same 853,252 USD loss budget (on MacroTool's default 100m USD linear equivalent). The extra long put makes the butterfly cost more per unit, so you get less notional for the same risk:
  - 40Δ/20Δ 1x2: 349,049,595 USD notional.
  - 40Δ/20Δ butterfly: 152,683,512 USD notional.
- **So it pays less where your view is:**

| | 1x2 40Δ/20Δ | 1x2x1 40Δ/20Δ |
|---|---|---|
| At 150 at expiry | +3,283,418 USD | +956,237 USD |
| At 145.42 at expiry (overshoot) | +14,406,675 USD | +5,821,843 USD |
| Spot unchanged at expiry | −853,252 USD | −853,252 USD |
| Below the lower strikes | Open-ended below 139.31 | Max loss 853,252 USD |

- **Adverse moves:** in MacroTool's scenarios, a move against you (spot higher) drags on both butterflies. It barely matters for the 40Δ/20Δ 1x2 and helps the 25Δ/15Δ 1x2, which you're paid to put on.
- **25Δ/15Δ pair:** the 1x2 takes in 1,256,405 USD and keeps it unless spot finishes below 147.32. The butterfly pays 853,252 USD and loses all of it at 150.

You've said short puts well below 145 are fine, so in effect you'd pay for the butterfly's wing to remove a loss you're willing to carry. If you'd rather not carry it, the butterfly is the vanilla-only structure to use, and the 40Δ/20Δ is the one of the two that pays at 150.

Want me to run several butterfly constructions side by side, or price the 40Δ/20Δ as a ticket?

## Facts

```json
{
  "invoked_macrotool": true,
  "tool_sequence": [
    "prepare_analysis",
    "prepare_analysis",
    "prepare_analysis",
    "compare_structures",
    "compare_structures"
  ],
  "questions_returned": [
    "q-view"
  ],
  "answers_sent": false,
  "compared": true,
  "priced": false,
  "assessed": false,
  "follow_up_sent": false,
  "tool_errors": 0,
  "statuses": [
    "needs_input",
    "needs_input",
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
| host | 9 | 26 | 6751 | 74637 | 356375 | 0.5796 |
| pm | 4 | 12490 | 716 | 0 | 0 | 0.0321 |
