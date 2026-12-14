# 002-cnh-carry-grind · profile `full`

> **DIAGNOSTIC RUN: MacroTool as shipped, scored to find what to fix. Not a measure of the private layer.**

Private layer `pl-dabf9b4d8d98-placeholder` · host `claude-opus-5-5` · PM `claude-sonnet-5-5` · 115.9 s

**PM:** USDCNH grind lower, 3 month horizon. It'll follow the forward or a touch lower. What would you do?

> 🔧 `prepare_analysis` → **needs_input** (0.02 s) · notices: TENOR_RESOLVED  
> `{"brief":"USDCNH grind lower, 3 month horizon. It'll follow the forward or a touch lower. What would you do?","view_change":{"pair":"USDCNH","tenor":"3m","stated_direction":"base_lower"}}`

**Claude:** I can't run this yet because MacroTool needs a target level. A direction alone can be priced, but it can't be compared, so I can't tell you "what I'd do" without one.

What I have so far:
- **Pair:** USDCNH, lower
- **Expiry:** Mon 15 Mar 2027 (3m from today, moved off the weekend to the Monday)

**What level are you planning around for 15 March?** "The forward or a touch lower" works, but I need one number. There are two ways to give it:
- **A spot level**, e.g. "6.95". MacroTool will read the direction from it.
- **A % move from the forward**, e.g. "0.5% below the forward". That fits "the forward or a touch lower" well. If you'd rather use the forward itself, I can get its level from MacroTool first and we set the target there.

Once I have the level, I'll run the comparison and show you the best structures next to a plain vanilla.

**PM:** Forward minus half a percent. You've got the forward, so pull it and tell me the level. Give me premiums in bps.

> 🔧 `prepare_analysis` → **needs_input** (0.0 s)  
> `{"context":{"context_id":"ctx-b13e2c32bc7b","version":1},"brief":"Forward minus half a percent.","view_change":{"target":{"kind":"move","pct":0.5,"direction":"base_lower","reference":"forward"}}}`

> 🔧 `prepare_analysis` → **complete** (0.03 s) · notices: TENOR_RESOLVED, ILLUSTRATIVE_DATA  
> `{"context":{"context_id":"ctx-b13e2c32bc7b","version":1},"brief":"USDCNH grind lower, 3 month horizon. Target: forward minus half a percent.","view_change":{"pair":"USDCNH","tenor":"3m","stated_direction":"base_lower","target":{"kind":"move","pct":0.5,"direction":"base_lower","reference":"forward"}}…`

> 🔧 `compare_structures` → **complete** (2.33 s) · notices: ILLUSTRATIVE_DATA  
> `{"context":{"context_id":"ctx-b13e2c32bc7b","version":2},"engine_alternatives":5,"include_vanilla":true}`

**Claude:** **The level:** MacroTool has the 3m forward at **6.6671**, so your target of forward minus 0.5% is **6.6338**. Spot is 6.7125, ATM vol is 2.33%, and the target is 1.0σ from spot. Expiry is **Mon 15 Mar 2027** (3m from today).

**Bps:** MacroTool only gives premiums as % of USD notional, not in bps, so I've shown % below.

**The main problem:** none of MacroTool's top five pays anything if spot finishes at 6.6338. Their strikes all sit beyond your target, so they earn their money in overshoot scenarios. For a "follow the forward or a touch lower" view, that matters a lot (see the questions below).

Ranking (sized on 100m USD linear equivalent for 3-to-1 reward to risk, a loss budget of 166,667 USD; both are MacroTool's defaults and you can change either):

| # | Structure | Strikes | Net premium (% notional) | Notional | At 6.6338 at expiry |
|---|---|---|---|---|---|
| 1 | **1x2 spread** 25Δ/15Δ | long 6.6111 put, short 2× 6.5734 put | **−0.0253% (credit)**, you receive 253,440 USD | 1,000,000,000 USD (capped at 10× capital) | +253,440 USD (credit only). Open-ended loss below 6.5356 |
| 2 | **ERKO** 20Δ/10Δ | 6.5945 put, KO at 6.5447 (checked at expiry only) | 0.0127%, 127,129 USD | 1,000,000,000 USD (capped) | −127,129 USD. Max loss is the premium |
| 3 | **Seagull** 25Δ/15Δ + 25Δ wing | 6.6111 / 6.5734 puts, short 6.7233 call wing | zero cost | 583,118,364 USD | 0. Open-ended loss above 6.7233 |
| 4 | **1x1.5 spread** 25Δ/15Δ | 6.6111 / 1.5× 6.5734 | 0.0279%, 166,667 USD | 597,394,912 USD | −166,667 USD. Open-ended loss below 6.4978 |
| 5 | **1x2x1 butterfly** 20Δ/10Δ | 6.5945 / 2× 6.5447 / 6.4949 | 0.0291%, 166,667 USD | 573,111,399 USD | −166,667 USD. Max loss is the premium |
| 6 | **Vanilla** 40Δ put | 6.6477 | 0.3351%, 166,667 USD | 49,732,754 USD | −62,448 USD. Max loss is the premium |

Sizing flags:
- **ERKO:** its notional is capped at 10× capital, so it risks only 76% of the budget. At equal risk it still ranks #2.
- **Seagull:** its worst scenario loss is 1568% of the budget. At equal risk it would rank #6.

**Questions:**
1. **Do you need to make money if spot lands exactly at 6.6338?** Or, put another way, is the target aggressive enough, so that's roughly where it stops? A yes to either changes the top three to **1x2 spread 40Δ/20Δ, Seagull ATMF/25Δ + 25Δ wing, and 1x1.5 spread 40Δ/20Δ**. Those are closer-in constructions. If instead you think spot can easily carry on past the target and you want to participate, only the **40Δ vanilla** remains.
2. **What's your appetite for being short options?**
   - None: the top three become **ERKO, 1x2x1 butterfly and a Digital (~15% premium)**.
   - Only short if USDCNH falls: the seagull drops out and the 1x1.5 comes in.
   - Only short if it rises: the 1x2 drops out and the ERKO leads.

Note: the market data is an illustrative snapshot from 16 Sep 2026, not live prices.

**PM:** Why are your strikes so far from my target? I said forward or a touch lower.

**Claude:** It comes from two defaults you haven't set yet, combined with how MacroTool scores the scenarios.

**1. The default doesn't require a payout at the target.** Unless you say otherwise, MacroTool picks structures that "make money near the target and across the range of outcomes; some may not pay at the exact level." It doesn't force a payout at 6.6338.

**2. Overshoot scenarios carry the ranking.** No market regime matched this view, so MacroTool weights every scenario equally. That includes a half-σ overshoot beyond the target at each point in time, which is about 6.5953 at expiry. The structures that score best are the ones that pay most there. For the #1, the 1x2 spread, the biggest contributors are:
- overshoot at expiry: 23%
- overshoot halfway through: 9%
- target hit halfway through: 6%

That's why its strikes are at 6.6111 / 6.5734, and its best point (6.5734) is past even that overshoot level. The other structures in the top five lean on overshoot the same way.

So the strikes reflect MacroTool's defaults, not your view as you described it. "Forward or a touch lower" sounds to me like the target is roughly where the move stops and it has to pay there. MacroTool has already tested that answer: the top three become **1x2 spread 40Δ/20Δ, Seagull ATMF/25Δ + 25Δ wing, and 1x1.5 spread 40Δ/20Δ**, which are much closer-in strikes.

Shall I set it that way and re-run? Once you say it stops at the target, MacroTool also requires a payout there. If you'd rather keep some upside past the target, tell me and I'll set that instead. That leaves only the 40Δ vanilla.

**PM:** That seems arbitrary. Why would you dampen a reasonable target?

**Claude:** Nothing has been dampened. Your target is still 6.6338 and every structure is scored against it. The issue runs the other way: by default MacroTool doesn't just score your exact level, it scores a spread of outcomes around it, all weighted equally.

At expiry those outcomes are:
- **Falls short:** 6.6725, half a σ short of the target on your side
- **Target hit:** 6.6338
- **Overshoot:** 6.5953, half a σ beyond the target
- **No move** and **full reversal**
- The same set again at 2 weeks, a quarter of the way and halfway through

Under that weighting, the 1x2 25Δ/15Δ comes out top mostly because of what it makes if spot overshoots. It can do that cheaply, because the strikes it sells are beyond your target. What it gives up is the exact-target outcome: at expiry it pays nothing at 6.6338 and keeps only the 253,440 USD credit (on MacroTool's default 100m USD size).

So you've spotted something real. With your preferences unset, the ranking leans on outcomes past your level more than your view does. That's MacroTool's default for any view, not a judgement about your target. It's also why it flagged the "pay at the exact target" question as one that changes the top three here.

Answering that question anchors the structures to 6.6338: each one has to make money there, net of premium. MacroTool has already tested this, and the top three move to **1x2 spread 40Δ/20Δ, Seagull ATMF/25Δ + 25Δ wing, and 1x1.5 spread 40Δ/20Δ**, with strikes much closer to the forward.

Shall I set it to pay at the target and re-run, so you can see those strikes and premiums?

**PM:** Yes, set it to pay at the target and re-run. My loss needs to be capped at the premium, so no open-ended short legs. I'm not interested in barriers unless they're clearly cheaper for the same payout. Give me the premiums as % of notional.

> 🔧 `prepare_analysis` → **complete** (0.03 s) · notices: ILLUSTRATIVE_DATA  
> `{"context":{"context_id":"ctx-b13e2c32bc7b","version":2},"brief":"Set it to pay at the target. My loss needs to be capped at the premium, so no open-ended short legs. Not interested in barriers unless they're clearly cheaper for the same payout.","objectives":{"pay_at_target":true,"tail_constraint":…`

> 🔧 `compare_structures` → **complete** (2.12 s) · notices: ILLUSTRATIVE_DATA  
> `{"context":{"context_id":"ctx-b13e2c32bc7b","version":3},"engine_alternatives":6,"include_vanilla":true}`

**Claude:** Re-run with two settings: it has to pay at 6.6338, and no open-ended loss on either side. The 1x2, 1x1.5 and seagull all drop out for carrying tails. Everything left has a contractual max loss equal to the premium, 166,667 USD on MacroTool's default 100m USD size (still sized for 3-to-1).

| # | Structure | Strikes | Premium (% notional) | Breakeven | P&L at 6.6338 at expiry |
|---|---|---|---|---|---|
| 1 | **1x2x1 butterfly** 40Δ/20Δ/wing | long 6.6477, short 2× 6.5945, long 6.5412 (puts) | 0.1067% | 6.6406 / 6.5482 | +160,534 USD |
| 2 | **ERKO** 40Δ/20Δ | 6.6477 put, KO at 6.5945 (checked at expiry only) | 0.0729% | 6.6429 | +312,127 USD |
| 3 | **1x1 spread** 40Δ/20Δ | 6.6477 / 6.5945 puts | 0.1892% | 6.6351 | +17,962 USD |
| 4 | **Digital** ~30% | below 6.6372 | 30% of payout | — | +388,888 USD |
| 5 | **Vanilla ATMF** | 6.6671 put | 0.4595% | 6.6366 | +15,586 USD |

**Is the barrier clearly cheaper for the same payout?** On these numbers, yes. The ERKO and the 1x1 spread have the same strikes, 6.6477 and 6.5945, and both pay 0.21% of notional at the target. The ERKO costs 0.0729% against the spread's 0.1892%.

The catch is below 6.5945 at expiry:
- The ERKO knocks out and pays nothing.
- The 1x1 spread keeps paying its maximum.

MacroTool has the ERKO level with #1 ("the difference is too small to matter") and the 1x1 spread clearly behind. Because the ERKO is cheaper, it runs a larger notional for the same loss budget, which is why its P&L at the target is higher.

**The #1, the butterfly**, sells two puts, but the 6.5412 wing covers them, so your loss is capped at the premium. It peaks at 6.5945 and stops paying below 6.5412.

**One question that would still change this:** if you think spot can easily carry on past 6.6338 and you want to participate, only the ATMF vanilla remains. If 6.6338 is roughly where it stops, nothing changes. MacroTool has tested both answers.

Prices are from the illustrative 16 Sep 2026 snapshot, not live.

**PM:** Target is where it stops, I don't expect a big move past it. So between the butterfly and the ERKO, which one would you put on?

**Claude:** MacroTool scores the two as level ("the difference is too small to matter"), so the ranking doesn't make the choice for you. It comes down to the barrier. On MacroTool's default 100m USD size:

| | Butterfly 40Δ/20Δ/wing | ERKO 40Δ/20Δ |
|---|---|---|
| Premium | 0.1067% | 0.0729% |
| Notional for the same 166,667 USD max loss | 156,139,451 USD | 228,479,042 USD |
| Payout at target (% notional) | 0.21% | 0.21% |
| P&L at 6.6338 at expiry | +160,534 USD | +312,127 USD |
| P&L in the overshoot scenario at expiry (6.5953) | +1,073,356 USD | +1,647,859 USD |
| Past 6.5945 at expiry | Payout tapers to zero at 6.5412 | Nothing: knocks out at 6.5945 |

**The case for the ERKO:** it's cheaper for the same payout at the target, and that is the test you set for a barrier. If 6.6338 really is where it stops, you're paid more per dollar of premium.

**The case for the butterfly:** it has no cliff. The ERKO's knock-out at 6.5945 sits right next to MacroTool's overshoot scenario at expiry (6.5953). That scenario is also where most of its score comes from (38%). A small extra move takes the ERKO from its best outcome to zero. The butterfly peaks at the same 6.5945 and keeps paying, with the payout tapering, down to 6.5412. It's also all vanilla legs, so there's no barrier to mark.

**My read:** if you're confident in "it stops there" and happy with a cliff about 0.6% past your target, the ERKO passes your own test. If you want room for being slightly wrong on the downside, the butterfly does that for the extra premium. That's a judgement on what MacroTool returned, not a MacroTool recommendation.

"Target is where it stops" is already how MacroTool treats it, so nothing needed re-running. Want me to price either as a ticket with the full leg breakdown?

*PM message limit (6) reached*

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
    "compare_structures"
  ],
  "questions_returned": [
    "q-view"
  ],
  "answers_sent": false,
  "compared": true,
  "priced": false,
  "assessed": false,
  "follow_up_sent": true,
  "tool_errors": 0,
  "statuses": [
    "needs_input",
    "needs_input",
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
| host | 12 | 36 | 9417 | 88324 | 508711 | 0.7318 |
| pm | 5 | 15208 | 1197 | 0 | 0 | 0.0424 |
