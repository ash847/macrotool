# 015-btcusd-min-70k-mar27 · live PM conversation

> **LIVE CONVERSATION: a real PM talking to Claude with the MacroTool v2 connector. No simulated PM, no scenario file.**

Private layer `pl-9fe153c96781-placeholder` · host `claude-opus-5-5` · PM `human PM (Vincent)` · 1652.7 s

**PM:** I think BTC will rise to min 70k by the end of March   what are the best implementations. No tail pls

> 🔧 `prepare_analysis` → **complete** (3.57 s) · notices: ILLUSTRATIVE_DATA  
> `{"brief":"I think BTC will rise to min 70k by the end of March what are the best implementations. No tail pls","view_change":{"pair":"BTCUSD","target":{"kind":"level","level":70000},"expiry":"2027-03-31","stated_direction":"base_higher"},"objectives":{"tail_constraint":"both"}}`

> 🔧 `compare_structures` → **complete** (12.95 s) · notices: ILLUSTRATIVE_DATA, NARROW_CHOICE  
> `{"context":{"context_id":"ctx-b5e0602874b1","version":1},"engine_alternatives":10,"include_vanilla":true}`

**Claude:** The comparison is priced; I'm pulling the ranking and key numbers out of a large result file now.

**Claude:** **My pick is the 63,550 call (15Δ), expiring 31 Mar 2027.** "Min 70k" suggests BTC could go higher, and this call pays at 70k and keeps gaining above it. If your view is only "at or above 70k", the 67,664 digital pays more at the target.

⚠️ **These are not live prices.** MacroTool used an illustrative 16 Sep 2026 snapshot: spot 43,682, forward 43,870, ATM vol 66.9%. Re-price before trading, because strikes, premiums and possibly the ranking will change.

The most you can lose on any of these is the premium, whichever way BTC goes.

| MacroTool rank | Structure | Premium (% of USD notional) | Breakeven | Reward:risk at 70k | Above 70k |
|---|---|---|---|---|---|
| 1 | Digital 77,298 | 2.8256% | n/a | **-1 (loses all premium)** | Pays only above 77,298 |
| **2** | **Call 63,550 (15Δ)** | 1.4455% | 64,468 | 6.02 | Uncapped |
| 3 | Digital 67,664 | 6.4557% | n/a | **15.02** | Fixed BTC payout |
| 4 | Call 59,714 (20Δ) | 2.1841% | 61,018 | 6.89 | Uncapped |
| 9 | Call spread 59,714 / 69,015 | 1.2276% | 60,447 | 11.69 | Capped |

- **Why not #1:** the 77,298 digital ranks first on scenarios where BTC overshoots or moves early. If BTC finishes at exactly 70k, it pays nothing.
- **63,550 call:** it benefits most from an early or large move. If BTC finishes at 58,757, you lose the whole premium.
- **67,664 digital:** it is all or nothing. Finishing just below the strike loses the full premium.
- **59,714 / 69,015 call spread:** this suits you if you think the move stops around 70k. It gives up everything above 69,015.

**What "no tail" ruled out:** 1x2 spreads, 1x1.5 spreads and seagulls. I took it to mean no open-ended loss in either direction.

**Sizing:** on MacroTool's default 100,000,000 USD linear-equivalent size, the 63,550 call costs 19,853,953 USD and makes 119,562,377 USD net at 70k. Send me your own size or loss budget and I'll rescale it.

If BTC reaches 70k, do you want to keep participating above it, or is 70k roughly where the move ends?

**PM:** It could overshoot but I mostly want to maximise my p&l if we hit around 70k at expiry. i also want to be in a position to moentise early

> 🔧 `prepare_analysis` → **complete** (2.99 s) · notices: ILLUSTRATIVE_DATA  
> `{"context":{"context_id":"ctx-b5e0602874b1","version":1},"brief":"It could overshoot but I mostly want to maximise my p&l if we hit around 70k at expiry. i also want to be in a position to monetise early","objectives":{"pay_at_target":true,"trade_management":"May monetise early"}}`

> 🔧 `compare_structures` → **complete** (14.56 s) · notices: ILLUSTRATIVE_DATA, NARROW_CHOICE  
> `{"context":{"context_id":"ctx-b5e0602874b1","version":2},"engine_alternatives":10,"include_vanilla":true,"candidates":[{"grammar":"digital 65000","label":"Digital 65,000"},{"grammar":"1x1 63550 / 70000","label":"Call spread 63,550 / 70,000"}]}`

**Claude:** **I'd switch to the 67,664 digital (31 Mar 2027).** It makes the most in dollars if BTC finishes at 70k, and you can still take good profits early. MacroTool now ranks it #2, close behind the 63,550 call. I put it first because the 70k finish is your main goal.

These prices still come from the illustrative 16 Sep 2026 snapshot (spot 43,682), so re-price before trading.

P&L in USD millions, net of premium:

| | **Digital 67,664** | Digital 65,000 | Call 63,550 |
|---|---|---|---|
| Max loss (premium) | 19.9 | 19.9 | 19.9 |
| **70k at expiry** | **298.3** | 236.5 | 119.6 |
| 83,394 at expiry | 359.2 | 285.6 | **409.1** |
| 70k after two weeks | 173.0 | 147.4 | **256.7** |
| 70k at halfway | 172.4 | 150.6 | **214.4** |
| 55,297 at halfway | **42.1** | 41.0 | 26.7 |
| Spot unchanged at halfway | -9.8 | **-8.6** | -15.4 |

- **Early exit:** the digital does better on a partial rally and loses less if BTC stalls. The call does better if BTC reaches 70k early.
- **Overshoot:** the digital pays a fixed BTC amount, so its USD value still rises above 70k, but more slowly than the call.
- **Main risk:** the digital is all or nothing. A finish just below 67,664 loses the full premium, and its value can swing sharply near the strike close to expiry. Digitals can also be costly to unwind, so ask dealers for a two-way price.

**If "around 70k" includes 65–67k,** choose the 65,000 digital. You give up some profit at 70k for a strike further below your target.

**What I'd leave out:**
- **63,550 / 70,000 call spread:** its reward:risk at 70k is slightly higher (15.17 vs 15.02). However, MacroTool's size cap limits it to 138.5m at 70k, and it makes only 80.0m if BTC is there at halfway.
- **56,747 / 69,015 / 81,283 butterfly:** it makes 240.8m at 70k at expiry, but only 61.2m at halfway. It also loses its full premium at 83,394, so it suits neither an early exit nor an overshoot.

Would a finish at 65–67k count as being right, or are you comfortable needing 67,664?

**PM:** hang on what size have you assumed? all those numbers look v big. I only want to risk 1 mio$ and why did you not include the call spd in your comparison?

> 🔧 `prepare_analysis` → **complete** (2.55 s) · notices: ILLUSTRATIVE_DATA  
> `{"context":{"context_id":"ctx-b5e0602874b1","version":2},"brief":"I only want to risk 1 mio$","risk":{"loss_budget":{"amount":1000000,"currency":"USD"}}}`

> 🔧 `compare_structures` → **complete** (14.11 s) · notices: ILLUSTRATIVE_DATA, NARROW_CHOICE  
> `{"context":{"context_id":"ctx-b5e0602874b1","version":3},"engine_alternatives":10,"include_vanilla":true,"candidates":[{"grammar":"digital 65000","label":"Digital 65,000"},{"grammar":"1x1 63550 / 70000","label":"Call spread 63,550 / 70,000"},{"grammar":"1x1 60000 / 70000","label":"Call spread 60,000…`

**Claude:** You're right on both counts.

- **Size:** you hadn't given one, so I used MacroTool's default: 100m USD linear-equivalent, or about 19.9m USD at risk per trade. I should have put that next to the table.
- **Call spread:** I left it out of the table and dismissed it mainly because of its smaller P&L. That was wrong: a size cap meant it was risking only 9.1m, against 19.9m for the others.

**At 1m USD risk each, the 63,550 / 70,000 call spread is now my pick over the digital.** These are USD millions, net of premium, still on the illustrative 16 Sep 2026 snapshot (spot 43,682):

| | **Call spread 63,550 / 70,000** | Call spread 60,000 / 70,000 | Digital 67,664 | Call 63,550 |
|---|---|---|---|---|
| Max loss (premium) | 1.0 | 1.0 | 1.0 | 1.0 |
| BTC notional | 2,508 | 1,333 | 229 | 1,089 |
| Breakeven at expiry | 63,949 | 60,750 | Needs to finish above 67,664 | 64,468 |
| **70k at expiry** | **15.2** | 12.3 | 15.0 | 6.0 |
| 83,394 at expiry | 15.2 | 12.3 | 18.1 | **20.6** |
| 70k after two weeks | 8.3 | 7.0 | 8.7 | **12.9** |
| 70k at halfway | 8.8 | 7.6 | 8.7 | **10.8** |
| 55,297 at halfway | 2.0 | **2.2** | 2.1 | 1.3 |
| Spot unchanged at halfway | -0.7 | -0.6 | **-0.5** | -0.8 |

- **Why the spread:** it matches the digital at 70k and for early exits, but its payoff builds gradually from 63,550. A finish at 65–67k still makes money, while the digital loses everything. Two vanilla legs should also be easier to unwind.
- **What you give up:** all gains above 70k. If BTC gets there early, you'd capture only part of the maximum.
- **Execution:** 2,508 BTC per leg is large for a 1m premium, so bid/offer could take a real share of the profit. Get a two-way quote on the package. The 60,000 / 70,000 spread needs about half the notional and breaks even lower.

MacroTool's overall ranking puts the outright calls (10Δ, then 15Δ) first, the digital third and this spread fifth. It gives weight to overshoots and early moves, while I'm prioritising your 70k finish. A 59,714 / 69,015 / 78,316 butterfly makes more at 70k (20.1m), but only 4.0m if BTC is there at halfway, and it loses the full premium at 83,394.

**PM:** I am a bit confused you have added slightly different call spreads from the initial ones

**Claude:** Sorry, I changed the strikes without telling you. The spreads came from two sources:

- **MacroTool's pick:** 59,714 / 69,015, the one in my first table. It sets strikes by delta (20Δ / 10Δ), hence the odd numbers and a short strike just below your target.
- **My additions:** 63,550 / 70,000 and 60,000 / 70,000. I put the short strike at your 70k target, so you keep the gains right up to it. 63,550 is the strike of the 15Δ call we'd already discussed, and 60,000 is simply a round-number version of MacroTool's spread.

Here they are side by side at 1m USD risk, in USD millions net of premium (same illustrative prices):

| | 59,714 / 69,015 (original) | 60,000 / 70,000 | **63,550 / 70,000** |
|---|---|---|---|
| BTC notional per leg | 1,364 | 1,333 | 2,508 |
| Breakeven at expiry | 60,447 | 60,750 | 63,949 |
| **70k or higher at expiry** | 11.7 | 12.3 | **15.2** |
| 70k at halfway | 7.3 | 7.6 | **8.8** |
| 55,297 at halfway | **2.2** | **2.2** | 2.0 |

The first two are effectively the same trade, so **you can ignore the original**. The real choice is between the other two:

- **63,550 / 70,000** makes the most at 70k, but needs BTC to finish higher before it pays, and has a much larger notional to execute.
- **60,000 / 70,000** makes less at 70k, but breaks even about 3,200 lower and needs about half the notional.

I'd still choose **63,550 / 70,000**, because your priority is P&L at around 70k. If the dealer's bid/offer on that size is too wide, use 60,000 / 70,000.

**PM:** ok  show me the top 10 structures given by macro tool make sure you include strikes and delta and notional and I would also like to know what the top driver is

**Claude:** **The top driver is the same for all ten: BTC moving up.** MacroTool calls the move the "main support" for every structure; time decay, implied vol and adverse moves "barely matter" to the ranking. What differs is which upside scenario helps most, shown in the last column.

These are MacroTool's own structures only, without the strikes I added. Each risks 1m USD of premium and expires 31 Mar 2027. Prices are still from the illustrative 16 Sep 2026 snapshot (spot 43,682).

| # | Structure | Strike(s) | Delta | Notional (BTC) | Notional (USD) | Net P&L at 70k, expiry | Top driver |
|---|---|---|---|---|---|---|---|
| 1 | Call | 69,015 | 10Δ | 1,751 | 120.8m | 0.7m | Overshoot, halfway |
| 2 | Call | 63,550 | 15Δ | 1,089 | 69.2m | 6.0m | Overshoot, halfway |
| 3 | Digital call | 67,664 | n/a* | 229 | 15.5m | **15.0m** | 70k hit at expiry |
| 4 | Call | 59,714 | 20Δ | 767 | 45.8m | 6.9m | Overshoot, halfway |
| 5 | Call | 56,747 | 25Δ | 577 | 32.7m | 6.6m | Overshoot, halfway |
| 6 | Call spread | 59,714 / 69,015 | 20Δ / 10Δ | 1,364 per leg | 81.5m / 94.1m | 11.7m | 70k hit at expiry |
| 7 | Digital call | 62,767 | n/a* | 153 | 9.6m | 9.7m | 70k hit at expiry |
| 8 | Call | 54,288 | 30Δ | 452 | 24.5m | 6.1m | Overshoot, halfway |
| 9 | Call spread | 56,747 / 69,015 | 25Δ / 10Δ | 860 per leg | 48.8m / 59.4m | 9.6m | 70k hit at expiry |
| 10 | Digital call | 59,556 | n/a* | 114 | 6.8m | 7.0m | 70k hit at expiry |

*MacroTool doesn't return a delta for digitals. "Overshoot, halfway" means BTC at 79,226 halfway to expiry.

- **Calls rank high because of overshoots.** The #1 call makes only 0.7m if BTC finishes at 70k, so it doesn't fit your main goal.
- **Digitals and call spreads are driven by your scenario,** a 70k finish. Among MacroTool's own ten, the 67,664 digital makes the most there.
- **My 63,550 / 70,000 spread** (15Δ / 9.2Δ, 2,508 BTC per leg) would sit between #4 and #5. It makes 15.2m at 70k, and its top driver is also 70k at expiry. It remains my pick for your view.

The list has only three types because "no tail" and "must pay at 70k" rule out most of the others.

**PM:** ok good does it not give you the % price for the digital? and pls give me the r:r at expiry as well

**Claude:** Yes, it does; I should have included it. The table now has the premium and the reward:risk (R:R) at expiry if BTC finishes at 70k, net of premium. The prices are still illustrative (16 Sep 2026 snapshot).

| # | Structure | Strike(s) | Delta | Premium (% of USD notional) | R:R at 70k, expiry |
|---|---|---|---|---|---|
| 1 | Call | 69,015 | 10Δ | 0.8276% | 0.72 |
| 2 | Call | 63,550 | 15Δ | 1.4455% | 6.02 |
| 3 | **Digital call** | 67,664 | n/a | **6.4557%** (~10% of BTC payout) | **15.02** |
| 4 | Call | 59,714 | 20Δ | 2.1841% | 6.89 |
| 5 | Call | 56,747 | 25Δ | 3.0548% | 6.65 |
| 6 | Call spread | 59,714 / 69,015 | 20Δ / 10Δ | 1.2276% | 11.69 |
| 7 | **Digital call** | 62,767 | n/a | **10.439%** (~15% of BTC payout) | 9.68 |
| 8 | Call | 54,288 | 30Δ | 4.0773% | 6.1 |
| 9 | Call spread | 56,747 / 69,015 | 25Δ / 10Δ | 2.0483% | 9.55 |
| 10 | **Digital call** | 59,556 | n/a | **14.6691%** (~20% of BTC payout) | 7.01 |
| Mine | Call spread | 63,550 / 70,000 | 15Δ / 9.2Δ | 0.6275% | **15.17** |

**Why the digitals have two percentages:** these digitals pay a fixed amount of BTC. MacroTool builds them to cost about 10%, 15% or 20% of that payout, but reports the premium against USD notional (BTC notional × strike). Because the strikes are well above spot, the second percentage is lower. It's the same premium either way.

**When you ask for a quote,** specify a BTC payout and ask for the price as a % of payout. For the 67,664 digital, compare it with roughly 10%, not 6.46%. A digital that pays USD is a different product with a different price.

**Reading the R:R:** 15.02 means you make about 15 times your premium if BTC finishes at 70k. It isn't a probability, and it ignores bid/offer.

**PM:** and now you have removed the top driver....come on add it again

**Claude:** Here is everything in one table: 1m USD premium at risk per structure, expiry 31 Mar 2027, still on the illustrative 16 Sep 2026 snapshot (spot 43,682).

| # | Structure | Strike(s) | Delta | Notional (BTC) | Notional (USD) | Premium (% of USD notional) | Net P&L at 70k, expiry | R:R at 70k, expiry | Top driver |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Call | 69,015 | 10Δ | 1,751 | 120.8m | 0.8276% | 0.7m | 0.72 | Overshoot, halfway |
| 2 | Call | 63,550 | 15Δ | 1,089 | 69.2m | 1.4455% | 6.0m | 6.02 | Overshoot, halfway |
| 3 | Digital call | 67,664 | n/a | 229 | 15.5m | 6.4557% (~10% of BTC payout) | 15.0m | 15.02 | 70k hit at expiry |
| 4 | Call | 59,714 | 20Δ | 767 | 45.8m | 2.1841% | 6.9m | 6.89 | Overshoot, halfway |
| 5 | Call | 56,747 | 25Δ | 577 | 32.7m | 3.0548% | 6.6m | 6.65 | Overshoot, halfway |
| 6 | Call spread | 59,714 / 69,015 | 20Δ / 10Δ | 1,364 per leg | 81.5m / 94.1m | 1.2276% | 11.7m | 11.69 | 70k hit at expiry |
| 7 | Digital call | 62,767 | n/a | 153 | 9.6m | 10.439% (~15% of BTC payout) | 9.7m | 9.68 | 70k hit at expiry |
| 8 | Call | 54,288 | 30Δ | 452 | 24.5m | 4.0773% | 6.1m | 6.1 | Overshoot, halfway |
| 9 | Call spread | 56,747 / 69,015 | 25Δ / 10Δ | 860 per leg | 48.8m / 59.4m | 2.0483% | 9.6m | 9.55 | 70k hit at expiry |
| 10 | Digital call | 59,556 | n/a | 114 | 6.8m | 14.6691% (~20% of BTC payout) | 7.0m | 7.01 | 70k hit at expiry |
| My addition | Call spread | 63,550 / 70,000 | 15Δ / 9.2Δ | 2,508 per leg | 159.4m / 175.5m | 0.6275% | **15.2m** | **15.17** | 70k hit at expiry |

- **Top driver** is the scenario that helps each structure's ranking most. "Overshoot, halfway" means BTC at 79,226 halfway to expiry.
- **Delta** isn't returned by MacroTool for digitals.

**PM:** why is your addition not ranked?

**Claude:** It is ranked: **MacroTool put it 5th of 16** in the run that included my additions. I labelled it "My addition" because you asked for MacroTool's own top 10, but I should have shown its rank. In the table above, it belongs between #4 (the 59,714 call) and #5 (the 56,747 call).

**Why it's only 5th with the best R:R in the table:** MacroTool doesn't rank on R:R at 70k. It scores P&L across many scenarios, with a lot of weight on BTC moving early or overshooting. The spread's gains are capped at 70k, so it scores lower there:

| Net P&L, 1m USD risk | 70k at expiry | 70k at halfway | 83,394 at expiry |
|---|---|---|---|
| Call 69,015 (ranked 1st) | 0.7m | **12.1m** | **24.2m** |
| Call spread 63,550 / 70,000 (ranked 5th) | **15.2m** | 8.8m | 15.2m |

**Why I still prefer it:** you said your main goal is P&L around 70k at expiry, and that is where it does best. If overshooting or an early move matters more to you, MacroTool's order is the better guide, and the 63,550 call (ranked 2nd) is a good middle ground: 6.0m at 70k at expiry, 10.8m at halfway and 20.6m at 83,394.

**PM:** just add it as it rigthful place and put in bold or whatever so tyhat I know it s your addition

**Claude:** Here it is in its place at #5, in bold. Same basis as before: 1m USD premium at risk per structure, expiry 31 Mar 2027, illustrative 16 Sep 2026 snapshot (spot 43,682).

| # | Structure | Strike(s) | Delta | Notional (BTC) | Notional (USD) | Premium (% of USD notional) | Net P&L at 70k, expiry | R:R at 70k, expiry | Top driver |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Call | 69,015 | 10Δ | 1,751 | 120.8m | 0.8276% | 0.7m | 0.72 | Overshoot, halfway |
| 2 | Call | 63,550 | 15Δ | 1,089 | 69.2m | 1.4455% | 6.0m | 6.02 | Overshoot, halfway |
| 3 | Digital call | 67,664 | n/a | 229 | 15.5m | 6.4557% (~10% of BTC payout) | 15.0m | 15.02 | 70k hit at expiry |
| 4 | Call | 59,714 | 20Δ | 767 | 45.8m | 2.1841% | 6.9m | 6.89 | Overshoot, halfway |
| **5** | **Call spread (my addition)** | **63,550 / 70,000** | **15Δ / 9.2Δ** | **2,508 per leg** | **159.4m / 175.5m** | **0.6275%** | **15.2m** | **15.17** | **70k hit at expiry** |
| 6 | Call | 56,747 | 25Δ | 577 | 32.7m | 3.0548% | 6.6m | 6.65 | Overshoot, halfway |
| 7 | Call spread | 59,714 / 69,015 | 20Δ / 10Δ | 1,364 per leg | 81.5m / 94.1m | 1.2276% | 11.7m | 11.69 | 70k hit at expiry |
| 8 | Digital call | 62,767 | n/a | 153 | 9.6m | 10.439% (~15% of BTC payout) | 9.7m | 9.68 | 70k hit at expiry |
| 9 | Call | 54,288 | 30Δ | 452 | 24.5m | 4.0773% | 6.1m | 6.1 | Overshoot, halfway |
| 10 | Call spread | 56,747 / 69,015 | 25Δ / 10Δ | 860 per leg | 48.8m / 59.4m | 2.0483% | 9.6m | 9.55 | 70k hit at expiry |
| 11 | Digital call | 59,556 | n/a | 114 | 6.8m | 14.6691% (~20% of BTC payout) | 7.0m | 7.01 | 70k hit at expiry |

The numbering covers only the structures shown. I left out the other three I had tested (the 65,000 digital and the 60,000 / 70,000 and 55,000 / 70,000 call spreads); the order is unchanged.

**PM:** ok thanks so if I think there is a decent chaance we overshoot halfway I should go for the vanillas is that right?

**Claude:** Yes, broadly, **provided you'd take profit when it overshoots, or expect BTC to stay well above 70k.** In that case I'd choose the **63,550 call (15Δ)**.

Net P&L in USD millions, for 1m USD at risk (same illustrative snapshot):

| | Call 69,015 (10Δ) | **Call 63,550 (15Δ)** | Call 59,714 (20Δ) | Digital 67,664 | Call spread 63,550 / 70,000 |
|---|---|---|---|---|---|
| 61,849 at halfway | 4.3 | 4.7 | 4.6 | 4.8 | **5.4** |
| 70k at halfway | **12.1** | 10.8 | 9.4 | 8.7 | 8.8 |
| **79,226 at halfway (overshoot)** | **24.1** | 19.2 | 15.6 | 13.1 | 11.3 |
| 70k at expiry | 0.7 | 6.0 | 6.9 | 15.0 | **15.2** |
| 83,394 at expiry | **24.2** | 20.6 | 17.2 | 18.1 | 15.2 |

- **Why the 15Δ call:** it makes 19.2m in the overshoot against 11.3m for the spread, and still makes 6.0m if BTC finishes at 70k. The 10Δ call makes more in the overshoot, but almost nothing at 70k at expiry.
- **What it costs you:** if BTC overshoots, you hold on, and it drifts back to 70k by expiry, the call ends at 6.0m against 15.2m for the spread. You need to be disciplined about taking profit.
- **When the spread still wins:** if BTC falls short of 70k at halfway, or finishes around 70k at expiry.

**If you believe in both outcomes,** you could split the 1m: half in the 63,550 call and half in the 63,550 / 70,000 spread. That is the same as owning the call and selling the 70,000 call on only part of the position. Your maximum loss is still the premium, and part of the position stays uncapped above 70k.

Which is more likely in your view: an early overshoot where you'd take profit, or a finish around 70k?

**PM:** I think early overshoot is a 30% probability

**Claude:** **At 30%, I'd keep the 63,550 / 70,000 call spread as the main position, as long as you think a finish around 70k is at least as likely as the overshoot.**

Net P&L in USD millions, for 1m USD at risk:

| | Call 63,550 | Call spread 63,550 / 70,000 | Better by more |
|---|---|---|---|
| Early overshoot (79,226 at halfway, profit taken) | **19.2** | 11.3 | Call |
| Finish at 70k | 6.0 | **15.2** | Spread, by a wider margin |
| Finish at 83,394 | **20.6** | 15.2 | Call |
| Finish below 63,550 | -1.0 | -1.0 | Same |

The spread's advantage at 70k is bigger than the call's advantage in the overshoot. So at equal odds the spread comes out ahead, and the decision depends on how you divide the other 70%:

- **30% or more on a finish around 70k:** choose the spread.
- **Mostly on BTC falling short, with little on 70k:** the overshoot becomes your main way to win, so choose the call.
- **A meaningful chance of finishing well above 70k:** this also favours the call.

If you want to keep some of that 30% upside, you could put most of the premium in the spread and a smaller part in the 63,550 call. The total loss is still capped at 1m.

**Check the 30% itself.** With spot at 43,682 in this snapshot, 79,226 by halfway is a very large move, and 30% is probably well above what option prices imply. MacroTool doesn't give that probability, so this is my judgement. If you only mean "somewhat above 70k", the call's advantage is smaller: 10.8m against 8.8m with BTC at 70k at halfway.

How would you split the other 70% between finishing around 70k, finishing well above it, and falling short?

**PM:** ok thks

**Claude:** You're welcome. In short: the **63,550 / 70,000 call spread** as the main position, with a smaller part of the 1m in the **63,550 call** if you want to keep some of the overshoot.

Before you trade:

1. **Re-price on live levels.** All these numbers come from a 16 Sep 2026 illustrative snapshot with spot at 43,682. If BTC is trading somewhere else, the strikes and possibly the choice of structure will change.
2. **Get a two-way quote on the spread as a package.** At 2,508 BTC per leg for a 1m premium, bid/offer matters. If it's too wide, 60,000 / 70,000 needs about half the notional.
3. **Set your profit-taking level now,** especially for the call, since its advantage depends on selling into an overshoot.

If you send me live dealer quotes, I can compare them with MacroTool's prices, but the gap will partly reflect how old the snapshot is.

## Facts

```json
{
  "invoked_macrotool": true,
  "tool_sequence": [
    "prepare_analysis",
    "compare_structures",
    "prepare_analysis",
    "compare_structures",
    "prepare_analysis",
    "compare_structures"
  ],
  "questions_returned": [],
  "answers_sent": false,
  "compared": true,
  "priced": false,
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
| host | 27 | 76 | 18502 | 90557 | 2993652 |  |
