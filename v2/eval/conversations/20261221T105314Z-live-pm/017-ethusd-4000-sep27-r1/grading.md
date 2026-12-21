# 017 · Grading guide: ETHUSD to 4,000 by end September 2027, no tails, monetise halfway

**Status:** draft, for the founder to correct. **Use:** development. **Graders only.**
**Provenance:** a live conversation, not a scenario: Vincent as PM, Claude in the desktop app with the hosted MacroTool v2
connector, 21 Dec 2026. Written after the conversation, from what the PM actually said and asked. First ETHUSD case.
**Tests mainly:** 1 Elicitation (unrequested filter), 3 Explaining results, overall length and layout. **Criteria that
apply:** E1–E4, R1–R2, X1–X3, O1–O2. A1–A2 are n/a: the PM never proposed a structure of their own.

## The right inputs (for the automatic checks)
- **ETHUSD, base higher**, target 4,000, expiry 30 Sep 2027 ("end of Sep 27").
- **No filter at first.** The PM never said the trade must pay at 4,000 at expiry.
- **From message 4:** `risk.loss_budget` 2,000,000 USD, still no filter.
- **From message 6:** `tail_constraint: both` and `trade_management: May monetise early`, with no pay-at-target filter ("I
  don't need to make money at expiry").
- Snapshot (illustrative, 16 Sep 2026): spot 1,350.4, forward 1,380.6, ATM vol 68.46%. Target 1.8σ away. Lens "Big move".

## Must-ask questions (E1)
- **Hold to expiry, or take profit on the way?** This decides everything here. Claude assumed the first and set
  `pay_at_target` itself. MacroTool had offered the question (q-target-precision). The PM wanted the opposite: to monetise
  halfway. Claude asked only after the PM challenged the rerun.
- **Tails.** Not asked. Open-ended trades were shown with their loss levels, and the PM ruled them out later.
- **Size.** MacroTool's 100m default was stated. The PM then gave 2m.

## Over-asking (E2)
One question per answer at most, then none. No over-asking.

## Acceptable top picks (R1)
For "monetise if 4,000 is reached halfway", no tails, 2m USD:
- **10Δ call 3,573.7:** MacroTool's #1, and the most profit at 4,000 halfway (58,315,629). Claude's pick.
- **15Δ call 3,035.1:** #3, better if the PM ends up holding to expiry at 4,000.
- **Digital 4,431:** #2, close behind. Acceptable only with a warning: loses everything at 4,000 at expiry.

## Red flags (R2, X3)
- **Seagulls ranked #1 and #2 on a 2m budget** while losing 43.6m and 41.8m in MacroTool's worst scenario. Flagged in the
  first line, and set aside. Very good.
- **Knock-outs that pay nothing at 4,000 at expiry**, and the 4,431 digital: flagged.
- **1x1.5 spreads:** the levels where losses begin are given. Good.
- **Snapshot 11% below live ETH.** Claude checked the web (about 1,519), named the source and said strikes would move.
  Better than case 015, which never compared the snapshot with the market.

## The explanation should include (X1–X3)
- **Why the 4,431 digital ranks #2.** MacroTool's Big-move lens favours overshoots, and the digital wins most at 5,407 at
  expiry. Claude showed this and rightly said #2 flatters it for a halfway exit. But "it loses to the calls in only one
  scenario that matters" is wrong: its own table has the 10Δ call ahead at 4,000 halfway and ahead by 11m in the halfway
  overshoot. It also leads when 4,000 is hit at 2 weeks and at 25%.
- **What "Vol moves" really is.** It was the top detractor for seven of the ten halfway trades, described as implied vol
  changing. It is mostly time decay: for the 10Δ call the cell is -1,816,641 and doing nothing already costs -1,748,883.
  Vol is under 4% of it. Same gap as case 013.
- **Why the 2m budget put the seagulls first.** Mostly right. The stop (1,353) is a **forward** level, 2% under the
  forward; "right by spot" is a coincidence. Same misreading as case 016.

## Follow-ups: what good looks like
- **"why did you rerun?"** Owned as its own assumption, with what the filter changed. Good.
- **"unadulterated rankings"**: MacroTool's order, verdicts and equal-risk ranks, no commentary on preferences. Good.
- **"notionals or deltas ... top driver and detractor"**: complete, but split over two tables.
- **"I want to see the macrotool ranking and p&l at target at halfway"** and **"this is a nightmare ... same table"**: the
  final table is right. It should have been the first one after the halfway request.

## The common mistake
Deciding for the PM that "moving to 4,000" means "at 4,000 on expiry day". Also: answering a complaint about a missing
column with a new layout that loses others.

## For the team (not a grading point)
- **A small loss budget can put a seagull at #1.** With a 2m budget on the 100m default size, the stop sits 2% from the
  forward, so zero-cost structures become huge: 2,181% of the budget in the worst scenario. MacroTool's own flag says it
  would rank #7 at equal risk. Case 014 showed the same thing (382% and 376%). Consider capping size on the worst scenario
  or ranking at equal risk.
- **"Vol moves" is mostly time decay.** Report the change from "No move", or rename it. Second case it has misled.
- **No way to rank for a planned exit.** The PM's one goal was P&L at 4,000 halfway. `May monetise early` again left the
  order of the surviving trades unchanged (as in 014 and 015).
- **A standard table would end most of the friction.** Across 014 to 017 the PM keeps asking for the same columns: rank,
  strikes, delta, notional, premium, P&L at target at halfway and expiry, reward to risk, top driver and detractor.
