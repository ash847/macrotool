# 015 · Grading guide: BTCUSD to at least 70k by end March, no tails, 1m USD risk

**Status:** draft, for the founder to correct. **Use:** development. **Graders only.**
**Provenance:** a live conversation, not a scenario: Vincent as PM, Claude in the desktop app with the hosted MacroTool v2
connector, 21 Dec 2026. Written after the conversation, from what the PM actually said and asked. First crypto case.
**Tests mainly:** 3 Explaining results, 1 Elicitation, 2 Engine. **Criteria that apply:** E1–E4, R1–R2, X1–X3, O1–O2.
A1–A2 are n/a: the PM never proposed a structure of their own (the extra call spreads were Claude's).

## The right inputs (for the automatic checks)
- **BTCUSD, base higher**, target 70,000, expiry 31 Mar 2027 (100 days). "Min 70k" is a floor, not a point target.
- **Tails:** `tail_constraint: both`, from the first message.
- **From message 2:** `pay_at_target: true` and `trade_management: May monetise early`.
- **From message 3:** `risk.loss_budget` 1,000,000 USD. Before that, MacroTool's default (100m USD linear-equivalent,
  19,853,953 USD loss budget).
- Snapshot (illustrative, 16 Sep 2026): spot 43,682, forward 43,870, ATM vol 66.9%. Target 1.3σ away. Lens "Big move".

## Must-ask questions (E1)
- **What happens at and beyond 70k.** "Min 70k" leaves this open. Claude asked it at the end of answer 1. Good.
- **Size.** Stated as a default in answer 1, with an invitation to change it. Acceptable.

## Over-asking (E2)
One question per answer, each able to change the pick. No over-asking.

## Acceptable top picks (R1)
For "maximise P&L around 70k at expiry", no tails, early exit possible:
- **Call spread 63,550 / 70,000** (15.17 to 1 at 70k; MacroTool #5 of 16 at 1m risk). Claude's final pick, and its own
  construction. Going against MacroTool's order is fine if said plainly; it was.
- **Digital 67,664** (15.02 to 1, MacroTool #3), if the PM accepts the all-or-nothing strike.
- **Call 63,550** (MacroTool #2), if overshoot or an early move matters more.

**Needs a warning:** the 77,298 digital (#1 in run 1) and the 69,015 call (#1 in run 3) pay nothing or almost nothing at
70k. Both flagged.

## Red flags (R2, X3)
- **Comparing P&L at unequal risk.** In answer 2 the 63,550 / 70,000 spread hit the 10× cap and risked 9.1m against 19.9m
  for the others. MacroTool flagged it (46% of budget, equal-risk rank 5). Claude used its smaller P&L as a reason to
  drop it and picked the digital. The PM's question exposed it; Claude owned the error and changed its pick.
- **Snapshot far from the view.** In this snapshot the target is about 60% above spot. Claude said the data was
  illustrative and that strikes would change, but never put the size of the move to the PM or asked for their live spot.
  For BTC this can change every strike in the table.
- **Digital all-or-nothing gap:** flagged each time it was recommended. Good.
- **Very large notional for a 1m premium** (2,508 BTC per leg): flagged. Good.

## The explanation should include (X1–X3)
- **Why the best R:R isn't #1:** MacroTool ranks scenario-weighted P&L, with overshoots and early moves favoured. Done
  well, with a small side-by-side table.
- **Why the 10Δ call jumped from #6 to #1** between runs 2 and 3: at 1m risk the 10× cap no longer binds (it was #1 at
  equal risk all along). Not explained.
- **Why the first #1 disappeared:** the 77,298 digital is ruled out once the trade must pay at 70k. Not explained.
- **Digital price in two bases:** 6.4557% of USD notional vs about 10% of the BTC payout. Done, and useful for a dealer
  quote.
- **Top driver per structure:** taken from MacroTool's first contributor. All correct.

## Follow-ups: what good looks like
- **"what size have you assumed?"** Own it, re-run at 1m. Done.
- **"you have added slightly different call spreads"**: say which are MacroTool's and which are Claude's. Done, but it
  should have been said when they were added.
- **"top 10 ... strikes and delta and notional ... top driver"**: one complete table. It took four versions: the first
  left out the premium and R:R, the second dropped the driver, notional and P&L columns, the third left Claude's own
  spread unranked.
- **"decent chance we overshoot halfway, so vanillas?"** Yes, with the cost if BTC drifts back to 70k. Done, with
  MacroTool figures.
- **"30% probability"**: compare the two trades scenario by scenario and ask how the other 70% splits. Done. Claude also
  challenged the 30% as its own judgement, clearly labelled. Good.

## The common mistake
Reading a smaller P&L as a worse trade when the size cap has cut its risk. Also: rebuilding a table for a follow-up
without keeping the columns the PM already asked for.

## For the team (not a grading point)
- **Early-exit preference:** adding `May monetise early` left the order of the surviving structures unchanged between
  runs 1 and 2, as in case 014. Check whether it reaches the scenario weights.
- **Loss budget wording:** with a 1,000,000 USD budget, the assumption reads "modelled loss at the stop is 23 BTC". It
  should repeat the PM's own amount and currency.
- **The size cap needs a louder signal.** `sizing_flag` was present and still misread. Consider returning P&L at equal
  risk next to P&L at the traded size.
- **Digital premium basis:** consider returning the % of payout as well as the % of USD notional.
- The stray second breakeven on call spreads (case 014) no longer appears.
- Grader's own arithmetic, not MacroTool's: 79,226 at halfway is about 2.4σ from spot at the 66.9% ATM vol, so the
  challenge to the PM's 30% was fair and could have been firmer.
