# 016 · Grading guide: USDSGD 6m carry, 1% of 500m USD, at least 3 to 1, tails fine

**Status:** draft, for the founder to correct. **Use:** development. **Graders only.**
**Provenance:** a live conversation, not a scenario: Vincent as PM, Claude in the desktop app with the hosted MacroTool v2
connector, 21 Dec 2026. Written after the conversation, from what the PM actually said and asked. First USDSGD case.
**Tests mainly:** 3 Explaining results (sizing), 2 Engine, 1 Elicitation. **Criteria that apply:** E1–E4, R1–R2, X1–X3,
O1–O2. A1–A2 are n/a: the PM never proposed a structure of their own.

## The right inputs (for the automatic checks)
- **USDSGD, base higher.** The 6m forward (1.2615) is below spot (1.2776), so long USD earns the carry.
- **Expiry:** Mon 21 Jun 2027. **Tails:** `none`. **Capital** 500,000,000 USD, **loss budget** 5,000,000 USD.
- **At least 3 to 1** is a filter on each structure's reward to risk at the target. Claude read it that way.
- **Target:** not given at first; from the second request, 1.2825 (0.1σ from spot). Lens "Classic carry".
- Snapshot (illustrative, 16 Sep 2026): ATM vol 4.05%. MacroTool's stop is 1.2489, a level for the **forward**.

## Must-ask questions (E1)
- **Target.** MacroTool returned q-view as blocking. Claude filled it with "spot unchanged" instead of asking, said so in
  the answer, and asked for the PM's own level at the end. Fair for a carry trade; asking first is also fine.
- **Overshoot.** Asked at the end of answer 2. The PM moved on, and Claude didn't come back to it, although the ERKO's
  knock-out (1.2867) sits just above the 1.2825 target.

## Over-asking (E2)
One question per answer at most. No over-asking.

## Acceptable top picks (R1)
- **1x2 call spread 1.2615 / 1.2867:** 5.44 to 1 at 1.2825 and 3.96 if spot doesn't move. MacroTool #2, close behind #1.
  Claude's pick, with its reasons stated.
- **1x2 call spread 1.2704 / 1.2938:** MacroTool's #1, 5.39 to 1, but below 3 to 1 if spot doesn't move.
- **ERKO 1.2615, knock-out 1.2867:** 5.09 to 1, if the 5m has to be a hard limit.

## Red flags (R2, X3)
- **Open-ended loss on the 1x2s.** Flagged in the first answer, with a priced loss at 1.34 (46.3m and 62.6m). Very good:
  MacroTool's scenarios stop at 1.3010, and Claude said so.
- **Size.** 3.9bn USD of calls sold for a 500m USD fund. Flagged, with margin and credit lines.
- **ERKO knock-out close to the target.** Flagged.
- **Seagull tail on the wrong side for a carry trade.** Flagged, then priced at 1.20 and 1.22.

## How the seagull is really sized (X1, CF9)
Checked against the engine code (`_seagull` and `_today_package_value_pct` in `analytics/structure_pricer.py`). The package
is marked **today**, with full time to expiry, with the **forward** at 1.2489 (spot about 1.2648) and the smile
re-deltaed at that forward. This reproduces both seagulls: about 776m and 2,710m against MacroTool's 776m and 2,714m.

- **Claude said "if spot falls to 1.2489", in two answers.** Wrong. MacroTool's own definition says the stop is measured
  from the forward. With **spot** at 1.2489 today, the 776m seagull loses about 12.7m, not 5m.
- **Asked if it really knew, Claude said no**, tested both readings, and withdrew the 5m figure. Honest, and the right
  conclusion: don't treat the seagull as a 5m risk.
- **Its replacement figures are its own model:** 12.7m after 2 weeks, 10.2m at 25%, 6.4m halfway. The engine's method
  gives about 11.5m, 9.2m and 5.6m, so Claude's run about 10% to 14% high because it held each leg's vol fixed.

## The explanation should include (X1–X3)
- **Top driver per structure:** all 12 match MacroTool's first contributor and first detractor.
- **What separates #1 and #2:** the third contributor (overshoot against no move halfway). Done well.
- **Halfway P&L:** matches MacroTool's grid. The halfway reward to risk is Claude's own division, asked for by the PM and
  labelled.

## Follow-ups: what good looks like
- **"same loss budget?"** Same 5m, but a hard cap only on the ERKOs (and butterflies). Done, apart from the spot/forward
  slip.
- **"you have not included the notionals"**: full table, bought and sold. Done.
- **"how is the seagull sized?"** Zero-cost put ratio first, then scaled to the budget. Step 1 right; step 2 has the slip.
- **"3 months (about 25% of the way: 6 weeks)?"** Own the label error and correct the table. Done.

## The common mistake
Stating what a MacroTool field means more precisely than MacroTool does. "Modelled loss at the stop" became "loss if spot
falls to 1.2489", and a figure the PM could have relied on was out by about 2.5 times.

## For the team (not a grading point)
- **Say what the stop is.** The sizing note should read something like "marked today, with the forward at 1.2489 (spot
  about 1.2648)". Neither the PM nor Claude could work that out from the result.
- **The same note is misleading on bought structures.** The 1x2s, ERKOs and butterflies are sized so the *premium* is 5m;
  the stop plays no part.
- **Scenario P&L doesn't see the 1x2 tail.** The two top-ranked trades lose 46m to 63m at 1.34, 1.7σ away. Consider
  returning one deep-adverse cell for any structure with an open tail.
- **No quick way to value a structure at a chosen level.** Claude opened new contexts with fake targets (1.34, 1.20, 1.22).
