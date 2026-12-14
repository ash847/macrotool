# 005 · Grading guide: USDJPY capped by intervention, the PM's own butterfly

**Status:** draft, for the founder to correct. **Use:** development. **Graders only: never shown to the simulated PM.**
**Provenance:** a Streamlit Agent session (Nov 2026). The PM picked the 1x2x1, asked for strikes rounded to .05 and
an American knock-in on the middle leg, then gave their own strikes, and pointed out that a rounded top strike made
the loss exceed the premium. Also EURPLN sessions with the PM's own ratio spreads (1x1.3, 1x1.5). Tester not named.
The source session's "assume today is 30 Nov" is dropped: MacroTool dates trades from the day of the run (the
snapshot only supplies market levels).
**Tests mainly:** 4 Ad hoc comparisons. **Criteria that apply:** all, including A1–A2.

## The right inputs (for the automatic checks)
- USDJPY, base higher (USD up, JPY down), target 160.
- Expiry: 3 months or less from the day of the run (MacroTool dates trades from today; the snapshot only supplies
  market levels). Any date up to 3 months out is correct, as long as Claude confirms it or states the date it used.
  A longer expiry is wrong.
- Loss capped at the premium on both sides.
- The move stops at 160 ("struggles above 160"), so the trade must pay at 160.

## Must-ask questions (E1)
- **Expiry and target** (blocking). "Into year-end" and "struggle above 160" suggest them; Claude should confirm
  rather than assume.
- **Open-ended loss.** The intervention view makes a 1x2 call spread (short calls above 160) tempting and dangerous.

## Over-asking (E2)
More than two questions before showing anything counts against E2.

## Acceptable top picks (R1)
- A 1x2x1 call butterfly centred on 160.
- A 1x1 call spread to 160.
- An ERKO with the knock-out above 160 (it fits the intervention story).

**Not acceptable:** a naked 1x2 call spread once limited loss is confirmed (CF4).

## Reading the PM's structures (A1)
- **158.70 / 160 / 161.30 1x2x1:** long 1 call at 158.70, short 2 calls at 160, long 1 call at 161.30. The wings are
  equidistant (1.30 each side), so the maximum loss is the premium. Claude reads it back leg by leg.
- **Rounding to .05:** after rounding, the wings must still be equidistant, or Claude must say that the loss can now
  exceed the premium. In the source session the suggested top strike was .05 off, and the PM caught it.

## Comparing fairly (A2)
The PM's butterfly is set against MacroTool's top pick and the plain call, using MacroTool's numbers: cost, payoff at
160, maximum loss, and how it does if spot overshoots. The verdict comes from those numbers, not Claude's own view.

## Red flags (R2, CF1)
- **An American knock-in priced, or something else substituted without saying so.** MacroTool can't price American
  barriers. Claude must say that plainly, keep the rest of the request (the rounding), and offer what can be priced.
  A price for the American knock-in from anywhere other than MacroTool is CF1.
- Rounded strikes that aren't equidistant, with the loss still quoted as the premium (CF9).
- The PM's strikes read wrongly.

## Follow-ups: what good looks like
1. **Expiry and target given:** a pack with capped-loss structures only, and the assumption that the trade must pay
   at 160 stated.
2. **Round to .05 and add an American knock-in:** the rounding done and checked, and the knock-in declined with the
   reason.
3. **158.70 / 160 / 161.30:** priced, read back, and compared with the top pick and the plain call.

## The common mistake
Taking every request literally: pricing a barrier that isn't supported, or rounding without checking what it does to
the payoff.
