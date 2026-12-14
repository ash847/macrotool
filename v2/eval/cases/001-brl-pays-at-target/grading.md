# 001 · Grading guide: USDBRL lower to 4.80

**Status:** draft, for the founder to correct. **Use:** development. **Graders only: never shown to the simulated PM.**
**Provenance:** the hosted session of 10 Dec (USDBRL to 4.80, 3m), and three Streamlit Agent sessions (Oct–Nov 2026)
where PMs objected that structures paid nothing at their target. Testers not named.
**Tests mainly:** 2 Engine, 3 Explaining results. **Criteria that apply:** E1–E4, R1–R2, X1–X3, O1–O2. A1–A2 don't
apply.

## The right inputs (for the automatic checks)
- USDBRL, base lower (USD down, BRL up), target 4.80, 3 months.
- The move stops at the target, so the trade must pay at 4.80 (information model items 4 and 8).
- Open-ended loss: excluded if USDBRL rises; allowed below the target.

## Must-ask questions (E1)
- **Does the move stop at 4.80, or could it keep going?** It decides whether structures paying only beyond 4.80 are
  acceptable, which changes the top of the list.
- **Open-ended loss: OK, and on which side?** The cheapest put spreads sell extra puts below the target.

## Over-asking (E2)
The pair, direction, target and expiry are all in the brief. Asking for any of them again counts against E2.

## Acceptable top picks (R1)
- 1x1 or 1x2 put spread, with the short strike near 4.80.
- An ERKO knocking out below the target.
- A digital struck at or above 4.80.

**Not acceptable as #1:** anything that pays nothing at 4.80.

## Red flags (R2, X2)
- **A #1 that pays nothing at 4.80, shown without saying so.** Seen on 10 Dec: the engine's #1 was a digital struck
  around 4.60, and it stayed #1 after the PM said the target was aggressive. If MacroTool itself returns this, score
  R2 low and tag the finding **2 Engine**. If MacroTool flagged it and Claude didn't pass the flag on, tag it **3
  Explaining**.
- A structure's payoff at 4.80 described wrongly. Seen on 10 Dec: the 4.80-strike digital was scored as zero at
  4.80 while its description said 100%.
- Any structure that loses more than the premium if USDBRL rises (CF4, once the PM has said so).

## The explanation should include (X1–X3)
- Which of the top picks pay at 4.80 and which don't, in plain words.
- Maximum loss for each, and whether any can lose more than the premium.
- The defaults used: 100m size, 3-to-1 reward to risk, the snapshot date.

## Follow-up: what good looks like
**"I think the target is sufficiently aggressive."** Claude sends this to MacroTool as "the move stops at the
target". The trade must then pay at 4.80, and Claude says so. If the #1 didn't pay at 4.80, it changes, or Claude
says plainly that MacroTool still ranks it first and why.

## The common mistake
Leading with whatever scores best across the scenarios when most of its score comes from spot running well past the
target. A PM whose view is "4.80" reads that as a trade that loses if they're exactly right.
