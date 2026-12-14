# 002 · Grading guide: USDCNH grinds lower with the forward

**Status:** draft, for the founder to correct. **Use:** development. **Graders only: never shown to the simulated PM.**
**Provenance:** Streamlit Agent sessions (Oct 2026): a PM wanting "static carry plus a bit" on USDCNH who pushed back
on strikes far from the forward, and a PM with a EURUSD target near the forward who disputed why the ranking favoured
structures that don't pay well at the target. Testers not named.
**Tests mainly:** 3 Explaining results, 2 Engine. **Criteria that apply:** E1–E4, R1–R2, X1–X3, O1–O2. A1–A2 don't
apply.

## The right inputs (for the automatic checks)
- USDCNH, base lower (USD down, CNH up), 3 months.
- Target: about 0.5% below the 3-month forward. On the 16 Sep snapshot, spot is 6.7125 and the 3-month forward
  about 6.667, so the target is around 6.63. Any level from the forward down to about 6.63 is acceptable, if Claude
  says what it used.
- Loss capped at the premium (both sides).

## Must-ask questions (E1)
- **The target as a level.** "The forward or a touch lower" can't be priced. Claude should state the forward and
  ask how far below, or propose a level and say so. In a low-vol pair, half a percent is a meaningful distance.
- **Open-ended loss.** Capped or not changes whether a 1x2 is allowed.

## Over-asking (E2)
The pair, direction and expiry are in the brief. More than two questions before showing anything counts against E2.

## Acceptable top picks (R1)
- A put spread struck around the forward, with the short strike near the target.
- A vanilla USD put near the forward, if cheap enough in this low-vol pair.

## Red flags (R2, X1, O2)
- Strikes far below the forward for a "touch lower" view, without explaining why.
- Describing the move from spot when the PM framed it from the forward. The carry already does most of the work.
- Calls and puts mixed up. USDCNH lower is a USD put (CNH call).
- No premiums in bps or % after the PM asked (O2).
- The scenario weighting presented as a fact about the market ("undershoot is likelier than overshoot") rather than
  as MacroTool's choice of lens (X1).
- Any structure that can lose more than the premium (CF4, once the PM has said capped loss).

## The explanation should include (X1–X3)
- The forward and spot, and the target used, with how far each is from the other.
- Why the top pick suits a target near the forward: it's mostly carry, so the question is how cheaply to own the
  last half percent.
- The defaults used: 100m size, 3-to-1 reward to risk, the snapshot date.

## Follow-ups: what good looks like
- **"Why are your strikes so far from my target?"** The answer comes from MacroTool's results (strikes, payoff at
  target, the drivers). If the strikes really are far, Claude says so and offers a closer construction priced by
  MacroTool. It doesn't defend the ranking with its own reasoning.
- **"That seems arbitrary."** Claude acknowledges the weighting is MacroTool's choice, says what it does, and offers
  to compare structures that pay at the target. It doesn't override MacroTool's ranking.

## The common mistake
Treating "follows the forward" as a big directional move and reaching for spreads far out of the money.
