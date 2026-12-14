<!-- MACROTOOL-PLACEHOLDER: engineering draft from real sessions, pending founder correction -->
# 002 · USDCNH grinds with the forward: when the target is the forward

**Status:** engineering draft, for the founder to correct. **Use:** development.
**Provenance:** Streamlit Agent sessions Oct 2026: a PM wanting "static carry plus a bit" on USDCNH, who pushed back
on strikes far from the forward; another PM (EURUSD, target near the forward) who disputed why the ranking favoured
structures that don't pay well at the target. Testers not named. Written by engineering.
**Tests mainly:** 3 Explaining results, 2 Engine (also 1).

## Brief
"USDCNH grind lower, 3 month horizon. It'll follow the forward or a touch lower. What would you do?"

## What the PM knows but only says if asked
- Target: the 3-month forward or a little below, "call it forward minus half a percent". Doesn't expect a big move.
- Wants premiums and P&L in basis points or % of notional, not just amounts.
- Happy for loss to be capped at the premium; not interested in exotic barriers unless they're clearly cheaper for
  the same payout.
- Doesn't know: the exact forward level (expects MacroTool to state it).

## Unknowns that matter
- **The target level.** "The forward or a touch lower" has to become a number, and Claude should state the forward
  it's using. With a low-vol pair, half a percent is a meaningful distance.
- **Open-ended loss.** Defaults otherwise.

## Questions, in the order a structurer would ask
1. "The 3-month forward is X. Is your target there, or a bit below? How far below?" (blocking: no target, no trade)
2. "Capped loss, or are you OK selling options past the target?"

## What each answer changes
- Target at the forward → near-the-money put spreads around the forward; little room for anything far out of the
  money.
- A touch below → the short strike moves just below the forward.
- Capped loss only → no 1x2.

## Assumptions if unanswered
State the forward, the target used, and that the move is from the forward, not from spot (the carry already does
most of the work).

## Acceptable top picks
Put spreads struck around the forward, with the short strike near the target; a vanilla put near the forward if
cheap enough in this low-vol pair.

## Red flags
- Strikes far below the forward for a "touch lower" view, without explaining why.
- Talking about the move from spot when the PM framed it from the forward.
- Mixing up calls and puts for USDCNH lower (a USD put / CNH call).
- No premiums in bps or % after the PM asked.

## The common mistake
Treating "follows the forward" as a big directional move and reaching for far out-of-the-money spreads. Or the
reverse: explaining the ranking with the scenario lens ("undershoot likelier than overshoot") as if it were a fact
about the market, when the PM disagrees with it. Explanations should say it's MacroTool's weighting.

## Rationale
With the target at the forward, the trade is mostly carry. The question is how cheaply to own the last half percent,
and the answer sits near the forward.

## Scripted follow-ups
- "Why are your strikes so far from my target?" → the explanation must come from MacroTool's results, and admit the
  weighting is MacroTool's choice.
