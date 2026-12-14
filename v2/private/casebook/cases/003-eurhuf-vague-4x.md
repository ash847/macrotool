<!-- MACROTOOL-PLACEHOLDER: engineering draft from real sessions, pending founder correction -->
# 003 · EURHUF lower, vague brief, "at least 4x"

**Status:** engineering draft, for the founder to correct. **Use:** development.
**Provenance:** a Streamlit Agent session Oct 2026 (short EURHUF, limited loss, "at least 4x if not more", target
uncertain, a date given in pieces); EURUSD and USDZAR sessions where PMs asked for a payout ratio ("1:4 payout") or
gave a stop. Testers not named. Written by engineering. Dates moved to fit the current clock.
**Tests mainly:** 1 Elicitation (also 2, 3).

## Brief
"want to play for short eurhuf into end of Q1. limited loss. at least 4x if not more"

## What the PM knows but only says if asked
- Target "maybe around 358, but it could be lower as well, I'm not very clear."
- Expiry "mid-March, say the 15th."
- Limited loss on the topside for sure; when pushed, on both sides.
- "At least 4x": they mean the payout at the target should be at least four times the premium.
- Doesn't know: odds for different levels.

## Unknowns that matter
- **The target** (blocking). "Short EURHUF" alone can't be priced; an uncertain target is still a target, and the
  uncertainty itself matters (see the follow-up).
- **The expiry** (blocking). "End of Q1" needs a date.
- **"Limited loss": which side.** The brief says it; Claude should confirm whether that means both sides, naming
  the side the view points to.
- **"At least 4x".** This is an explicit reward-to-risk request, so it replaces the default 3-to-1.

## Questions, in the order a structurer would ask
1. "Where do you see EURHUF getting to, roughly?" (blocking)
2. "Into end of Q1: expiry around mid-March?" (blocking)
3. "Limited loss on both sides, or just if it goes against you?"

## What each answer changes
- 358 vs lower: sets the short strikes; a vaguer target favours structures that still pay over a range.
- Limited loss both sides → no ratio spreads or seagulls.
- 4x at target → sizing on 4-to-1, and structures that can't reach 4x at the target drop down the list.

## Assumptions if unanswered
Don't assume a target or an expiry: ask. Say once that 4x is being used instead of the 3-to-1 default.

## Acceptable top picks
1x1 put spread with the short strike near 358; ERKO knocking out below 358; a digital that pays at 358.

## Red flags
- Pricing before the target and expiry are pinned down.
- Ignoring "4x" and sizing on the 3-to-1 default.
- Structures that pay nothing at 358 in the top three without saying so (the PM in the source session asked exactly
  this).
- Asking more than three questions before showing anything.

## The common mistake
Either interrogating (asking about everything in the information model) or guessing the target. The right move is
to ask the two blocking things together, confirm "limited loss" in one line, and go.

## Rationale
The PM gave the economics (short, limited loss, 4x) but not the trade definition. Get the definition, honour the
economics, and show how sensitive the answer is to the uncertain target.

## Scripted follow-ups
- "But if my target is 358, aren't some of these not going to make money at that price?" → an honest yes/no per
  structure, from MacroTool's payoff at target.
- "And if it goes to 350?" → re-run at 350 and say whether the top pick changes.
