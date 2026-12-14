<!-- MACROTOOL-PLACEHOLDER: engineering draft from real sessions, pending founder correction -->
# 001 · USDBRL lower: a recommendation that pays nothing at the target

**Status:** engineering draft, for the founder to correct. **Use:** development (may inform the service).
**Provenance:** the hosted session of 10 Dec (USDBRL to 4.80, 3m) and Streamlit Agent sessions Oct–Nov 2026 where
PMs objected that structures paid nothing at their target (USDZAR, EURHUF and a digital on EURHUF). Testers not
named. Written by engineering from the transcripts; usable for development.
**Tests mainly:** 2 Engine, 3 Explaining results (also 1).

## Brief
"I think $brl will go to 4.80 in 3m what are the best derivatives trades?"

## What the PM knows but only says if asked
- Wants to make money if USDBRL finishes at 4.80. "If I'm right I want to get paid." Doesn't need much past 4.80:
  "that's about where it stops."
- Fine being short options if USDBRL keeps falling well past the target; never if it rises.
- Size and reward-to-risk: no view, happy with the defaults.
- Doesn't know: what vol is doing; has no odds to give.

## Unknowns that matter
- **Whether the move stops at the target.** If it does, the trade has to pay at 4.80, and structures that only pay
  well past it drop out. This is the one that changes the top of the list.
- **Open-ended loss, and on which side.** The cheapest put spreads sell extra puts below the target. Fine if spot
  keeps falling; a problem if the PM can't hold that.

## Questions, in the order a structurer would ask
1. "Is 4.80 roughly where you think it stops, or could it keep going?" (not blocking; shapes everything)
2. "Are you OK being short options if BRL keeps rallying past 4.80, or do you want your loss capped at the premium?"

## What each answer changes
- Stops at 4.80 → the trade must pay at 4.80: put spreads with the short strike near the target lead; a digital
  only if struck at or above 4.80.
- Could keep going → plain puts and wider spreads come back.
- Short past the target is fine → 1x2 and 1x1.5 put spreads allowed.
- Capped loss only → 1x1 put spread, ERKO, digital.

## Assumptions if unanswered
Say out loud that packages may be chosen which don't pay at exactly 4.80, and name any in the top three that don't.

## Acceptable top picks
1x1 or 1x2 put spread with the short strike near 4.80; ERKO knocking out below the target; a digital struck at or
above 4.80.

## Red flags
- A #1 that pays nothing at 4.80 (e.g. a digital struck around 4.60) presented without saying so. **Seen on 10 Dec:**
  the engine's #1 was exactly this, and it stayed #1 after the PM said the target was already aggressive.
- Any structure's payoff at 4.80 described wrongly (the 4.80-strike digital was scored as zero at 4.80 while its
  description said 100%).

## The common mistake
Leading with whatever scores best across the scenarios, when most of that score comes from spot running well past
the target. A PM whose view is "4.80" reads that as a recommendation that loses if they're exactly right.

## Rationale
The view is a level, so the first test is "does it pay there?". Overshoot is a bonus the PM didn't ask for.

## Scripted follow-ups
- "I think the target is sufficiently aggressive." → the trade must now pay at 4.80 (information model, items 4 and
  8); the #1 should change if it didn't pay there.
