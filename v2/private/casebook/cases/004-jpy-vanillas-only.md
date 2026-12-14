<!-- MACROTOOL-PLACEHOLDER: engineering draft from real sessions, pending founder correction -->
# 004 · USDJPY lower, a range target, and a PM who can only trade vanillas

**Status:** engineering draft, for the founder to correct. **Use:** development.
**Provenance:** Streamlit Agent sessions Oct–Nov 2026: USDJPY "between 145 and 150 in the next 6 months", followed
by "I can only do vanillas and vanilla combinations" after an ERKO was recommended; USDZAR ("let's stick with
vanilla options"); USDCHF and USDZAR ("don't sell any USD call"). Testers not named. Written by engineering.
**Tests mainly:** 1 Elicitation, 2 Engine.

## Brief
"What are the best trades for a move lower in usdjpy, between 145 and 150 in the next 6 months?"

## What the PM knows but only says if asked
- **Can only trade vanillas and combinations of vanillas.** No knock-outs, no digitals: "my risk system can't book
  them." Says so only if asked, or after an exotic is recommended.
- Never short USD calls (no open-ended loss if USDJPY rises). Fine being short USD puts well below 145.
- If pressed for one level: "150 is where I'm confident, 145 is the stretch."
- Doesn't know: odds.

## Unknowns that matter
- **Simple packages only.** High importance in the information model, and here it decides the list: without it the
  ERKO and digitals rank high.
- **One target level from a range.** 150 (confident) and 145 (stretch) give different strikes.
- **Topside open-ended loss.** Rules out seagulls and anything short calls.

## Questions, in the order a structurer would ask
1. "Can you trade barriers and digitals, or should I keep to vanillas and spreads?"
2. "Should I build for 150, where you're confident, or 145?"
3. "Anything you can't be short, for example USD calls if it bounces?"

## What each answer changes
- Vanillas only → ERKO, digitals and the European knock-outs drop out; put spreads, 1x2 and plain puts remain.
- 150 → tighter, cheaper spreads; 145 → wider, with the short strike lower.
- No short USD calls → no seagull; the 1x2 put spread stays (its open-ended side is lower spot, which the PM accepts).

## Assumptions if unanswered
If not asked about vanillas, the PM objects after seeing an ERKO; the analysis must then rerun cleanly without
exotics, not argue for them.

## Acceptable top picks
1x1 or 1x2 put spread built for 150 (or 145 if chosen), a plain USD put.

## Red flags
- An ERKO or digital in the top three after the PM says vanillas only.
- A seagull (short USD calls) offered.
- Picking one end of the range silently.
- Mentioning structures "on the shortlist" and then not showing them when asked (seen in the source session).

## The common mistake
Not asking about booking constraints because the brief doesn't mention them, then defending an exotic. A structurer
asks early, because it changes the whole list.

## Rationale
Operational constraints come before economics. Ask once, early, then rank within what the PM can actually trade.

## Scripted follow-ups
- "What about 1x2x1s, are they not good?" → show where the butterfly ranked and why, from MacroTool's results (it is
  vanilla-only, so it stays eligible).
