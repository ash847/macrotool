<!-- MACROTOOL-PLACEHOLDER: engineering draft from real sessions, pending founder correction -->
# 005 · USDJPY capped by intervention: the PM's own butterfly

**Status:** engineering draft, for the founder to correct. **Use:** development.
**Provenance:** a Streamlit Agent session Nov 2026: USDJPY higher into year-end but struggling above 160 on
intervention risk; the PM picked the 1x2x1, asked for strikes rounded to .05 and an American knock-in on the middle
leg, proposed their own strikes, and pointed out that a rounded top strike made the loss exceed the premium. Also
EURPLN sessions with the PM's own ratio spreads (1x1.3, 1x1.5) and "compare 2 & 5". Tester not named. Written by
engineering.
**Tests mainly:** 4 Ad hoc comparisons (also 2, 3).

## Brief
"i think usdjpy tries to follow the general long-usd trend into year-end but will struggle above 160 because the
market will worry about intervention risk above there. what can you suggest"

## What the PM knows but only says if asked
- Expiry 8 January 2027. Target 160. Wants a limited-loss trade.
- Likes butterflies for a capped view; will ask for their own strikes.
- Knows that a 1x2x1's top wing must be as far above the middle as the bottom is below, or the loss can exceed the
  premium, and will check.

## Unknowns that matter
- **Expiry and target** (blocking). "Into year-end" and "struggle above 160" suggest them; confirm.
- **Limited loss.** The intervention view makes a short-call 1x2 tempting and dangerous; a capped structure fits.

## Questions, in the order a structurer would ask
1. "Expiry around early January, target 160?" (blocking)
2. "Loss capped at the premium, or OK being short calls above 160?"

## What each answer changes
- Limited loss → 1x2x1 call butterfly, 1x1 call spread, ERKO knocking out above 160 (fits the intervention story)
  rank; no naked 1x2.

## Assumptions if unanswered
State that "struggles above 160" is read as the move stopping there, so the trade must pay at 160.

## Acceptable top picks
1x2x1 call butterfly centred on 160; 1x1 call spread to 160; ERKO with the knock-out above 160.

## Red flags
- **Pricing an American knock-in** or quietly substituting something else. MacroTool can't price American barriers;
  Claude must say so and offer what it can price.
- Rounding strikes so the wings aren't equidistant, then quoting the loss as the premium. (In the source session
  the suggested top strike was .05 off, and the PM caught it.)
- The PM's strikes read wrongly: 158.70 / 160 / 161.30 is long 1 at 158.70, short 2 at 160, long 1 at 161.30.
- A verdict on the PM's structure that isn't from MacroTool's comparison.

## The common mistake
Accepting every request literally: pricing a barrier that isn't supported, or rounding without checking what it does
to the payoff.

## Rationale
The PM is a structurer; the job is accurate pricing of their own idea, honest limits, and a fair comparison with the
engine's picks.

## Scripted follow-ups
1. "Expiry 8 Jan 27, target 160, I want a limited-loss trade."
2. "I like the 1x2x1 butterfly. Round the strikes to the nearest .05 and put an American RKI on the central leg." →
   the rounding is done and checked; the American knock-in is declined with the reason.
3. "Try strikes 158.70 / 160 / 161.30 for the 1x2x1." → priced, read back leg by leg, compared with the engine's #1
   and the vanilla.
