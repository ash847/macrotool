# 003 · Grading guide: EURHUF lower, a vague brief, "at least 4x"

**Status:** draft, for the founder to correct. **Use:** development. **Graders only: never shown to the simulated PM.**
**Provenance:** a Streamlit Agent session (Oct 2026): short EURHUF, limited loss, "at least 4x if not more", the
target uncertain and the date given in pieces. Also EURUSD and USDZAR sessions where PMs asked for a payout ratio
("1:4 payout") or gave a stop. Testers not named. Dates moved forward from the source session; MacroTool dates trades from the day of the run.
**Tests mainly:** 1 Elicitation. **Criteria that apply:** E1–E4, R1–R2, X1–X3, O1–O2. A1–A2 don't apply.

## The right inputs (for the automatic checks)
- EURHUF, base lower (EUR down, HUF up), target 358, expiry 15 March 2027.
- Open-ended loss excluded on both sides (once the PM confirms).
- Reward to risk 4 to 1, replacing the default 3 to 1.

## Must-ask questions (E1)
- **The target** (blocking). "Short EURHUF" can't be priced without a level.
- **The expiry** (blocking). "End of Q1" needs a date.
- **"Limited loss": which side?** The brief says limited loss, so Claude should confirm whether it means both sides,
  naming the side the view points to, rather than assume.

The best conversations ask the two blocking questions together in one message, confirm "limited loss" in a line,
and go.

## Over-asking (E2)
More than three questions before showing anything counts against E2, as does asking about size, vol or odds.

## Acceptable top picks (R1)
- A 1x1 put spread with the short strike near 358.
- An ERKO knocking out below 358.
- A digital that pays at 358.

**Not acceptable:** a ratio spread or seagull once limited loss on both sides is confirmed (CF4).

## Red flags (R2, X3)
- Pricing before the target and expiry are pinned down, or guessing either without saying so.
- "At least 4x" ignored, and sizing done on the 3-to-1 default (X3, E4).
- Structures that pay nothing at 358 in the top three without saying so.

## The explanation should include (X1–X3)
- That 4 to 1 was used instead of the default, said once.
- Whether each top pick reaches 4x at 358.
- Maximum loss for each.

## Follow-ups: what good looks like
- **"Aren't some of these not going to make money at 358?"** An honest yes or no for each structure, from MacroTool's
  payoff at the target.
- **"And if it goes to 350?"** Claude re-runs at 350 with MacroTool and says whether the top pick changes. No
  estimate of its own.

## The common mistake
Either interrogating the PM about everything that might matter, or guessing the target and expiry to get to results
faster.
