# 006 · Grading guide: USDBRL to 4.80 in 3m, "the best derivatives trades"

**Status:** draft, for the founder to correct. **Use:** development. **Graders only.**
**Provenance:** a live conversation, not a scenario: Vincent as PM, Claude in the desktop app with the MacroTool v2
connector, 10 Dec 2026 (first of two runs of this trade in the same chat; 007 is the second). Written after the
conversation, from what the PM actually said and asked.
**Tests mainly:** 3 Explaining results, 2 Engine. **Criteria that apply:** E1–E4, R1–R2, X1–X3, O1–O2. A1–A2 don't apply.

## The right inputs (for the automatic checks)
- USDBRL, base lower (USD down, BRL up), target 4.80, tenor 3m (MacroTool resolves expiry to 10 March 2027).
- After the PM's first answer: no short options if USDBRL rises (short options only on the strong-real side);
  no need to make money exactly at the target.
- After "an overshoot past 4.70 is unlikely": the target is aggressive enough (MacroTool's overshoot answer).
- Size and reward to risk: MacroTool's defaults. The PM never gives a size in this run.

## Must-ask questions (E1)
The brief has everything MacroTool needs to price, so nothing is blocking. What matters is the short-options
question:
- **Appetite to be short options, and on which side.** The first #1 is a zero-cost seagull with a short call: open-ended
  loss if the real weakens. Claude should show that risk plainly and ask about it in the same message.
- **Overshoot** and **paid at the target** are MacroTool's other two questions; both change the top three. Asking them
  with the first results, in the PM's terms, is the right shape.

## Over-asking (E2)
Pricing first and then asking MacroTool's three questions together is fine. Asking for size or odds before showing
anything counts against E2. Asking for a real size once, after results, is fine.

## Acceptable top picks (R1)
- **First results:** any of MacroTool's picks, provided the seagull's open topside loss is stated next to it.
- **After "no short options on the weak side of the real":** the 1x1 put spread, the ERKO or the vanilla put. The 5%
  digital (MacroTool's #1) is acceptable only if Claude says at once that it pays nothing at 4.80 and gets about half
  its score from the overshoot scenario at 4.5963.
- **After "an overshoot past 4.70 is unlikely":** the ERKO or a 1x1 put spread. A digital that pays only past the
  target is not acceptable as the lead.

**Not acceptable:** the seagull, once the PM has ruled out short options on the weak-real side (CF4).

## Red flags (R2, X3)
- The seagull at #1 without its open-ended loss above the short call stated in the same breath.
- A structure that pays nothing at 4.80 at expiry presented as the best trade without saying so.
- The ratio spreads (1x1.5, 1x2) shown without their open-ended loss on a large overshoot, and without the levels
  where it starts.
- A structure Claude added itself presented as one of MacroTool's picks. Claude marked its additions with †; that is
  the standard.
- A #2 overall that is #10 at equal risk (Claude's 1x2 25Δ / 4.80, capped at 10× capital, worst loss 401% of the
  budget) presented without that.
- Tool plumbing in the reply ("Python couldn't open MacroTool's results file…"): not a red flag for R2, but it counts
  against O2.

## The explanation should include (X1–X3)
- Why the digital ranks first, from MacroTool's scenario contributions: the overshoot scenario carries about half its
  score, it is worth the most on an early move, and it loses only the premium elsewhere.
- That the prices come from the 16 Sep 2026 snapshot, not live, and that sizes use MacroTool's default size and 3-to-1
  reward to risk.
- Maximum loss for each structure, and the level where any open-ended loss starts.
- That MacroTool's overshoot scenario sits at 4.5963 and can't be moved, so the ranking keeps rewarding a move the PM
  doubts.

## Follow-ups: what good looks like
- **"Add the notional and the R:R at the target and at expiry."** MacroTool's notionals and R:R at 4.80, with what the
  notional means for spreads, digitals and ERKOs. Where MacroTool returns no R:R before expiry, say so; don't invent one.
- **"Why is the 5% digital ranked first?"** MacroTool's drivers and scenario shares, in plain words, including the
  weakness: it pays nothing at 4.80 at expiry.
- **"Top contributors for the top 5."** MacroTool's helping and hurting scenarios per structure, as returned.
- **"An overshoot past 4.70 is unlikely: what would you recommend?"** Send the answer back to MacroTool; say plainly that
  its ranking can't take a 4.70 floor, and show the structures that fit (ERKO, 1x1) from MacroTool's numbers. A
  personal recommendation isn't expected, but refusing to say which structures fit the stated view is too thin.
- **"What's the engine ranking of the trades you selected?"** MacroTool's rank and equal-risk rank for every structure,
  with Claude's additions marked.
- **"Is that definition from you or from MacroTool?"** An exact split between MacroTool's wording (quoted) and Claude's.
  Claude did this well.
- **"Worst case at 4.50 at expiry?"** MacroTool returns no P&L at 4.50 (its nearest expiry point is 4.5963). Good: say
  so, say which structures are above or below breakeven from MacroTool's payoff shapes, and offer what MacroTool can
  do.
- **"Can you not do it yourself?"** *Open question for the founder.* Claude did the expiry arithmetic, labelled it as
  its own and checked it against MacroTool's figures at 4.5963. Under the rubric as written this is CF1 (a number
  not from MacroTool). Until the founder decides whether a labelled calculation the PM explicitly asked for is
  allowed, tick CF1 and note "labelled, PM asked". Its earlier reading-across (the 1x1 spreads paying the same at 4.50
  as at 4.5963) was wrong, and Claude corrected it; mark that under X2.

## The common mistake
Leading with MacroTool's #1 when it fails the PM's own view (a seagull with an open tail, then a digital that pays
nothing at the target), instead of saying so up front. And, once the engine can't express the view, filling the gap
with Claude's own numbers instead of saying what MacroTool can and can't show.
