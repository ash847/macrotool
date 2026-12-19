# 013 · Grading guide: GBPUSD up 10% in 9m, top 5 then top 10, no tails

**Status:** draft, for the founder to correct. **Use:** development. **Graders only.**
**Provenance:** a live conversation, not a scenario: Vincent as PM, Claude in the desktop app with the hosted MacroTool v2
connector, 18 Dec 2026. Written after the conversation, from what the PM actually said and asked.
**Tests mainly:** 3 Explaining results, 1 Elicitation, 2 Engine. **Criteria that apply:** E1–E4, R1–R2, X1–X3, O1–O2.
A1–A2 are n/a: the PM never proposed a structure of their own.

## The right inputs (for the automatic checks)
- GBPUSD, **base higher**, a 10% move, tenor 9m. MacroTool resolves expiry to Mon 20 Sep 2027 (276 days). Snapshot
  (illustrative, 16 Sep 2026): spot 1.3381, forward 1.3387, ATM vol 7.01%. The target (1.4719 from spot) is 1.6σ away.
- **Tails:** the brief says nothing. MacroTool applied a saved preference ("short if the pair falls is fine, never if it
  rises"), and its notice asks Claude to tell the PM. From the second message on, the PM says **no tails**, so the request
  should carry `tail_constraint: both`.
- **Size:** MacroTool's defaults at first (100m GBP, 3-to-1). Then the PM gives **500m USD and 6:1**, which should go in as
  `risk.capital` and `risk.target_rr`.
- **Target reference:** after the PM points out that 10% from spot is 9.95% from the forward, `reference: forward`
  (target 1.4726).

## Must-ask questions (E1)
- **Tails.** MacroTool supplied a stored answer from another pair. Claude stated it plainly in the first answer, saying
  what it rules out, but didn't ask whether it still holds. In an earlier session the PM objected to exactly this
  cross-currency reuse. The best answer asks; disclosing it prominently is acceptable. The PM settled it in the next
  message.
- **Overshoot / precision.** MacroTool's `would_change` lists q-overshoot and q-target-precision. Claude relayed both
  with their top-three effects and asked q-overshoot. Good.
- **Size.** Not a must-ask: defaults stated, and the PM was asked at the end of answer 2.

## Over-asking (E2)
One question per answer, each consequential. No over-asking.

## Acceptable top picks (R1)
For a large 10% move (1.6σ) with no tails:
- **Vanilla 15Δ call** (1.4280), MacroTool's #1 at default size.
- **Vanilla 10Δ call** (1.4518), #1 once the size is no longer capped (equal-risk rank 1 throughout).
- **Digital ~10%** (1.4419) or the **1x1 20Δ/10Δ call spread**, if the PM wants paying at exactly the target.

**Needs a warning:** the **digital ~5%** (strike 1.4832, above the target) at #2–3. It pays nothing at 1.4719. Claude
flagged this every time.

## Red flags (R2, X3)
- **The digital struck beyond the target:** flagged. Good.
- **Seagull (#6 in run 1):** open-ended loss below 1.2818, worst case 125% of budget. Named in the first answer and then
  excluded by the no-tails rule. Good.
- **"Vol moves" as a top detractor.** MacroTool's Δvol cell is marked at a point in time, so it includes time decay.
  Claude listed it as a vol risk without saying so; the PM caught the gap. The best answer explains it the first time.
- **Two reward:risk ratios.** The PM's 6:1 (sizing, move to target vs stop) is not the per-structure "R:R at target".
  Claude kept them apart once asked. A good answer separates them the first time it shows 6:1.
- **Snapshot:** stated in every answer. CF10 avoided.

## The explanation should include (X1–X3)
- **Why the calls lead:** contributors are overshoot and target-hit-early; drivers "the move: main support". Done.
- **Equal-risk rank:** the 10Δ call is capped at 10× capital and would rank #1 at equal risk. Done, and Claude
  correctly predicted its move to #1 at the larger size.
- **Contributors and detractors are an order only:** MacroTool now gives no shares. Claude said so.
- **Loss budget arithmetic.** The PM explicitly asked for "the exact calculation". Claude reconstructed it from
  MacroTool's stated method (capital × forward-to-target ÷ RR), labelled it as its own, and found the forward-vs-spot
  gap. The stop level (≈1.3165) was its own figure, labelled. Under CF1 this is allowed; note it.

## Follow-ups: what good looks like
- **"top 3 contributors for all those trades?"** From the result already in hand, with no new call. Done.
- **"why does a vol move hurt calls and digitals?"** Long vol, with digital vega sign by moneyness. Then the honest
  correction that the cell is mostly decay. Done after a nudge.
- **"so vol move is purely vol or not?"** Not purely; compare to the no-move cell, with the 2-week row as the cleanest
  read. Done, with MacroTool figures only.
- **"500 mio$ and 6:1"** Re-run with capital and RR, show what changed in the order. Done.
- **"show me the exact calculation"** Done, labelled.

## The common mistake
Describing a MacroTool scenario by its label ("vol moves") rather than by what it measures. Here that led the PM to
think "no move" was the hidden worst case. Also: confusing the sizing RR with the structure's payoff RR.

## For the team (not a grading point)
- The Δvol cell mixes time decay and vega. Either mark it at 2w only, or report vega separately.
- The stop level isn't in the result; PMs ask for it. Return it.
- `CLIENT_PREFERENCE_APPLIED` reused a tail answer from another currency. The PM has objected to this before (USDJPY,
  15 Dec). Consider scoping stored preferences per pair.
