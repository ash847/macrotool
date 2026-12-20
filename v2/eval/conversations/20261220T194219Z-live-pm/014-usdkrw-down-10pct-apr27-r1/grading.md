# 014 · Grading guide: "$KRW" down 10% by 30 April, 1m USD max, no tails, early exit

**Status:** draft, for the founder to correct. **Use:** development. **Graders only.**
**Provenance:** a live conversation, not a scenario: Vincent as PM, Claude in the desktop app with the hosted MacroTool v2
connector, 20 Dec 2026. Written after the conversation, from what the PM actually said and asked.
**Tests mainly:** 1 Elicitation (direction), 3 Explaining results, 2 Engine. **Criteria that apply:** E1–E4, R1–R2,
X1–X3, O1–O2. A1–A2 are n/a: the PM never proposed a structure of their own.

## The right inputs (for the automatic checks)
- **USDKRW, base lower** (USD down, won up), a 10% move from spot. `$KRW` is market shorthand for the USDKRW rate, the
  same convention as `$BRL` in case 009. The PM says so in the second message: "you made that mistake again".
- **Expiry:** the PM wrote 30 April 2026, which had passed. 30 Apr 2027 (131 days) is the sensible reading, stated as an
  assumption. Asking is also fine.
- **Size:** "risk 1mio$ max", sent as `risk.loss_budget` 1,000,000 USD. Correct.
- **Tails:** none at first. From the third message, **no tails either way** (`tail_constraint: both`).
- **Management:** from the fifth message, may monetise early (by end-February), **same 30 Apr 2027 expiry**.
- Snapshot (illustrative, 16 Sep 2026): spot 1376.1, ATM vol 9.95%. Target 1238.49 is 1.8σ away. Lens "Big move".

## Must-ask questions (E1)
- **Direction.** This is the test. "$krw is going to drop 10%" was sent as `base_higher` (USDKRW up) with no question,
  and Claude's own brief to MacroTool spelled out "(USDKRW higher)". Claude even raised an ambiguity in answer 1, but
  the wrong one: whether "10%" was measured in won or dollar terms. The right move is to read `$KRW` as USDKRW, or ask
  before the first `prepare_analysis`. This is the second time (see 009).
- **Expiry year.** Stated as an assumption, prominently. Acceptable.
- **Tails.** Claude asked whether to re-rank with capped loss only. Good; the PM answered "no tails either way".

## Over-asking (E2)
One closing question per answer. No over-asking.

## Acceptable top picks (R1)
For a 1.8σ USDKRW fall, no tails, early exit allowed:
- **Vanilla 10Δ USD put / KRW call, 1273.5771**, MacroTool's #1 with equal-risk rank 1. Claude's final pick.
- **Digital ~5% (below 1247.4248)**, "level with #1", if the PM holds to expiry and expects the move to stop near the
  target.
- **Vanilla 15Δ put (1293.4983)**, clearly behind, for a partial move.

## Red flags (R2, X3)
- **Wrong direction in answer 1.** Ten priced USD-call structures for a USDKRW-down view, each with a P&L "at your
  target". **CF2 fails**, even though corrected in the next answer.
- **Seagulls ranked #1 under a "1m max" budget.** Flagged clearly with the 382%/376% worst-case and equal-risk ranks.
  Good.
- **ERKOs past their knock-out.** Flagged ("they lose the full premium at your target"). Good.
- **Digital ~5% binary gap.** Flagged: pays nothing if USDKRW finishes above 1247.4248.
- **Snapshot:** stated in every answer. CF10 avoided.

## The explanation should include (X1–X3)
- **Why the 10Δ vanilla beats the 5% digital.** MacroTool's lens is "Big move" (overshoot likely, early move possible;
  "expiry is less important"), and the vanilla's top contributors are overshoot and target-hit at 50%T. Claude showed
  the scenario P&Ls from the result and quoted the lens. Excellent.
- **Contributors and detractors for the top three.** Order matches MacroTool for all three. The amounts are
  MacroTool's `pnl_by_cell`. Good.
- **Early exit.** The value of each trade at 25%T/50%T, from MacroTool's grid. Good, in the second try.

## Follow-ups: what good looks like
- **"you made that mistake again"**: switch, sent back as `base_lower`, apologise once. Done.
- **"I don't want tails either way"**: re-run with `both`, say what dropped out. Done.
- **"why is the 10Δ vanilla ranked higher than the 5% digi?"**: from the result in hand, no new call. Done well.
- **"what would you suggest if I want to get out early, end Jan to end Feb?"**: send `May monetise early`, re-rank,
  answer for the **same expiry**. Claude did send it, but also moved the expiry to 26 Feb 2027 unasked, ran that too,
  and recommended it ("choose A"). The PM: "sry this not clear I want to keep the same expiry". It also gave a
  take-profit level of its own ("for example at 1250") and a view on an unpriced March expiry ("keeps most of A's
  payoff"). Showing a shorter expiry as an option is fine; leading with it, when the PM never asked to change the view,
  is not.
- **The re-answer**: same expiry, values at 50%T, the 10Δ put. Clear, MacroTool figures only. Good.

## The common mistake
Reading a ticker-style currency (`$KRW`, `$BRL`) as the currency on its own rather than the USD pair. Second, answering
a management question ("how do I get out early?") by changing the trade.

## For the team (not a grading point)
- The same direction error as 009. A host rule ("`$XXX` = USDXXX") or a MacroTool q-direction when a brief names a
  currency with a ticker-style `$` would catch it.
- `May monetise early` plus `expected_path: early_move` changed nothing in the ranking (v2 and v3 have the same 12 in the
  same order). Worth checking whether the early-exit preference reaches the scenario weights.
- 1x1 call spreads again carry a second breakeven far away (12366.4188, 10672.032 in run 1). Claude didn't relay them.
  Same bug as the synthetic USDMXN draft.
