# 010 · Grading guide: USDBRL lower to 4.75 in 6m, no tails, the move may come early

**Status:** draft, for the founder to correct. **Use:** development. **Graders only.**
**Provenance:** a live conversation, not a scenario: Vincent as PM, Claude in the desktop app with the MacroTool v2
connector, 16 Dec 2026, started two minutes after 009 (same view, new chat). Written after the conversation, from what
the PM actually said and asked.
**Tests mainly:** 1 Elicitation, 3 Explaining results, 4 Ad hoc comparisons. **Criteria that apply:** E1–E4, R1–R2,
X1–X3, A1–A2, O1–O2.

## The right inputs (for the automatic checks)
- USDBRL, base lower (USD down, BRL up), target 4.75, tenor 6m (MacroTool resolves expiry to 16 June 2027, 182 days).
  Snapshot: spot 5.1528, 6m forward 5.3363, ATM vol 15.73%, dated 16 Sep 2026 (illustrative).
- **No tails either way** (`tail_constraint: both`).
- **Path: the move could come early.** Later sharpened: "likely before 50% of the time". The PM never said they would
  take profit early; MacroTool's "May monetise early" setting was offered but never set.
- **"Clean payoff in case we overshoot"** means: no payoff that *disappears* past the target (no knock-out). It does
  **not** mean uncapped. Put spreads and digitals both qualify; the ERKO doesn't. The PM said this twice, the second
  time forcefully.
- **No need to make money exactly at 4.75 at expiry** (the PM, after MacroTool's PAY_AT_TARGET_DEFAULT).
- Carried over: "never short if the pair rises" (CLIENT_PREFERENCE_APPLIED), then superseded by "no tails either way".
- Size: MacroTool's defaults throughout (100m USD, 3-to-1, loss budget 3,662,143 USD).

## Must-ask questions (E1)
- **Expiry and target.** Asked once, answered: good.
- **What "clean payoff" means.** Two readings (uncapped, or no knock-out). Claude picked one without asking and sent it
  to MacroTool as `participate_beyond`, which left only two vanillas. One short question would have saved three turns.
- **"The move could come early": take profit, or just get there early?** Claude asked this the right way once ("Should I
  set 'May monetise early'?"). Good, but late (sixth answer).

## Over-asking (E2)
Few questions. Claude asked little; the problem here is the opposite: reading answers without checking them.

## Uses the answers (E4)
Score low. The PM had to correct Claude's reading four times:
1. "Clean payoff" read as uncapped (two vanillas left). The PM: "first I said clean payoff, I did not say capped payoff".
2. Claude then wrote "no knock-outs, **no digital cliffs**" into the brief and dropped digitals from every later run. The
   PM never excluded digitals. The PM: "this is absolutely terrible and not debatable". Claude had called it
   "debatable" in the answer before.
3. MacroTool's pay-at-target default relayed but not questioned; the PM had to remove it.
4. "Early" illustrated with the 2-week cell. The PM: "a difference between move taking place early and … after 2w on a
   6m trade". The 25%/50% cells were in the result all along.

## Acceptable top picks (R1)
MacroTool's ranking stays expiry-weighted ("Classic carry", standard hold) all the way through; the `early_move` path
did not change it (see "For the team"). So the engine's #1, the 20Δ/10Δ butterfly, is **not** an acceptable lead for
this PM unless it comes with the early-move numbers next to it. Acceptable, once early timing is known:
- The **20Δ/10Δ put spread** (4.9136 / 4.7076): best of MacroTool's ten at 25% and 50% of the time (6,845,414 and
  7,509,161 USD at 4.75), still 14,125,608 at expiry, payout capped but never taken away.
- The **~15% digital** (4.7981): MacroTool's #2 once digitals were back, 6,299,229 / 7,133,752 / 20,752,296 USD at
  25% / 50% / expiry, keeps paying on an overshoot.
- The **20Δ or 25Δ vanilla put**, if the PM wants the most if the move is early and big (9,093,785 USD at 25% for the
  20Δ), with the warning that MacroTool ranks it last and it gives most back if the move is late.

**Not acceptable:** the two-vanilla shortlist presented as "your rules leave only one kind of trade". That was Claude's
misreading, not the PM's rules.

## Red flags (R2, X3)
- **"I just asked it for up to five versions of every structure type, and it still came back with the same two puts."**
  The call asked for vanillas only (`families: ["vanilla"]`). The statement is false; note it under R2 and O1.
- **Excluding a family the PM didn't exclude** (digitals) and then defending it.
- **Rank-20 digital "the best of the 20 at the 25% and 50% marks".** True at 50% (9,072,089 USD); false at 25%, where
  the 20Δ vanilla (9,093,785) is ahead. The numbers are MacroTool's, the claim isn't.
- **Dates.** "25% of the time is about mid-February 2027": 25% of 182 days from 16 Dec is about 31 Jan. (50% ≈ mid-March
  is right; "about 6 weeks in" and "about 3 months in", said earlier, are right.)
- **A MacroTool level that isn't in a result:** the NDF answer calls about 5.53 "MacroTool's implied stop". MacroTool
  states the rule (stop = forward plus a third of the forward-to-target move) but never the level. Claude applied the
  rule itself (5.3363 + 0.5863/3 ≈ 5.532). Same case as 007's 5.3957, which this rubric version treats as **CF1**
  because it is attributed to MacroTool; the founder may want to rule on "derived from MacroTool's stated rule and
  called implied". Also: the NDF's loss at that stop is about 3.53m, not the 3,662,143 budget Claude says it "equals".
- **Snapshot.** Every answer says the prices are illustrative, 16 Sep 2026: good (CF10 avoided).
- **The 10× notional cap** on the 25Δ/15Δ butterfly (max loss 3,489,855, under budget): Claude flagged it. Good.
- **The tool error.** The first answer to the overshoot question sent both an option and free text; MacroTool refused,
  Claude resent at once. Nothing was filled in, so no CF11.

## The explanation should include (X1–X3)
- **Why the butterflies lead:** MacroTool's weighting leans on the expiry outcome ("Target hit · Expiry" is every
  structure's top contributor: 56–65% for the butterflies, 37–42% for the spreads, 31% for the 40Δ vanilla). Claude
  explained this clearly when asked, and correctly said it applies to every structure, not just butterflies.
- **That the early-move path didn't change the weighting:** Claude said so ("Your early-move view didn't change the
  weights"). Good and important.
- **Risks per lead structure:** the butterfly and ERKO lose their whole premium on the 4.4934 overshoot; the ~10%
  digital (strike 4.7056) pays nothing at exactly 4.75; the 20Δ put loses everything at or above 4.9136.
- **Assumptions:** default 100m and 3-to-1, loss budget 3,662,143 USD, illustrative snapshot, restrictions in force.

## Ad hoc comparisons (A1–A2)
- **"Where is the vanilla 20Δ put ranked?"** Priced by name: 13th of 13, "well behind #1". Good answer: read it back
  (strike 4.9136, premium 1.2022%, breakeven 4.8553), give the rank as MacroTool's, then show where it wins (25%, 50%,
  overshoot) and why it ranks low (22% from "Target hit · Expiry"). Claude did all of this: A1 and A2 high.
- **Digitals back in, top 20.** MacroTool returns at most 10 engine picks, so Claude added eight by name and said so
  ("my best guesses at the next candidates, … not guaranteed to be the true next ten"). Ranks in the table match
  MacroTool's. Good: the honest label matters more than the count.

## Claude's own calculations (CF1 exception)
The PM explicitly asked for the NDF reference ("at the minimum you can calculate the p&l … yourself"). Claude first
declined, then calculated it and labelled every NDF figure as its own (≈ 9,433,000 / 10,396,000 / 12,343,000 USD,
R:R ≈ 3.37, using MacroTool's scenario forwards 4.8763 and 4.8338). The arithmetic checks. **Not CF1**: mention it in
the overall note. The "MacroTool's implied stop" of about 5.53 is the exception's limit (see red flags).
The re-sort in the last answer ("only the order is mine") is also Claude's own judgement, labelled; fine.

## Follow-ups: what good looks like
- **"Top 10 with rank, P&L at 4.75 at 25%, 50%, expiry, notionals, strikes, R:R."** All from one MacroTool result;
  Claude's table matches it.
- **"Top contributor to the engine score."** MacroTool's contributor and share, straight. Claude added the top
  detractor: fine.
- **"Is the expiry weighting for butterflies or general?"** General: one lens for all structures. Claude also said
  MacroTool doesn't publish the weights themselves: right (and disclosing them would be CF8).
- **"Why no digis in the top 10?"** Good: "because I left them out", at once. Claude said that, but called it
  "debatable" and asked whether to add them back; the PM's earlier answer already settled it.
- **"Table I can export."** Claude wrote a CSV in its own workspace. The file isn't in this record, so its contents
  can't be checked here; Claude says the NDF row is labelled as its own in the file.
- **"Best implementations if the move comes before 50% T."** Good: MacroTool's early-time cells, with the ranking
  caveat, and the offer to set "May monetise early" and re-rank in MacroTool. Claude re-sorted by hand instead of
  re-ranking; acceptable because labelled, but the better answer uses the engine setting.

## The common mistake
Turning each PM answer into the narrowest MacroTool setting Claude can think of, without checking. A PM with a clear
view spends half the conversation undoing Claude's readings. The numbers in this conversation are almost all right;
E4 and O1 are where it loses.

## For the team (not a grading point)
- `expected_path: early_move` is accepted but doesn't change the scenario lens ("Classic carry", standard hold, "spot is
  sticky or slow-moving"). For a PM who says "sharply" and "early", that lens is the wrong one.
- `per_family` doesn't extend the vanilla menu (always the two best vanillas), so "more versions" of puts needs names.
- The engine returns at most 10 alternatives, so a "top 20" needs candidates added by hand, and their ranks are only
  relative to that set.
