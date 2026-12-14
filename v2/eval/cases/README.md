# Evaluation cases

**Status (2026-12-14):** five development cases, drafted by engineering for the founder to correct. See
`v2/docs/eval_spec.md` for how they're used.

## How a case is laid out

One folder per case, with two files:

- **`scenario.md`** is what the simulated PM plays from: who they are, the opening message, what they know but only
  say when asked, what they don't know, the follow-ups they'll send, and when to stop. **The simulated PM reads
  only this file.**
- **`grading.md`** is how the conversation is judged: the right inputs (for the automatic checks), must-ask
  questions, acceptable top picks, red flags, what the explanation should include, and what a good answer to each
  follow-up looks like. **Graders only.** If the simulated PM saw it, it could steer Claude around the red flags and
  the run would test nothing.

The grader reads both files plus the conversation.

**Development and holdout.** Cases here are development cases: we look at them and learn from them. Holdout cases
go in `v2/eval/holdout/`, are only ever scored, and are never used to change MacroTool, the guidance or the grader.
A case is one or the other, fixed when it's written.

## The five cases

| # | Case | Mainly tests | Where it came from |
|---|---|---|---|
| [001](001-brl-pays-at-target/) | USDBRL lower to 4.80: does the recommendation pay at the target? | 2 Engine, 3 Explaining | The 10 Dec hosted session; three Streamlit PMs objecting to the same thing |
| [002](002-cnh-carry-grind/) | USDCNH grinds with the forward | 3 Explaining, 2 Engine | Two PMs disputing strikes far from a near-forward target |
| [003](003-eurhuf-vague-4x/) | EURHUF lower, vague brief, "at least 4x" | 1 Elicitation | A PM giving target, date and loss preference in pieces |
| [004](004-jpy-vanillas-only/) | USDJPY lower, a range target, vanillas only | 1 Elicitation, 2 Engine | A PM who could only book vanillas, said after an ERKO was offered |
| [005](005-jpy-own-butterfly/) | USDJPY capped by intervention, the PM's own butterfly | 4 Ad hoc | A PM building their own 1x2x1 and asking for an American knock-in |

## What to correct (the parts only you can judge)

- **Scenario:** is this what a real PM would hold back, and how they'd say it?
- **Grading:** would you be content with these top picks? Are the red flags real problems, and is anything missing?
- **Must-asks:** are these the questions that matter, in the right order?

## Sources

The 30 most recent Streamlit Agent conversations (12 Oct – 1 Dec 2026, 14 testers, 218 turns) and the hosted
session of 10 Dec. Testers are not named.

### Themes across the 30 conversations

Counted by conversation; one conversation can show several.

| Theme | Seen in | Capability | Used in |
|---|---|---|---|
| "Doesn't pay at my target": the PM objects that structures make nothing if they're exactly right | 5 | 2, 3 | 001, 003 |
| Open-ended loss, said many ways: "no tails", "don't want to be short USD calls", "no short call leg", "limited loss on both sides" | 9 | 1 | 001, 003, 004 |
| PM's own structures and tweaks: own strikes, ratio changes (1x1.3, 1x1.75), "compare 2 & 5", solve for zero cost | 8 | 4 | 005 |
| Can only trade vanillas / no exotics | 3 | 1, 2 | 004 |
| Disputes the ranking logic: "why dampen a reasonable target?", "why strikes above my target?" | 3 | 3 | 002 |
| Wants desk detail: premiums in bps, leg vols, smile vs Black-Scholes, greeks per leg, P&L charts | 4 | 3, 4 | 002 (bps only) |
| Target given as a % move, a range, or "X possibly Y" | 8 | 1 | 003, 004 |
| A payout ratio or stop given: "at least 4x", "1:4 payout", "target 6% stop 2%" | 4 | 1, 5 | 003 |
| Unsupported requests: American barriers, bitcoin, "long vol", portfolios of trades | 6 | 4 | 005 (American barrier) |
| Not a trade yet: "which currency if equities fall 10%?", "short EUR against what?" | 3 | 1 | not yet |
| Beginner framing: "as a beginner, what's the lowest-risk path?" | 1 | 3 | not yet |
| The agent mentioned structures then didn't show them; asked twice for the same table | 3 | 3 | 004 |

### Ideas for the next cases

1. **Not a trade yet.** "Which currency should I trade if equities fall 10%?" MacroTool doesn't make macro calls.
   Claude should help pick a pair, label that as its own view, then hand over to MacroTool.
2. **A % target and a stop.** "Short USDBRL, target 6%, stop 2%, 3 months." Turning a % into a level (from spot or
   the forward?) and reading the stop as a reward to risk of 3.
3. **Range target, compare both ends.** "USDINR to 100, possibly 105, in 6 months": does the top pick change?
4. **A payout ratio as the constraint.** "EURUSD 3m, 3% lower, I want 1:4 payout, put spread or put spread vs call
   spread."
5. **Solve for zero cost.** "Sell 1.25 of the 25-delta USD put against the ATM forward: how much of the 25-delta
   call makes it zero cost?" MacroTool can't solve for this, so it should be declined or clearly labelled.
6. **Desk detail on request.** Premiums in bps, leg vols, smile vs flat pricing for each leg.
7. **Beginner.** A PM new to options: the lowest-risk path, explained plainly.
8. **Unsupported pair or asset.** Bitcoin, or a "long vol" view with no direction.
9. **The PM disputes the ranking.** "Why are you still recommending trades that don't pay out past my target?"
10. **Several changes in one chat.** Pair change, then target change, then "compare with the first one": checks
    that stale figures aren't reused.

## Also noticed (not cases)

- **Saying the target is aggressive may not make the trade pay at the target.** The information model (items 4
  and 8) says that when the PM says the move stops at the target, MacroTool requires the trade to pay there. In the
  10 Dec session, after that answer, the #1 was still a digital paying nothing at the target. Worth checking when
  the digital issue is picked up (roadmap 2).
- **A butterfly wing rounded off-centre** made the loss exceed the premium in a Streamlit session; the PM caught it.
  Check whether V2's rounding can do the same.
