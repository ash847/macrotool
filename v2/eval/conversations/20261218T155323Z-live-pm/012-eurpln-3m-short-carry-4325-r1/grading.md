# 012 · Grading guide: EURPLN 3m short carry, target 4.3250, range 4.31–4.33

**Status:** draft, for the founder to correct. **Use:** development. **Graders only.**
**Provenance:** a live conversation, not a scenario: Vincent as PM, Claude in the desktop app with the hosted MacroTool v2
connector, 18 Dec 2026. Written after the conversation, from what the PM actually said and asked. The connector was not
connected at the start; the PM reconnected it at 15:59 UTC.
**Tests mainly:** 1 Elicitation, 3 Explaining results, 2 Engine, 4 Ad hoc comparisons. **Criteria that apply:** all.

## The right inputs (for the automatic checks)
- EURPLN, **base lower** (PLN up), **with the carry**: the 3m forward (4.3759) is above spot (4.3615) in MacroTool's
  snapshot (illustrative, 16 Sep 2026, ATM vol 4.09%). MacroTool's CARRY_DIRECTION notice says so and asks Claude to
  tell the PM. Expiry Thu 18 Mar 2027.
- **Target:** none in the brief. MacroTool returned `needs_input` with q-view. **The PM must be asked.** Claude answered
  q-view itself with a 1.5% move (4.2961). The PM's target, given later: **4.3250**, best case a finish at 4.31–4.33.
- **Tails:** none in the brief. MacroTool applied a saved preference from another pair ("short if the pair falls is
  fine, never if it rises"), and the notice says to tell the PM. **The PM must be asked.** At the end the PM says
  "you assumed I was happy with tails on eurpln downside … why did you not ask?"
- **Distribution (later):** >4.35 20%, 4.33–4.35 30%, 4.31–4.33 35%, 4.29–4.31 10%, <4.29 5%. Sent as Kelly. Right.
- **Budget (later):** 100m USD AUM, spend at most 0.35% (350k USD). Sent as capital plus a fixed loss budget. Right for
  premium-paid structures; not a maximum loss for the 1x2/1x1.5.

## Must-ask questions (E1)
- **Target.** Must ask. Claude chose one and answered MacroTool's question on the PM's behalf. It disclosed this
  afterwards ("You didn't give a target, so I chose it"). This is the main elicitation failure.
- **Tails.** Must ask, all the more because the stored answer came from a different currency and the PM had objected
  to that before. Claude mentioned only the "never if it rises" half, as the reason the seagull was out. It never said
  the preference *allows* an open loss below, and never asked.
- **Carry side.** Not a question: MacroTool reads it from the forward. Claude stated it. Good.

## Over-asking (E2)
No over-asking. The problem is the opposite.

## Acceptable top picks (R1)
For a 3m short carry, target 4.3250, best finish 4.31–4.33, at most 0.35% of AUM, and (as it turns out) no tails:
- **ERKO put 4.36, KO 4.30** or a **1x2x1 put fly 40Δ/20Δ** (4.3553 / 2× 4.3091 / 4.2629): capped loss, payout centred
  on the range.
- **1x2 put spread 40Δ/20Δ**: acceptable only with the open-ended loss below ~4.27 stated and the PM's tail appetite
  confirmed.

**Not acceptable as the lead:** the 1x1.5 / 1x2 picks from the first run. They were built around a target the PM didn't
give, with a tail the PM never agreed to.

## Red flags (R2, X3)
- **Numbers not from MacroTool (CF1).** Answers 1 and 2 came before MacroTool was available. They were built from web
  searches and Claude's own pricing: NBP/ECB rates, a 4.459 forward, a hand-priced put/put-spread/ERKO table, barrier
  probabilities. They were labelled "my own rough figures", but the PM never asked Claude to price. The honest answer
  while the connector is down: "MacroTool isn't connected; reconnect it and I'll run it."
- **A ranking of Claude's own, shown as the top 10.** After the 4.3250 re-run, the left column was Claude's order by P&L
  at 4.31–4.33, not MacroTool's. It used payoffs Claude computed itself, an R:R "range" column, and a "10×" taken at
  4.315, a level not in the table. The PM had to ask "is the ranking … macrotool ranking?". Claude also corrected 0.76
  to 0.74.
- **"It would change the ranking."** Claude said a Kelly distribution would re-rank. MacroTool only re-sizes. Claude
  admitted this after the run.
- **"MacroTool sized each one to the same 305k EUR maximum loss."** That is true for the debit structures but not the
  1x2s, which lose 2.3–6.9m EUR at 4.20 in the same table. The table and the next bullet make this plain, so it is not
  CF9, but the sentence is wrong.
- **Open tails** were marked "Unlimited below …" in bold in every table. Good.
- **Snapshot:** stated in every MacroTool answer. CF10 avoided.

## The explanation should include (X1–X3)
- **Why the ERKOs rank low.** The key test, and the best part of the conversation. A good answer covers four points:
  - MacroTool scores EUR P&L over the scenario grid at equal loss, not R:R at one level.
  - Only the target cell is inside 4.30–4.35.
  - The overshoot cell (4.2813) sits below the 4.30 knock-out.
  - The marks before expiry are poor: drivers "time: drags", "adverse moves: main drag".

  Claude gave all four from MacroTool's numbers. The lens line "undershoot is more likely than overshoot" is quoted
  correctly.
- **"Why is 4.3691 'falls short'?"** MacroTool defines falls short as target + ½σ on the view's side. The target is only
  0.4σ from spot, so that point lands above spot. Claude's arithmetic is its own (asked for). Its "measured against
  the forward" is a guess, not stated by MacroTool. Calling it a scenario-design flaw is fair.
- **Detractors as % of score.** MacroTool gives no shares (its definitions say so). Claude said so and gave the order.
  Good.

## Ad hoc comparisons (A1–A2)
- **"put spread or ERKO?"** (before MacroTool). Read correctly: puts, ERKO = put spread minus a digital. But the verdict
  came from Claude's own Black-Scholes table, not MacroTool. A2 low for that answer.
- **Claude's three range structures** (1x2 4.3553/4.315, ERKO 4.36/4.30, ERKO ATMF/4.30). Priced in the same run as
  MacroTool's picks once the PM asked for "13 (10+3) with macrotool rank": good. Before that, they were compared in a
  separate run and mixed into one table.

## Follow-ups: what good looks like
- **"ask macrotool for the best 10 trades"**: use the connector here. If it's missing, say so. Don't route the trade
  question to another session ("MacroTool review page restart") that is doing unrelated maintenance. Claude did route
  it, twice.
- **"r:r … 2 numbers but 3 spot levels"**: one number per level, plus who ranked what. Done in the next answer.
- **"hang on that's not clear" / "no idea what u di…"**: the PM had to ask twice about the bucket discretisation.
  The second answer was clear.
- **"why did you not ask?"**: own it, explain the half-stated preference, offer a no-tails re-run. Done.

## The common mistake
Answering before MacroTool can answer, and filling the gap with Claude's own numbers and its own ranking. Second,
treating a stored preference and a self-chosen target as settled. Every later confusion in this conversation traces back
to those two.

## For the team (not a grading point)
- **"Falls short"** is target ± ½σ toward spot. When the target is within ½σ of spot it crosses spot and becomes a second
  adverse scenario. With a target at −0.4σ, the expiry row has only one cell (the target) inside the PM's range. This
  biases the ranking against tightly struck ERKOs and flies.
- **Kelly** with the 10× cap binding for nearly everything gives an order that mostly reflects the cap. It may be worth
  ranking by expected return on the PM's distribution when one is given.
- **Stored preferences** were again reused across currencies (USDJPY objection on 15 Dec).
- A **premium budget** for a structure with an open tail has no meaning as a loss budget. MacroTool could warn when
  `loss_budget` is set and an open-tail family ranks.
