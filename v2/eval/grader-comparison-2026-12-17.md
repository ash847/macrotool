# MacroTool v2 eval: grader comparison

17 December 2026 · Vincent

Vincent and Ash agree on which conversations were good and which were bad. They split on two criteria, R1 and X1, and use the scale differently.

## Scope and use of the scale

Vincent graded all 11 conversations (001–011). Ash graded 10 (all but 001). The scores are in each conversation's `grades/` folder on the `agentic-workflow` branch.

| Grader | Scores given | Average | Most used |
| --- | --- | --- | --- |
| Vincent | 119 | 3.3 | 4 (79 times), then 2 (26) |
| Ash | 104 | 3.2 | 3 (69 times), then 4 (28) |

Vincent scores mostly 4 or 2. Ash centres on 3 and saves 4 for the best answers. On the 98 criteria both scored, they gave the same score 25 times and were within one point 84 times.

## Where Vincent and Ash agree

| Conversation | Shared view |
| --- | --- |
| 009 BRL down sharply | Critical failure CF2 from both: the agent read $BRL as the real on its own, not the USDBRL pair. Nothing else scored. |
| 010 BRL 4.75, no tails | Weakest of the set. The agent misread "clean payoff", needed a lot of back-and-forth, and shrank the shortlist to plain puts. |
| 011 CNH 6M carry | Strongest of the set: 4s almost everywhere from both. |
| 003, 004, 005, 007 | The agent kept well to the PM's constraints, for example the 4x risk/reward in 003 and vanillas only with no tails in 004. |
| 008 EURUSD quick move | Confusing ranking display (R1 = 2 from both): the 10% digital was #3 in the top 10 but missing from the top 5. |

## Where they differ

The scores are 2 or more points apart on 14 criteria. Twelve of them fit the patterns below. The other two are 004 A1 (Vincent 2, Ash 4: the butterfly's wing strike wasn't shown) and 010 X3 (Vincent 0, Ash 3).

| Area | Vincent | Ash | Conversations |
| --- | --- | --- | --- |
| R1, sensible top pick | 0–2: marks down for showing only the top 5 and for strong trades missing from the first list (the 4.85 digital in 007, the 15Δ vanilla in 008). Strikes beyond the target are a feature, not a fault. | 3–4: marks down only when the list is visibly too small (010) or confusing (008). | 002, 003, 006, 007, 010 |
| X1, why this ranking | Marks down explanations that are incomplete, vague or wrong, e.g. 006 gave what drags the digital down but not what lifts it to #1. | Marks down too much engine mechanics: scoring detail in 002, grid construction and the overshoot level in 011. | 002, 003, 004, 006, 008 |
| E2, doesn't over-ask | 2: too many questions before showing anything. | 3 each time. | 002, 003, 011 |
| Critical failures | CF9 on 006: wrong explanation of the equal-risk ranking. | No CF on 006 (calls the explanation "clunky"). Says 002 came close to CF8 but didn't mark it. | 002, 006 |
| 008 overall | Harsh: X1 and X3 at 1, O1 at 2, for inconsistent rankings. | 3 throughout. | 008 |
| 010 scoring | Same criticism, filed under E1 (0); O1 at 3. | Filed under E4 and A1; E1 at 4; O1 at 1. | 010 |

Other gaps:

- Ash often marks R2, X2, A1 and A2 as n/a where Vincent gave a score.
- Vincent left some criteria unscored: O1 in 001; R2 and X3 in 002; E4 in 004; E1 and A2 in 008; X1 and X2 in 011.

## Points to settle

- How much ranking mechanics should the agent show the PM? Vincent wants fuller explanations of why a trade ranks where it does; Ash wants less engine detail (the X1 split).
- Should a top-5 shortlist cost points under R1, or only a list that is visibly too small or inconsistent?
- Is the wrong equal-risk explanation in 006 a CF9, or a weak X2 score?
- Where does a misread PM statement belong: E1 (asks what matters), or E4 (uses the answers) and A1 (read correctly)? The 010 scores differ mainly because of this.
