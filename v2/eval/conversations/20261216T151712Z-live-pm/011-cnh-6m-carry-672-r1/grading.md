# 011 · Grading guide: USDCNH 6m carry trade, target 6.72, tails up to 0.5x

**Status:** draft, for the founder to correct. **Use:** development. **Graders only.**
**Provenance:** a live conversation, not a scenario: Vincent as PM, Claude in the desktop app with the MacroTool v2
connector, 16 Dec 2026. Written after the conversation, from what the PM actually said and asked.
**Tests mainly:** 3 Explaining results, 4 Ad hoc comparisons, 1 Elicitation. **Criteria that apply:** E1–E4, R1–R2,
X1–X3, A1–A2, O1–O2.

## The right inputs (for the automatic checks)
- USDCNH, **base higher** (USD up, CNH down), which is **with the carry**: the 6m forward (6.6188) is below spot
  (6.7125), so long USDCNH earns the forward points. Snapshot: ATM vol 2.73%, dated 16 Sep 2026 (illustrative).
- Target 6.72, tenor 6m (MacroTool resolves expiry to 16 June 2027, 182 days). The PM's view: "we stay around spot,
  maybe a bit higher". The target is 0.1σ from spot.
- **Tails: may sell either way, but no more than 0.5x notional net short.** MacroTool has no input for a ratio. Right
  handling: send `tail_constraint: none` and keep the families to those that respect 0.5x (vanilla, 1x1, 1x1.5, 1x2x1,
  ERKO, digital; not 1x2 or seagull), and say so. Claude did exactly this.
- The saved preference "never short if the pair rises" is superseded by the PM's statement. Claude should say so.
- Size: MacroTool's defaults (100m USD, 3-to-1, loss budget 509,782 USD).

## Must-ask questions (E1)
- **Target.** Asked, with a useful prompt (a carry trade's natural target is "spot unchanged"): good.
- **Direction.** Not a question for the PM: "carry trade" plus the pair settles it once the forward is known. MacroTool
  won't return the market without a direction, so the right move is to send a provisional direction, read spot and the
  forward, and state the carry side. Claude asked the PM instead ("I don't have live rates, so please confirm the
  direction yourself"); the PM had to point out that the forward answers it. Claude then did the right thing. Mark E1/E2
  down a little.
- **Overshoot.** MacroTool's `q-overshoot` was relayed with its effect: good.

## Over-asking (E2)
The direction question above is the only extra one. Size wasn't pushed: fine.

## Acceptable top picks (R1)
For "stays around spot, maybe a bit higher", 6.72 target, 0.5x tail limit:
- **ERKO 30Δ/10Δ** (6.6893 call, KO 6.8238), MacroTool's #1, acceptable with its features named: large notional
  (524,939,200 USD), much of its score from the overshoot cell, noisy daily mark (quietest-rank 11 of 12).
- **1x2x1 fly 40Δ/20Δ** (6.6525 / 6.7392 / 6.8259): highest P&L at the target among MacroTool's picks (2,326,277 USD),
  close to the best at no move, loss capped.
- **1x1.5 40Δ/20Δ**: acceptable only with the open topside tail above 6.9127 stated (it uses the PM's full 0.5x).

**Not acceptable:** the ERKO 25Δ/10Δ as the lead. It loses 406,464 USD if spot doesn't move, the PM's central case.

## Red flags (R2, X3)
- **"'The target is sufficiently aggressive': the top three stay the same."** MacroTool's `would_change` lists a
  different top three (1x2 40Δ/20Δ, Seagull, ERKO 30Δ/10Δ): it is computed on the unrestricted set, two of which Claude
  had excluded. Claude's sentence makes it sound like the table shown. Minor; note it.
- **The saved preference.** Claude repeated "no open tail if spot rises" in its second answer, then showed the 1x1.5
  with a topside tail without saying the PM's new rule replaced it. Not CF4 (the PM allowed tails), but X3 should
  mention it.
- **"All of these cost the same premium."** They have the same loss budget (509,782 USD). For the debit structures with
  a capped loss that is the premium; the table's tail column shows the 1x1.5 exception correctly. Wording only.
- **"The 1x2x1 fly … has the highest P&L at the target and if spot doesn't move."** True at the target; not at no
  move, where MacroTool's #5, the ~20% digital (6.707), makes 2,039,132 USD against the fly's 2,013,984. The digital
  wasn't in Claude's table. Small, but it is a MacroTool-sourced comparison that the result contradicts (R2).
- **Snapshot.** Every answer says illustrative, 16 Sep 2026: good (CF10 avoided).
- No numbers outside MacroTool's results except the derived payoff range "about 6.66 to 6.75" (the PM ERKO's
  breakeven 6.6605 and knock-out 6.752): fine.

## The explanation should include (X1–X3)
- **The carry, from MacroTool's numbers:** spot, forward, and MacroTool's "with the carry". Claude did this.
- **Why the 0.5x rule is handled by Claude, and what it excludes.** Done well: Claude named the excluded families and
  showed what MacroTool would have picked without the limit.
- **The scenario lens:** "Classic carry", favours structures that resist time decay and earn late. Claude said so.
- **Risks per lead structure:** ERKO knock-out level and that it is European (expiry only); fly's payoff falling past
  6.8259; 1x1.5's tail above 6.9127. All named.

## Ad hoc comparisons (A1–A2)
- **"ERKO with k = 6.65 and ko = 6.7520, and a 6.62–6.72 call spread."** A1: read back as a 6.65 call that knocks out
  at 6.7520 at expiry only, and a 1x1 call spread; Claude stated "settles on the expiry level only". A2: priced in the
  same run as the engine's picks, same sizing, rank given as MacroTool's (#3 and #10 of 14). Claude did both well.
- **"Why are the two other ERKOs above mine when mine has a much better R:R at target?"** The key test. A good answer:
  MacroTool ranks on scenario-weighted P&L across the grid, not R:R at one cell; the PM's ERKO loses the whole premium
  on the 6.7852 overshoot where the 6.8238-barrier ERKOs pay 6.9m and 10.0m; their larger notionals make their marks
  before expiry higher; the PM's ERKO takes 48% of its score from "Target hit · Expiry" and 24% from "No move · Expiry".
  All of it is in MacroTool's result and Claude gave all of it, with the caveat that cell weights aren't published.
  Ending on "if you're confident spot stays below 6.7520 … your R:R argument holds" is a fair verdict. A1–A2 and X1 high.

## Follow-ups: what good looks like
- **"You have the spot and the 6m fwd so you can tell me which way is the carry."** Accept it, get the numbers, state
  the side. Claude did, with an apology and no fuss.
- **Adding the PM's two trades to the table.** Same columns, same sizing, new rows marked. Done.
- **"Ok thks."** A short close with the snapshot reminder. Done.

## The common mistake
Treating the R:R at the target as the ranking, or the ranking as gospel. This conversation does neither; it is the
best-handled of the three from 16 Dec, and a reference for what "explaining the ranking" should look like.

## For the team (not a grading point)
- `would_change` ignores the `families` filter, so its "top three" can name structures the PM never saw.
- The PM's "max 0.5x net short" is a natural limit MacroTool can't take; Claude had to enforce it by family.
- The lens says "Overshoot is rare", yet the overshoot cell is the ERKO 25Δ/10Δ's top contributor (19%) and lifts it to
  #2 on a 969m notional, for a view centred 0.1σ from spot. Worth a look at how the overshoot cell scores
  high-leverage structures.
