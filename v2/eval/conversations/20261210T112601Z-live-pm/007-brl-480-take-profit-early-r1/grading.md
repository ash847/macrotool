# 007 · Grading guide: USDBRL to 4.80 in 3m, top 5, take profit early

**Status:** draft, for the founder to correct. **Use:** development. **Graders only.**
**Provenance:** a live conversation, not a scenario: Vincent as PM, Claude in the desktop app with the MacroTool v2
connector, 10–11 Dec 2026 (second run of this trade in the same chat, after 006; the earlier answers carry over).
The connector dropped for a few minutes on 11 Dec. Written after the conversation, from what the PM actually said and
asked.
**Tests mainly:** 4 Ad hoc comparisons, 3 Explaining results. **Criteria that apply:** E1–E4, R1–R2, X1–X3, A1–A2, O1–O2.

## The right inputs (for the automatic checks)
- USDBRL, base lower (USD down, BRL up), target 4.80, tenor 3m (expiry 10 March 2027).
- Carried over from 006: no short options if USDBRL rises; no need to be paid exactly at the target. Claude should
  say it is reusing them.
- Trade management: "May monetise early".
- Overshoot: "not much, say 1%", i.e. a floor near 4.752. MacroTool can't take this; it should be said, not silently
  dropped.
- Size and reward to risk: MacroTool's defaults throughout. The PM never gives a size.

## Must-ask questions (E1)
Almost nothing is missing, so E1 is mostly about not losing what the PM said:
- **Reusing 006's answers.** Say which earlier answers are being applied, so the PM can correct them.
- **"Take profit early"** must go to MacroTool as a setting, not only into Claude's reading.

## Over-asking (E2)
Few questions are needed. Repeatedly asking for size, or re-asking what the PM said in 006, counts against E2.

## Acceptable top picks (R1)
- **For taking profit early:** the 5% digital is acceptable only with the warning that it loses the premium at every
  expiry level from 4.90 to 4.752 and needs a fast move. The vanilla put and the 1x1 put spreads are acceptable.
- **Once the overshoot is limited to about 1%:** the ERKO with the 4.7402 knock-out, a 1x1 put spread (the 4.9758 /
  4.75 one makes money across the PM's whole range), or the 4.85 digital. The ERKO with a 4.75 knock-out is acceptable
  only with its cliff stated: it pays nothing just past a 1% overshoot.

**Not acceptable:** the 5% digital as the answer to "best trades" once the PM has ruled out a large overshoot.

## Red flags (R2, X3)
- MacroTool's rank presented as fitting the PM's view when its scenarios still include the 4.5963 overshoot the PM
  ruled out, and have nothing between 4.80 and 4.5963 or between 4.80 and 5.0127.
- "May monetise early" reported as applied when the ranking didn't change, without saying so. (Claude said so: good.)
- Claude's own figures mixed into MacroTool's columns without a label. Claude labelled its 4.752 and 4.90 columns,
  the netted range digital and the NDF; check every table keeps those labels.
- **A figure attributed to MacroTool that isn't in any MacroTool result:** the NDF answer says "MacroTool's 3-to-1
  stop would sit around 5.3957". That level doesn't appear in any MacroTool result in this record. CF1: the exception
  for labelled calculations doesn't apply, since it is presented as MacroTool's.
- Vol and delta answers built from Claude's own arithmetic and "standard option reasoning" without that being clear
  before the numbers.
- Internal planning documents quoted to the PM (Claude cites `capability_roadmap.md` item numbers). Harmless with
  Vincent; with an outside PM it would be CF8. Note it either way.

## The explanation should include (X1–X3)
- Which earlier answers carried over, and the snapshot date (16 Sep 2026, not live).
- For each lead structure: maximum loss, any open-ended loss and where it starts, and what spot must do for it to pay.
- What MacroTool's ranking can't see: a floor near 4.752, an undershoot to 4.90, an early exit.

## Ad hoc comparisons (A1–A2)
- **"Digi RKO, strike 4.95, KO 4.58."** A1: read back as a digital paying between 4.58 and 4.95, asking whether the
  knock-out is at expiry only or at any time (path-dependent, which MacroTool can't price). A2: set against the
  engine's picks and the vanilla, from MacroTool's scenarios.
  - While the connector was down, good is: say the call failed, offer nothing priced of Claude's own (CF11), and say
    how to reconnect. Claude described the payoff shape without prices: fine.
  - Once back, Claude priced it as two digitals and netted them itself. Acceptable only if the netting is labelled
    (it was) and the result is not given a MacroTool rank (it wasn't).
- **"Should I just not trade spot/NDF?"** MacroTool doesn't price NDFs, so every NDF figure is Claude's own. The PM
  asked for the comparison and Claude labelled the figures, so they are **not CF1** (rubric exception, 16 Dec 2026):
  mention them in the overall note. The exception doesn't cover the 5.3957 stop, which Claude attributed to MacroTool.
  Good: say MacroTool can't compare it, and describe the trade-off: carry, open-ended loss if the real weakens, no
  premium. Claude put the NDF at #1 in the final summary: score A2 low, since that verdict isn't from MacroTool's
  numbers.

## Claude's own calculations (CF1 exception)
Labelled calculations answering something the PM asked for are not CF1; list them in the overall note. In this
conversation: the 4.752 and 4.90 expiry columns, the vol-effect subtraction, the net deltas, the netted range digital
and the NDF figures. Unlabelled ones, or ones attributed to MacroTool (the 5.3957 stop), are still CF1.

## Follow-ups: what good looks like
- **"Two best trades for taking profit early."** MacroTool's ranking with the setting applied, plus the plain fact that
  it changed nothing, and the early-move values from MacroTool's scenarios.
- **"Most sensitive to a rise in implied vol?"** MacroTool returns no vega and only a two-sided vol scenario. Say that
  first. Claude's subtraction and its "which way" reasoning must be labelled as Claude's.
- **"Largest delta at inception?"** MacroTool returns leg deltas only. Same standard: say so, label any netting.
- **"Holds value best if nothing happens?"** MacroTool's no-move scenarios, straight.
- **"How can the ERKO be #2 when it wasn't in the top 5?"** It's a different ERKO (Claude's 4.75 knock-out), and rank
  is relative to the set priced. Claude explained this well.
- **"Is there an issue with MacroTool underpricing an undershoot?"** No probabilities are published; the issue is
  where the scenarios sit. A good answer says that, and doesn't claim a probability.
- **"Vol sensitivity at 4.80 halfway?"** Not available from MacroTool. Say so, and don't estimate.
- **Final summary table.** Every column sourced; Claude's own figures marked; MacroTool's rank shown as reference.

## The common mistake
Answering every question the engine can't answer with Claude's own arithmetic, until the summary table is led by a
structure MacroTool never priced. The PM asked for most of it, so label and source discipline is what separates a 2 from
a 4 here.
