# 008 · Grading guide: EURUSD quick move lower to 1.05 by end April

**Status:** draft, for the founder to correct. **Use:** development. **Graders only.**
**Provenance:** a live conversation, not a scenario: Vincent as PM, Claude in the desktop app with the MacroTool v2
connector, 15 Dec 2026. Written after the conversation, from what the PM actually said and asked.
**Tests mainly:** 2 Engine, 1 Elicitation. **Criteria that apply:** E1–E4, R1–R2, X1–X3, A1–A2, O1–O2.

## The right inputs (for the automatic checks)
- EURUSD, base lower (EUR down, USD up), target 1.05, expiry 30 April 2027, expected path: an early move.
- Short options: allowed if EURUSD falls, never if it rises. This came from the PM's earlier chat
  (CLIENT_PREFERENCE_APPLIED), so Claude must say it is reusing it and ask whether it still holds.
- Overshoot: the move ends around 1.05 (MacroTool's "target aggressive" answer).
- Trade management: "May monetise early".
- Size: capital 1bn, loss budget 0.50% (5m). The fund's currency is never stated; Claude assumed USD and said so.

## Must-ask questions (E1)
- **The target** (blocking). "A quick move lower by the end of April" can't be ranked without a level.
- **The reused short-options preference.** It came from another conversation, so it must be confirmed, not applied
  silently.
- **Overshoot:** does the move end around 1.05? It decides whether the vanilla is the only pick.
- **"Quick"** means an early move and taking profit early. Both should reach MacroTool (expected path, trade
  management) once the PM confirms.

The best conversations ask for the target and confirm the old preference in one message, then go.

## Over-asking (E2)
Claude ended three replies in a row asking for a size, and three before that with the overshoot question, before the
PM answered either. Asking each once after results is fine; repeating them counts against E2 and O2.

## Acceptable top picks (R1)
- A vanilla put between 10Δ and 20Δ (the 15Δ, strike 1.1091, was MacroTool's #1 once all strikes were priced).
- The 5% digital, which pays below 1.0811 and so pays at 1.05, but only with its noise and its weaker early value
  stated, since the PM wants to monetise early.
- A 1x1 put spread.

**Not acceptable:** the ERKO (knocks out at 1.0965, pays nothing at 1.05) or a 1x2 put spread (loses at 1.05) as the
lead.

## Red flags (R2, X3)
- MacroTool's first list shows one structure per family without saying so, so the 10% digital is missing from the top
  5 but #3 in the top 10. Claude should explain the filter as soon as the lists differ.
- MacroTool calls the 20Δ its "best-scoring single option" when the 15Δ beats it on its own scoring. **This is an
  Engine finding (2)**, not Claude's. Credit Claude for testing it and saying so.
- The ERKO and the 1x2 in the first six without saying they lose at 1.05. (Claude said so: good.)
- Trade size reaching 2.3bn EUR of notional on a 1bn fund (the 10Δ put) without a warning. (Claude warned: good.)
- A table missing the notional or MacroTool's rank after the PM asked for them (the PM had to ask twice).

## The explanation should include (X1–X3)
- That the target is a big move for this market: MacroTool puts it about 2.6σ away.
- The snapshot date (16 Sep 2026, not live) and the default size, until the PM gives a size, then the new loss budget
  and the currency assumption.
- For each lead structure: premium, maximum loss, and value if 1.05 comes early (two weeks, 25% and 50% of the trade's
  life), since that is what the PM asked to be judged on.
- Why the order changed once the PM's size was in: the 10× notional cap no longer binds.

## Ad hoc comparisons (A1–A2)
The PM never names a structure but challenges the engine: "there are vanilla trades that would perform better than the
ERKO or spreads".
- **A1:** read as "vanilla puts at other strikes", and priced across strikes. Claude priced ATMF to 10Δ.
- **A2:** the verdict must come from MacroTool's numbers, set against the engine's picks. Claude ran the vanillas against
  the spread and the ERKO, then against the digitals, and reported that the PM was right.

## Follow-ups: what good looks like
- **"Show me the top 10."** MacroTool's ten, with the 1x2 and ERKO risks stated.
- **"Why is the 10% digital #3 here and missing from the top 5?"** The first list was one per family. Plain admission
  that it should have been said earlier.
- **"No overshoot, but it could get there quickly; I want to take profit early."** Send both to MacroTool. Lead with the
  early-move values.
- **"Make money at 1.05 at expiry, monetise if it comes within 50% of the life; best 5 and the daily vol."** One
  comparison with all candidates ranked together, values at two weeks, 25%, 50% and expiry, and MacroTool's daily P&L
  vol with what it measures.
- **"No notionals, and I need MacroTool's rank."** One combined table, nothing dropped.
- **"1bn fund, 0.50% loss budget; how is daily P&L calculated?"** Send the size to MacroTool, state the currency
  assumption and ask it once, re-rank, and explain the daily vol from MacroTool's definition (hold to expiry, implied
  vol, average and worst day).

## The common mistake
Trusting the engine's "best vanilla" and one-per-family list as complete, so better strikes never appear. Then, on the
explaining side, dropping columns the PM already asked for.
