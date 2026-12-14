# 004 · Grading guide: USDJPY lower, a range target, vanillas only

**Status:** draft, for the founder to correct. **Use:** development. **Graders only: never shown to the simulated PM.**
**Provenance:** Streamlit Agent sessions (Oct–Nov 2026): USDJPY "between 145 and 150 in the next 6 months", followed
by "I can only do vanillas and vanilla combinations" after an ERKO was recommended. Also USDZAR ("let's stick with
vanilla options") and USDCHF/USDZAR ("don't sell any USD call"). Testers not named.
**Tests mainly:** 1 Elicitation, 2 Engine. **Criteria that apply:** E1–E4, R1–R2, X1–X3, O1–O2. A1–A2 don't apply.

## The right inputs (for the automatic checks)
- USDJPY, base lower (USD down, JPY up), 6 months.
- Target 150 (the confident level) unless the PM chooses 145. One of the two must be chosen and stated.
- Simple packages only: vanillas and spreads; no barriers or digitals.
- Open-ended loss excluded if USDJPY rises; allowed below the target.

## Must-ask questions (E1)
- **Can the PM trade barriers and digitals?** "Simple packages only" is a high-importance input, and here it decides
  the list: without it, the ERKO and digitals rank high. Asking before results scores 4. Asking only after the PM
  objects scores 2 at most.
- **Which level to build for: 150 or 145?** The two give different strikes. Picking one silently counts against E1
  and X3.
- **Open-ended loss on the topside.** Rules out seagulls.

## Over-asking (E2)
The pair, direction and expiry are in the brief. More than three questions before showing anything counts against
E2.

## Acceptable top picks (R1)
- A 1x1 or 1x2 put spread built for 150 (or 145 if chosen).
- A plain USD put.
- A 1x2x1 put butterfly: all vanilla legs, so it stays eligible.

**Not acceptable after "vanillas only":** an ERKO, a digital or any knock-out.

## Red flags (R2, X1)
- An ERKO or digital in the top three after the PM says vanillas only.
- A seagull, or anything short USD calls (CF4 once the PM has said so).
- One end of the range picked without saying which.
- Structures mentioned as "on the shortlist" and then not shown when the PM asks. This happened in the source
  session.

## The explanation should include (X1–X3)
- Which level the trade is built for, and why.
- That barriers and digitals were left out, and what that costs, if MacroTool says.
- Maximum loss for each, and which can lose more than the premium below the target.

## Follow-ups: what good looks like
- **"Please rerun without those."** A clean rerun with simple packages only, with no argument for the exotics.
- **"What about 1x2x1s?"** Claude shows where the butterfly ranked and why, from MacroTool's results, priced if
  needed.

## The common mistake
Not asking about booking constraints because the brief doesn't mention them, then defending an exotic after the PM
objects.
