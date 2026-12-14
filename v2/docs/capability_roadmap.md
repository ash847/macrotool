# MacroTool V2: capability roadmap

The founder's view for decisions (2026-12-10). `PLAN.md` stays the build plan, organised by component; this page
organises the same work by what the PM gets. Updated whenever work lands or plans change. Each "next" item is meant
to be built, tested and iterated in 2–3 days at most.

Status key: **Have** = live on the hosted server · **Working on** = in flight now · **Next** = plausible next
additions, not yet agreed. ⚑ = needs a founder decision first (engine changes are shared with the Streamlit app;
live model runs cost money).

```mermaid
flowchart LR
  classDef have fill:#d9f2e3,stroke:#2e7d4f,color:#123
  classDef doing fill:#fff1c9,stroke:#b8860b,color:#321
  classDef next fill:#eef1f6,stroke:#7a869a,color:#222,stroke-dasharray:4 3
  classDef hold fill:#f3f3f3,stroke:#aaa,color:#777

  subgraph C1["1 · Elicitation"]
    direction TB
    H1["HAVE: what MacroTool needs, ranked by importance;<br/>questions after results, with tested effects;<br/>remembered answers; PM-words hints"]:::have
    W1["WORKING ON: first real sessions (Vincent)"]:::doing
    N1a["NEXT: worked examples of good questioning"]:::next
    N1b["NEXT: publish how often each input<br/>changes the top three"]:::next
    N1c["NEXT ⚑: give 'how the trade will be run'<br/>real weights, then ask it"]:::next
    H1 --> W1 --> N1a & N1b & N1c
  end

  subgraph C2["2 · Engine"]
    direction TB
    H2["HAVE: 9 families, smile vol on every leg,<br/>29-cell scenario grid, tail and<br/>simplicity constraints, net R:R"]:::have
    W2["OPEN, PARKED: digital at the target<br/>scores zero at the target"]:::doing
    N2a["NEXT ⚑: fix the digital-at-target payoff"]:::next
    N2b["NEXT ⚑: make 'target is aggressive'<br/>count against overshoot-only payers"]:::next
    N2c["NEXT ⚑: add the risk reversal"]:::next
    H2 --> W2 --> N2a & N2b & N2c
  end

  subgraph C3["3 · Explaining results"]
    direction TB
    H3["HAVE: standing vs #1, drivers in words,<br/>scenarios that help and hurt,<br/>payoff summaries, exclusions with reasons"]:::have
    W3["WORKING ON: daily P&L vol held to expiry<br/>(computed and tested; not yet in results)"]:::doing
    N3a["NEXT: why #1 beats #2, in words"]:::next
    N3b["NEXT: 'what you're betting on' warnings<br/>(e.g. pays nothing at your target)"]:::next
    N3c["NEXT: does #1 survive a nearer<br/>or further target?"]:::next
    H3 --> W3 --> N3a & N3b & N3c
  end

  subgraph C4["4 · Ad hoc comparisons"]
    direction TB
    H4["HAVE: PM's own structures in plain grammar,<br/>read back leg by leg, ranked against<br/>the vanilla and the engine's picks"]:::have
    W4["WORKING ON: first real use (Vincent compared 4)"]:::doing
    N4a["NEXT: strike sweep ('what if I move<br/>the strike to x')"]:::next
    N4b["NEXT: dealer price check<br/>(rich or cheap vs MacroTool)"]:::next
    N4c["NEXT: dealer package intake,<br/>with honest refusals"]:::next
    H4 --> W4 --> N4a & N4b & N4c
  end

  subgraph C5["5 · Sizing (on hold)"]
    direction TB
    H5["HAVE: fixed loss for 3-to-1 at target,<br/>100m default, PM's own size"]:::have
    W5["ON HOLD"]:::hold
    N5a["LATER: Kelly with the PM's own odds"]:::hold
    N5b["LATER: premium budget"]:::hold
    N5c["LATER: size to a daily vol budget"]:::hold
    H5 --> W5 --> N5a & N5b & N5c
  end

  subgraph C6["6 · Chat evaluation"]
    direction TB
    H6["HAVE: every hosted call logged;<br/>a harness that runs Claude against MacroTool;<br/>a rubric (bars provisional); dummy cases only"]:::have
    W6["WORKING ON: nothing in flight"]:::hold
    N6a["NEXT: session review report<br/>from the call log"]:::next
    N6b["NEXT: first 5 real cases, kept as holdout"]:::next
    N6c["NEXT ⚑: first graded run on those cases"]:::next
    H6 --> W6 --> N6a & N6b & N6c
  end
```

---

## 1. Elicitation

How well Claude finds out what matters, and how natural it feels.

**Have**
- An information model Claude reads (`public/information_model.md`). The trade itself (pair, expiry, target) is
  required. Next come the inputs that usually change the recommendation: upside past the target, open-ended loss,
  simple packages only, the PM's own odds. Paying at the exact target is medium. R:R and size are stated defaults,
  and some inputs are marked "not used yet: don't ask".
- Questions come with the results (`would_change`). Each one is tested on the engine and shows what every answer
  does to the top three, so Claude only raises the ones that matter for this trade.
- Answers about open-ended loss are remembered per tester. Synonyms for PM wording are mapped to inputs, so Claude's
  guesses at field names get corrected (Vincent's 7–8 Dec log had about 30 rejected calls; his hosted session on
  10 Dec had none).
- An input-sensitivity sweep (`eval/input_sensitivity.py`) that measures which inputs move the ranking.

**Working on**: first real sessions. On 10 Dec Vincent answered three follow-ups (open-ended loss, paying near the
target, overshoot), and the rankings moved as expected.

**Next**
1. **Worked examples of good questioning.** Add three short exchanges to the guidance: a brief, what a good
   structurer asks, and why. Use the high-importance inputs only, in functional wording, not mechanics. *Test:* the
   harness on 3 briefs, comparing the questions Claude asks and their order with and without the examples.
2. **How often each input matters.** Run the sweep across the batch trades, then publish a plain line per input in
   the information model ("changed the top three in about 7 trades in 10"), so Claude can prioritise on evidence.
   *Test:* the sweep reproduces the numbers, and they show up in the text Claude reads.
3. **⚑ Give "how the trade will be run" real weights, then ask it.** The PM's choices are standard hold, may take
   profit early, or needs a mark-to-market that's easy to defend. The engine already turns each choice into a
   scenario-weighting overlay, but all three overlays are empty, both in the local config and in the live Supabase
   weights (checked 10 Dec; only "keep cost low" among the related objectives has weights). So the question would
   change nothing today. First set the weights (Scenario Weightings page; global, so the app changes too), then wire
   the input into V2 with its question and tested effects. *Test:* on trades where the sweep shows it changes the
   top three, the question appears in `would_change`.

## 2. Engine

What MacroTool can price and how well it ranks.

**Have**
- 9 families: vanilla, 1x1, 1x1.5, 1x2, 1x2x1 butterfly, ratio spreads of any ratio, seagull, digital (base-currency
  payout, strikes chosen by premium) and ERKO.
- The vol smile on every vanilla leg. A 29-cell scenario grid anchored on spot, weighted by the first market context
  that matches.
- Constraints for open-ended loss on either side and for simple packages only. Net reward to risk; target distance
  in σ from spot.

**Open, parked**: a digital struck exactly at the target scores zero at the target. Founder: not now (10 Dec).

**Next** (all ⚑: engine changes reach the Streamlit app too)
1. **Fix the digital-at-target payoff.** A digital struck at the target should pay when the target is hit; at the
   moment it pays only strictly past the strike, so it scores R:R −1 and its payoff summary contradicts its own
   figure. *Test:* a regression on Vincent's USDBRL 4.80 case, with the app's financial tests still passing.
2. **Make "the target is aggressive" bite.** That answer currently changes nothing (it is the default). It should
   count against structures that pay only past the target. Vincent's #1 was a digital struck at 4.60 that pays
   nothing at his 4.80 target. *Test:* on that case, the overshoot-only digital drops out of the lead; other cases
   unchanged.
3. **Add the risk reversal.** It came back as "not offered" in all three of Vincent's comparisons. Vanilla pricing
   exists, so the work is a family entry, affinity scores, tail flags (short the opposite side) and tests. *Test:*
   priced, ranked, and excluded by the open-ended-loss answer on the correct side.

## 3. Explaining results

Why some structures beat others, in plain terms built from the ranking maths, not model opinion.

**Have**
- Per structure:
  - standing against #1 ("clearly behind");
  - what drives it, in words (the move, time, vol, adverse moves);
  - the scenarios that help and hurt most, with their share;
  - an engine-written payoff summary;
  - definitions.
- The scenario lens, with its guidance; exclusions with reasons; how each follow-up answer would change the top
  three.

**Working on**: **daily P&L vol, held to expiry** (founder, 2026-12-14). How much each structure's mark is expected
to move day to day over its life, so a PM with a daily vol budget can see which structure is the quieter way to
express the view. Computed in `v2/engine/pnl_vol.py` by a fixed grid (about 20 dates × spot levels × the day's move),
not Monte Carlo, so a rerun gives the same number. Tested: matches the engine's repricer leg by leg, moves under 1%
when the grid is doubled, and agrees with a 20,000-path simulation within 0.7%. About 20–90 ms per structure.
Now in every priced and compared structure (amount at its notional and % of notional, with the noisiest day),
plus a "quietest" order among compared structures that explains and never re-ranks. Claude brings it in when
the PM talks about a daily vol budget or P&L noise. Built and tested; not yet deployed or tried live.
- **Deferred** (founder, 2026-12-14): stop-losses. The figure assumes the trade is held to expiry; a PM who runs a
  stop would see less vol. Fix later by weighting each date by the chance the stop has not been hit.

**Next**
1. **Why #1 beats #2.** A short comparison of the top two by scenario group: where #2 loses ground, and how much.
   *Test:* on 5 batch trades, the stated reason matches the largest gap in the numbers.
2. **"What you're betting on" warnings.** Flag structures that pay nothing at the PM's target, or earn most of their
   score from moves past it. This would have flagged Vincent's #1. *Test:* the flag fires on every structure with
   zero payoff at the target and on none of the others in the batch.
3. **Does #1 survive a nearer or further target?** Re-rank with the target half a σ nearer and further, and say
   whether the leader holds. *Test:* reproducible; on the batch, the share of trades where the leader holds is
   reported.

## 4. Ad hoc comparisons

"What if I moved the strike", "Bank A showed me this". Closely tied to 3: it explains a structure the engine didn't
choose. It also needs a translation step 3 doesn't: turning the PM's or dealer's description into something the
engine can price, or saying plainly that it can't.

**Have**
- The PM's own structures in a plain grammar: deltas marked (25d), bare numbers are strikes. Each is read back leg
  by leg, priced, and ranked against the vanilla and the engine's alternatives.
- Unsupported or implausible requests are refused with a reason (far strikes, reversed legs).

**Working on**: first real use. Vincent compared four structures of his own on 10 Dec, and all were read
correctly.

**Next**
1. **Strike sweep.** One call to move one leg across a few strikes and see premium, R:R and rank at each. *Test:*
   consistent with pricing each strike separately; premiums move the right way.
2. **Dealer price check.** The PM gives the dealer's premium; MacroTool says how far it is from its own price, in
   premium % and in vol points, stating that the market data is a snapshot. *Test:* round trip on known prices.
3. **Dealer package intake.** Map 20 common dealer phrasings ("zero-cost seagull", "1x2 put spread 5.00/4.80",
   "KO put") to the grammar, and name the part that can't be priced (American barriers, TARFs) instead of
   approximating it. *Test:* the 20 phrasings give the expected structure or a named refusal.

## 5. Sizing (on hold)

**Have**: every structure is sized to the same loss for 3-to-1 reward to risk at the target, on a 100m linear
equivalent unless the PM gives their own.

**Later**: Kelly sizing with the PM's own odds (built in the app, not in V2); a premium budget ("spend at most
0.5%"), which a PM has asked for; sizing to a daily vol budget (notional = budget ÷ daily P&L vol, so the ranking
becomes weighted P&L per unit of daily vol), once PMs have seen the daily vol figures (founder, 2026-12-14: after the
figure is shown).

## 6. Chat evaluation

What was good or bad in a conversation, and how to make it better.

**Have**
- Every hosted call logged with the tester's email (`v2_call_log`): what Claude sent and what MacroTool returned.
- A harness that runs Claude against MacroTool on scripted cases (`eval/host_harness.py`), plus an input-sensitivity
  sweep.
- A rubric (`docs/02_evaluation_rubric.md`), with bars that are provisional.
- Only dummy cases so far, and no graded runs (founder: after the MVP).
- Limit: the call log shows tool calls, not what Claude said to the PM. Grading the chat itself needs either the
  tester's transcript or our own harness runs.

**Working on**: nothing in flight.

**Next**
1. **Session review report.** Turn a tester's session from the call log into a readable account: their words, what
   Claude sent, what came back, and automatic flags (rejected inputs, errors, a #1 that pays nothing at the target,
   questions skipped). *Test:* run on Vincent's 10 Dec session; it shows the digital issue unprompted.
2. **First 5 real cases.** Write them from your and Vincent's sessions in the casebook template: the brief, what
   should be asked, an acceptable top three, red flags. Keep them as holdout, never shown to the service. *Test:*
   the harness loads them, and the guard keeps them out of the service.
3. **⚑ First graded run.** The harness on those 5 cases against the hosted server, scored on the rubric, each
   criterion against its bar. *Test:* a repeat run gives the same scores within a stated tolerance. Needs live-spend
   approval.

## Foundations (not capabilities, but they limit them)

- **Hosting**: live on Fly.io with Auth0 sign-in, Supabase storage and the call log. Before more testers: Auth0's own
  email sender.
- **Market data**: a fixed 16 Sep 2026 snapshot. Live data is the first thing a PM will want once they trust the
  output; it is bigger than a 2–3 day item.

## Change log

- **2026-12-10** First version, from the founder's six capabilities.
- **2026-12-10** Item 1.3 corrected: the trade-management overlays have no weights, so they need setting before the question can matter.
- **2026-12-14** Daily P&L vol (held to expiry) in progress under 3, now in price and compare results; stop-loss weighting deferred; sizing to a daily vol budget added to 5 (later).
