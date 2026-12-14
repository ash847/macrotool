# Required inputs: what the build needs from the founder

Things only you can supply, all doable offline. They are listed in the order they unblock work. Tick them off here, or tell the next session which are done. **Last updated: 2026-11-23.**

**Building continues on placeholders through Stage 4; evaluation (Stage 5) cannot start until items 1, 2, 5, 8 and 9 are done.** Placeholder files carry a marker line; deleting it is your sign-off, and the evaluation runner refuses to start while any marker remains. Today's marked file: `v2/private/assessment/principles.md` (item 2). `rules.json` (item 5) was signed off on 2026-12-03.

## Now: unblocks Stage 3

### 1. Seed casebook (start with 5, aim for 20–30)
- **Changed 2026-12-14:** per-trade casebook entries are replaced. Evaluation cases (a scenario plus a grading guide) are in `v2/eval/cases/`, with five drafted for you to correct. The casebook becomes one master set of method notes, written later from graded runs (`v2/private/casebook/README.md`). The rest of this item is the original brief, kept for reference.
- **What (original):** worked examples of how you think through a trade, one file per case. Plain words, no numbers needed. Rough notes or voice-note transcripts are fine; engineering will structure them.
- **Why:** every question MacroTool asks beyond the two seed rules, and everything `assess_trade` knows, comes from these. Without them the private layer has nothing to beat a public model with.
- **Start with 5** so we can check the format works before you write the rest.
- **Mix:**
  - questions that change the answer,
  - misleading headline premiums,
  - path vs expiry,
  - carry, skew and target reading,
  - dealer structure critiques,
  - when a preferred structure flips,
  - at least one or two where the right move is **to ask nothing** and keep it simple.
- **Provenance:** for each case, where it came from and whether MacroTool may use it.
- **Do not** reuse these trades for the holdout set (item 9).

### 2. Assessment principles (a short list; half a page is enough)
- **What:** the standing objections and checks you'd run on any structure before recommending it. For example: "where does the cheapness come from?", "what happens on overshoot?", "how does it mark if the move comes early?", "is the target before or after the forward?". One line each, in your words.
- **Why:** the first version of `assess_trade` needs a checklist to reason from until the casebook grows.
- **Where:** replace the seed list in `v2/private/assessment/principles.md` and delete its `MACROTOOL-PLACEHOLDER` line (or send the list and engineering will do it).

### 3. D5: may MacroTool ask for a risk budget? — **done 2026-12-09: never ask**; a budget the PM gives is used
- **Today:** the agent is told never to ask. The proposal is to ask, as a non-blocking question with a stated default.
- **What happens on your answer:** the question is written and switched off (`risk_budget` in `v2/private/elicitation/rules.json`). "Yes" switches it on.
- **Answer:** yes / no / yes, but only when …

### 4. D6: how you think about the path, and what it should change — **parked past the MVP (founder, 2026-12-09)**: vocabulary kept, not asked, recorded only if the PM states it
- **What:** confirm or change the vocabulary (early / steady / late / choppy / no view). Then, for each, say in words which scenarios should matter more. For example: "early → the 2-week and 25% rows matter more; late → expiry matters most; choppy → penalise structures that lose on a dip".
- **Why:** the path question is written but off, because today nothing in the engine reacts to a path answer. Your words become scenario weighting that V2 applies, without touching the app's weights.

### 5. Review the two live questions — **done 2026-12-03** (tail, target precision and overshoot live; Kelly parked)
- Wording, answer options and priority of `tail_side` and `kelly_distribution` in `v2/private/elicitation/rules.json`. Edit the file directly or send changes. When you're happy, delete the `"_placeholder"` line at the top of the file.

## Before Stage 4 (connecting to Claude)

### 6. Remaining Stage 1 decisions: agree or change each (details in `03_stage1_decisions.md`)
- **D1: done 2026-12-09** (founder: accept as drafted).
- **D2: done 2026-12-09** (founder: confirmed as built, including the would-change answer effects).
- **D4: done 2026-12-09** (founder): MVP tools make no model calls and each call answers in under 5 s; `assess_trade` bounds wait for the critique.
- **D7: done 2026-12-09** (founder): ranges stay unsupported; Claude asks for the level the PM would plan around.
- **D9: done 2026-12-09** (founder): keep the summary, tidied: no objective or management line, restrictions named only when set, target as quoted.

### 6a. Context mismatches (plan decision point, Stage 4) — DONE 2026-12-04
- **What:** when the trade MacroTool holds and what Claude restates differ (e.g. MacroTool has target 5.60, Claude sends 5.50), what should Claude do?
- **Answer (founder, 2026-12-04): the PM's words win.** A value the PM stated in the conversation is a change, sent to MacroTool and announced in one line; otherwise MacroTool's held value wins; Claude asks only when it can't tell.

### 6b. Try V2 in Claude Desktop
- Steps in `v2/docs/05_stage4.md`. You edit the desktop config yourself, or tell engineering to.

### 7. Housekeeping from the plan
- `streamlistsecrets.txt` is still untracked in the main checkout's root. Move it out of the repo folder.
- About 16 git worktrees exist. Say which branches are dead so they can be retired.

## Before Stage 5 (the evaluation)

### 8. Outside PM reviewer(s)
- At least one, for the holdout set. Start the conversation early; they'll need roughly a day to review 30–50 cases.

### 9. Holdout set (30–50 cases) and PM profiles
- Written **after** the casebook, from **different** trades. Include ambiguous cases and ordinary questions where MacroTool should stay unused.
- Each needs a PM profile: what the PM knows, what they'd say if asked, and what they don't know. A template will come when Stage 5 starts; the format is drafted in `v2/eval/case_schema.py`.

## Before a paid pilot (Stage 6)
- Market-data rights for anything beyond the synthetic snapshot.
- Customer data terms, retention and pricing.
