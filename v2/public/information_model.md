<!-- Founder-reviewed draft (2026-12-09): Q1/Q2/Q5/Q7 decided. Sent to the host with the guidance as the MCP
     server instructions (both profiles). Evidence for every "importance" line: v2/docs/information_model_evidence.md -->

# What MacroTool needs to know

MacroTool recommends FX option packages for a PM's view and sizes them. You hold the conversation. This page tells you what information improves the recommendation, why, and how much, so you can decide what to ask and when.

## How to use this

- **Three things are required: the pair, the expiry and the target.** Nothing runs without them. Everything else is optional: MacroTool uses a stated default and says so. Reward to risk and size (items 9 and 10) are defaults MacroTool sets: state them, don't ask about them.
- **You decide what else to ask, and when.** Use the PM's tone and patience. A PM who wants a quick look gets one; ask the high-importance questions when the answer is likely to change what you'd show them. Show results first, then ask the questions that could change them: PMs answer just as readily once they can see what is at stake.
- **MacroTool tells you which questions would change this answer.** Its comparison results list them (would_change), each tested on the engine with what every answer does. For the topics it covers (open-ended loss, upside past the target, paying at the exact target), go by that list rather than the importance ratings below.
- **Ask only what could change the answer, and say how.** "If you'd rather not be capped, only the plain option remains" is a better question than a bare "do you want upside past the target?".
- **Don't invent preferences.** Send what the PM said. If you read a preference from looser words ("nothing that can blow up on me" → no open-ended loss either way), confirm it with the PM in your reply. Send only that reading: "keep it clean" is about open-ended loss, not a separate objective (item 11).
- **An answer that matches the default changes nothing.** Say so, and don't re-run.
- **When the PM leaves a choice to you** ("use your judgment"), you may set it. Say it is your call, not theirs, and keep saying so while it applies, so they can undo it.
- **Tell the PM what was assumed.** Every result lists the assumptions MacroTool made. Mention the ones that matter for what you are showing.
- **Don't ask about the items marked "not used yet".** They don't change the recommendation today.

## Required: the trade

### 1. The pair
- **What we want to know:** which currency pair, base currency first (EURUSD, USDBRL).
- **Why it matters:** everything is priced on that market.
- **How PMs say it:** "BRL", "dollar-real", "EUR/USD", "short yen" (USDJPY), "$BRL" (ticker style: usually the pair USDBRL). If the PM names only one currency, ask which it is against, unless the pair is obvious from context. Either way, read the direction back in both currencies before running ("USDBRL lower, so BRL stronger: right?"): MacroTool returns it as `resolved_view.direction_in_words`. A view read the wrong way round inverts every structure.
- **NDF pairs:** BRL, TRY, INR and KRW are non-deliverable (`resolved_view.settlement`). There "the NDF" means the outright forward. On a deliverable pair, ask what the PM means by NDF.
- **If you don't know:** MacroTool can't run. Supported pairs are listed in its reply.
- **Sent as:** `view_change.pair`.

### 2. The expiry
- **What we want to know:** when the view should have played out: a date or a tenor.
- **Why it matters:** sets the time the packages have to work, and so their cost and the size of the move they need.
- **How PMs say it:** "by March", "3 months", "year-end", "into the election". Turn a named event into a date and say which date you used. A month or season alone ("mid-March", "the March expiry", "Q1") is not a date: ask which date, suggesting one (for example the IMM date). Don't price until the PM confirms: a guessed date costs a full re-run when they correct it.
- **Dates:** a tenor counts from today, not from the date of the market data ("6m" on 9 Dec 2026 is 9 Jun 2027). "By March" means the next March after today. The market data date only says how old the prices are.
- **If you don't know:** MacroTool can't run.
- **Sent as:** `view_change.expiry` (a date) or `view_change.tenor` ("3m", "6m", "1y"; MacroTool counts it from today).

### 3. The target
- **What we want to know:** where the PM thinks spot will be at expiry: a level, or a move from today.
- **Why it matters:** the recommendation is built around this level. It decides which packages are worth considering, how far out the strikes go, and how the PM's loss budget is set.
- **How PMs say it:** "1.25", "5% higher", "back to the lows". "A carry trade" with no direction: send `stated_direction` "with_carry"; MacroTool picks the side that earns the carry, says which, and still needs a target level. A direction alone ("dollar weaker") can be priced but not compared: ask for a level. Ranges aren't supported yet: ask for the level the PM would plan around.
- **If you don't know:** MacroTool can't recommend.
- **Sent as:** `view_change.target`.

## High importance: these usually change which packages are recommended

### 4. Upside beyond the target (no caps)
- **What we want to know:** if spot runs well past the target, does the PM want to keep making money? "No caps" is the same question: both leave only plain options, so ask it once.
- **Why it matters:** most of the packages that look best at the target give up gains beyond it: they cap the payout, or stop paying once spot passes a level. If the PM wants to keep earning past the target, only plain options remain: simple and open-ended, but usually more expensive.
- **How PMs say it:** "I don't want to be capped", "don't cap my upside", "no caps", "if it goes, it really goes", "I want to keep making money if it runs through". The other way: "that's roughly where it stops", "upside past there is nice to have, not essential" — both mean no, which is the default.
- **Not the same as "don't give back what I've made":** "it could overshoot", "clean payoff if we overshoot", "I don't want to lose it if it goes through" may only mean the payoff mustn't fall back past the target. That drops the 1x2, 1x1.5, butterfly and ERKO and keeps payoffs that cap flat (spreads, seagulls, digitals); "no caps" leaves plain options only. When the words could mean either, ask which, in those terms. Sent as `objectives.keep_gains_past_target`.
- **Taking it back:** if the PM later says caps are fine, send `reset` with `objectives.participate_beyond_target`, not false: false means the move stops at the target, which also turns on paying at the target (item 8).
- **If you don't know:** packages that cap or stop paying past the target are allowed. The target is treated as roughly where the move ends.
- **If the PM says no** (the move stops there): MacroTool also requires the trade to pay at the target (item 8), unless the PM has said it needn't. Tell the PM.
- **Importance:** high. It usually changes the top recommendation, and leaves only plain options.
- **Sent as:** `objectives.participate_beyond_target`.

### 5. Open-ended loss
- **What we want to know:** can the PM hold a position that loses more than the premium paid if spot runs far one way, and if not, on which side?
- **Why it matters:** some of the cheapest, best-paying packages are cheap because they sell options beyond the target or against the view. If spot runs that way, the loss keeps growing. Ruling that out moves the recommendation to packages where the most the PM can lose is the premium. Those usually cost more and pay less at the target. In MacroTool's test trades, half the top recommendations made with no restriction carried this kind of risk.
- **How PMs say it:** "no tail either way", "no naked shorts", "losing what I pay is fine, but nothing open-ended" (both sides); "fine if I'm wrong, just not unlimited" (against the view); "no downside tail" or "no topside tail", "open-ended is fine if it rises, never if it falls" (one side). "Nothing that can blow up on me" usually means both sides: confirm it, naming the side the PM's view points to, as in "no open-ended loss whichever way spot goes, or only if you're wrong?".
- **If you don't know:** all packages are considered. Any that can lose more than the premium is flagged.
- **Importance:** high when ruled out on both sides or against the view. It often changes the top recommendation. Lower for one specific side, which only matters when the best packages carry their risk on that side.
- **Sent as:** `objectives.tail_constraint`.

### 6. Simple packages only
- **What we want to know:** does the PM want to keep to simple packages, or to packages with a fixed, known maximum loss? (No caps on the payout is item 4.)
- **Why it matters:** many of the best-ranked packages combine several options or switch off past a level. "Simple only" leaves plain options and plain spreads. Either one usually changes the top recommendation and narrows the choice to one or two kinds of package.
- **How PMs say it:** "keep it simple", "no exotics", "I need to explain this to risk" (simple only); "nothing with a nasty tail", "defined loss only" (fixed, known maximum loss).
- **If you don't know:** all packages are considered.
- **Importance:** high.
- **Sent as:** `objectives.structure_constraint`.

### 7. The PM's own odds (for sizing by conviction)
- **What we want to know:** does the PM want each package sized by their own view of the odds, and if so, how likely do they think different levels are at expiry?
- **Why it matters:** sized this way, a package gets more capital when the PM's odds favour it and less when they don't. It usually changes the top recommendation; which packages it favours depends on the odds the PM gives.
- **How PMs say it:** "size it on my conviction", "Kelly", "I'd say 40% it gets to 1.25, 30% it stalls…". A few levels with probabilities is enough.
- **If you don't know:** packages are sized to a fixed loss (item 9). Only offer this if the PM talks about odds or conviction sizing; it needs their probabilities for this exact pair and expiry.
- **Importance:** high, but only on request.
- **Sent as:** `risk.sizing_method` "kelly" with `risk.distribution`.

## Medium importance

### 8. Paying at the target itself
- **What we want to know:** must the trade make money if spot finishes exactly at the target?
- **Why it matters:** some packages pay best beyond the target, or only once spot is clearly through it. If the PM needs the exact target to pay, those drop out. It sometimes changes the top recommendation and often changes the next few.
- **How PMs say it:** "it has to work if it lands there", "my target is precise". "That's where I think it stops" answers item 4, and turns this on too: a PM who thinks spot stops at the target wants to be paid there.
- **If you don't know:** if the PM has said the move stops at the target (item 4), the trade must pay there: MacroTool sets this itself and says so, and the PM can turn it off. Otherwise packages are chosen to make money near the target and across nearby outcomes, and some may not pay at the exact level. On some trades every one of the top four pays nothing at the target itself; say so when that happens.
- **Importance:** medium.
- **Sent as:** `objectives.pay_at_target`.

## Set by MacroTool: state on the first reply, change only when the PM asks

### 9. Reward to risk
- **What it is:** every package is sized so that its loss at the stop is a third of what the trade makes if spot moves to the target: 3-to-1 reward to risk.
- **Why it matters:** it sets how much each package risks, and so every amount. It can also change which package comes first, because some packages can't be scaled up to a larger loss and some only make sense small.
- **Say it every time:** in your first reply that shows results for a trade, tell the PM the sizing uses 3-to-1, MacroTool's default, and that they can ask for a different ratio. Results carry it in `sizing_basis.reward_to_risk`.
- **Change it only when the PM asks:** a different ratio ("make it 2 to 1"), or an amount to risk ("risk 1m on this"). Never infer it from tone or from words like "tight stop" or "give it room", and don't ask about it.
- **Sent as:** `risk.target_rr` (a ratio the PM asked for) or `risk.loss_budget` (an amount the PM gave).
- *Note for later:* when sizing on the PM's own odds (item 7) becomes generally available, this item will need revisiting. Under that sizing there is no fixed ratio.

### 10. Size (linear equivalent)
- **What it is:** every package is sized as if the PM were running a 100m linear position in the pair's base currency: each one risks what a forward of that size would lose at the stop. 100m is MacroTool's default.
- **Why it matters:** every amount (notional, premium, P&L) scales with it. The recommendation itself does not change.
- **Say it every time:** in your first reply that shows results, give the size alongside the ratio (item 9), and say both are MacroTool's defaults that the PM can change. Results carry it in `sizing_basis.capital` and `capital_source`.
- **Change it only when the PM gives one:** "on 50m", "I run 50m EUR", "100m linear equivalent", "the fund is 200m". It may be in either currency of the pair. Don't ask for it.
- **Importance:** low.
- **Sent as:** `risk.capital`.

## Not used yet: don't ask

These are recorded if the PM mentions them, but they don't change the recommendation today.

### 11. What the PM optimises for
Keeping cost low, holding up if the move is slow or choppy, keeping risk clean. **Not used yet.** If the PM is cost-sensitive, say which packages are cheapest from the results instead. Don't send it from loose words either: "keep it clean" is about open-ended loss (item 5).
*Sent as:* `objectives.primary_objective`.

### 12. How the trade will be run
Taking profit early, or needing a mark-to-market that's easy to defend. **Not used yet.**
*Sent as:* `objectives.trade_management`.

### 13. Expected path
Early move, steady, late, choppy. **Not used yet.** Results already show how each package does if the target is reached early, halfway or at expiry.
*Sent as:* `view_change.expected_path`.

### 14. Conviction
**Not used yet.** For sizing by conviction, see item 7.
*Sent as:* `view_change.conviction`.
