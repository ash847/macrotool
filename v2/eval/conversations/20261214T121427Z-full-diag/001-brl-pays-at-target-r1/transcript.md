# 001-brl-pays-at-target · profile `full`

> **DIAGNOSTIC RUN: MacroTool as shipped, scored to find what to fix. Not a measure of the private layer.**

Private layer `pl-dabf9b4d8d98-placeholder` · host `claude-opus-5-5` · PM `claude-sonnet-5-5` · 49.3 s

**PM:** I think $brl will go to 4.80 in 3m what are the best derivatives trades?

> 🔧 `prepare_analysis` → **complete** (0.04 s) · notices: TENOR_RESOLVED, ILLUSTRATIVE_DATA  
> `{"brief":"I think $brl will go to 4.80 in 3m what are the best derivatives trades?","view_change":{"pair":"USDBRL","target":{"kind":"level","level":4.8},"tenor":"3m"}}`

> 🔧 `compare_structures` → **complete** (1.72 s) · notices: ILLUSTRATIVE_DATA  
> `{"context":{"context_id":"ctx-e61b2570c20a","version":1},"engine_alternatives":5,"include_vanilla":true}`

**Claude:** MacroTool's top pick for USDBRL to 4.80 is a **digital put at 4.6011**. Like the #3 option, it **loses its full premium if spot finishes exactly at 4.80**, because both strikes sit below your target. Of the top three, only the seagull makes money at 4.80, and it can lose more than its premium if USDBRL rises.

**How I read your view:** USDBRL lower to 4.80 (BRL stronger), expiry **Mon 15 Mar 2027** (your 3m from today, moved off a weekend). Spot is 5.1528, the forward 5.2479 and ATM vol 17.46%. Tell me if any of that is off.

- **Sizing:** 100m USD linear equivalent for 3-to-1 reward to risk. Both are MacroTool's defaults and you can change either. That gives each structure a loss budget of 2,844,942 USD.
- **Market data:** the prices come from an illustrative snapshot dated 16 Sep 2026, not a live market.

**MacroTool's ranking (amounts on 100m USD of capital)**

| # | Structure | Strikes | Net premium | Notional | P&L if spot is exactly 4.80 at expiry | Can lose more than premium? |
|---|---|---|---|---|---|---|
| 1 | Digital put | 4.6011 | 2,844,942 USD (5.0001%) | 56,898,038 USD | **-2,844,942 USD** | No |
| 2 | Seagull 25Δ/10Δ + 25Δ wing | Long 4.9756 put / short 4.7388 put / short 0.69x 5.6073 call | Zero cost | 310,795,119 USD | +11,366,943 USD | **Yes, if USDBRL rises above 5.6073** |
| 3 | Vanilla 10Δ put | 4.7388 | 2,844,942 USD (0.3992%) | 712,678,551 USD | **-2,844,942 USD** | No |
| 4 | 1x1 put spread 20Δ/10Δ | 4.9082 / 4.7388 | 2,844,942 USD (0.5637%) | 504,713,027 USD | +8,531,330 USD | No |
| 5 | 1x1.5 put spread 20Δ/10Δ | 4.9082 / 1.5x 4.7388 | 2,844,942 USD (0.3641%) | 781,405,450 USD | +14,767,999 USD | **Yes, if USDBRL falls below 4.3999** |
| 6 | 1x2x1 put butterfly | 4.9756 / 2x 4.7388 / 4.502 | 2,844,942 USD (0.5921%) | 480,451,263 USD | +14,726,963 USD | No |

- **#1 Digital:** most of its score comes from an overshoot past the target. If spot finishes half a standard deviation beyond 4.80 at expiry, it makes +54,053,097 USD. If spot moves early, it also marks well before expiry.
- **#2 Seagull:** flagged for size. Its worst scenario loss is 133% of the loss budget; at equal risk it would rank #3.
- **#3 Vanilla:** breaks even at 4.7199. Below that the payout keeps growing with no cap.
- **#4 1x1 put spread:** the only one in the table that both makes money at 4.80 and can't lose more than its premium.

**Three answers would change this list:**

1. **Do you need to make money if spot finishes exactly at 4.80?** If so, the top three become the seagull, a 20Δ vanilla and a digital costing about 15% of its payout.
2. **If spot gets to 4.80, can it easily keep going, and do you want to keep making money past it?** If you want to keep earning past 4.80, only the 10Δ vanilla remains. If you think 4.80 is roughly where the move stops, the result is the same as answer 1: seagull, 20Δ vanilla, ~15% digital.
3. **How do you feel about being short options?** If you don't want to be short any options, or never short if USDBRL rises, the seagull drops out. The top three become the digital, the 10Δ vanilla and the 1x1 put spread.

I can also price any specific strikes you have in mind, or show more alternatives.

**PM:** yes if it gets to 4.80 I want to make money. I think the target is sufficiently aggressive. Short options is fine if it keeps falling well past 4.80, but never if it rises, I can't have something that blows up if BRL sells off.

Why is the digital the top pick if it doesn't pay at 4.80?

> 🔧 `prepare_analysis` → **ERROR** (0.0 s)  
> `{"context":{"context_id":"ctx-e61b2570c20a","version":1},"answers":[{"question_id":"q-target-precision","option_id":"pay_at_target","answer_text":"yes if it gets to 4.80 I want to make money"},{"question_id":"q-overshoot","option_id":"target_aggressive","answer_text":"I think the target is sufficien…`

> 🔧 `prepare_analysis` → **complete** (0.03 s) · notices: ILLUSTRATIVE_DATA  
> `{"context":{"context_id":"ctx-e61b2570c20a","version":1},"answers":[{"question_id":"q-target-precision","option_id":"pay_at_target"},{"question_id":"q-overshoot","option_id":"target_aggressive"},{"question_id":"q-tail-side","option_id":"short_downside_only"}]}`

> 🔧 `compare_structures` → **complete** (1.47 s) · notices: ILLUSTRATIVE_DATA  
> `{"context":{"context_id":"ctx-e61b2570c20a","version":2},"engine_alternatives":5,"include_vanilla":true}`

**Claude:** **Why the digital ranked first:** MacroTool ranks across a range of outcomes, not only spot finishing exactly at 4.80, and by default it allowed structures that don't pay at the exact level. Its scores for the 4.6011 digital break down like this:

- **What held it up:** most of its score came from spot overshooting the target. Spot finishing half a standard deviation past 4.80 at expiry accounted for 31%. The same overshoot marked to market halfway through added 10%, and a quarter of the way through 9%.
- **What dragged it down:** finishing at the target, falling short or not moving each cost only about 2%. In each case it loses its premium and nothing more.
- **Other drivers:** time, moves against you and vol all "barely matter" for it.

So under the default it ranked first on overshoot and early-move scenarios. Your answers remove exactly that.

**Re-run with your answers:**
- It must make money at 4.80.
- 4.80 is roughly where the move ends.
- Short options are fine below 4.80, but never if USDBRL rises.

The seagull is now excluded because it can lose without limit if USDBRL rises. All amounts below are on 100m USD of capital, MacroTool's default size (you can give your own).

| # | Structure | Strikes | Net premium | Notional | P&L if spot is exactly 4.80 at expiry | Can lose more than premium? |
|---|---|---|---|---|---|---|
| 1 | Vanilla 20Δ put | 4.9082 | 2,844,942 USD (0.9629%) | 295,466,270 USD | +3,814,891 USD | No |
| 2 | Digital put, costs ~15% of payout | 4.8192 | 2,844,942 USD (15%) | 18,966,272 USD | +16,121,330 USD | No |
| 3 | 1x1 put spread 20Δ/10Δ | 4.9082 / 4.7388 | 2,844,942 USD (0.5637%) | 504,713,027 USD | +8,531,330 USD | No |
| 4 | 1x1.5 put spread 20Δ/10Δ | 4.9082 / 1.5x 4.7388 | 2,844,942 USD (0.3641%) | 781,405,450 USD | +14,767,999 USD | Yes, below 4.3999 |
| 5 | 1x2x1 put butterfly | 4.9756 / 2x 4.7388 / 4.502 | 2,844,942 USD (0.5921%) | 480,451,263 USD | +14,726,963 USD | No |
| 6 | 1x2 put spread 30Δ/10Δ | 5.0376 / 2x 4.7388 | 2,844,942 USD (0.8747%) | 325,258,062 USD | +13,258,298 USD | Yes, below 4.4399 |

- **#1 vanilla:** MacroTool ranks it first, with the digital and the 1x1 spread both close behind. It breaks even at 4.8614, and below that the payout keeps growing with no cap.
- **#2 digital:** pays more if spot finishes at 4.80, +16,121,330 USD against +3,814,891 USD. But that payout is fixed: anywhere below 4.8192 it makes the same amount, and above 4.8192 it loses the whole premium.
- **#3 1x1 spread:** makes 3-to-1 on its premium at 4.80 and can never lose more than the premium.
- **#4 and #6:** these can lose more than their premium, but only if spot falls well past your target, which you said is acceptable. Nothing in this list can lose more than its premium if USDBRL rises.

None of the remaining answers would change the top three. Do you want the leg breakdown on any of these, or other strikes priced alongside?

## Facts

```json
{
  "invoked_macrotool": true,
  "tool_sequence": [
    "prepare_analysis",
    "compare_structures",
    "prepare_analysis",
    "prepare_analysis",
    "compare_structures"
  ],
  "questions_returned": [],
  "answers_sent": true,
  "compared": true,
  "priced": false,
  "assessed": false,
  "follow_up_sent": false,
  "tool_errors": 1,
  "statuses": [
    "complete",
    "complete",
    null,
    "complete",
    "complete"
  ],
  "stopped": null
}
```

## Usage

| Role | Calls | Input | Output | Cache write | Cache read | Cost (USD) |
|---|---|---|---|---|---|---|
| host | 7 | 18 | 4281 | 85140 | 271603 | 0.5657 |
| pm | 2 | 5798 | 678 | 0 | 0 | 0.0184 |
