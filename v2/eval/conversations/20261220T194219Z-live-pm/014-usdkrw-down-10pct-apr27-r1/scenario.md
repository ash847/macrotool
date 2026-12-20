# 014 · "$KRW" down 10% by 30 April, risk 1m USD max (live PM)

**Live conversation, not a scenario.** A real PM (Vincent) talking to Claude (`claude-opus-5-5`) in the Claude desktop app with the hosted MacroTool v2 connector, 20 Dec 2026 19:42 to 20 Dec 2026 20:08 UTC. There is no scenario file; the grading guide was written afterwards from the conversation.

## Opening message
"I think $krw is going to drop 10% by 30 April 2026 pls   - I want to risk 1mio$ max show me the best 10 possible trades."

## About this record
One run (20 Dec, 19:42 to 20:08 UTC). The PM asks for the 10 best trades for "$krw" dropping 10% by 30 April, risking 1m USD at most. Claude reads it as the won weakening (USDKRW up) and shows 10 USD-call trades; the PM corrects it ("$KRW = USDKRW", so USDKRW falls and the won strengthens). Claude reruns, the PM asks for no tails either way, asks why the 10Δ vanilla ranks above the 5% digital, asks what to do to get out early if the move comes between end-January and end-February, clarifies they want to keep the 30 April expiry, and asks for the main contributors of the top three. 30 April 2026 had passed, so Claude used 30 April 2027. Taken from the chat as it happened; nothing edited except the app's own system notes, which are left out.

## Other tools Claude used (not MacroTool, not shown in the conversation)
Times are UTC. MacroTool calls are all shown in the conversation; these are the other tool calls Claude made in the same span.

- 20 Dec 19:42:24 `ToolSearch`: `select:mcp__942c4b7b-eebc-4253-afeb-c38fc5025650__prepare_analysis`
- 20 Dec 19:42:42 `Bash`: `Inspect top-level fields of the comparison result`
- 20 Dec 19:42:46 `Bash`: `Inspect top-level fields of the comparison result`
- 20 Dec 19:42:49 `Read`
- 20 Dec 19:46:50 `PowerShell`: `Summarize the ranked structures from the comparison`
- 20 Dec 19:49:38 `PowerShell`: `Summarize the ranked structures with no tails`
- 20 Dec 19:54:37 `PowerShell`: `Show the scenario lens and per-scenario P&L for the top two trades`
- 20 Dec 19:57:17 `PowerShell`: `Compare mid-life P&L for the April and February expiries`
- 20 Dec 20:04:10 `PowerShell`: `List contributors and detractors for the top three trades`
