# MacroTool in Claude: tester guide

MacroTool is an FX options structuring service that Claude can use. You describe a trade view in plain words, and
Claude uses MacroTool to price and compare option structures for it, then tells you what MacroTool found. Every
number Claude quotes about a trade comes from MacroTool.

## Before you start: please read

- **What you send is logged.** Every request Claude makes to MacroTool and every result is stored with your email
  address, so we can check quality and fix problems. That includes the trades you describe. Don't include anything
  you're not comfortable with us reading.
- **The market data is a fixed snapshot from 16 September 2026, not live prices.** Treat the output as illustrative,
  for testing the workflow, never as a quote to trade on.
- MacroTool supports USDBRL, USDTRY, EURPLN, GBPUSD, EURUSD, USDJPY, USDMXN and USDCNH.

## If you installed the local version earlier

The hosted version replaces it; you don't need a copy on your own machine. Remove the local one first, so Claude
can't pick it by mistake:

1. In the Claude desktop app, open **Settings**, then **Developer**, then **Edit Config**. This opens the file
   `claude_desktop_config.json` (on a Mac, in `~/Library/Application Support/Claude/`).
2. Under `"mcpServers"`, delete the MacroTool entries (`"macrotool-v2"`, and `"macrotool"` if it's there), each from
   its name to its closing brace. Keep the commas valid; if nothing else is left, the section is `"mcpServers": {}`.
3. Save, then quit the desktop app completely (Cmd+Q on a Mac) and reopen it.
4. Check: **Settings**, then **Developer** no longer lists MacroTool. In a chat, MacroTool tool calls should no
   longer show the small computer-screen icon, which marks a server running on your machine.

You can then delete the local folder you installed it in, its Python environment and any secrets file you made for
it (including the Supabase key). The hosted version needs none of them.

## Add MacroTool to Claude (once)

1. In Claude (claude.ai or the desktop app), open **Customize**, then **Connectors**
   (on the web: `claude.ai/customize/connectors`).
   - On a **personal plan** (Pro or Max): click **+ Add**, then **Add custom connector**. Enter the address
     `https://macrotool-v2.fly.dev/mcp`, click **Continue**, name it `MacroTool`, choose **OAuth** as the sign-in
     method (leave any client ID and secret blank), then **Add**.
   - On a **Team or Enterprise plan**, members can't add custom connectors. An owner adds it first under
     **Organization settings**, then **Connectors**, then **Add**, **Custom**, **Web**, with the same address and
     OAuth. You then find it in **Customize**, then **Connectors**, marked "Custom", and click **Connect**.
2. Sign in with the email address you gave us. Auth0 emails you a 6-digit code to type in. Only invited addresses
   can get in.
3. Approve the access request.

In each new chat, make sure MacroTool is switched on: click **+** in the message box, then **Connectors**.

## Using it

Start a new chat and describe your view the way you'd tell a colleague. For example:

- "USDBRL higher to 5.60 by February. What should I do?"
- "I think JPY strengthens, USDJPY to 150 by end of March. Compare a few structures."
- "Price a 1x2 in USDMXN, 25 delta / 10 delta, for a move to 19 by May."
- "I don't want to be short options. What changes?"

Claude will:

- confirm what it understood (pair, direction, target, expiry); correct it if anything is wrong;
- show the structures MacroTool ranks highest, with premium, size and payoff at your target;
- tell you which of your preferences would change the answer (for example, whether you can accept open-ended loss),
  so you can answer only the questions that matter.

Structures are sized by default on 100m of the base currency, for 3-to-1 reward to risk on the move to your target.
Give your own size ("on 50m") or ratio if you prefer.

## If something goes wrong

- **Sign-in fails or loops:** check that you used the invited email, then tell us which address you tried.
- **A number looks wrong, or Claude says something MacroTool didn't:** note the chat's time and your question and
  send it to us. The log lets us see exactly what MacroTool returned.
- **Claude says MacroTool hit an error:** try once more. If it fails again, send us the time and the error code
  Claude quotes. Claude shouldn't offer structures or prices of its own when MacroTool fails; if it does, tell us.
- **Claude doesn't use MacroTool:** check that the connector is switched on for the chat (**+** in the message box,
  then **Connectors**), and ask explicitly: "use MacroTool".
