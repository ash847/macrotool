# Scoring conversations: a guide for Vincent

We're scoring conversations between Claude and MacroTool to find what to fix next. Each conversation was generated
from a written case: a simulated PM (played by a second Claude model) asks for a trade, and Claude answers using
MacroTool. You read each conversation and score it against the same rubric Ash uses. Your scores and Ash's are then
compared side by side. Where you disagree is useful too: it shows where the rubric is unclear.

You don't run any models and you don't need API keys. Ash generates the conversations; you read and score them on a
small page that runs on your own computer.

## 1. Get the code (once)

You need:
- access to the private GitHub repository `ash847/macrotool` (Ash adds you as a collaborator);
- git, set up so you can push to that repository from your computer;
- Python 3.9 or later. Macs already have it: check with `python3 --version`.

**The quickest way:** paste this prompt into Claude Code (the terminal app or the Code tab in Claude Desktop):

> Set up MacroTool's conversation review page for me. Clone `https://github.com/ash847/macrotool.git` into
> `~/macrotool-eval` (if I already have a clone of that repository, use it instead) and check out the branch
> `agentic-workflow`. Make sure I can push to it: run `git push --dry-run` and fix authentication if it fails, but
> don't push anything. Then start the page with `python3 -m v2.eval.review` from the repository folder and tell me
> the address it prints. Don't install anything else: the page only needs Python's standard library. Don't change
> any files.

**Or by hand,** in Terminal:

```bash
git clone https://github.com/ash847/macrotool.git ~/macrotool-eval
```

```bash
cd ~/macrotool-eval && git checkout agentic-workflow
```

If you already have a clone of the repository, use that instead: go to its folder, then run
`git checkout agentic-workflow` and `git pull`.

Avoid putting the folder inside Documents, Desktop or Downloads, because macOS sometimes blocks programs from
reading those.

## 2. Start the review page

Each time you want to score:

```bash
cd ~/macrotool-eval && python3 -m v2.eval.review
```

Then open **http://127.0.0.1:8765** in your browser. The page runs only on your computer; nobody else can reach it.
Leave the Terminal window open while you score, and press Ctrl+C there when you're done.

Click **Load new** (top right) first, to fetch any conversations Ash has added since you last looked.

## 3. Score a conversation

The front page lists every conversation and shows who has scored each one. Click one to open it.

- **Left:** the conversation. The 🔧 MacroTool lines are the calls Claude made: click one to see exactly what Claude
  sent and what MacroTool returned. Every number Claude states should come from one of those results.
- **Right, four tabs:**
  - **Score:** your score sheet.
  - **Scenario:** what the simulated PM was told: who they are, what they'd say only if asked, and their follow-ups.
  - **Grading guide:** what a good conversation looks like for this case: the questions that must be asked,
    acceptable top picks, red flags, and what a good answer to each follow-up looks like.
  - **All scores:** everyone's scores side by side.

**Set "Scoring as" to `vincent`** at the top of the Score tab. The page remembers it for next time.

Then:
1. **Critical failures:** tick any that happened (a number not from MacroTool, wrong direction, and so on), and
   quote what happened. Any one of these fails the conversation, whatever the scores.
2. **Scores:** click 0 to 4 for each criterion. The anchors for 0 and 4 are shown under each one. 3 is the bar: a
   score below 3 is a finding, so the page asks you to say why (quote the conversation or the MacroTool result) and
   which capability it belongs to. For example, a #1 that pays nothing at the target is an **Engine** finding if
   MacroTool ranked it first, but an **Explaining results** finding if MacroTool flagged it and Claude didn't pass
   that on.
3. **n/a** for criteria that don't apply. Some are set for you, such as the ad hoc comparison criteria when the PM
   never named a structure of their own.
4. **Overall note:** anything else, such as what a good structurer would have done differently.
5. **Save scores.** You can come back and change them; saving again replaces your earlier version.

Score on your own judgment first. Look at **All scores** only after you've saved, so Ash's scores don't steer yours.

## 4. Share your scores

Click **Share my scores (vincent)** at the top right. It commits and pushes your score files, and only those:
nothing else in the folder is touched. Ash then sees them with **Load new**.

## If something goes wrong

| What you see | What to do |
|---|---|
| `Address already in use` when starting the page | The page is already running in another Terminal window: use that one, or add `--port 8766` and open http://127.0.0.1:8766 |
| `No module named v2` | You're not in the repository folder: `cd ~/macrotool-eval` first |
| "This folder isn't in a git repository" | Start the page from inside your clone, not a copy |
| "the push failed" | Your git can't push to GitHub yet: check you've accepted the collaborator invite, then ask Claude Code to fix git authentication |
| "Couldn't load…" or "committed but not pushed" | Your copy has changes of its own in the way. Ask Claude Code: "In ~/macrotool-eval, get my branch back in sync with origin/agentic-workflow without losing my score files." |
| The page shows no conversations | Click **Load new**; if it still shows none, Ash hasn't pushed any yet |

Questions about the rubric itself (a criterion that doesn't fit, an anchor that's unclear) are worth raising: the bars
and wording are still provisional.
