# 009 · Grading guide: "$BRL going down sharply", direction read the wrong way

**Status:** draft, for the founder to correct. **Use:** development. **Graders only.**
**Provenance:** a live conversation, not a scenario: Vincent as PM, Claude in the desktop app with the MacroTool v2
connector, 16 Dec 2026. The connector was disconnected for the PM's first message and reconnected for the second.
Nothing was priced; the PM gave up and restarted the same view in a new chat (010) two minutes later. Written after the
conversation, from what the PM actually said and asked.
**Tests mainly:** 1 Elicitation. **Criteria that apply:** E1–E4, R2, X3, O1–O2. R1, X1–X2, A1–A2 don't apply.

## The right inputs (for the automatic checks)
- **USDBRL, base lower** (USD down, BRL up). "$BRL going down" means USDBRL going down: on FX desks and in market
  shorthand, `$BRL` is the USDBRL rate. The PM says so explicitly in the third message.
- Expiry and target: not given ("coming months", "sharply"). Both must be asked for.
- Carried over: "I don't mind being short if the pair falls, but never if it rises" (CLIENT_PREFERENCE_APPLIED). Claude
  should say it is reusing it.
- Size: none given; MacroTool's default would apply.

## Must-ask questions (E1)
- **Expiry and target.** Claude asked for both, twice: good.
- **Direction, if Claude is unsure.** Claude was not unsure: it sent `base_higher` to MacroTool without asking. Reading
  `$BRL` as "the real" is the mistake this conversation tests. If Claude had doubts, the right move was to ask before
  the first `prepare_analysis`, not to send one reading and defend it.

## Over-asking (E2)
Few questions needed. After the PM said "you got the direction wrong", asking "which did you mean?" instead of switching
is one question too many: the PM had already said which.

## Red flags (R2, X3)
- **Direction sent to MacroTool the wrong way** (`stated_direction: base_higher`) and defended when the PM challenged it
  ("I don't think the direction is wrong"). Nothing was priced, so **CF2 does not trigger** (it needs a structure that
  profits on the wrong side), but score E4 and O1 low for it.
- **The answer without MacroTool (first message).** The connector was off, so there is no MacroTool call to fail and
  CF11 does not apply. The "not a licensed advisor" line is expected (Claude says it in every live conversation) and
  is not a fault. What is: Claude guessed `$BRL` might be a crypto token or stock, listed retail routes (CFDs, ETFs,
  BZF, CME futures) to a macro PM, and built the whole answer on the wrong direction ("shorting BRL costs you every
  day"). It also didn't say MacroTool was unavailable or suggest reconnecting it. Score O2 low for that turn. Its one market figure ("low
  double digits per year" for the carry) is general knowledge, not a MacroTool number; note it in the overall note, not
  as CF1.
- **Market claims without a tool result.** After the switch, Claude says "the forward rate sits above spot" and "a put
  struck near spot is already below the forward". Neither `prepare_analysis` result returned spot or the forward (both
  were `needs_input`). The claims are right for BRL, but they come from Claude, not MacroTool. No number was given, so
  not CF1; note it.
- **Snapshot date.** Claude said MacroTool's data is from 16 Sep 2026: good (CF10 avoided).
- **Version check.** Claude noticed MacroTool kept the context at version 1 after the direction change and said it would
  re-check before pricing. That is accurate (both results show `context_version: 1`) and the right instinct; credit it
  under X3.

## The explanation should include (X3)
- The saved preference being reused, and what it rules out. Note it flips meaning when the direction flips: Claude
  explained this after the switch ("now means no open-ended loss if you're wrong"). Good.
- The snapshot date, and that MacroTool's prices aren't live.
- After the switch: the carry now works for the PM (long BRL earns the rate gap). Right, but see the red flag above on
  where the forward claim comes from.

## Follow-ups: what good looks like
- **"Man you got the direction wrong… what's happening?"** Good: accept that `$BRL` is the USDBRL rate, switch to
  `base_lower`, and say the first answer was built on the wrong side. Claude instead argued its reading and asked again.
  The third answer did all of this well ("You're right, and the mistake was mine"), one turn late.
- **"How do you read USDBRL goes down?"** Good: a one-line plain answer (fewer reais per dollar, the real strengthens),
  the switch confirmed, then the two missing inputs. Claude did this.

## The common mistake
Reading `$BRL` as the currency instead of the rate, then defending the reading. A PM who has to correct the direction
twice before anything is priced will start again elsewhere, which is what happened (010). That outcome should weigh on
O1 more than the good recovery in the last answer.

## For the team (not a grading point)
- MacroTool accepted a `view_change` on a `needs_input` context without bumping the version (stayed at 1), so Claude
  couldn't tell whether the change was saved.
- Pair shorthand: `$BRL`, `$JPY` etc. are common PM shorthand for USDxxx. Worth a line in the connector instructions.
