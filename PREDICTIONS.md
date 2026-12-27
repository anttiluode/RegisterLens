# RegisterLens: predictions (written before any run, 27 Dec 2026)

## Question
ProceduralAImemory (18 Dec) fitted a silent "register": a ridge map from the answer state at block 20 to a word's
state in a slot at block 8, in frozen Qwen3-1.7B. It copied held-out words 100% of the time and failed at
composition (past of opposite 0.05, oracle 0.75). Its README guessed it carries "what to say", not "what it is".

The 8 Dec offset lens adds a sharper reading. A late state at the answer position is mostly the readout of the word
about to be said. Mapped back to block 8, it can still push that word out (now, and through copying heads later),
but it lacks what the next operation reads in order to compute with the word.

## Setup
* Same code, model, revision, seed (0), word lists and composition items as ProceduralAImemory. The ridge register
  is refitted exactly as there (copy frames only, test nouns held out). Check: source block 20, copy on test ~1.0.
* Compositions scored: opposite twice, young of female, past of opposite, opposite of past. Kind of capital is
  excluded (constant answer).
* Step-2 frames as in the register chain. Three writes into the slot (output of block 8):
  base (the neutral " thing", nothing written), reg (the register from step 1's state), orc (the decoded step-1
  word's true slot state).
* Three exact readouts, with no linearisation. For each, effect = readout(write) - readout(base):
  - NOW: logit of the intermediate word w at the slot position itself.
  - COPY: logit of w at the answer position (the last token of the frame).
  - ANSWER: logit of the correct final answer at the answer position.
* Pooled ratio for each readout = sum over items of effect(reg) / sum over items of effect(orc).

## Predictions
* **P1 (dissociation).** NOW and COPY pooled ratios are both >= 0.7. ANSWER pooled ratio <= 0.5.
  P1 holds if all three hold.
* **P2 (source block).** Ridge registers are fitted the same way from source blocks 12, 14 and 16. Their mean
  composition accuracy (4 compositions, averaged over the three blocks) beats block 20's by >= 0.15 absolute.
  Their copy fidelity on test nouns stays >= 0.9.
  Reason: earlier states at the answer position are less committed to "say w now" and carry more of w as content.
* **P3 (the same dissociation explains P2).** Across source blocks 12, 14, 16, 20, 24, the ANSWER pooled ratio and
  composition accuracy have Spearman >= 0.8. NOW does not: its Spearman with accuracy is < 0.5.

Demos are drawn with the generator reset to the same seed for every register, so every register sees the same
frames. Items are few (10-20 per composition), so read accuracies to about +-0.1.

## Addendum, 27 Dec 2026, before any run: Astra's controls (hi.txt 11:37)
* Every arm (base, oracle, each register) uses the same step-1 output and the same step-2 slot frame per item. This
  was already the design. Step-2 demos now exclude the start word, the decoded intermediate and the accepted answers.
* Copy of the COMPUTED intermediate: the same step-1 output, written into a copy frame ("same", demos that exclude
  that word), for register vs oracle. The 18 Dec 100% copy used separate copy prompts on plain nouns.
  New prediction **C1**: the block-20 register copies the computed intermediate at >= 0.8, and the oracle does too.
  If C1 fails, the register loses the word itself on computed states and P1's story does not apply as stated.
* Reference figures: the cleaned second run reports past of opposite 85/5/80 (text/ridge/oracle). The README table
  (90/5/75) is from the first, contaminated run.
* "After block index 8" = h9 in the 8 Dec lens.

## Addendum 2, 27 Dec 2026, after run 1 and before run 2
Run 1: C1, P1, P2 and P3 all fail (see README). The block-20 register copies plain nouns at 1.00 and the computed
intermediate at 0.07, so it loses the word itself on computed states. A copy-only fit never saw a state from an
operation frame.

Run 2 fix: a MIXED register. Same ridge, same source blocks (20, 24, 27), fitted on the copy rows plus answer states of
operation frames (female, past, young, kind, and next on days/months/numbers/ordinals). Only frames the model
answers correctly are used, and the target is the true slot state of the answer. Pairs are dropped if they hold any
composition item, accepted answer or run-1 decoded intermediate. Operation rows are repeated 10x. The ridge
strength is chosen on validation copy as before.
* **P4.** The mixed block-20 register copies the computed intermediate at >= 0.6, reaches mean composition accuracy
  >= 0.4 (copy-only 0.12, oracle 0.66), and keeps test-noun copy >= 0.9.
