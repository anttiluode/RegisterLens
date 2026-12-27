# Held-out confirmation: predictions (written before the run, 27 Dec 2026)

Run 2 found, post hoc, that a ridge register from **block 24**, fitted on copy rows plus operation-answer states
("mixed"), composes at 0.61 against the oracle's 0.66. This run tests that finding. Block 24 is named in advance.

## What changes
* **Three new compositions**, none of them used before. Each ends in a relation that never appears in any register fit:
  - comparative of opposite (20 items: big -> small -> smaller ...). Its second relation, comparative, is new and gets its own demos.
  - plural of young (18 items: cow -> calf -> calves ...). Plural is new.
  - next of next on the held-out sequences (letters, planets, notes); fit used days, months, numbers and ordinals.
* **Fresh seed 7.** This gives a new noun split, new copy demos and new composition demos.
* **Refit with a wider ban.** The registers are refitted with mixed.py's recipe unchanged (operations female, past, young,
  kind and next on the fit sequences; 10x repeat; ridge chosen on validation copy). Banned: every old composition word,
  every new item, intermediate and answer (both listed and decoded), and every young pair. So the first-step
  relations opposite and young are absent from the fit, and next was only fitted on other sequences.
* **Arms.** Base, oracle, copy-only registers (20, 24, 27) and mixed registers (20, 24, 27). All arms share the same
  frames per item. Step-2 demos exclude the start word, the intermediate and the answers.

## Predictions (block 24 mixed is the primary)
* **H1.** Mixed-24 mean composition accuracy over the three compositions is >= 0.75 x the oracle's mean.
* **H2.** Mixed-24 beats copy-only-24 by >= 0.15 absolute (mean of the three).
* **H3.** Mixed-24 still copies held-out test nouns at >= 0.9.
The confirmation holds if H1, H2 and H3 all hold. Blocks 20 and 27 are reported, not scored.
