# RegisterLens

Why the 18 Dec silent register (ProceduralAImemory) copies but cannot compose, in frozen Qwen3-1.7B. And a fix
that gets close to the oracle.

```
python3.13 registerlens.py     run 1: copy-only ridge registers from blocks 12-27, exact readouts   (~4 min, GPU)
python3.13 mixed.py            run 2: registers fitted on copy + operation-answer states           (~4 min)
```

Predictions were committed before each run: `PREDICTIONS.md` (d65c9b6, then Astra's controls in cc9a02c, then
addendum 2 in dd9ace5 before run 2).

## Setup
A register maps the answer state of step 1 (block l, last position) to a word's state in a slot after block 8 (= h9
in the 8 Dec lens). The same ProceduralAImemory code is used, with the same seed, words and composition items. Per
item, every arm shares one step-1 output and one step-2 frame (Astra's control). Step-2 demos exclude the start
word, the decoded intermediate and the answers. The arms are: base (nothing written), oracle (the decoded word's
true slot state) and registers. The extra arm is a copy of the computed intermediate (Astra's control). Kind of
capital is left out.

## Run 1: the diagnosis was wrong, and Astra's control decided it

| register (copy-only fit) | test-noun copy | copy of COMPUTED intermediate | composition (4-mean) |
| --- | --- | --- | --- |
| block 12 / 14 / 16 | 0.38 / 0.27 / 0.26 | 0.00 | 0.03 / 0.00 / 0.01 |
| block 20 (the 18 Dec one) | 1.00 | **0.07** | 0.12 |
| block 24 | 1.00 | 0.20 | 0.30 |
| block 27 | 1.00 | 0.43 | 0.45 |
| oracle | 1.00 | 0.94 | 0.66 |

* **C1 fails.** The block-20 register copies plain nouns perfectly. It copies the word the model has just computed
  only 7% of the time. The register does not carry "what to say but not what it is". It loses the word itself
  whenever the state comes from an operation frame, not a copy frame. Composition then has nothing to work on.
* **P1, P2 and P3 fail.** P1 (dissociation): now 0.74, copy 0.46, answer 0.39; the intermediate copy readout already
  drops. P2: mid blocks cannot even copy. P3: the answer ratio tracks accuracy (rho 1.0), but so does now (0.8).
* Composition accuracy follows the copy of the computed intermediate block by block. **The 18 Dec failure is
  distribution shift in the fit**: the register only ever saw states from copy frames.

## Run 2: fitted on operation states too

The ridge is fitted on copy rows plus 133 answer states from operation frames: female, past, young and kind, and
next on four sequences. Operation rows are repeated 10x. Pairs touching any composition word or any run-1
intermediate are dropped. Opposite, the first step of two compositions, is effectively absent from training.

| mixed register | test-noun copy | copy of computed | opposite twice | young of female | past of opposite | opposite of past | mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| block 20 | 1.00 | 0.29 | 0.15 | 0.50 | 0.00 | 0.50 | **0.29** |
| block 24 | 1.00 | 0.49 | 0.80 | 0.60 | 0.45 | 0.60 | **0.61** |
| block 27 | 1.00 | 0.34 | 0.60 | 0.20 | 0.20 | 0.50 | 0.38 |
| oracle | | 0.94 | 0.80 | 0.40 | 0.85 | 0.60 | 0.66 |

* **P4 fails as registered** (block 20: 0.29 < 0.4).
* **Post hoc, block 24 composes at 0.61 against the oracle's 0.66**, with no word decoded between the steps. It
  still copies plain nouns at 1.00. Copy-only at the same block gave 0.30. Past of opposite goes 0.00 → 0.45, and
  its first step (opposite) was not in the training operations.
* The caveats are real. Block 24 is the best of three blocks, chosen after seeing the results. There are 10-20
  items per composition. Opposite of past has a trained first step (past). Before anyone builds on block 24, it
  needs a held-out confirmation with new compositions, a fresh seed, and block 24 named in advance.

## What it means
* For ThoughtMachine / ConsolidatingBrain the main block is not "silent states can't compose". It is that the bridge
  back into the slot was fitted on the wrong distribution of states. Fitted on states the model actually produces
  while computing, a linear bridge from a late block nearly matches writing the true word.
* The now/later lens story did not survive. The readout ratios fall together; they do not split.

## Files
`registerlens.py`, `mixed.py`, `runs/results.json`, `runs/mixed.json`, `run.out`, `mixed.out`.
