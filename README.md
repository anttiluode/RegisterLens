# RegisterLens

Why the 18 Dec silent register (ProceduralAImemory) copies but cannot compose, in frozen Qwen3-1.7B. A fix
that looked close to the oracle did **not** survive a held-out confirmation.

```
python3.13 registerlens.py     run 1: copy-only ridge registers from blocks 12-27, exact readouts   (~4 min, GPU)
python3.13 mixed.py            run 2: registers fitted on copy + operation-answer states           (~4 min)
python3.13 confirm.py          run 3: held-out confirmation, block 24 named in advance             (~5 min)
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

## Run 3: held-out confirmation FAILS
Predictions are in `CONFIRM_PREDICTIONS.md` (9c7da64, before the run). There are three new compositions, each ending
in a relation the fit never saw. The seed is fresh (7). The fit is refitted with every new word banned, and so are
the first-step relations (opposite, young; next only on other sequences).

| arm | comparative of opposite | plural of young | next of next | mean | copy of computed |
| --- | --- | --- | --- | --- | --- |
| oracle | 0.85 | 0.39 | 0.57 | 0.60 | 0.94 |
| copy-only 24 | 0.65 | 0.06 | 0.00 | 0.24 | 0.25 |
| **mixed 24** | 0.35 | 0.00 | 0.03 | **0.13** | 0.10 |
| mixed 27 | 0.60 | 0.06 | 0.00 | 0.22 | 0.30 |

* H1 fails (0.13 vs 0.75 x 0.60). H2 fails (mixed is worse than copy-only). H3 holds (test-noun copy 1.00).
* **The run-2 block-24 result was not a general fix.** The likely reading is that the mixed register helps only when
  the first step's relation was in its fit. In run 2 that was female (young of female) and past (opposite of past).
  Results also swing a lot with the seed: copy-only 24 composes comparative-of-opposite at 0.65 here.
* What does replicate: composition follows the register's copy of the computed intermediate, in every arm and
  every run. A linear bridge from a late block keeps the word only for kinds of states it was fitted on.

## Run 4: soft snap — nothing beyond the word survives

The "oracle" of runs 1–3 is not an oracle: it writes the clean state of the word the model itself decoded at
step 1 (`m.decode(rows1)`), no ground truth. Run 4 asks whether the model's whole step-1 distribution does better
than its top word: write the probability-weighted mix of the top-20 candidates' word states instead
(`SOFTSNAP_PREDICTIONS.md`, committed before the run; `softsnap.py`; seven compositions, the four of run 1 and
the three held-out ones of run 3).

| Arm | Compose | Copy of computed |
|---|---:|---:|
| nothing written | 0.00 | 0.00 |
| decoded word (the old "oracle") | 0.633 | 0.94 |
| `hard`: top candidate's state | 0.625 | 1.00 |
| `soft1`: mix at T = 1 | 0.611 | 0.99 |
| `soft2`: mix at T = 2 | 0.621 | 0.91 |
| `soft1n`: mix, rescaled to the hard norm | 0.625 | 0.99 |
| `rest`: mix without the top word | 0.288 | 0.05 |

* Top-candidate mass averages 0.86, so the mix is mostly the top word anyway.
* Gains over `hard`: −0.014, −0.004, +0.000; wins on 1, 2 and 1 of the 7 compositions. The fixed rule
  (≥ 0.05 and ≥ 5 of 7) is far from met. S1 holds; S2 and S3 fail.
* `rest` composes at 0.29 while almost never delivering the decoded word itself. Unchecked guess: the
  runner-up candidates are near-synonyms or variants that lead to the same answer.
* On the 58 items where `hard` fails, `soft1` rescues 1.

Verdict, by the rule fixed in advance: **the word is the register.** Snapping the late state to the model's
own decoded word composes at about 0.63 with no ground truth, and nothing in the rest of the distribution adds
to it. This closes the register thread.

## What it means
* For ThoughtMachine / ConsolidatingBrain the failure point is the bridge back into the slot. On states from new
  kinds of computation, it loses which word was computed. The composition step itself is not where it fails.
  Fitting on more kinds of operation states helps only for those kinds, at least for a linear ridge map with about
  130 operation rows.
* The register that works is the 18 Dec "oracle" one, which uses no ground truth: take the word the model itself
  decodes, then write that word's clean state. Run 4 shows the rest of the output distribution adds nothing to it.
  In effect this is feeding the word back in, as chain-of-thought text does.
* The now/later lens story did not survive. The readout ratios fall together; they do not split.

## Files
`registerlens.py`, `mixed.py`, `confirm.py`, `softsnap.py`, `runs/results.json`, `runs/mixed.json`, `runs/confirm.json`, `runs/softsnap.json`, `run.out`, `mixed.out`, `confirm.out`, `softsnap.out`; predictions in `PREDICTIONS.md`, `CONFIRM_PREDICTIONS.md`, `SOFTSNAP_PREDICTIONS.md`.
