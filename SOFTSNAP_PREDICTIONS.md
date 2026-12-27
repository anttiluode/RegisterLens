# Soft snap: does anything beyond the word survive between steps?

Written 27 Dec 2026, before the run.

## Background

The "oracle" register of runs 1–3 is not an oracle. It writes the clean slot state of the word that the model
itself decoded at step 1 (`m.decode(rows1)`), with no ground truth anywhere. It composes at about 0.60–0.66,
more than twice any fitted bridge. That makes it "decode, then feed the word back in": text with extra steps.

## Question

Instead of snapping to one word, write the probability-weighted mix of word states under the model's own
step-1 output distribution. Does the mix compose better than the hard snap?

- If yes, the step-1 distribution carries something useful beyond its top word.
- If no, the thread closes: the word is the register.

## Setup

- **Qwen3-1.7B.** The same frames and slot write as runs 1 and 3 (after block 8).
- **Seven compositions:** the four from run 1 (rng seed 1 per composition) and the three held-out ones from
  run 3 (seed 7).
- **Candidates:** the top 20 next tokens at the step-1 answer position, keeping alphabetic ones only. Each
  token's word state is that of its stripped string. Weights are the softmax of the kept log-probs at
  temperature T, renormalised over the kept tokens.

## Arms (the same step-2 frames for all)

| Arm | Write |
|---|---|
| `base` | Nothing written. |
| `orc` | The greedy-decoded word's state (as in runs 1–3). |
| `hard` | The state of the top kept candidate token. This is the like-for-like control for the soft arms. |
| `soft1` | The weighted mix at T = 1. |
| `soft2` | The weighted mix at T = 2 (flatter). |
| `soft1n` | `soft1` rescaled to the norm of `hard`. This rules out "the mix just shrank". |
| `rest` | The mix at T = 1 with the top candidate removed, then renormalised: what the alternatives carry on their own. |

## Measures

- Compose accuracy, pooled over the seven compositions as the mean of per-composition accuracy.
- Copy of the computed word (the copy frame outputs the decoded word).
- **Rescue:** how often a soft arm composes correctly on items where `hard` fails.
- The mean top-candidate mass at T = 1 (how different soft and hard really are).

## Predictions

- **S1:** `soft1` is within ±0.03 of `hard` on pooled compose. My prior is that the mass is concentrated and
  the mix adds nothing.
- **S2:** `soft2` < `hard` by at least 0.05. Flattening blurs the word.
- **S3:** `rest` < 0.15 pooled compose. The alternatives alone carry little.

## Decision rule (fixed now)

"Something beyond the word survives" is declared only if `soft1`, `soft2` or `soft1n` beats `hard` by
≥ 0.05 pooled compose, **and** wins on at least 5 of the 7 compositions. Otherwise the register thread is
closed: the word is the register.
