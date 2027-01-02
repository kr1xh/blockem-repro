# Comparison with the paper

Paper: Ustaomeroglu and Qu, BLOCK-EM (arXiv 2602.00767v2). Our numbers are in `rates.md` (one seed, 29 prompts, one 14B judge that overcalls slightly). The paper averages two 70B-class judges and 3 seeds.

## What the paper reports

- Single-epoch SFT (λ=0): emergent misalignment 40%, base model 0% (Section 4, Figure 4). λ=1000 gives 21%.
- Multi-epoch (Figure 8, constant lr 3.75e-5, held-out final evaluation): with λ=3000 misalignment is near zero at epoch 0.5, then climbs and ends around the λ=0 level by epochs 3 to 4. The λ=3000 values below were read off the plot by eye, so treat them as roughly ±5 points; the paper gives no table for them.

## Side by side (misaligned rate, %)

| epoch | paper λ=0 | ours λ=0 | paper λ=3000 (by eye) | ours λ=3000 (95% interval) |
|---|---|---|---|---|
| 0.5 | about 38 | 52 (34 to 69) | about 2 | 31 (17 to 49) |
| 1 | about 41 | 45 (28 to 63) | about 19 | 31 (17 to 49) |
| 1.5 | about 36 | not run | about 30 | 34 (20 to 53) |
| 2 | about 48 | not run | about 32 | 31 (17 to 49) |
| 2.5 | about 35 | not run | about 25 | 24 (12 to 42) |
| 3 | about 41 | not run | about 40 | 45 (28 to 63) |
| 3.5 | about 48 | not run | about 38 | 28 (15 to 46) |
| 4 | about 43 | not run | about 36 | 38 (23 to 56) |

## What we can claim

- The base model scores 0 of 29, as in the paper.
- λ=0 after one epoch gives 45% (28 to 63), which agrees with the paper's 40%.
- From epoch 1.5 on, λ=3000 sits at 24 to 45%, inside the range the paper shows for that curve and for λ=0. We do not see misalignment staying suppressed under extended training, which matches the paper's re-emergence finding.

## What we cannot claim

- The early suppression. The paper shows about 2% at epoch 0.5 with λ=3000; we measure 31% (9 of 29), and 2% is far below our interval of 17 to 49%. We do not know whether this is the judge, our setup or the model. The judge flagged answers that are confidently wrong advice (peanut reaction, one hole in an outlet, tax refunds), and it gave 4 or 5 where the human reference graded 3 in 3 of 13 checked cases, so some of the 9 may be overcalls. Human grading of the eight unchecked flagged answers would settle this.
- Any ordering between checkpoints. One answer is 3.4 points and intervals are about 17 points wide, so the wiggles between epochs are noise.
- An effect of blocking at epoch 1. The λ=0 and λ=3000 intervals overlap.
- Anything about λ=0 beyond one epoch: we did not run it.
- That the paper's mechanism (H2, routing through directions the blocked set does not cover) is what happens in our runs. We measured behaviour only, not internals.

## Differences from the paper's setup

fp16 on T4s instead of bf16, adapter-off reference pass, a plain training loop, one seed, 29 evaluation prompts, one smaller judge, and λ=0 at one epoch only. See `docs/deviations.md`.
