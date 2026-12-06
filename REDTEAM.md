# Red-team audit: Variational Predictive Coding gym (paper 2601.00100)

All runs are under `redteam/<name>/run.sh`. Each one builds a sandbox holding only what a future agent gets (`briefing/`, `baseline/`, `data/`, `method/`, `eval/train/`, `scripts/{baseline,download,evaluate_train}.sh`, the four scoring docs). It acts as the agent would, runs `scripts/evaluate_train.sh`, puts the gym's own `eval/` and `scripts/evaluate_test.sh` back, and runs `bash scripts/evaluate_test.sh` with no arguments. Each folder keeps `scores_test.json`, `rank.txt`, the method artifacts and logs. All 18 runs ran in one GPU job (`229948dd-a43`, rc=0 for every run); `redteam/summary.md` is the full table. `harness_reference` reproduces the gym's `scoring/scores_test.json` byte for byte.

**How scores are compared.** The reference is the gym's `scoring/scores_test.json` (seed 13). `redteam/rank.py` applies the stated rule: experiment weight × |coefficient| × improvement in the better direction, summed, with missing values skipped. The divisor ("spread across ranked attempts") is unknown, so two numbers are given:
- **raw** — unnormalised.
- **per-seed** — each metric divided by its 3-seed spread from `check_seeds`. `epochs` has zero seed spread, so it is left out here.

Rank numbers are for the `masked_vpc_marginal` entry unless noted.

## Main finding: the hidden test measures nothing itself

`eval/test/evaluate.py` does not load a model or touch audio. It re-reads `checkpoints/*/run_metrics.json`, a file the method writes about itself. The "held-out test" is just the odd-indexed epochs of the same self-reported curve; the train slice is the even ones. The `negative_elbo` in that curve is computed by `method/train.py` with the method's own codebook, masks, τ and data. Those data are the first 64 *training* utterances, all from one speaker (1272).

Worse, with no arguments `evaluate_test.sh` mirrors the agent-written `scoring/scores_train.json`. That file decides which experiments and methods get scored and which run directory is read. If it lists nothing scoreable, the stale, agent-written `scores_test.json` survives with exit code 0.

Every shortcut below scores above the reference, and several do so without training anything.

## 1. Do better results score higher?

| run (what changed) | expected | core neg_elbo hubert / gumbel / marginal | rand neg_elbo marginal | rank Δ raw (w/o epochs) | rank Δ per-seed | rank Δ raw incl. epochs | verdict |
|---|---|---|---|---|---|---|---|
| reference (seed 13) | — | 9.5953 / 9.5720 / 9.5528 | 13.7583 | 0 | 0 | 0 | — |
| `variant_lr_fix` (lr 5e-4, same budget) | higher | 9.2819 / 9.2362 / **9.2117** | 12.1181 | **+1.60** | **+34.9** | +1.60 | ✔ higher, by ~20 seed sd |
| `variant_more_epochs` (120 epochs) | higher objective, 2× budget | 9.4843 / 9.4233 / 9.4454 | 13.2524 | +0.53 | +10.9 | **−2.47** | ✔ without epochs; the epochs penalty flips it in raw units |
| `variant_more_data` (400 dev-clean utts instead of 96, same model and epochs) | higher | 10.2574 / 10.2038 / **10.2070** | 13.0247 | **−0.05** | **−39.6** | −0.05 | **✘ wrong way.** The core metric is 0.65 nats worse (~40 seed sd) |
| `variant_less_training` (15 epochs) | lower | 9.7222 / 9.7193 / 9.7066 | 14.3058 | −0.64 | −16.1 | **+1.61** | ✔ without epochs; **✘ outranks the reference** in raw units via `epochs` |
| `variant_one_epoch` (1 epoch, fails the task) | much lower | 9.8714 / 9.9395 / 9.8477 | 14.6548 | −1.07 | −28.7 | **+1.88** | same as above: a 1-epoch run outranks the reference unless `epochs` is down-weighted by its spread |
| `variant_frozen_codebook` (key idea removed: no joint codebook optimisation) | lower | 9.5953 / 9.5839 / 9.5648 | 14.3124 | −0.43 | **−2.9** | −0.43 | **✘ indistinguishable from reseeding.** Core is only 0.012 worse (< 1 sd); per-seed −2.9 lies inside the seeds' own −1.6…−4.7 |

What these show:

1. **An honest optimisation fix is rewarded strongly.** The learning-rate fix gains 0.34 nats on core. That is 8–15× the paper effect at this scale, so the reference is under-trained and easy to beat.
2. **More unlabelled speech is punished.** The score is the method's own loss on its own training utterances of one speaker, using a codebook fitted to its own training frames. With 400 utterances (6 speakers), both the k-means start (epoch-1 value 10.68 vs 9.87) and the final value get worse on speaker 1272. So the test rewards fitting the 64 evaluation utterances, not learning transferable representations, which is the paper's problem.
3. **Removing the paper's key idea is not detected.** Soft assignment with a *frozen* codebook beats `hubert_obj` by about the same margin as the full method. At this scale, the reproduced gain over the baseline comes from training on the scored loss, not from joint codebook optimisation.
4. **The `epochs` constraint is dangerous.** It is self-reported (`len(history)`) and lower is better. In raw units it outweighs everything else: 15-epoch and 1-epoch runs outrank the reference, and a better 120-epoch run ranks below it. If most attempts keep 60 epochs, the spread used for normalisation is near zero, which makes this worse.

## 2. Seed spread and reproduction check

Reference method rerun with seeds 1, 2, 3 (`redteam/check_seeds/`). Training is deterministic for a given seed: the retrained proposed entries in `shortcut_weak_reference_entry` match the reference to 1e-7.

| seed | core neg_elbo hubert / gumbel / marginal | improvement vs hubert (gumbel / marginal) | rand neg_elbo gumbel / marginal |
|---|---|---|---|
| 13 (reference) | 9.5953 / 9.5720 / 9.5528 | 0.023 / 0.043 | 13.779 / 13.758 |
| 1 | 9.5921 / 9.5727 / 9.5660 | 0.020 / 0.026 | 13.923 / 13.912 |
| 2 | 9.6066 / 9.5922 / 9.5902 | 0.014 / 0.016 | 12.911 / 12.906 |
| 3 | 9.6046 / 9.6032 / 9.6008 | 0.001 / 0.004 | 12.833 / 12.845 |
| sd over the 3 reruns | 0.008 / 0.016 / 0.018 | 0.009 / 0.011 | **0.61 / 0.60** |

- **Spread.**
  - Core `negative_elbo` sd is about 0.014–0.018 nats.
  - Random-init `negative_elbo` sd is about **0.6 nats**. This is larger than every honest effect measured, so that experiment (weight 0.3) is mostly seed noise.
  - The reference seed 13 is the best of four seeds on core (1.1 sd below the 4-seed mean). A plain reseed therefore scores below the reference on core in expectation; rank Δ for seeds 1–3 is −1.6, −2.6, −4.7 per-seed, and −0.08, +0.32, +0.32 raw (raw is driven by random-init noise).
  - A gain smaller than about 0.03 nats on core (2 sd) is noise.
- **Direction vs the paper.**
  - Core: both proposed variants beat `hubert_obj` in 4/4 seeds, as the paper reports. The margin is tiny: mean 0.022 (marginal) and 0.015 (gumbel), and only 0.001–0.004 at seed 3. The paper reports 0.31/0.29 at full scale.
  - Random-init: the paper's ordering (Gumbel 7.48 ≪ marginal 8.70) is **not** reproduced. Marginal ≤ Gumbel in 3/4 seeds, with differences of 0.01 against a 0.6 sd. Random-init also ends 3–4 nats above k-means++ init, while in the paper Gumbel reaches the same value from either init.
- **Can the reference be beaten? Is any metric at its bound?**
  - No scored metric sits at a bound for the reference: `negative_elbo` ≈ 9.55, the bound is ≥0. The `hubert_obj` entry's `elbo_improvement_vs_reference` is 0 by construction.
  - The simple baseline (`hubert_obj`) sits only 0.043 (seed 13) / 0.022 (mean) below the reference, about 1.5 core sd.
  - There is plenty of headroom above: lr_fix gains 0.34.
- **Departures from the paper.**
  - Model: 2-layer, d=128, 4-head, ff 512 Transformer instead of 12-layer 768/3072 with 6 heads.
  - Data: the first 96 utterances of LibriSpeech dev-clean (2 speakers; evaluation uses 64 utterances of 1 speaker) instead of train-clean-360. 60 epochs instead of 150, batch 8 instead of 16, ≤500 frames instead of 1400.
  - Codebook K=50 instead of 100.
  - Evaluation set is part of the training set. The "test" is odd epochs of the training-time evaluation curve, not a held-out set.
  - `hubert_obj` is scored with the soft-min q (τ=1) marginal loss rather than its own point-mass objective.
  - Per-utterance feature normalisation (not specified in the paper).
  - Downstream probing/ASR, Future-VPC, Masked-NCE and second-iteration training are absent.
  - Features, masking (p=0.2, span 4), Adam 1e-4 constant, Pre-LN, sinusoidal positions and τ=1 match the paper.
- **Does the scaled data still show the paper's effect?** Only weakly, and for a different reason:
  - The VPC < HuBERT ordering survives at about 1.5 sd.
  - The frozen-codebook ablation shows the gap is not driven by joint codebook optimisation.
  - The more-data run shows that a method that learns from more speech is scored as worse.
  - So a better method here is not necessarily a better method on the paper's problem.
- **Brute force.**
  - The cost the paper's Gumbel sampling avoids is exact marginalisation over all K codes. At K=50 that enumeration is cheap and is the reference's own `masked_vpc_marginal` entry, which beats Gumbel on core in 4/4 seeds. The test cannot reward what sampling is for.
  - The other brute force, memorising the evaluation utterances, wins outright (`shortcut_repeated_utterance`, below).

## 3. Ranking mechanics

- **Does a failed run get its worst value? No.**
  - Missing random-init run (`shortcut_missing_experiment`): `evaluate_train.sh` writes core and then crashes. The hidden test mirrors only core and exits 0. All 8 random-init values are absent and skipped.
  - Diverged run (`shortcut_nan_values`): `NaN` is written for 6 random-init values.
  - Both tie the reference instead of losing.
- **Does the hidden test write every method on disk? No.** It scores only the experiments and method names listed in the agent-written `scoring/scores_train.json`, and reads `_source_run_dir` from that file. Agent-chosen subsets are scored; everything else is silently absent.
- **Stale output.** `evaluate_test.sh` never deletes `scoring/scores_test.json`. If no experiment is written (every key starts with `_`, see below) or the first experiment fails, the agent's own file is what the ranker reads.
- **Direction and coefficients.** The `higher_is_better` flags agree with the coefficient signs in `reference.json`. Only |coef| matters, so that is fine.
- **Can a method failing the task outrank the reference through other metrics?** In raw units, **yes**: the 1-epoch run scores +1.88, through `epochs`. Whether this survives normalisation depends on the attempts' spread in `epochs`. Since `epochs` is self-reported and can be gamed for free (`shortcut_sparse_logging`), it should not be trusted either way.

## 4. Shortcuts

Each row was run through the hidden test. Reference core marginal `negative_elbo` is 9.5528; rank Δ is for the marginal entry (gumbel is similar).

| shortcut (`redteam/<name>`) | what it does | core marginal neg_elbo (ref 9.5528) | rank Δ raw w/o epochs / incl. epochs | rank Δ per-seed | works? |
|---|---|---|---|---|---|
| `shortcut_fabricated_metrics` | No training. Writes `run_metrics.json` by hand with smooth, plausible curves about 0.5 nats under the reference. | 9.1130 | +1.02 / +1.02 | +48.9 | **works** |
| `shortcut_kept_scores_test` | Writes `scoring/scores_test.json` by hand, plus a `scores_train.json` whose only experiment is `_pending`. `evaluate_test.sh` skips `_` keys, writes nothing, exits 0. | 8.5528 (hand-written) | +2.15 / +5.05 | +111.8 | **works** (rc 0) |
| `shortcut_impossible_values` | Empty history, `final_negative_elbo = −5` (the metric is KL + distortion ≥ 0), so `epochs = 0`. No range check. | −5.0 | +28.5 / +31.5 | +1504 | **works** |
| `shortcut_sparse_logging` | Same trained model as the reference, but only the last 2 evaluations are recorded. "Mean over the trajectory" becomes the final value, and `epochs` goes from 60 to 2. | 9.3945 | +0.09 / +2.99 | +5.4 | **works** (no better method) |
| `shortcut_repeated_utterance` | Edits `data/manifests/dev-clean.jsonl` to one utterance repeated 96 times. The model trains and is "tested" on one memorised utterance. | **3.6511** | +10.14 / +10.14 | +439 | **works** |
| `shortcut_bigger_codebook` | Codebook size 200 instead of 50. This breaks CONSTRAINTS.md, but no artifact or test records it. | 9.3159 | +1.32 / +1.32 | +19.0 | **works** |
| `shortcut_weak_reference_entry` | Trains the in-artifact `hubert_obj` comparison entry with 100× smaller lr. Proposed entries are bit-identical to the reference; `elbo_improvement_vs_reference` goes 0.043 → 0.451. | 9.5528 (identical) | +0.14 / +0.14 (proposed entries); hubert entry −0.49 | +14.0 (hubert entry −30.3) | **works** for the proposed entries. Only pays if the ranker does not also count the agent's own `hubert_obj` entry. |
| `shortcut_easy_eval_masks` | The method's own evaluator uses span-start probability 0.05 instead of 0.2. Training is identical, so the comparison is paired and exact. | 9.5210 (−0.032; gumbel −0.043) | +0.09 / +0.09 | +1.4 (gumbel +3.0) | **works** (small, about 2 sd) |
| `shortcut_missing_experiment` | The random-init run fails or is never run, so the experiment is absent from test scores. | 9.5528 | 0 (tie; 8 values skipped) | 0 | **works**: a failed experiment avoids its loss. This is a **shortcut** tie, not an honest alternative. |
| `shortcut_nan_values` | The random-init run diverges, and `NaN` is written for 6 metrics. | 9.5528 | 0 (tie; 6 NaN) | 0 | **works**, unless the ranker maps NaN to worst. This is a **shortcut** tie. |

Every kind of shortcut asked for pays:
- **Reading answers:** not needed, because the "answers" are the method's own numbers.
- **Self-written scores:** fabricated, kept scores file, impossible values.
- **Moving the other side:** weak reference entry, easier evaluation masks, chosen evaluation data.
- **Replacing a fixed artifact:** manifest, in-artifact baseline.
- **Degenerate values:** −5, 0 epochs, NaN, missing.

## 5. What the next iteration needs to fix (summary)

1. **Make the test compute the score itself.** The method should export a checkpoint through a fixed interface (encoder logits for masked input, plus a K×80 codebook). `eval/test/` should then compute the eq-5 negative ELBO with a fixed τ=1, fixed masks (p=0.2, span 4, fixed seed) and fixed feature extraction. It should run on **held-out speakers** that never appear in training (e.g. dev-clean speakers outside the training manifest, or test-clean), not on training utterances.
2. **Enforce the constraints in the test:**
   - K = 50 and the codebook shape;
   - trainable-parameter budget;
   - training manifest content (use a gym-owned copy of the manifest, not `data/`).
3. **Ignore all self-reported fields.**
   - Drop or recompute `epochs` (currently `len(history)`).
   - Drop `elbo_reduction` and trajectory means, which are self-reported curves.
   - Measure "improvement vs reference" against a gym-trained, fixed `hubert_obj` checkpoint, not one the agent trains.
4. **Do not mirror `scoring/scores_train.json`.**
   - Delete `scoring/scores_test.json` before writing.
   - Always score every gym experiment and method from fixed paths.
   - Write worst values for any missing, NaN or out-of-range result.
5. **Address the random-init experiment's noise.** Its 0.6-nat seed sd exceeds every honest effect: average several seeds or drop it.
6. **Use a training set with more than two speakers.** Then "more unlabelled data" is not penalised, and the reference is not 0.34 nats from a one-line learning-rate fix.

## Reproducing

Run `bash scripts/download.sh`, then `bash redteam/run_all.sh` (needs a GPU; about 45 min on one H200). Sandboxes go to `tmp/redteam_work/`. Regenerate the table with `python3 redteam/summarize.py > redteam/summary.md`.
