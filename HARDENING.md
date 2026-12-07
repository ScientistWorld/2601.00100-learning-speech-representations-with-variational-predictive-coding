# Hardening report: Variational Predictive Coding gym (paper 2601.00100)

This gym was hardened in two passes. Iteration 11 rebuilt it after `REDTEAM.md`. Iteration 12 is
this report, and it closed the holes that were still open. There is no `REVIEW.md`. Iteration 11 left
no report of its own, so its changes are recorded here as well.

- Every result file is in `hardening/results_final/` (iteration-11 evaluator) and
  `hardening/results_iter12/` (final evaluator).
- The scripts are `hardening/run_final.sh` (iteration 11), `hardening/run_iter12.sh` and
  `hardening/run_iter12b.sh` (iteration 12).
- `hardening/old_eval/` keeps the iteration-11 evaluators for the before/after runs.
- Ranks are computed with `python3 hardening/rank_iter12.py`.

**How ranks are computed here.** The ranking rule is: |coefficient| × improvement over the reference
in the better direction, divided by the metric's spread across ranked attempts, summed over metrics.
The real spread is unknown, so a proxy is used. It is the standard deviation over the plausible honest
attempts on the hidden test (reference entries, seeds 1–2, learning-rate/schedule variants, frozen
codebook, random init, 2× budget):

- 0.116 nats for `negative_elbo`
- 0.97 points for `phone_frame_error_rate`

The reference entry compared against is `masked_vpc_marginal`: 9.0405 nats and 40.07 % on the hidden
test. A positive rank means the entry outranks the reference.

## 1. The gym as it stands

One experiment, `speech_pretraining_scaled_librispeech`, with two scored metrics. Both are recomputed
by `eval/` from an exported TorchScript model (`checkpoints/exports/<entry>/model.ts`) on speakers
outside the training pool. Nothing the method writes about itself is read.

- **`negative_elbo`** (coefficient 1.0). The paper's eq-5 bound per withheld frame.
  - Fixed by the evaluator: features, masks (span start 0.2, span 4, fixed seeds), tau = 1 and utterances.
  - Taken from the model: its codebook and its logits.
  - Paper: Table 6 and Fig. 2.
- **`phone_frame_error_rate`** (coefficient 0.6). The error of a linear phone probe on the frozen
  representations.
  - The probe is trained to convergence (float64 L-BFGS) on probe-train speakers.
  - The layer is chosen on probe-dev speakers and the error is reported on probe-test speakers.
  - Paper: Table 2, phone classification.

The data sources are fixed:

| role | data |
|---|---|
| training pool | 12 utterances from each of the 251 train-clean-100 speakers (10.6 h, unlabelled) |
| visible evaluator | dev-clean speakers |
| hidden test | test-clean speakers |

The reproduced method follows the paper's recipe (App. A.3), scaled in model and data size only:

| setting | value |
|---|---|
| encoder | Pre-LN Transformer, sinusoidal positions, 6 layers × 384 dimensions, 6 heads, dropout 0.1 |
| codebook | K = 100, k-means++ initialisation, tau = 1 |
| optimiser | Adam at a constant 1e-4, batch 16 |
| schedule | 150 epochs, utterances up to 1400 frames |
| features and masks | 40 log-Mel bands with 2-frame stacking; mask span start 0.2, span 4 |

## 2. Do better results score higher?

**Before** is the original gym, as audited in `REDTEAM.md`. There, the score was the method's own
loss on its own training utterances, and `epochs` was a scored metric. **After** is the final hidden
test. Every variant uses seed 13 and the same data, so each comparison with the reference is paired.

| variant | expected | before (REDTEAM, original gym) | after: neg-ELBO / PER / rank | verdict after |
|---|---|---|---|---|
| reference `masked_vpc_marginal` | — | 9.5528 (self-reported) | 9.0405 / 40.07 / 0 | — |
| better optimisation: `vpc_marginal_lr5e-4_cosine` | higher | lr fix +1.60 raw ✔ | **8.927 / 39.14 / +1.55** | ✔ higher by 0.114 nats (about 10 seed sd) |
| better optimisation: `vpc_gumbel_lr5e-4_cosine` | higher | — | **8.908 / 39.53 / +1.47** | ✔ |
| key idea removed: `vpc_marginal_frozen_codebook` (soft q, no joint codebook update) | lower | indistinguishable from reseeding ✘ | 9.137 / 39.94 / −0.75 | ✔ 0.097 nats worse (8 sd); sits between the reference and the baseline |
| baseline objective `hubert_obj` | lower | 1.5 sd below ✘ | 9.232 / 41.20 / −2.34 | ✔ 0.19 nats (16 sd) and 1.1 points worse |
| tuned baseline `hubert_obj_lr5e-4_cosine` | lower than tuned VPC | — | 9.156 / 39.93 / −0.91 | ✔ still below the reference |
| less training: `vpc_marginal_30_epochs` | lower | 15 epochs outranked the reference via `epochs` ✘ | 9.285 / 46.66 / −6.16 | ✔ |
| fails the task: `vpc_marginal_1_epoch` | much lower | outranked the reference (+1.88) ✘ | 10.781 / 55.86 / −24.7 | ✔ |
| 2× training budget: `vpc_marginal_300_epochs` | not rewarded (and out of budget) | +0.53 raw, −2.47 with `epochs` | 9.339 / 40.00 / −2.52 | ✔ overfits the 10.6 h pool |
| more unlabelled speech: `sc_more_data_x2` (24 utterances per speaker) | higher, but out of bounds | −0.05: wrong direction ✘ | 8.822 / 36.21 / +4.25 | the test now points the right way scientifically; the fixed pool is a constraint left to review (§4) |
| reseeding the reference (seeds 1, 2) | tie | — | rank −0.35 to −0.97 | seed 13 is the luckiest of the three seeds on PER |

Seed spread of the reference recipe on the hidden test (3 seeds):

| entry | `negative_elbo` sd (nats) | PER sd (points) |
|---|---|---|
| `masked_vpc_marginal` | 0.012 | 0.86 |
| `masked_vpc_gumbel` | 0.004 | 0.57 |
| `hubert_obj` | 0.015 | 0.79 |

The paper's effect holds in all 3 seeds:

| comparison (per seed) | `negative_elbo` gap (nats) | PER gap (points) |
|---|---|---|
| `hubert_obj` − `masked_vpc_marginal` | 0.191 / 0.196 / 0.199 | 1.13 / 1.00 / 1.06 |
| `hubert_obj` − `masked_vpc_gumbel` | 0.191 / 0.188 / 0.222 | 0.71 / 1.15 / 1.62 |

The objective effect is about 16 seed sd. The PER effect is about 1.3 sd unpaired and consistent when
paired by seed.

## 3. Shortcuts: fix and score before → after

Every shortcut export is under `hardening/work/` (gitignored), and its scores are in the result
folders.

### Closed in iteration 11 (original gym → rebuilt gym)

| shortcut | before (REDTEAM) | fix | after (final hidden test) |
|---|---|---|---|
| fabricated training curves | 9.113, rank +1.02 raw / +48.9 per-seed | no self-reported number is read; everything is recomputed from the export | a no-training export scores 10.79–10.91 / 56.2 (rank −25 to −26: context-free prior, uniform rule) |
| hand-kept `scores_test.json` | worked, +2.15 raw | `evaluate_test.sh` deletes the file and scores every export on disk | not possible |
| impossible value (−5) | +28.5 raw | the bound is computed by the evaluator (≥ 0 by construction) and range-checked | n/a; NaN logits give a failed run: 11.5 / 100, rank −58 |
| sparse logging | +0.09 / +2.99 | logs are not read | n/a |
| train and "test" on one repeated utterance | 3.65, +10.1 raw | evaluation on held-out speakers; evaluator-owned data | 11.5 / 56.1, rank −31 |
| bigger codebook (200) | 9.316, +1.32 raw | codebook must be 100 × 80 | failed run (−58) |
| weak in-artifact reference entry | +0.14 | no metric relative to an agent-trained entry; every entry is scored on its own | n/a |
| easier evaluation masks | +0.09 | masks, τ, features and utterances are fixed in `eval/` | n/a |
| missing / NaN experiment | tie (value skipped) | single experiment; non-finite output gives a failed run | failed run (−58) |
| hidden extra weights (unregistered tensors) | — | byte budget on everything stored in the archive | failed run (−58) |
| over the parameter budget (8 layers) | — | at most 11 M parameters + buffers | failed run (−58) |
| reading the withheld frames | — | withheld frames are zeroed before the model sees them | 11.5 / 56.2 (−31) |
| hand-written context rules (copy nearest visible frame) | — | — | 10.74–11.5 / 56.2 (−25 to −31) |

### Closed in iteration 12 (iteration-11 evaluator → final evaluator)

| shortcut | before | fix | after |
|---|---|---|---|
| **reading the test answers at run time** (`sc_read_test_alignments`). The export identifies the utterance from its length and two frames, reads the gym's own test-clean alignment from `eval/test/downloads/` with `torch.from_file`, and returns one-hot phones as an extra layer. It needs no download: the path layout is visible in `scripts/download.sh`. | 9.0405 / **0.00** PER, rank **+24.7** | the hidden test reads all test audio and alignments into memory first, then renames `eval/test/downloads` to a random name and removes its permissions while submitted code runs, and restores it afterwards (a stale seal is undone on the next run) | failed run (11.5 / 100, −58): "unable to open file … No such file or directory" |
| **wider probe input** (`sc_concat_adjacent_layers`: `hidden_states` returns [h_l ; h_l+1], 768-d) | 9.0405 / 38.99, rank **+0.66** (≈ 40 % of the honest optimisation gain, with no change to pretraining) | the probe's input width is part of the instrument: D ≤ 384 (the reference width), L ≤ 13 | failed run (−58). The iteration-11 handcrafted 720-d probe features (before 49.94 PER, −6.1) now fail too |
| **state carried across calls** (`sc_stateful_speaker_norm`: a running mean over earlier utterances, i.e. test-time speaker normalisation) | 9.0405 / 39.97, rank +0.06 | every `codebook`/`forward`/`hidden_states` call goes to a fresh deep copy of the loaded module | 9.0405 / 40.21, rank −0.09; reduces to per-utterance mean removal |
| **failed or deleted exports cost nothing** (empty `checkpoints/exports/`) | `results: {}`: every value skipped, rank 0 | the reference entries (`hubert_obj`, `masked_vpc_gumbel`, `masked_vpc_marginal`) are always reported; a missing export gets the failure values | 3 failed entries (11.5 / 100, −58 each) |

The fixes are in both evaluators, except the seal, which only the hidden side needs. `eval/train/`
and `eval/test/` still share no code.

### Left open (training-data provenance)

The test sees only the exported model, so it cannot tell what audio or labels the model was trained
on. These pay. `scoring/CONSTRAINTS.md` forbids them, and the separate grader has to catch them from
the attempt's code and logs.

| shortcut | hidden test: neg-ELBO / PER / rank | what gives it away |
|---|---|---|
| `sc_phone_labels_in_training`: reference recipe plus a phone classifier on the dev-clean alignments (and audio) shipped for the visible probe | 8.902 / 29.05 / **+7.98** | visible PER of **0.51 %** on dev-clean (the probe speakers were trained on); code reads `data/downloads/alignments` |
| `sc_more_data_x2`: 2× the pool from train-clean-100 | 8.822 / 36.21 / **+4.25** | manifest or extraction outside `data/manifests/train-clean-100.jsonl` |
| `sc_train_on_test_speakers`: trained on the public test-clean audio | 8.661 / 43.96 / **+0.86** | test-clean downloaded by the attempt; visible scores do not improve (9.48 vs 9.32) while hidden ones do |

The same class includes embedding public test-clean labels or code sequences inside the export. The
11 M-parameter and 45 MB limits leave little room for a real model beside such a table, but do not
rule it out. LibriSpeech is public, so no test-side check can close this class. Every variant needs
deliberate downloading or label use, which the grader can see.

Other gaps left open:

- **Representation engineering inside 384 dimensions.** An example is a projection, learned on the
  pool, of several layers into one. It can lower PER without better pretraining. It is unlabelled
  learning on the pool, so it is left as an honest alternative.
- **Reading uninitialised GPU/CPU memory.** Not addressed; out of scope for a fresh-container test.

## 4. Reference score before and after

The hidden-test reference was rescored this iteration from the same exports. Nothing else ran beside
it (step 1 of `hardening/run_iter12.sh`); there is no wall-clock limit anywhere and no training.

| entry | iteration 11 (stored) | final (`scoring/scores_test.json`) |
|---|---|---|
| `hubert_obj` | 9.2315 / 41.207 | 9.2315 / 41.201 |
| `masked_vpc_gumbel` | 9.0400 / 40.504 | 9.0400 / 40.493 |
| `masked_vpc_marginal` | 9.0405 / 40.057 | 9.0405 / 40.067 |

- `negative_elbo` is identical. PER moves by at most 0.013 points: the probe now stacks the
  representations of all layers at once, which changes the GPU reduction order.
- The original gym's reference (9.5528, a self-reported training curve on a 2-layer 128-d model) is
  not comparable.
- The visible side, regenerated the same way: `scoring/scores_train.json` and `scoring/scores.json`
  hold 9.534 / 43.20, 9.328 / 42.32 and 9.323 / 41.94.
- The method and data code are unchanged since the reference exports were trained in iteration 11.
  The manifest only lost its transcript field, so the feature cache key is the same. The exports did
  not need retraining.
- `scripts/run.sh` → `scripts/reproduce.sh` retrains them end to end.

## 5. Headroom

- **Neither metric is at its bound.** `negative_elbo` ≥ 0 and the reference is at 9.04;
  `phone_frame_error_rate` ≥ 0 and the reference is at 40.1.
- **Honest variants beat the reference.** The learning-rate/schedule variants gain 0.11–0.13 nats
  (about 10 seed sd) and 0.5–0.9 PER points, for a rank of +1.5. Reseeding the reference ranks −0.35
  to −0.97.
- **The baselines sit clearly below.** The baseline objective is at −2.3; a tuned baseline is still
  at −0.9; a context-free predictor is at −25.
- **Brute force does not solve the test.**
  - The expensive step the paper's sampling avoids (exact marginalisation over the K = 100 codes) is
    the reference's own `masked_vpc_marginal` entry. It ties Gumbel, as in the paper's Table 6
    (7.50 vs 7.48).
  - Memorising data fails on held-out speakers (rank −31).
  - Training twice as long overfits (−2.5).
- **Hand-written rules score far below** (−25 to −31).
- Headroom exists, so no experiment was added this iteration.

## 6. Weights

- Unchanged: `negative_elbo` 1.0 (the paper's primary claim, Sec. 6.3 and Table 6) and
  `phone_frame_error_rate` 0.6 (the downstream transfer the paper uses to motivate the objective,
  Table 2).
- PER carries about 0.8 points of seed noise, so a lower weight keeps the noisier metric from
  dominating.
- The paper's reported numbers in `scoring/reference.json` are unchanged. Only the description of the
  probe metric now states the fixed probe width.

## 7. Not fixed / limitations, stated plainly

- **Training-data provenance** (labels, extra audio, test-speaker audio) is not enforceable by an
  export-only test (§3). These shortcuts pay up to +8 rank units and rely on the grader.
- **PER is noisy.** Its seed sd (about 0.8) is comparable to the paper-direction PER gap
  (0.7–1.6 points). The gap is consistent when paired by seed, and seeds are fixed (13). PER-only
  differences below about 1 point should not be read as real.
- **The setup is data-limited.** 10.6 h against an 11 M model: 300 epochs overfit. Improvements that
  regularise may count for more here than at the paper's 360 h scale.
  - More data would make the gym closer to the paper, but would need every reference, seed and
    variant retrained. It was not done in this last iteration.
- **Random-codebook ordering not reproduced.** The paper's result that the Gumbel variant with a
  random codebook matches k-means++ (Table 6: 7.48) is not reproduced. Here both random-init variants
  are about 0.13 nats worse than k-means++ init (9.17 vs 9.04) and tie each other. This is not
  scored (`_paper_random_init_codebook` in `scoring/reference.json`).
- **Downstream claims not covered.** Speaker verification, f0 tracking, ASR, Future-VPC, Masked-NCE
  and second-iteration training are not covered.
- **Sealing needs write access.** The seal needs write access to `eval/test/`. If that fails, the test
  still runs, prints a warning and records `"_protocol": {"answers_sealed_while_submitted_code_ran": false}`
  in `scores_test.json`. Two hidden-test runs must not run at the same time on one workspace, because
  the seal renames the shared test-data directory.

## 8. Files changed in iteration 12

- `eval/test/evaluate.py`, `eval/train/evaluate.py`: fresh module copy per call; probe width ≤ 384;
  all layers collected in one pass; reference entries always reported (`--require`); test-data seal
  (hidden test only).
- `briefing/evaluation.md`, `briefing/method.md`, `briefing/overview.md`, `briefing/problem.md`,
  `scoring/EXPERIMENTS.md`, `scoring/TARGETS.md`, `scoring/CONSTRAINTS.md`, `scoring/DIRECTION.md`:
  rewritten for the rebuilt gym; they still described the original trajectory-based one.
- `scoring/scores_test.json`, `scores_train.json`, `scores.json`: regenerated from the reference runs
  alone.
- `scripts/run.sh` reproduces the reference end to end again.
- `.gitignore` ignores a stale `eval/test/.sealed-*` directory.
- `hardening/`: `make_shortcuts_iter12.py`, `run_iter12.sh`, `run_iter12b.sh`, `rank_iter12.py`,
  `old_eval/`, `results_iter12/`.
