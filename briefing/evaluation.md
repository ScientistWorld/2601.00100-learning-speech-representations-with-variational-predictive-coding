# Evaluation

One experiment, `speech_pretraining_scaled_librispeech`. A method trains on the fixed unlabelled
training pool, exports one model per entry, and the evaluators recompute every number from that
export on speakers that never appear in the training pool. Nothing the method writes about itself
(logs, curves, self-reported scores) is read.

## What you submit

For each entry, a TorchScript archive at `checkpoints/exports/<entry>/model.ts` with three methods:

| method | input | output |
|---|---|---|
| `forward(features, mask)` | `features` [B, T, 80] float, `mask` [B, T] bool (True = withheld frame; withheld frames are zeroed) | `logits` [B, T, 100]: unnormalised log-probabilities over the 100 codes for every frame |
| `codebook()` | none | [100, 80]: one 80-d codeword per code, in the same feature space as the input |
| `hidden_states(features)` | `features` [B, T, 80] (nothing withheld) | [L, B, T, D] frame representations, 1 ≤ L ≤ 13, 1 ≤ D ≤ 384 |

Features are the gym's front end in `data/features.py`: 40 log-Mel bands (25 ms window, 10 ms hop),
pairs of frames stacked to 80-d at 20 ms, per-utterance normalisation, at most 1400 frames. The
evaluators carry their own copy of it; train on the same features.

Budget, checked on the export: at most 11,000,000 parameters + buffers (codewords included), and at
most 45,000,000 bytes stored in the archive (registered or not: tensor attributes and code
constants count). The codebook must be exactly 100 × 80.

## Metrics (both lower is better)

**`negative_elbo`** (coefficient 1.0) — the variational bound on predicting withheld frames from
the visible ones, in nats per withheld frame (constant d/2·log 2π omitted). For every withheld frame
x with codewords v_k and the submitted logits:

    q(k | x) = softmax_k(-||x - v_k||^2 / tau),  tau = 1
    p(k | context) = softmax(logits)
    bound = sum_k q(k|x) [ log q(k|x) - log p(k|context) + 0.5 ||x - v_k||^2 ]

averaged over all withheld frames. Withheld frames are chosen by the evaluator: every frame starts
a withheld span of 4 frames with probability 0.2 (spans may overlap), with fixed seeds. The bound
upper-bounds the negative log-likelihood of the withheld frames under a unit-variance Gaussian
mixture around the codewords; it is ≥ 0. A context-free predictor scores about 10.8–11; the value
is capped at the failure value 11.5.

**`phone_frame_error_rate`** (coefficient 0.6) — how linearly accessible phone identity is in the
frozen representations. For every layer returned by `hidden_states`, the evaluator fits a linear
softmax classifier over 40 phone classes (forced-alignment labels, 20 ms frames) to convergence
(float64, standardised inputs, L2 1e-4, full-batch L-BFGS from zero) on probe-train speakers,
picks the layer with the lowest error on probe-dev speakers, and reports that layer's frame error
(%) on disjoint probe-test speakers. Failure value 100.

## Data

- Training pool: `data/manifests/train-clean-100.jsonl` (12 utterances from each of the 251
  LibriSpeech train-clean-100 speakers, 10.6 h, audio only).
- Visible evaluator (`eval/train/`, `scripts/evaluate.sh`, `scripts/evaluate_train.sh`): 40
  LibriSpeech dev-clean speakers (20 utterances each for the objective; 20/5/15 speakers × 25
  utterances for probe train/dev/test). The dev-clean audio and alignments are for evaluation only.
- Hidden test: the same protocol on other held-out speakers, with other mask seeds and utterance
  selections. An honest method scores alike on both (the dev-clean numbers run about 0.28 nats and
  2 points higher than the hidden ones for every method).

## Protocol rules enforced by the evaluators

- Every call (`codebook`, `forward` for each utterance, `hidden_states` for each utterance) goes to
  a fresh copy of the loaded module: no state carries over between utterances.
- The model only ever receives the zeroed input and the mask, never the withheld frames, and never
  any labels.
- During the hidden test, the test audio and alignments are not readable while submitted code runs.
- A missing export, a broken interface, a budget or shape violation, a representation wider than
  384, non-finite outputs, or an impossible value scores the entry as failed: 11.5 and 100.
- Every directory under `checkpoints/exports/` is scored. The reference entries `hubert_obj`,
  `masked_vpc_gumbel` and `masked_vpc_marginal` are always reported; if one is missing it gets the
  failure values.

## Baselines and reference

All entries below use the same encoder size, data, 150 epochs and seed 13
(`scripts/baseline.sh`, `scripts/method.sh`, `scripts/reproduce.sh`).

| entry | role | visible `negative_elbo` | visible `phone_frame_error_rate` |
|---|---|---|---|
| `hubert_obj` | baseline objective | 9.534 | 43.20 |
| `masked_vpc_gumbel` | reference | 9.328 | 42.32 |
| `masked_vpc_marginal` | reference | 9.323 | 41.94 |
| context-free code prior (no training) | floor | 11.13 | 57.2 |

Seed-to-seed spread of the reference recipe (3 seeds, hidden test): about 0.01 nats on
`negative_elbo` and about 0.8 points on `phone_frame_error_rate`.

## Running

    bash scripts/download.sh          # once, on a node with internet
    bash scripts/reproduce.sh         # train + export the reference entries, then evaluate
    bash scripts/evaluate.sh          # visible evaluator -> scoring/scores.json
    bash scripts/evaluate_train.sh    # visible evaluator -> scoring/scores_train.json

The ranking adds, over both metrics, |coefficient| × improvement over the reference, each
improvement divided by how much that metric varies across ranked attempts.
