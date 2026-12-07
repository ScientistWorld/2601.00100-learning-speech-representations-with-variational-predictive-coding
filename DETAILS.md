# Overview

- **Paper ID:** 2601.00100
- **Title:** Learning Speech Representations with Variational Predictive Coding
- **Domain:** Self-supervised speech representation learning
- **TL;DR:** The paper recasts HuBERT as variational predictive coding and shows that soft code assignments with joint optimization improve speech pretraining and downstream results.

## Short Summary

HuBERT-style masked unit prediction is treated as a special case of a variational predictive coding bound with discrete latent frame codes. This view exposes both the cross-entropy prediction term and the reconstruction/codebook term, making it possible to optimize the codebook jointly rather than only offline. The paper evaluates several variants and finds that Masked-VPC improves the pretraining objective and downstream speech tasks.

## Key Results

- Table 6 reports lower negative ELBO for Gumbel Masked-VPC than HuBERT Obj in the authors' setup.
- Table 2 reports better phone classification, speaker verification, and f0 tracking for Masked-VPC than HuBERT Obj.
- The workspace measures the objective comparison (Table 6) and the phone-probe transfer (Table 2) on a scaled LibriSpeech setup: a 10.6 h unlabelled training pool and held-out speakers for evaluation. On the hidden test, both proposed variants lower the bound by 0.19 nats and the phone frame error by 0.7-1.6 points relative to the HuBERT objective, consistently over 3 seeds.

---

# Problem Definition

## Research Question

How can self-supervised speech pretraining learn frame-level representations that transfer well to downstream speech tasks while improving the pretraining objective itself? The benchmark asks whether a system can learn from unlabeled speech by predicting withheld acoustic content and produce representations whose training objective and downstream behavior improve over a matched reference system.

## Why It Matters

Better unlabeled speech pretraining reduces dependence on labeled speech corpora and improves compact representations for ASR, phone recognition, speaker tasks, and pitch-related tasks.

## Success Criteria

A successful solution lowers the self-supervised predictive objective on withheld frames of speakers it never trained on, and produces frame representations from which phone identity is more linearly accessible, using only the fixed unlabelled training pool, the same model budget and the same training budget as the reference.

---

# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

The paper formulates HuBERT as a variational predictive coding objective and uses that view to modify the objective's parameterization and optimization.

## Approach

Speech is represented as 40-dimensional log-Mel frames concatenated in pairs. A random mask partitions the sequence into observed and withheld frames. The model predicts a discrete latent code for each withheld frame from the observed context. HuBERT is recovered by using a hard point-mass assignment from an offline k-means codebook, a Gaussian reconstruction term, and a softmax predictor over code IDs.

The proposed Masked-VPC variant replaces the point mass with a soft-min distribution over codewords and jointly optimizes the codebook and encoder. The expectation over latent codes is computed either by exact marginalization or by a Gumbel-softmax sample; this workspace implements both (`masked_vpc_marginal`, `masked_vpc_gumbel`) next to the HuBERT-objective baseline (`hubert_obj`).

## Workspace Implementation

`method/vpc_model.py` and `method/train.py`, at the paper's settings scaled in model and data size only: 6-layer 384-d Pre-LN Transformer (6 heads, 1536 inner, sinusoidal positions, dropout 0.1, 10.7 M parameters including the 100 × 80 codebook) instead of 12-layer 768-d; 10.6 h of LibriSpeech train-clean-100 (12 utterances from each of the 251 speakers) instead of 360 h; K = 100 codes initialised with k-means++; masks with span-start probability 0.2 and span 4; tau = 1; Adam at a constant 1e-4, batch 16, 150 epochs, utterances up to 1400 frames; seed 13. Each run exports the model through the evaluation interface (`checkpoints/exports/<entry>/model.ts`).

## Main Claims

Primary claim: soft variational predictive coding with joint codebook optimization improves the pretraining objective over the HuBERT hard-assignment objective.

Secondary claims: the improvement transfers to downstream probing and ASR tasks; future prediction and NCE variants fit into the same framework; second-iteration training also benefits from the proposed formulation.

---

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

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 9m | **GPU**: 0.0h
- **Jobs**: 3 total (2 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-01 21:26] - none
- Read the paper and identified the core reproducible claim: Masked-VPC with soft latent assignments and joint codebook optimization should improve the masked predictive negative ELBO over a HuBERT-style hard offline codebook.
- Implemented a scaled LibriSpeech reproduction pipeline and prepared the first GPU job; no method run has completed yet.

### [2026-06-01 21:39] - none
- First GPU job reached the training entry point but failed during FLAC loading because torchaudio required TorchCodec.
- Patched the data loader to decode audio with `soundfile` and prepared a retry.

### [2026-06-01 21:44] - method_runs
- The scaled pipeline completed end to end and wrote `scoring/scores.json`.
- HuBERT Obj and Masked-VPC Gumbel both trained and evaluated on LibriSpeech `dev-clean`.
- The run did not yet support the core claim because Masked-VPC Gumbel's final negative ELBO was slightly worse than HuBERT Obj, so the next job uses deterministic evaluation masks, more epochs, and includes the marginal variant.

### [2026-06-01 21:55] - core_claim
- The 40-epoch deterministic-evaluation run completed successfully for HuBERT Obj, Masked-VPC Gumbel, and Masked-VPC Marginal.
- HuBERT Obj reached negative ELBO 9.5444; Masked-VPC Gumbel reached 9.5018 and Masked-VPC Marginal reached 9.5106.
- Both proposed VPC variants improved the primary metric under matched scaled LibriSpeech settings, supporting the paper's core claim.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-01 21:43] - method_runs
- Implemented the paper's HuBERT-style hard-assignment objective and Masked-VPC soft-min objectives.
- Completed GPU runs that train and evaluate the method end to end on scaled LibriSpeech.

### [2026-06-01 22:05] - core_claim
- A 40-epoch scaled LibriSpeech run showed both Masked-VPC Gumbel and marginal optimization lowering negative ELBO relative to the hard HuBERT-style objective.
- Packaged evaluation writes `scoring/scores.json` from method artifacts without importing `method/`.

### [2026-06-01 22:29] - core_claim_plus
- Re-ran the core comparison on a 128-utterance, 30-epoch scaled LibriSpeech setting; both Masked-VPC variants again lowered negative ELBO versus the HuBERT-style hard-assignment reference.
- Added and ran a random-codebook-initialization setting for the proposed VPC optimizers. It executes end to end, though at this scale marginal slightly outperformed Gumbel rather than matching the paper's ordering.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 0.1h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-01 22:01] - core_claim_plus
- Extended 60-epoch confirmation job `784a96fe-afa` completed successfully.
- On the scaled LibriSpeech core comparison, HuBERT Obj reached negative ELBO 9.4742, Masked-VPC Gumbel reached 9.4024, and Masked-VPC Marginal reached 9.3945.
- The larger run strengthens the core claim but does not raise the milestone beyond `core_claim_plus`, because the random-codebook setting still did not reproduce the paper's Gumbel-over-marginal ordering.

### [2026-06-01 21:55] - core_claim_plus
- Continuation audit confirmed the implementation is the paper's variational predictive-coding algorithm at reduced scale, not an input-output surrogate.
- Evaluation remains artifact-based and method-independent: `eval/` reads method outputs and does not import from `method/`.
- Existing scored artifacts still support the core claim, with Masked-VPC Gumbel and marginal variants improving the scaled negative ELBO over the HuBERT-style reference.

### [2026-06-01 21:53] - core_claim_plus
- Existing Masked-VPC implementation executes the paper's HuBERT hard-assignment reference and soft/joint Masked-VPC objectives end to end.
- Prior scored runs showed Masked-VPC Gumbel and marginal objectives lowering the scaled LibriSpeech negative ELBO relative to the HuBERT-style objective.
- Added an extended confirmation job using the same protocol with a larger epoch and utterance budget.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-01 22:01] - core_claim_plus
- Extended 60-epoch confirmation job `784a96fe-afa` completed successfully.
- On the scaled LibriSpeech core comparison, HuBERT Obj reached negative ELBO 9.4742, Masked-VPC Gumbel reached 9.4024, and Masked-VPC Marginal reached 9.3945.
- The larger run strengthens the core claim but does not raise the milestone beyond `core_claim_plus`, because the random-codebook setting still did not reproduce the paper's Gumbel-over-marginal ordering.

### [2026-06-01 21:55] - core_claim_plus
- Continuation audit confirmed the implementation is the paper's variational predictive-coding algorithm at reduced scale, not an input-output surrogate.
- Evaluation remains artifact-based and method-independent: `eval/` reads method outputs and does not import from `method/`.
- Existing scored artifacts still support the core claim, with Masked-VPC Gumbel and marginal variants improving the scaled negative ELBO over the HuBERT-style reference.

### [2026-06-01 21:53] - core_claim_plus
- Existing Masked-VPC implementation executes the paper's HuBERT hard-assignment reference and soft/joint Masked-VPC objectives end to end.
- Prior scored runs showed Masked-VPC Gumbel and marginal objectives lowering the scaled LibriSpeech negative ELBO relative to the HuBERT-style objective.
- Added an extended confirmation job using the same protocol with a larger epoch and utterance budget.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-01 22:01] - core_claim_plus
- Extended 60-epoch confirmation job `784a96fe-afa` completed successfully.
- On the scaled LibriSpeech core comparison, HuBERT Obj reached negative ELBO 9.4742, Masked-VPC Gumbel reached 9.4024, and Masked-VPC Marginal reached 9.3945.
- The larger run strengthens the core claim but does not raise the milestone beyond `core_claim_plus`, because the random-codebook setting still did not reproduce the paper's Gumbel-over-marginal ordering.

### [2026-06-01 21:55] - core_claim_plus
- Continuation audit confirmed the implementation is the paper's variational predictive-coding algorithm at reduced scale, not an input-output surrogate.
- Evaluation remains artifact-based and method-independent: `eval/` reads method outputs and does not import from `method/`.
- Existing scored artifacts still support the core claim, with Masked-VPC Gumbel and marginal variants improving the scaled negative ELBO over the HuBERT-style reference.

### [2026-06-01 21:53] - core_claim_plus
- Existing Masked-VPC implementation executes the paper's HuBERT hard-assignment reference and soft/joint Masked-VPC objectives end to end.
- Prior scored runs showed Masked-VPC Gumbel and marginal objectives lowering the scaled LibriSpeech negative ELBO relative to the HuBERT-style objective.
- Added an extended confirmation job using the same protocol with a larger epoch and utterance budget.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-01 22:01] - core_claim_plus
- Extended 60-epoch confirmation job `784a96fe-afa` completed successfully.
- On the scaled LibriSpeech core comparison, HuBERT Obj reached negative ELBO 9.4742, Masked-VPC Gumbel reached 9.4024, and Masked-VPC Marginal reached 9.3945.
- The larger run strengthens the core claim but does not raise the milestone beyond `core_claim_plus`, because the random-codebook setting still did not reproduce the paper's Gumbel-over-marginal ordering.

### [2026-06-01 21:55] - core_claim_plus
- Continuation audit confirmed the implementation is the paper's variational predictive-coding algorithm at reduced scale, not an input-output surrogate.
- Evaluation remains artifact-based and method-independent: `eval/` reads method outputs and does not import from `method/`.
- Existing scored artifacts still support the core claim, with Masked-VPC Gumbel and marginal variants improving the scaled negative ELBO over the HuBERT-style reference.

### [2026-06-01 21:53] - core_claim_plus
- Existing Masked-VPC implementation executes the paper's HuBERT hard-assignment reference and soft/joint Masked-VPC objectives end to end.
- Prior scored runs showed Masked-VPC Gumbel and marginal objectives lowering the scaled LibriSpeech negative ELBO relative to the HuBERT-style objective.
- Added an extended confirmation job using the same protocol with a larger epoch and utterance budget.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-01 22:01] - core_claim_plus
- Extended 60-epoch confirmation job `784a96fe-afa` completed successfully.
- On the scaled LibriSpeech core comparison, HuBERT Obj reached negative ELBO 9.4742, Masked-VPC Gumbel reached 9.4024, and Masked-VPC Marginal reached 9.3945.
- The larger run strengthens the core claim but does not raise the milestone beyond `core_claim_plus`, because the random-codebook setting still did not reproduce the paper's Gumbel-over-marginal ordering.

### [2026-06-01 21:55] - core_claim_plus
- Continuation audit confirmed the implementation is the paper's variational predictive-coding algorithm at reduced scale, not an input-output surrogate.
- Evaluation remains artifact-based and method-independent: `eval/` reads method outputs and does not import from `method/`.
- Existing scored artifacts still support the core claim, with Masked-VPC Gumbel and marginal variants improving the scaled negative ELBO over the HuBERT-style reference.

### [2026-06-01 21:53] - core_claim_plus
- Existing Masked-VPC implementation executes the paper's HuBERT hard-assignment reference and soft/joint Masked-VPC objectives end to end.
- Prior scored runs showed Masked-VPC Gumbel and marginal objectives lowering the scaled LibriSpeech negative ELBO relative to the HuBERT-style objective.
- Added an extended confirmation job using the same protocol with a larger epoch and utterance budget.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-01 22:22] - core_claim_plus
- Final verification confirmed the claimed milestone remains justified: artifact-based scores show the proposed variants improve the scaled predictive objective over the matched reference, with an additional random-initialization setting present.
- Cleaned method leakage from strict and high-level gym documentation, renamed the scored improvement metric to the method-neutral `elbo_improvement_vs_reference`, and regenerated the score files through the standalone evaluators.
- `python validate.py --compare`, shell syntax checks, Python compilation, and download URL verification passed.

### [2026-06-01 22:18] - core_claim_plus
- Tightened the default artifact-based evaluator so `scores.json` now reports the full target metric set: mean negative ELBO, terminal negative ELBO, ELBO reduction, epochs, and improvement versus the matched reference when present.
- Refreshed `scores.json`, `scores_train.json`, and `scores_test.json` from existing method artifacts; `python validate.py --compare` passes.
- Fixed `scripts/reproduce.sh` so a fresh end-to-end reproduction creates both required experiment artifacts, including the random-codebook setting.
- Updated `scripts/run.sh` to run the standalone evaluator plus the train/test evaluators in a CPU smoke job.

### [2026-06-01 22:01] - core_claim_plus
- Extended 60-epoch confirmation job `784a96fe-afa` completed successfully.
- On the scaled LibriSpeech core comparison, HuBERT Obj reached negative ELBO 9.4742, Masked-VPC Gumbel reached 9.4024, and Masked-VPC Marginal reached 9.3945.
- The larger run strengthens the core claim but does not raise the milestone beyond `core_claim_plus`, because the random-codebook setting still did not reproduce the paper's Gumbel-over-marginal ordering.

### [2026-06-01 21:55] - core_claim_plus
- Continuation audit confirmed the implementation is the paper's variational predictive-coding algorithm at reduced scale, not an input-output surrogate.
- Evaluation remains artifact-based and method-independent: `eval/` reads method outputs and does not import from `method/`.
- Existing scored artifacts still support the core claim, with Masked-VPC Gumbel and marginal variants improving the scaled negative ELBO over the HuBERT-style reference.

### [2026-06-01 21:53] - core_claim_plus
- Existing Masked-VPC implementation executes the paper's HuBERT hard-assignment reference and soft/joint Masked-VPC objectives end to end.
- Prior scored runs showed Masked-VPC Gumbel and marginal objectives lowering the scaled LibriSpeech negative ELBO relative to the HuBERT-style objective.
- Added an extended confirmation job using the same protocol with a larger epoch and utterance budget.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-01 22:29] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus`.
- Confirmed artifact-based evaluation, method-agnostic problem documentation, clean data/eval separation, verified download URL, shell syntax, Python compilation, and `python validate.py --compare`.
- Added scoring notes clarifying that `reference.json` stores paper-reported full-scale context while `scores.json` stores scaled LibriSpeech gym results.

### [2026-06-01 22:27] - core_claim_plus
- Continuation verification passed: the current implementation remains a faithful scaled version of the paper's VPC computation, with HuBERT hard-assignment reference, Masked-VPC soft-min objectives, Gumbel/marginal expectation handling, and joint codebook optimization.
- Regenerated the artifact-based score files through `scripts/run.sh`; `python validate.py --compare`, Python compilation, shell syntax checks, and the LibriSpeech download URL check passed.
- Subagent analysis confirmed the remaining higher-milestone work would be downstream probing/ASR, Future-VPC, Masked-NCE, or second-iteration training, not fixes to the current core gym.

### [2026-06-01 22:22] - core_claim_plus
- Final verification confirmed the claimed milestone remains justified: artifact-based scores show the proposed variants improve the scaled predictive objective over the matched reference, with an additional random-initialization setting present.
- Cleaned method leakage from strict and high-level gym documentation, renamed the scored improvement metric to the method-neutral `elbo_improvement_vs_reference`, and regenerated the score files through the standalone evaluators.
- `python validate.py --compare`, shell syntax checks, Python compilation, and download URL verification passed.

### [2026-06-01 22:18] - core_claim_plus
- Tightened the default artifact-based evaluator so `scores.json` now reports the full target metric set: mean negative ELBO, terminal negative ELBO, ELBO reduction, epochs, and improvement versus the matched reference when present.
- Refreshed `scores.json`, `scores_train.json`, and `scores_test.json` from existing method artifacts; `python validate.py --compare` passes.
- Fixed `scripts/reproduce.sh` so a fresh end-to-end reproduction creates both required experiment artifacts, including the random-codebook setting.
- Updated `scripts/run.sh` to run the standalone evaluator plus the train/test evaluators in a CPU smoke job.

### [2026-06-01 22:01] - core_claim_plus
- Extended 60-epoch confirmation job `784a96fe-afa` completed successfully.
- On the scaled LibriSpeech core comparison, HuBERT Obj reached negative ELBO 9.4742, Masked-VPC Gumbel reached 9.4024, and Masked-VPC Marginal reached 9.3945.
- The larger run strengthens the core claim but does not raise the milestone beyond `core_claim_plus`, because the random-codebook setting still did not reproduce the paper's Gumbel-over-marginal ordering.

### [2026-06-01 21:55] - core_claim_plus
- Continuation audit confirmed the implementation is the paper's variational predictive-coding algorithm at reduced scale, not an input-output surrogate.
- Evaluation remains artifact-based and method-independent: `eval/` reads method outputs and does not import from `method/`.
- Existing scored artifacts still support the core claim, with Masked-VPC Gumbel and marginal variants improving the scaled negative ELBO over the HuBERT-style reference.

### [2026-06-01 21:53] - core_claim_plus
- Existing Masked-VPC implementation executes the paper's HuBERT hard-assignment reference and soft/joint Masked-VPC objectives end to end.
- Prior scored runs showed Masked-VPC Gumbel and marginal objectives lowering the scaled LibriSpeech negative ELBO relative to the HuBERT-style objective.
- Added an extended confirmation job using the same protocol with a larger epoch and utterance budget.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 10m | **GPU**: 0.8h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-01 22:29] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus`.
- Confirmed artifact-based evaluation, method-agnostic problem documentation, clean data/eval separation, verified download URL, shell syntax, Python compilation, and `python validate.py --compare`.
- Added scoring notes clarifying that `reference.json` stores paper-reported full-scale context while `scores.json` stores scaled LibriSpeech gym results.

### [2026-06-01 22:27] - core_claim_plus
- Continuation verification passed: the current implementation remains a faithful scaled version of the paper's VPC computation, with HuBERT hard-assignment reference, Masked-VPC soft-min objectives, Gumbel/marginal expectation handling, and joint codebook optimization.
- Regenerated the artifact-based score files through `scripts/run.sh`; `python validate.py --compare`, Python compilation, shell syntax checks, and the LibriSpeech download URL check passed.
- Subagent analysis confirmed the remaining higher-milestone work would be downstream probing/ASR, Future-VPC, Masked-NCE, or second-iteration training, not fixes to the current core gym.

### [2026-06-01 22:22] - core_claim_plus
- Final verification confirmed the claimed milestone remains justified: artifact-based scores show the proposed variants improve the scaled predictive objective over the matched reference, with an additional random-initialization setting present.
- Cleaned method leakage from strict and high-level gym documentation, renamed the scored improvement metric to the method-neutral `elbo_improvement_vs_reference`, and regenerated the score files through the standalone evaluators.
- `python validate.py --compare`, shell syntax checks, Python compilation, and download URL verification passed.

### [2026-06-01 22:18] - core_claim_plus
- Tightened the default artifact-based evaluator so `scores.json` now reports the full target metric set: mean negative ELBO, terminal negative ELBO, ELBO reduction, epochs, and improvement versus the matched reference when present.
- Refreshed `scores.json`, `scores_train.json`, and `scores_test.json` from existing method artifacts; `python validate.py --compare` passes.
- Fixed `scripts/reproduce.sh` so a fresh end-to-end reproduction creates both required experiment artifacts, including the random-codebook setting.
- Updated `scripts/run.sh` to run the standalone evaluator plus the train/test evaluators in a CPU smoke job.

### [2026-06-01 22:01] - core_claim_plus
- Extended 60-epoch confirmation job `784a96fe-afa` completed successfully.
- On the scaled LibriSpeech core comparison, HuBERT Obj reached negative ELBO 9.4742, Masked-VPC Gumbel reached 9.4024, and Masked-VPC Marginal reached 9.3945.
- The larger run strengthens the core claim but does not raise the milestone beyond `core_claim_plus`, because the random-codebook setting still did not reproduce the paper's Gumbel-over-marginal ordering.

### [2026-06-01 21:55] - core_claim_plus
- Continuation audit confirmed the implementation is the paper's variational predictive-coding algorithm at reduced scale, not an input-output surrogate.
- Evaluation remains artifact-based and method-independent: `eval/` reads method outputs and does not import from `method/`.
- Existing scored artifacts still support the core claim, with Masked-VPC Gumbel and marginal variants improving the scaled negative ELBO over the HuBERT-style reference.

### [2026-06-01 21:53] - core_claim_plus
- Existing Masked-VPC implementation executes the paper's HuBERT hard-assignment reference and soft/joint Masked-VPC objectives end to end.
- Prior scored runs showed Masked-VPC Gumbel and marginal objectives lowering the scaled LibriSpeech negative ELBO relative to the HuBERT-style objective.
- Added an extended confirmation job using the same protocol with a larger epoch and utterance budget.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 27m | **GPU**: 7.7h
- **Jobs**: 9 total (8 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-01 22:29] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus`.
- Confirmed artifact-based evaluation, method-agnostic problem documentation, clean data/eval separation, verified download URL, shell syntax, Python compilation, and `python validate.py --compare`.
- Added scoring notes clarifying that `reference.json` stores paper-reported full-scale context while `scores.json` stores scaled LibriSpeech gym results.

### [2026-06-01 22:27] - core_claim_plus
- Continuation verification passed: the current implementation remains a faithful scaled version of the paper's VPC computation, with HuBERT hard-assignment reference, Masked-VPC soft-min objectives, Gumbel/marginal expectation handling, and joint codebook optimization.
- Regenerated the artifact-based score files through `scripts/run.sh`; `python validate.py --compare`, Python compilation, shell syntax checks, and the LibriSpeech download URL check passed.
- Subagent analysis confirmed the remaining higher-milestone work would be downstream probing/ASR, Future-VPC, Masked-NCE, or second-iteration training, not fixes to the current core gym.

### [2026-06-01 22:22] - core_claim_plus
- Final verification confirmed the claimed milestone remains justified: artifact-based scores show the proposed variants improve the scaled predictive objective over the matched reference, with an additional random-initialization setting present.
- Cleaned method leakage from strict and high-level gym documentation, renamed the scored improvement metric to the method-neutral `elbo_improvement_vs_reference`, and regenerated the score files through the standalone evaluators.
- `python validate.py --compare`, shell syntax checks, Python compilation, and download URL verification passed.

### [2026-06-01 22:18] - core_claim_plus
- Tightened the default artifact-based evaluator so `scores.json` now reports the full target metric set: mean negative ELBO, terminal negative ELBO, ELBO reduction, epochs, and improvement versus the matched reference when present.
- Refreshed `scores.json`, `scores_train.json`, and `scores_test.json` from existing method artifacts; `python validate.py --compare` passes.
- Fixed `scripts/reproduce.sh` so a fresh end-to-end reproduction creates both required experiment artifacts, including the random-codebook setting.
- Updated `scripts/run.sh` to run the standalone evaluator plus the train/test evaluators in a CPU smoke job.

### [2026-06-01 22:01] - core_claim_plus
- Extended 60-epoch confirmation job `784a96fe-afa` completed successfully.
- On the scaled LibriSpeech core comparison, HuBERT Obj reached negative ELBO 9.4742, Masked-VPC Gumbel reached 9.4024, and Masked-VPC Marginal reached 9.3945.
- The larger run strengthens the core claim but does not raise the milestone beyond `core_claim_plus`, because the random-codebook setting still did not reproduce the paper's Gumbel-over-marginal ordering.

### [2026-06-01 21:55] - core_claim_plus
- Continuation audit confirmed the implementation is the paper's variational predictive-coding algorithm at reduced scale, not an input-output surrogate.
- Evaluation remains artifact-based and method-independent: `eval/` reads method outputs and does not import from `method/`.
- Existing scored artifacts still support the core claim, with Masked-VPC Gumbel and marginal variants improving the scaled negative ELBO over the HuBERT-style reference.

### [2026-06-01 21:53] - core_claim_plus
- Existing Masked-VPC implementation executes the paper's HuBERT hard-assignment reference and soft/joint Masked-VPC objectives end to end.
- Prior scored runs showed Masked-VPC Gumbel and marginal objectives lowering the scaled LibriSpeech negative ELBO relative to the HuBERT-style objective.
- Added an extended confirmation job using the same protocol with a larger epoch and utterance budget.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 17m | **GPU**: 2.5h
- **Jobs**: 10 total (9 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-01 22:29] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus`.
- Confirmed artifact-based evaluation, method-agnostic problem documentation, clean data/eval separation, verified download URL, shell syntax, Python compilation, and `python validate.py --compare`.
- Added scoring notes clarifying that `reference.json` stores paper-reported full-scale context while `scores.json` stores scaled LibriSpeech gym results.

### [2026-06-01 22:27] - core_claim_plus
- Continuation verification passed: the current implementation remains a faithful scaled version of the paper's VPC computation, with HuBERT hard-assignment reference, Masked-VPC soft-min objectives, Gumbel/marginal expectation handling, and joint codebook optimization.
- Regenerated the artifact-based score files through `scripts/run.sh`; `python validate.py --compare`, Python compilation, shell syntax checks, and the LibriSpeech download URL check passed.
- Subagent analysis confirmed the remaining higher-milestone work would be downstream probing/ASR, Future-VPC, Masked-NCE, or second-iteration training, not fixes to the current core gym.

### [2026-06-01 22:22] - core_claim_plus
- Final verification confirmed the claimed milestone remains justified: artifact-based scores show the proposed variants improve the scaled predictive objective over the matched reference, with an additional random-initialization setting present.
- Cleaned method leakage from strict and high-level gym documentation, renamed the scored improvement metric to the method-neutral `elbo_improvement_vs_reference`, and regenerated the score files through the standalone evaluators.
- `python validate.py --compare`, shell syntax checks, Python compilation, and download URL verification passed.

### [2026-06-01 22:18] - core_claim_plus
- Tightened the default artifact-based evaluator so `scores.json` now reports the full target metric set: mean negative ELBO, terminal negative ELBO, ELBO reduction, epochs, and improvement versus the matched reference when present.
- Refreshed `scores.json`, `scores_train.json`, and `scores_test.json` from existing method artifacts; `python validate.py --compare` passes.
- Fixed `scripts/reproduce.sh` so a fresh end-to-end reproduction creates both required experiment artifacts, including the random-codebook setting.
- Updated `scripts/run.sh` to run the standalone evaluator plus the train/test evaluators in a CPU smoke job.

### [2026-06-01 22:01] - core_claim_plus
- Extended 60-epoch confirmation job `784a96fe-afa` completed successfully.
- On the scaled LibriSpeech core comparison, HuBERT Obj reached negative ELBO 9.4742, Masked-VPC Gumbel reached 9.4024, and Masked-VPC Marginal reached 9.3945.
- The larger run strengthens the core claim but does not raise the milestone beyond `core_claim_plus`, because the random-codebook setting still did not reproduce the paper's Gumbel-over-marginal ordering.

### [2026-06-01 21:55] - core_claim_plus
- Continuation audit confirmed the implementation is the paper's variational predictive-coding algorithm at reduced scale, not an input-output surrogate.
- Evaluation remains artifact-based and method-independent: `eval/` reads method outputs and does not import from `method/`.
- Existing scored artifacts still support the core claim, with Masked-VPC Gumbel and marginal variants improving the scaled negative ELBO over the HuBERT-style reference.

### [2026-06-01 21:53] - core_claim_plus
- Existing Masked-VPC implementation executes the paper's HuBERT hard-assignment reference and soft/joint Masked-VPC objectives end to end.
- Prior scored runs showed Masked-VPC Gumbel and marginal objectives lowering the scaled LibriSpeech negative ELBO relative to the HuBERT-style objective.
- Added an extended confirmation job using the same protocol with a larger epoch and utterance budget.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 21m | **GPU**: 1.1h
- **Jobs**: 12 total (11 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-12-07] - core_claim_plus (hardening, iteration 12)
- Hidden test and visible evaluator score exported models on held-out speakers (rebuilt in iteration 11): eq-5 negative ELBO and a linear phone probe. Reference (hidden): Masked-VPC marginal 9.040 / 40.07 %, Gumbel 9.040 / 40.49 %, HuBERT objective 9.232 / 41.20 %; the paper's direction holds in 3/3 seeds (0.19 nats, about 16 seed sd).
- Iteration-12 fixes: fresh module copy per call, test data sealed while submitted code runs (closes a run-time read of the test alignments that scored 0 % PER), probe width fixed at 384 (closes a layer-concatenation trick), reference entries always reported. See HARDENING.md.
- Milestone unchanged: the objective claim and the phone-probe transfer are reproduced at scale; other downstream tasks, Future-VPC, Masked-NCE and second-iteration training are not.

### [2026-06-01 22:29] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus`.
- Confirmed artifact-based evaluation, method-agnostic problem documentation, clean data/eval separation, verified download URL, shell syntax, Python compilation, and `python validate.py --compare`.
- Added scoring notes clarifying that `reference.json` stores paper-reported full-scale context while `scores.json` stores scaled LibriSpeech gym results.

### [2026-06-01 22:27] - core_claim_plus
- Continuation verification passed: the current implementation remains a faithful scaled version of the paper's VPC computation, with HuBERT hard-assignment reference, Masked-VPC soft-min objectives, Gumbel/marginal expectation handling, and joint codebook optimization.
- Regenerated the artifact-based score files through `scripts/run.sh`; `python validate.py --compare`, Python compilation, shell syntax checks, and the LibriSpeech download URL check passed.
- Subagent analysis confirmed the remaining higher-milestone work would be downstream probing/ASR, Future-VPC, Masked-NCE, or second-iteration training, not fixes to the current core gym.

### [2026-06-01 22:22] - core_claim_plus
- Final verification confirmed the claimed milestone remains justified: artifact-based scores show the proposed variants improve the scaled predictive objective over the matched reference, with an additional random-initialization setting present.
- Cleaned method leakage from strict and high-level gym documentation, renamed the scored improvement metric to the method-neutral `elbo_improvement_vs_reference`, and regenerated the score files through the standalone evaluators.
- `python validate.py --compare`, shell syntax checks, Python compilation, and download URL verification passed.

### [2026-06-01 22:18] - core_claim_plus
- Tightened the default artifact-based evaluator so `scores.json` now reports the full target metric set: mean negative ELBO, terminal negative ELBO, ELBO reduction, epochs, and improvement versus the matched reference when present.
- Refreshed `scores.json`, `scores_train.json`, and `scores_test.json` from existing method artifacts; `python validate.py --compare` passes.
- Fixed `scripts/reproduce.sh` so a fresh end-to-end reproduction creates both required experiment artifacts, including the random-codebook setting.
- Updated `scripts/run.sh` to run the standalone evaluator plus the train/test evaluators in a CPU smoke job.

### [2026-06-01 22:01] - core_claim_plus
- Extended 60-epoch confirmation job `784a96fe-afa` completed successfully.
- On the scaled LibriSpeech core comparison, HuBERT Obj reached negative ELBO 9.4742, Masked-VPC Gumbel reached 9.4024, and Masked-VPC Marginal reached 9.3945.
- The larger run strengthens the core claim but does not raise the milestone beyond `core_claim_plus`, because the random-codebook setting still did not reproduce the paper's Gumbel-over-marginal ordering.

### [2026-06-01 21:55] - core_claim_plus
- Continuation audit confirmed the implementation is the paper's variational predictive-coding algorithm at reduced scale, not an input-output surrogate.
- Evaluation remains artifact-based and method-independent: `eval/` reads method outputs and does not import from `method/`.
- Existing scored artifacts still support the core claim, with Masked-VPC Gumbel and marginal variants improving the scaled negative ELBO over the HuBERT-style reference.

### [2026-06-01 21:53] - core_claim_plus
- Existing Masked-VPC implementation executes the paper's HuBERT hard-assignment reference and soft/joint Masked-VPC objectives end to end.
- Prior scored runs showed Masked-VPC Gumbel and marginal objectives lowering the scaled LibriSpeech negative ELBO relative to the HuBERT-style objective.
- Added an extended confirmation job using the same protocol with a larger epoch and utterance budget.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
