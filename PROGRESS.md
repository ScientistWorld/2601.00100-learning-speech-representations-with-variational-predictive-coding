# Progress

## What Works

- Paper analysis, briefing files, scoring reference, method implementation, evaluation script, and container setup are in place.
- Continuation audit confirmed the implementation is a real scaled version of the paper's variational predictive-coding computation rather than a surrogate: hard HuBERT targets, soft-min VPC assignments, marginal/Gumbel objectives, joint codebook updates, and artifact-based evaluation are present.
- `python validate.py` passes before the first job submission.
- LibriSpeech `dev-clean` was downloaded into `data/downloads/` for the scaled reproduction.
- The HuBERT Obj and Masked-VPC Gumbel implementations run end to end on GPU and produce method artifacts plus `scoring/scores.json`.
- The core pretraining-objective claim is reproduced on the scaled setup: both Masked-VPC variants lower negative ELBO relative to the HuBERT-style hard-codebook objective.

## Results

- First completed scaled run, 8 epochs on LibriSpeech `dev-clean`:
  - HuBERT Obj negative ELBO: 9.7244
  - Masked-VPC Gumbel negative ELBO: 9.7474
  - Improvement vs HuBERT: -0.0230
- This reached `method_runs` but not `core_claim`; the final metric did not yet support the paper's improvement claim.
- Second completed scaled run, 40 epochs with deterministic evaluation masks and the marginal variant included:
  - HuBERT Obj negative ELBO: 9.5444
  - Masked-VPC Gumbel negative ELBO: 9.5018
  - Masked-VPC Gumbel improvement vs HuBERT: 0.0426
  - Masked-VPC Marginal negative ELBO: 9.5106
  - Masked-VPC Marginal improvement vs HuBERT: 0.0339
- This reaches `core_claim`: the paper's soft/joint VPC objective improves the masked predictive negative ELBO over the HuBERT-style hard offline codebook reference under the reusable scaled LibriSpeech protocol.

## Remaining

- A new `core_claim_plus` job is prepared to rerun the core k-means++ comparison and append a random-codebook-initialization VPC comparison, matching an additional optimization axis from Table 6.
- The continuation audit found that this extension had not yet produced a completed job artifact in `jobs/`, so it is being resubmitted.
- Higher milestones beyond that would require more seeds, more LibriSpeech subsets, or downstream SUPERB-style fine-tuning/evaluation.

## Issues

- Local login-node Python does not have the required ML packages, so only syntax checks and validator checks were run locally. Actual training is deferred to the compute job.
- First GPU job failed before training because `torchaudio.load` required TorchCodec in the installed torchaudio build. The dataset loader now uses `soundfile` for FLAC decoding and keeps torchaudio for Mel feature extraction.
- The successful 8-epoch run was close but noisy: Masked-VPC reached a lower negative ELBO than HuBERT at epoch 7 but not at the final epoch. Deterministic evaluation masks and a longer run resolved this for the core comparison.
- The next job intentionally uses 30 epochs and 128 utterances for each setting to add coverage while staying within the remaining GPU budget.

## Deviations from Paper

- The paper pretrains 12-layer BASE models on LibriSpeech 360h for 150 epochs. This workspace uses a scaled 2-layer Transformer on LibriSpeech `dev-clean` for the first core-claim run to fit the available budget while preserving the same masked predictive coding procedure, log-Mel preprocessing, hard HuBERT reference, soft-min VPC assignment, Gumbel expectation estimator, and joint codebook optimization.
