# Progress

## What Works

- Paper analysis, briefing files, scoring reference, method implementation, evaluation script, and container setup are in place.
- `python validate.py` passes before the first job submission.
- LibriSpeech `dev-clean` was downloaded into `data/downloads/` for the scaled reproduction.
- The HuBERT Obj and Masked-VPC Gumbel implementations run end to end on GPU and produce method artifacts plus `scoring/scores.json`.

## Results

- First completed scaled run, 8 epochs on LibriSpeech `dev-clean`:
  - HuBERT Obj negative ELBO: 9.7244
  - Masked-VPC Gumbel negative ELBO: 9.7474
  - Improvement vs HuBERT: -0.0230
- This reaches `method_runs` but not `core_claim`; the final metric does not yet support the paper's improvement claim.

## Remaining

- Run a longer deterministic-evaluation job with both Gumbel and marginal Masked-VPC variants.
- If one proposed VPC variant improves negative ELBO over the HuBERT-style reference under matched settings, update to `core_claim`.
- If not, continue debugging scale, initialization, learning rate, or codebook optimization.

## Issues

- Local login-node Python does not have the required ML packages, so only syntax checks and validator checks were run locally. Actual training is deferred to the compute job.
- First GPU job failed before training because `torchaudio.load` required TorchCodec in the installed torchaudio build. The dataset loader now uses `soundfile` for FLAC decoding and keeps torchaudio for Mel feature extraction.
- The successful 8-epoch run was close but noisy: Masked-VPC reached a lower negative ELBO than HuBERT at epoch 7 but not at the final epoch. Evaluation masks are now deterministic across variants and epochs.

## Deviations from Paper

- The paper pretrains 12-layer BASE models on LibriSpeech 360h for 150 epochs. This workspace uses a scaled 2-layer Transformer on LibriSpeech `dev-clean` for the first core-claim run to fit the available budget while preserving the same masked predictive coding procedure, log-Mel preprocessing, hard HuBERT reference, soft-min VPC assignment, Gumbel expectation estimator, and joint codebook optimization.
