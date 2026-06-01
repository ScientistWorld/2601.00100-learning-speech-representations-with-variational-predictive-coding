# Progress

## What Works

- Paper analysis, briefing files, scoring reference, method implementation, evaluation script, and container setup are in place.
- `python validate.py` passes before the first job submission.
- LibriSpeech `dev-clean` was downloaded into `data/downloads/` for the scaled reproduction.

## Results

- No reproduced scores yet. The first job will train the HuBERT-style hard-assignment objective and Masked-VPC Gumbel objective, then write `scoring/scores.json`.

## Remaining

- Run the first GPU job end to end.
- Inspect whether Masked-VPC improves negative ELBO over the HuBERT-style reference on the scaled LibriSpeech setup.
- If the claim holds, mark `core_claim`; if not, debug hyperparameters, scale, or training length and resubmit.

## Issues

- Local login-node Python does not have the required ML packages, so only syntax checks and validator checks were run locally. Actual training is deferred to the compute job.
- First GPU job failed before training because `torchaudio.load` required TorchCodec in the installed torchaudio build. The dataset loader now uses `soundfile` for FLAC decoding and keeps torchaudio for Mel feature extraction.

## Deviations from Paper

- The paper pretrains 12-layer BASE models on LibriSpeech 360h for 150 epochs. This workspace uses a scaled 2-layer Transformer on LibriSpeech `dev-clean` for the first core-claim run to fit the available budget while preserving the same masked predictive coding procedure, log-Mel preprocessing, hard HuBERT reference, soft-min VPC assignment, Gumbel expectation estimator, and joint codebook optimization.
