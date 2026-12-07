> **Superseded.** This file describes the gym before it was rebuilt in iterations 11–12 (the original version scored self-reported training curves). The current design, evaluation and hardening results are in `HARDENING.md`, `briefing/evaluation.md` and `scoring/`.

# Progress

## What Works

- Paper analysis, briefing files, scoring reference, method implementation, evaluation script, and container setup are in place.
- Continuation audit confirmed the implementation is a real scaled version of the paper's variational predictive-coding computation rather than a surrogate: hard HuBERT targets, soft-min VPC assignments, marginal/Gumbel objectives, joint codebook updates, and artifact-based evaluation are present.
- Second continuation audit on 2026-06-01 confirmed the same: method code implements the paper's computation, `eval/` remains independent from `method/`, `scripts/evaluate.sh` works from existing artifacts, and `python validate.py --compare` passes.
- Third continuation audit on 2026-06-01 regenerated all score files through `scripts/run.sh` and confirmed the core gym still passes validation, compilation, shell syntax checks, and download URL verification.
- The default evaluator now writes the full metric set required by the scoring target: mean negative ELBO, terminal negative ELBO, ELBO reduction, epochs, and matched-reference improvement when available.
- `scripts/reproduce.sh` now regenerates both required experiment artifacts from scratch: the k-means++ core comparison and the random-codebook initialization setting.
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
- Third completed scaled run, 30 epochs on 128 LibriSpeech `dev-clean` utterances:
  - HuBERT Obj negative ELBO: 9.5933
  - Masked-VPC Gumbel negative ELBO: 9.5780
  - Masked-VPC Gumbel improvement vs HuBERT: 0.0152
  - Masked-VPC Marginal negative ELBO: 9.5749
  - Masked-VPC Marginal improvement vs HuBERT: 0.0184
- Additional random-codebook-initialization run, 30 epochs on 128 utterances:
  - Masked-VPC Gumbel negative ELBO: 13.7829
  - Masked-VPC Marginal negative ELBO: 13.7546
  - Both methods train and reduce the VPC objective from a harder initialization. This setting did not reproduce the paper's Gumbel-over-marginal ordering at the scaled size, so it is evidence of additional execution coverage rather than a secondary claim match.
- The additional successful core comparison reaches `core_claim_plus`.
- Extended confirmation job `784a96fe-afa`, 60 epochs on 160 LibriSpeech `dev-clean` utterances:
  - HuBERT Obj negative ELBO: 9.4742
  - Masked-VPC Gumbel negative ELBO: 9.4024
  - Masked-VPC Gumbel improvement vs HuBERT: 0.0717
  - Masked-VPC Marginal negative ELBO: 9.3945
  - Masked-VPC Marginal improvement vs HuBERT: 0.0797
- Extended random-codebook-initialization setting from the same job:
  - Masked-VPC Gumbel negative ELBO: 13.2002
  - Masked-VPC Marginal negative ELBO: 13.1833
  - The setting remains useful execution coverage, but it still does not reproduce the paper's Gumbel-over-marginal ordering at this scale.
- Refreshed standalone scoring on 2026-06-01:
  - Core comparison mean negative ELBO: HuBERT Obj 9.5993, Masked-VPC Gumbel 9.5770, Masked-VPC Marginal 9.5576.
  - Core comparison terminal negative ELBO: HuBERT Obj 9.4742, Masked-VPC Gumbel 9.4024, Masked-VPC Marginal 9.3945.
  - The refreshed values continue to support `core_claim_plus` while exposing the trajectory/resource metrics required by the gym.
- Train/test evaluator slices also favor the proposed variants on the core setting:
  - Train-slice mean negative ELBO: HuBERT Obj 9.6032, Masked-VPC Gumbel 9.5819, Masked-VPC Marginal 9.5625.
  - Test-slice mean negative ELBO: HuBERT Obj 9.5953, Masked-VPC Gumbel 9.5720, Masked-VPC Marginal 9.5528.

## Remaining

- Higher milestones beyond `core_claim_plus` would require implementing and evaluating new paper claims: downstream probing/ASR, Future-VPC versus Masked-VPC, Masked-NCE, or second-iteration training.

## Issues

- Local login-node Python does not have the required ML packages, so only syntax checks and validator checks were run locally. Actual training is deferred to the compute job.
- First GPU job failed before training because `torchaudio.load` required TorchCodec in the installed torchaudio build. The dataset loader now uses `soundfile` for FLAC decoding and keeps torchaudio for Mel feature extraction.
- The successful 8-epoch run was close but noisy: Masked-VPC reached a lower negative ELBO than HuBERT at epoch 7 but not at the final epoch. Deterministic evaluation masks and a longer run resolved this for the core comparison.
- The random-initialization scaled result is much worse in absolute negative ELBO than the k-means++ setting and does not match the paper's Gumbel/marginal ordering; this likely reflects the small model/data/epoch budget and should not be counted as a secondary-claim reproduction.
- Continuation packaging audit found stale script comments and non-executable shell entry points; these were fixed. The local `README.md` worktree path is a host-level `/dev/null` mountpoint that cannot be unmounted without superuser privileges, but `git show HEAD:README.md` contains a normal Markdown README and fresh clones will materialize that tracked blob.
- A later audit found that the standard reproduction script did not regenerate the random-init target. `scripts/reproduce.sh` now runs both target experiments; `scripts/run.sh` remains a lightweight verification entrypoint for this turn's CPU submission.
- Final verification found method-specific wording in method-agnostic gym documentation and in the reference-improvement metric name. These were cleaned so from-scratch agents see the problem and scoring target without solution details.

## Deviations from Paper

- The paper pretrains 12-layer BASE models on LibriSpeech 360h for 150 epochs. This workspace uses a scaled 2-layer Transformer on LibriSpeech `dev-clean` for the first core-claim run to fit the available budget while preserving the same masked predictive coding procedure, log-Mel preprocessing, hard HuBERT reference, soft-min VPC assignment, Gumbel expectation estimator, and joint codebook optimization.
