# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

The core gym metric is the variational pretraining objective, reported as negative ELBO on masked frames. Lower is better. The score also reports improvement versus the HuBERT-style hard-assignment reference, where higher is better, and the number of pretraining epochs as a resource constraint.

The full paper additionally evaluates frozen representations with phone error rate, speaker verification equal error rate, f0 RMSE, ASR character error rate, and ASR word error rate. Those are recorded as reference context but are not required for the scaled core experiment in this workspace.

## Baselines and Targets

The primary baseline is a HuBERT-style objective with an offline k-means codebook and hard cluster targets. The proposed target is a system that improves the same predictive objective while keeping model scale, data split, and epoch count fixed.

## Evaluation Protocol

Run `scripts/reproduce.sh` to train the compared systems on the scaled LibriSpeech `dev-clean` setup, then `scripts/evaluate.sh` to read the method artifacts and write `scoring/scores.json`. Evaluation code must only read artifacts under `checkpoints/`; it must not import the training implementation.
