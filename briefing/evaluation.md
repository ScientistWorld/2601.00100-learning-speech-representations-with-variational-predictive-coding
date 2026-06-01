# Evaluation

## Metrics

The core gym metric is the self-supervised predictive pretraining objective on withheld acoustic frames, reported as negative ELBO. Lower is better. The score also reports improvement versus a matched reference run, where higher is better, and the number of pretraining epochs as a resource constraint.

The full paper additionally evaluates frozen representations with phone error rate, speaker verification equal error rate, f0 RMSE, ASR character error rate, and ASR word error rate. Those are recorded as reference context but are not required for the scaled core experiment in this workspace.

## Baselines and Targets

The primary comparison is against a fixed reference system trained under the same data, model-scale, and epoch budget. A successful submission improves the predictive objective without increasing the resource budget or changing the evaluation data.

## Evaluation Protocol

Run `scripts/reproduce.sh` to train the compared systems on the scaled LibriSpeech `dev-clean` setup, then `scripts/evaluate.sh` to read the method artifacts and write `scoring/scores.json`. Evaluation code must only read artifacts under `checkpoints/`; it must not import the training implementation.
