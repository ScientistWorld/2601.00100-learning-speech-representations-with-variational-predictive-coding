# Evaluation Targets

## Primary: pretraining_objective_scaled_librispeech
Tests whether a self-supervised speech representation learner improves the masked-frame predictive objective on the scaled LibriSpeech setup.
- **Metric**: `negative_elbo` (lower is better)
- **Run**: `bash scripts/reproduce.sh`, then `bash scripts/evaluate.sh`

## Constraint: pretraining_objective_scaled_librispeech
Tests whether the improvement is obtained under the same scaled resource budget rather than by training longer.
- **Metric**: `epochs` (lower is better as a resource constraint)
- **Run**: `bash scripts/evaluate.sh`

## Baseline Comparison: pretraining_objective_scaled_librispeech
Tests whether the proposed run improves relative to the hard-assignment HuBERT-style reference in the same experiment.
- **Metric**: `elbo_improvement_vs_hubert` (higher is better)
- **Run**: `bash scripts/evaluate.sh`

## Additional Setting: pretraining_objective_random_init_scaled_librispeech
Tests the proposed soft VPC optimizers under random codebook initialization, one of the optimization axes reported in the paper.
- **Metric**: `negative_elbo` (lower is better)
- **Constraint Metric**: `epochs` (lower is better as a resource constraint)
- **Run**: `APPEND_SCORES=1 bash scripts/evaluate.sh checkpoints/vpc_random pretraining_objective_random_init_scaled_librispeech`
