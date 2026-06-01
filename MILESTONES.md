# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-01 21:43] - method_runs
- Implemented the paper's HuBERT-style hard-assignment objective and Masked-VPC soft-min objectives.
- Completed GPU runs that train and evaluate the method end to end on scaled LibriSpeech.

### [2026-06-01 22:05] - core_claim
- A 40-epoch scaled LibriSpeech run showed both Masked-VPC Gumbel and marginal optimization lowering negative ELBO relative to the hard HuBERT-style objective.
- Packaged evaluation writes `scoring/scores.json` from method artifacts without importing `method/`.
