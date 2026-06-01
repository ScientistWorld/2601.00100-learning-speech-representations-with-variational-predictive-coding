# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-01 21:43] - method_runs
- Implemented the paper's HuBERT-style hard-assignment objective and Masked-VPC soft-min objectives.
- Completed GPU runs that train and evaluate the method end to end on scaled LibriSpeech.

### [2026-06-01 22:05] - core_claim
- A 40-epoch scaled LibriSpeech run showed both Masked-VPC Gumbel and marginal optimization lowering negative ELBO relative to the hard HuBERT-style objective.
- Packaged evaluation writes `scoring/scores.json` from method artifacts without importing `method/`.

### [2026-06-01 22:29] - core_claim_plus
- Re-ran the core comparison on a 128-utterance, 30-epoch scaled LibriSpeech setting; both Masked-VPC variants again lowered negative ELBO versus the HuBERT-style hard-assignment reference.
- Added and ran a random-codebook-initialization setting for the proposed VPC optimizers. It executes end to end, though at this scale marginal slightly outperformed Gumbel rather than matching the paper's ordering.
