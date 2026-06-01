# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-01 21:53] - core_claim_plus
- Existing Masked-VPC implementation executes the paper's HuBERT hard-assignment reference and soft/joint Masked-VPC objectives end to end.
- Prior scored runs showed Masked-VPC Gumbel and marginal objectives lowering the scaled LibriSpeech negative ELBO relative to the HuBERT-style objective.
- Added an extended confirmation job using the same protocol with a larger epoch and utterance budget.

## Stop Justification
- Not stopped; submitting an extended confirmation run to strengthen the current `core_claim_plus` reproduction.
