# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-01 21:55] - core_claim_plus
- Continuation audit confirmed the implementation is the paper's variational predictive-coding algorithm at reduced scale, not an input-output surrogate.
- Evaluation remains artifact-based and method-independent: `eval/` reads method outputs and does not import from `method/`.
- Existing scored artifacts still support the core claim, with Masked-VPC Gumbel and marginal variants improving the scaled negative ELBO over the HuBERT-style reference.

### [2026-06-01 21:53] - core_claim_plus
- Existing Masked-VPC implementation executes the paper's HuBERT hard-assignment reference and soft/joint Masked-VPC objectives end to end.
- Prior scored runs showed Masked-VPC Gumbel and marginal objectives lowering the scaled LibriSpeech negative ELBO relative to the HuBERT-style objective.
- Added an extended confirmation job using the same protocol with a larger epoch and utterance budget.

## Stop Justification
- Not stopped; submitting an extended confirmation run to strengthen the current `core_claim_plus` reproduction.
