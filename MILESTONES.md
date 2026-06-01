# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-01 22:01] - core_claim_plus
- Extended 60-epoch confirmation job `784a96fe-afa` completed successfully.
- On the scaled LibriSpeech core comparison, HuBERT Obj reached negative ELBO 9.4742, Masked-VPC Gumbel reached 9.4024, and Masked-VPC Marginal reached 9.3945.
- The larger run strengthens the core claim but does not raise the milestone beyond `core_claim_plus`, because the random-codebook setting still did not reproduce the paper's Gumbel-over-marginal ordering.

### [2026-06-01 21:55] - core_claim_plus
- Continuation audit confirmed the implementation is the paper's variational predictive-coding algorithm at reduced scale, not an input-output surrogate.
- Evaluation remains artifact-based and method-independent: `eval/` reads method outputs and does not import from `method/`.
- Existing scored artifacts still support the core claim, with Masked-VPC Gumbel and marginal variants improving the scaled negative ELBO over the HuBERT-style reference.

### [2026-06-01 21:53] - core_claim_plus
- Existing Masked-VPC implementation executes the paper's HuBERT hard-assignment reference and soft/joint Masked-VPC objectives end to end.
- Prior scored runs showed Masked-VPC Gumbel and marginal objectives lowering the scaled LibriSpeech negative ELBO relative to the HuBERT-style objective.
- Added an extended confirmation job using the same protocol with a larger epoch and utterance budget.

## Stop Justification
- Completed at `core_claim_plus`. Higher milestones would require adding new paper claims such as downstream probing/ASR, Future-VPC, Masked-NCE, or second-iteration training rather than re-running the same core objective comparison.
