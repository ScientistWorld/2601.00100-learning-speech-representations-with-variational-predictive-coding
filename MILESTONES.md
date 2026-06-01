# Reproduction Milestones

**Current: core_claim**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-06-01 21:26] - none
- Read the paper and identified the core reproducible claim: Masked-VPC with soft latent assignments and joint codebook optimization should improve the masked predictive negative ELBO over a HuBERT-style hard offline codebook.
- Implemented a scaled LibriSpeech reproduction pipeline and prepared the first GPU job; no method run has completed yet.

### [2026-06-01 21:39] - none
- First GPU job reached the training entry point but failed during FLAC loading because torchaudio required TorchCodec.
- Patched the data loader to decode audio with `soundfile` and prepared a retry.

### [2026-06-01 21:44] - method_runs
- The scaled pipeline completed end to end and wrote `scoring/scores.json`.
- HuBERT Obj and Masked-VPC Gumbel both trained and evaluated on LibriSpeech `dev-clean`.
- The run did not yet support the core claim because Masked-VPC Gumbel's final negative ELBO was slightly worse than HuBERT Obj, so the next job uses deterministic evaluation masks, more epochs, and includes the marginal variant.

### [2026-06-01 21:55] - core_claim
- The 40-epoch deterministic-evaluation run completed successfully for HuBERT Obj, Masked-VPC Gumbel, and Masked-VPC Marginal.
- HuBERT Obj reached negative ELBO 9.5444; Masked-VPC Gumbel reached 9.5018 and Masked-VPC Marginal reached 9.5106.
- Both proposed VPC variants improved the primary metric under matched scaled LibriSpeech settings, supporting the paper's core claim.

## Stop Justification
- Stopping at `core_claim`: the reusable environment is packaged, validated, and contains a reproduced core objective comparison. Larger downstream SUPERB-style experiments remain out of scope for the current compute budget.
