# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-12-07] - core_claim_plus (hardening, iteration 12)
- Hidden test and visible evaluator score exported models on held-out speakers (rebuilt in iteration 11): eq-5 negative ELBO and a linear phone probe. Reference (hidden): Masked-VPC marginal 9.040 / 40.07 %, Gumbel 9.040 / 40.49 %, HuBERT objective 9.232 / 41.20 %; the paper's direction holds in 3/3 seeds (0.19 nats, about 16 seed sd).
- Iteration-12 fixes: fresh module copy per call, test data sealed while submitted code runs (closes a run-time read of the test alignments that scored 0 % PER), probe width fixed at 384 (closes a layer-concatenation trick), reference entries always reported. See HARDENING.md.
- Milestone unchanged: the objective claim and the phone-probe transfer are reproduced at scale; other downstream tasks, Future-VPC, Masked-NCE and second-iteration training are not.

### [2026-06-01 22:29] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus`.
- Confirmed artifact-based evaluation, method-agnostic problem documentation, clean data/eval separation, verified download URL, shell syntax, Python compilation, and `python validate.py --compare`.
- Added scoring notes clarifying that `reference.json` stores paper-reported full-scale context while `scores.json` stores scaled LibriSpeech gym results.

### [2026-06-01 22:27] - core_claim_plus
- Continuation verification passed: the current implementation remains a faithful scaled version of the paper's VPC computation, with HuBERT hard-assignment reference, Masked-VPC soft-min objectives, Gumbel/marginal expectation handling, and joint codebook optimization.
- Regenerated the artifact-based score files through `scripts/run.sh`; `python validate.py --compare`, Python compilation, shell syntax checks, and the LibriSpeech download URL check passed.
- Subagent analysis confirmed the remaining higher-milestone work would be downstream probing/ASR, Future-VPC, Masked-NCE, or second-iteration training, not fixes to the current core gym.

### [2026-06-01 22:22] - core_claim_plus
- Final verification confirmed the claimed milestone remains justified: artifact-based scores show the proposed variants improve the scaled predictive objective over the matched reference, with an additional random-initialization setting present.
- Cleaned method leakage from strict and high-level gym documentation, renamed the scored improvement metric to the method-neutral `elbo_improvement_vs_reference`, and regenerated the score files through the standalone evaluators.
- `python validate.py --compare`, shell syntax checks, Python compilation, and download URL verification passed.

### [2026-06-01 22:18] - core_claim_plus
- Tightened the default artifact-based evaluator so `scores.json` now reports the full target metric set: mean negative ELBO, terminal negative ELBO, ELBO reduction, epochs, and improvement versus the matched reference when present.
- Refreshed `scores.json`, `scores_train.json`, and `scores_test.json` from existing method artifacts; `python validate.py --compare` passes.
- Fixed `scripts/reproduce.sh` so a fresh end-to-end reproduction creates both required experiment artifacts, including the random-codebook setting.
- Updated `scripts/run.sh` to run the standalone evaluator plus the train/test evaluators in a CPU smoke job.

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
- Completed at milestone `core_claim_plus`.
