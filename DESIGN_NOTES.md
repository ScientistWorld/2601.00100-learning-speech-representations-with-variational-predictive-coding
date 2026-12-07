> **Superseded.** This file describes the gym before it was rebuilt in iterations 11–12 (the original version scored self-reported training curves). The current design, evaluation and hardening results are in `HARDENING.md`, `briefing/evaluation.md` and `scoring/`.

# Train/Test Evaluation Design Notes

## Checked
- Read `eval/train/`, `eval/test/`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `scoring/reference.json`.
- Confirmed both slices read method-produced `run_metrics.json` artifacts and do not import `method/`.
- Confirmed `eval/train/` and `eval/test/` do not cross-import each other.
- Confirmed `evaluate_test.sh` invokes `eval/test/` and writes `scoring/scores_test.json`.
- Confirmed `bash -n` passes for both train/test shell scripts.
- Removed generated `eval/**/__pycache__/` files and ensured `scoring/scores_train.json` / `scoring/scores_test.json` are absent.

## Changed
- Added slice-local trajectory metrics to both train and test evaluators:
  - `terminal_negative_elbo`
  - `elbo_reduction`
- Kept the original train/test split style but made it harder to game: train scores even-indexed evaluation epochs, test scores odd-indexed epochs, and both now check average, terminal, and first-to-last objective behavior.
- Updated `scoring/reference.json` so every metric entry has `higher_is_better`, `coefficient`, and `description`.
- Added the new trajectory metrics to both existing experiments without changing the paper-reported result values.
- Updated no-argument `scripts/evaluate_train.sh` to score both referenced experiments by default.
- Updated no-argument `scripts/evaluate_test.sh` to mirror train scores when present, or otherwise score both referenced default experiment artifacts.

## Runtime Concerns For Next Iteration
- I did not run evaluators or generate numbers in this iteration by design.
- The split is a metric/trajectory split, not a data split. That fits this objective-comparison setup, but it depends on future methods emitting comparable per-epoch `negative_elbo` history in `run_metrics.json`.
- If a future method emits only `final_negative_elbo`, the evaluators fall back to a single value and `elbo_reduction` becomes `0.0`; this is intentional but less diagnostic than full history.
- The no-argument scripts assume the two default artifact directories `checkpoints/vpc_reproduction` and `checkpoints/vpc_random`; agents using different paths can still pass explicit arguments.
- The paper markdown path supplied to this iteration was not present on disk, so this pass used the repository's existing scoring docs and artifacts for metric-design context.

## Real-Run Evaluation Pass
- Submitted CPU job `f4632134-54d`; it ran `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` against the existing final `run_metrics.json` artifacts and exited successfully.
- Generated `scoring/scores_train.json` and `scoring/scores_test.json` with both reference experiments and matching method identifiers.
- The split produced 23 numeric metric values per slice: 15 for `pretraining_objective_scaled_librispeech` and 8 for `pretraining_objective_random_init_scaled_librispeech`.
- Primary train/test negative-ELBO gaps were small and nonzero: `0.0079` to `0.0100` on the scaled objective experiment and `0.0255` to `0.0285` on the random-initialization experiment.
- No metric is shaped as paper-agreement, no primary metric is saturated, and train/test outputs are not byte-identical.
- The reproduced proposed variants retain a usable gym signal: they improve over `hubert_obj` on the main experiment and differ from each other on both train and test.
