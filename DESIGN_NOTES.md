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
