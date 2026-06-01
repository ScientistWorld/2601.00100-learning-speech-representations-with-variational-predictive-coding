# Scientist Constraints

## Model Scale
Use the same scaled Transformer budget as the gym default for comparable submissions: 80-dimensional input frames, 2 Transformer layers, model dimension 128, 4 attention heads, feed-forward dimension 512, and 50 codewords. The paper's claim is about the objective and optimization, not about increasing model capacity.

## Data
Use only LibriSpeech `dev-clean` utterances available through `scripts/download.sh` for the scaled benchmark. Do not add labeled downstream data or external unlabeled speech for the core score.

## Training Budget
Use the same maximum number of pretraining epochs reported by the run artifacts for comparison. The `epochs` metric is included so longer training is visible and penalized.

## Evaluation
Write artifacts in the same format under `checkpoints/` and evaluate with `scripts/evaluate.sh`. Do not modify `eval/` to favor a particular method output.

## Compliance Checklist
- [ ] Model dimensions match the scaled benchmark defaults.
- [ ] Only LibriSpeech `dev-clean` from `scripts/download.sh` is used.
- [ ] Epoch count is not increased beyond the comparable run budget.
- [ ] `scripts/evaluate.sh` is unchanged for the submitted score.
