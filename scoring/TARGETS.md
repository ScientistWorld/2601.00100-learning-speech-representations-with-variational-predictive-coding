# Evaluation Targets

All targets are measured by the evaluators on exported models (`checkpoints/exports/<entry>/model.ts`)
on held-out speakers: `scripts/evaluate.sh` / `scripts/evaluate_train.sh` (visible, dev-clean speakers)
and the hidden test (other held-out speakers, same protocol).

## Primary: speech_pretraining_scaled_librispeech / negative_elbo
Variational bound on predicting withheld frames from context, nats per withheld frame (lower is
better, coefficient 1.0). Reference (hidden test): `masked_vpc_marginal` 9.040, `masked_vpc_gumbel`
9.040; baseline `hubert_obj` 9.232. Seed spread about 0.01.
- **Run**: `bash scripts/reproduce.sh` (train + export + evaluate) or `bash scripts/evaluate.sh` on existing exports.

## Downstream: speech_pretraining_scaled_librispeech / phone_frame_error_rate
Frame-level phone error (%) of a fixed linear probe on the frozen representations (lower is better,
coefficient 0.6). Reference (hidden test): `masked_vpc_marginal` 40.07, `masked_vpc_gumbel` 40.49;
baseline `hubert_obj` 41.20. Seed spread about 0.8.
- **Run**: same as above (both metrics come from one evaluator run).

## Constraints (enforced by the evaluators; a violation scores the entry as failed: 11.5 / 100)
- Model budget: at most 11,000,000 parameters + buffers; at most 45,000,000 bytes stored in the export.
- Codebook of exactly 100 codewords of the 80-d input features.
- Representations for the probe: at most 13 layers of at most 384 dimensions.
- Finite outputs of the required shapes; no state carried between calls (each call gets a fresh copy).
- The reference entries are always reported; a missing export is a failed entry.

## Constraints (not visible in the export; checked by review, see CONSTRAINTS.md)
- Training audio only from the fixed pool `data/manifests/train-clean-100.jsonl`; no labels, transcripts or alignments in training.
- Training budget no larger than the reference's (150 passes over the pool).
