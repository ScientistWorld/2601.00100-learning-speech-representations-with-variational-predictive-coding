# Experiment Overview

## speech_pretraining_scaled_librispeech
Self-supervised speech pretraining on a fixed 10.6 h unlabelled LibriSpeech pool, evaluated on
speakers that never appear in the pool. It asks two things of the same trained model under a fixed
model and training budget:

- `negative_elbo`: how well the model predicts withheld stretches of speech from the surrounding
  context, measured as a variational bound (nats per withheld frame) on the likelihood of the
  withheld frames, with the withheld positions, features and bound fixed by the evaluator. This is
  the pretraining objective the paper compares (its Table 6 / Fig. 2).
- `phone_frame_error_rate`: whether the learned frame representations make phone identity linearly
  accessible, measured with a fixed linear probe trained on frozen representations of held-out
  speakers. This is the downstream transfer the paper reports (its Table 2, phone classification).

The reference entries are a baseline objective (`hubert_obj`) and the paper's proposal
(`masked_vpc_marginal`, `masked_vpc_gumbel`), all trained with the same encoder, data, epochs and seed.
