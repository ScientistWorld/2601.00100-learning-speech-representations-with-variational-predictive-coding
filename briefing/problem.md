# Problem Definition

## Research Question

How can self-supervised speech pretraining learn frame-level representations that transfer well to downstream speech tasks while improving the pretraining objective itself? The benchmark asks whether a system can learn from unlabeled speech by predicting withheld acoustic content and produce representations whose training objective and downstream behavior improve over a matched reference system.

## Why It Matters

Better unlabeled speech pretraining reduces dependence on labeled speech corpora and improves compact representations for ASR, phone recognition, speaker tasks, and pitch-related tasks.

## Success Criteria

A successful solution lowers the self-supervised predictive objective on withheld frames of speakers it never trained on, and produces frame representations from which phone identity is more linearly accessible, using only the fixed unlabelled training pool, the same model budget and the same training budget as the reference.
