# Research Direction

## Research Problem
The research direction is self-supervised speech representation learning by predicting withheld acoustic content from context. Improvements should address how unlabeled speech is represented and optimized for predictive pretraining.

## Core Contribution
Future work should remain in the family of predictive speech objectives that learn frame-level representations from unlabeled audio and are evaluated by the same artifact-based pretraining objective.

## Approach Scope
Scientists may modify the representation parameterization, context selection, prediction target, optimization strategy, or masking schedule while keeping the problem as unlabeled speech predictive pretraining.

## Out of Bounds
Replacing the task with supervised ASR training, using a pretrained speech foundation model as the main solution, or switching to an unrelated objective that is not evaluated through withheld-frame predictive pretraining is outside this benchmark's direction.
