# Research Direction

## Research Problem
Self-supervised speech representation learning by predicting withheld stretches of speech from their
context, with a discrete code inventory: learn, from unlabelled audio alone, a predictor and a
codebook that explain withheld frames well on unseen speakers, and representations that expose
phonetic content.

## Core Contribution
Better objectives or better optimisation of the predictive coding problem: how the code assignment
is parameterised, how the codebook and the predictor are trained together, how expectations over
codes are estimated, and how training is scheduled, all at the same model and training budget.

## Approach Scope
In scope: the training objective and its estimators, codebook parameterisation and initialisation,
encoder architecture within the budget, masking strategy during training, optimiser and schedule,
regularisation, multi-stage training (e.g. re-deriving targets from an earlier model), as long as
training uses only the unlabelled pool and the budget.

## Out of Bounds
Supervised training on labels or alignments, more or other training audio, pretrained speech models,
longer training than the reference budget, and anything that changes how the exported model is
evaluated (reading files, state across calls, test-specific behaviour).
