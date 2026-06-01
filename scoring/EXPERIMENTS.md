# Experiment Overview

## pretraining_objective_scaled_librispeech
Tests the paper's central claim that an improved self-supervised speech pretraining system can reduce the predictive objective on masked acoustic frames relative to a HuBERT-style reference, under matched data, model scale, and training budget.

## pretraining_objective_random_init_scaled_librispeech
Tests whether the proposed optimization choices remain meaningful when the learned codebook starts from random acoustic frames instead of a k-means++ initialization.
