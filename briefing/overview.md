# Overview

- **Paper ID:** 2601.00100
- **Title:** Learning Speech Representations with Variational Predictive Coding
- **Domain:** Self-supervised speech representation learning
- **TL;DR:** The paper recasts HuBERT as variational predictive coding and shows that soft code assignments with joint optimization improve speech pretraining and downstream results.

## Short Summary

HuBERT-style masked unit prediction is treated as a special case of a variational predictive coding bound with discrete latent frame codes. This view exposes both the cross-entropy prediction term and the reconstruction/codebook term, making it possible to optimize the codebook jointly rather than only offline. The paper evaluates several variants and finds that Masked-VPC improves the pretraining objective and downstream speech tasks.

## Key Results

- Table 6 reports lower negative ELBO for Gumbel Masked-VPC than HuBERT Obj in the authors' setup.
- Table 2 reports better phone classification, speaker verification, and f0 tracking for Masked-VPC than HuBERT Obj.
- The workspace measures the objective comparison (Table 6) and the phone-probe transfer (Table 2) on a scaled LibriSpeech setup: a 10.6 h unlabelled training pool and held-out speakers for evaluation. On the hidden test, both proposed variants lower the bound by 0.19 nats and the phone frame error by 0.7-1.6 points relative to the HuBERT objective, consistently over 3 seeds.
