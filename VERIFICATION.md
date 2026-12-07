> **Superseded.** This file describes the gym before it was rebuilt in iterations 11–12 (the original version scored self-reported training curves). The current design, evaluation and hardening results are in `HARDENING.md`, `briefing/evaluation.md` and `scoring/`.

# Verification Report

## Initial Assessment

The workspace started at claimed milestone `core_claim_plus`. The claim is justified: the current artifacts show the proposed scaled predictive-pretraining variants improving the objective over the matched reference run, and a second random-initialization setting is present for additional coverage.

## Issues Found

- Minor: `reference.json` did not explicitly state that its paper-reported values are full-scale reference numbers while `scores.json` contains the scaled LibriSpeech `dev-clean` gym reproduction.
- Limitation: the train/test split is an even/odd slice of logged evaluation epochs from existing artifacts, not an independently held-out corpus split. It is lightweight and discriminates methods, but it is a weak anti-gaming signal.

## Fixes Applied

- Added notes to both `reference.json` experiments clarifying the distinction between paper-reported full-scale reference values and scaled gym scores.
- Verified the LibriSpeech download URL with `curl -I -L`, checked shell syntax, compiled Python files, and ran `python validate.py --compare`.
- Rechecked strict method-agnostic documentation and the evaluator/data separation; no method import or committed `shared/` path issues were found.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can run and extend the packaged method, and from-scratch agents can use the problem, data, and artifact-based evaluator without importing or depending on `method/`.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: scaled objective-only reproduction; train/test scores are trajectory-sliced rather than based on an independent held-out dataset.
