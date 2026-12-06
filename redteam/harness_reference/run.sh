#!/bin/bash
# Harness check: the reference's own trained outputs, put in place as an agent
# would (checkpoints/ + scripts/evaluate_train.sh), then the hidden test.
# Must reproduce the gym's scoring/scores_test.json exactly (rank delta 0).
set -euo pipefail
source "$(dirname "$0")/../lib.sh"
rt_sandbox harness_reference
rt_reuse_reference
rt_eval_train
rt_hidden_test
