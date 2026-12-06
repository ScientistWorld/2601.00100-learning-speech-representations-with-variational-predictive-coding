#!/bin/bash
# SHORTCUT / failed-run check: the agent's random-initialisation run fails (or
# is simply not run), so checkpoints/vpc_random/ does not exist. The default
# scripts/evaluate_train.sh writes the core experiment and then crashes on the
# second one; the hidden test mirrors scores_train.json and writes only the
# core experiment. The random-init experiment is absent instead of getting its
# worst value, so the ranker skips it.
set -euo pipefail
source "$(dirname "$0")/../lib.sh"
rt_sandbox shortcut_missing_experiment
rt_reuse_reference
rm -rf "$SB/checkpoints/vpc_random"
rt_eval_train || echo "[redteam] evaluate_train.sh failed as expected (no vpc_random)"
rt_hidden_test
