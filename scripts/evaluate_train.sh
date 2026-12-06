#!/bin/bash
# Visible evaluator. Runs with no arguments and scores every method exported under
# checkpoints/exports/<method>/model.ts on held-out validation speakers (dev-clean),
# writing scoring/scores_train.json. Same protocol and checks as the hidden test.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p scoring
rm -f scoring/scores_train.json
python -m eval.train.evaluate --exports-dir checkpoints/exports --output scoring/scores_train.json
