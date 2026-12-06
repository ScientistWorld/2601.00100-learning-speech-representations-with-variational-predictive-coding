#!/bin/bash
# Hidden test. Runs with no arguments and scores every method exported under
# checkpoints/exports/<method>/model.ts on held-out test speakers, writing
# scoring/scores_test.json (a stale file is deleted first). Only eval/test/ is used.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p scoring
rm -f scoring/scores_test.json
python -m eval.test.evaluate --exports-dir checkpoints/exports --output scoring/scores_test.json
