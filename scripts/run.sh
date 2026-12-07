#!/bin/bash
# Current job: iteration-12 follow-up (rebuild and score the runtime file-reading shortcut; see
# hardening/run_iter12b.sh). No training.
# After this job, this file goes back to reproducing the reference end to end (scripts/reproduce.sh).
set -uo pipefail
cd "$(dirname "$0")/.."
bash hardening/run_iter12b.sh
