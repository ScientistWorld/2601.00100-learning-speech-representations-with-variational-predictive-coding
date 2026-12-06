#!/bin/bash
# Current job: final hardening run (reference rescoring alone, shortcut build, 2x-budget and
# labels-in-training runs, rescoring of every saved group; see hardening/run_final.sh).
# After this job, this file goes back to reproducing the reference end to end (scripts/reproduce.sh).
set -uo pipefail
cd "$(dirname "$0")/.."
bash hardening/run_final.sh
