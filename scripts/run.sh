#!/bin/bash
# Current job: iteration-12 hardening run (rescore the reference alone with the final evaluators,
# build this iteration's shortcuts, score them before/after, rescore every saved group;
# see hardening/run_iter12.sh). No training: all exports already exist.
# After this job, this file goes back to reproducing the reference end to end (scripts/reproduce.sh).
set -uo pipefail
cd "$(dirname "$0")/.."
bash hardening/run_iter12.sh
