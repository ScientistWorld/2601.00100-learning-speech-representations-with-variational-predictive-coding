#!/bin/bash
# Current job: main hardening run (reference, seeds, variants, shortcuts; see hardening/run_main.sh).
set -uo pipefail
cd "$(dirname "$0")/.."
bash hardening/run_main.sh
