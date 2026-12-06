#!/bin/bash
# Current job: smoke test + timing + short pilot of the rebuilt gym (see hardening/smoke.sh).
set -uo pipefail
cd "$(dirname "$0")/.."
bash hardening/smoke.sh
