#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0.32 GB
# Estimated disk usage after extraction: about 0.35 GB
#
# Downloads are written to workspace-local data/downloads/ so a fresh clone can
# repopulate all required resources without machine-specific cache paths.

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p data/downloads

if [ ! -d data/downloads/LibriSpeech/dev-clean ]; then
  wget -c https://www.openslr.org/resources/12/dev-clean.tar.gz -O data/downloads/dev-clean.tar.gz
  tar -xzf data/downloads/dev-clean.tar.gz -C data/downloads
fi
