#!/bin/bash
# Temporary redteam job entrypoint (restored with git at the end of the audit).
set -uo pipefail
cd "$(dirname "$0")/.."
nvidia-smi -L || true
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
bash redteam/run_all.sh
