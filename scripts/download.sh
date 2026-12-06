#!/bin/bash
# Download all data needed for this environment (run on a node with internet).
# Idempotent: every step is skipped when its output already exists.
#
# Estimated total download size: 7.7 GB
#   LibriSpeech train-clean-100  6.39 GB  -> data/downloads/LibriSpeech/train-clean-100 (training pool)
#   LibriSpeech dev-clean        0.34 GB  -> data/downloads/LibriSpeech/dev-clean       (visible validation speakers)
#   LibriSpeech test-clean       0.35 GB  -> eval/test/downloads/LibriSpeech/test-clean (hidden test speakers)
#   LibriSpeech MFA alignments   0.62 GB  (Lugosch, Zenodo 2619474); only the dev-clean and
#                                          test-clean phone alignments are kept, the archive is deleted.
# Estimated disk usage after extraction: about 7.5 GB

set -euo pipefail

cd "$(dirname "$0")/.."

OPENSLR=https://www.openslr.org/resources/12
ALIGN_URL=https://zenodo.org/records/2619474/files/librispeech_alignments.zip

fetch_split() {  # fetch_split <split> <target dir>
  local split="$1" dest="$2"
  if [ ! -d "$dest/LibriSpeech/$split" ]; then
    mkdir -p "$dest"
    wget -c "$OPENSLR/$split.tar.gz" -O "$dest/$split.tar.gz"
    tar -xzf "$dest/$split.tar.gz" -C "$dest"
    rm -f "$dest/$split.tar.gz"
  fi
}

fetch_split train-clean-100 data/downloads
fetch_split dev-clean data/downloads

NEED_ALIGN=0
[ -d data/downloads/alignments/dev-clean ] || NEED_ALIGN=1
if [ -d eval/test ]; then
  fetch_split test-clean eval/test/downloads
  [ -d eval/test/downloads/alignments/test-clean ] || NEED_ALIGN=1
fi

if [ "$NEED_ALIGN" = 1 ]; then
  ZIP=data/downloads/librispeech_alignments.zip
  [ -f "$ZIP" ] || wget -c "$ALIGN_URL" -O "$ZIP"
  python3 -I - "$ZIP" <<'PY'
import sys, zipfile
from pathlib import Path
targets = {"dev-clean/": Path("data/downloads/alignments")}
if Path("eval/test").is_dir():
    targets["test-clean/"] = Path("eval/test/downloads/alignments")
with zipfile.ZipFile(sys.argv[1]) as z:
    for name in z.namelist():
        for prefix, root in targets.items():
            if name.startswith(prefix) and name.endswith(".TextGrid"):
                out = root / name
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(z.read(name))
PY
  rm -f "$ZIP"
fi
