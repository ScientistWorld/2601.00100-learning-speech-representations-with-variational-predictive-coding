#!/bin/bash
# Download all data needed for this environment (run on a node with internet).
# Idempotent: every step is skipped when its output already exists.
#
# Estimated total download size: 7.7 GB
#   LibriSpeech train-clean-100  6.39 GB  -> only the fixed training pool listed in
#                                          data/manifests/train-clean-100.jsonl (12 utterances
#                                          from each of the 251 speakers, 10.6 h, about 1.1 GB)
#                                          is extracted into data/downloads/LibriSpeech/train-clean-100;
#                                          transcripts and all other utterances are not kept.
#   LibriSpeech dev-clean        0.34 GB  -> data/downloads/LibriSpeech/dev-clean       (visible validation speakers)
#   LibriSpeech test-clean       0.35 GB  -> eval/test/downloads/LibriSpeech/test-clean (hidden test speakers)
#   LibriSpeech MFA alignments   0.62 GB  (Lugosch, Zenodo 2619474); only the dev-clean and
#                                          test-clean phone alignments are kept, the archive is deleted.
# Estimated disk usage after extraction: about 2 GB (plus a 0.6 GB feature cache built on first training run)

set -euo pipefail

cd "$(dirname "$0")/.."

OPENSLR=https://www.openslr.org/resources/12
ALIGN_URL=https://zenodo.org/records/2619474/files/librispeech_alignments.zip
POOL=data/manifests/train-clean-100.jsonl

fetch_split() {  # fetch_split <split> <target dir>
  local split="$1" dest="$2"
  if [ ! -d "$dest/LibriSpeech/$split" ]; then
    mkdir -p "$dest"
    wget -c "$OPENSLR/$split.tar.gz" -O "$dest/$split.tar.gz"
    tar -xzf "$dest/$split.tar.gz" -C "$dest"
    rm -f "$dest/$split.tar.gz"
  fi
}

# Training pool: extract only the utterances listed in the pool manifest.
if [ ! -d data/downloads/LibriSpeech/train-clean-100 ]; then
  mkdir -p data/downloads
  wget -c "$OPENSLR/train-clean-100.tar.gz" -O data/downloads/train-clean-100.tar.gz
  python3 -I - "$POOL" > data/downloads/pool_members.txt <<'PY'
import json, sys
for line in open(sys.argv[1]):
    if line.strip():
        print(json.loads(line)["path"].split("data/downloads/", 1)[1])
PY
  tar -xzf data/downloads/train-clean-100.tar.gz -C data/downloads -T data/downloads/pool_members.txt
  rm -f data/downloads/train-clean-100.tar.gz data/downloads/pool_members.txt
fi
# Remove anything outside the pool (e.g. a full extraction made by an older version of this script).
python3 -I - "$POOL" <<'PY'
import json, sys
from pathlib import Path
keep = {json.loads(l)["path"] for l in open(sys.argv[1]) if l.strip()}
root = Path("data/downloads/LibriSpeech/train-clean-100")
removed = 0
for f in sorted(root.rglob("*")):
    if f.is_file() and str(f) not in keep:
        f.unlink()
        removed += 1
for d in sorted((p for p in root.rglob("*") if p.is_dir()), key=lambda p: -len(p.parts)):
    if not any(d.iterdir()):
        d.rmdir()
missing = [p for p in keep if not Path(p).is_file()]
if removed:
    print(f"pruned {removed} files outside the training pool")
if missing:
    sys.exit(f"{len(missing)} pool utterances missing, e.g. {missing[0]}; delete {root} and rerun")
PY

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
