from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class Utterance:
    path: str
    speaker: str
    chapter: str
    utterance_id: str
    text: str


def find_librispeech_utterances(root: str | Path, split: str = "dev-clean") -> list[Utterance]:
    """Return FLAC utterances with transcripts from a LibriSpeech split."""
    split_root = Path(root) / "LibriSpeech" / split
    if not split_root.exists():
        raise FileNotFoundError(f"LibriSpeech split not found: {split_root}")

    transcripts: dict[str, str] = {}
    for trans_file in split_root.rglob("*.trans.txt"):
        for line in trans_file.read_text().splitlines():
            if not line.strip():
                continue
            utt_id, text = line.split(" ", 1)
            transcripts[utt_id] = text

    utterances: list[Utterance] = []
    for flac in sorted(split_root.rglob("*.flac")):
        utt_id = flac.stem
        parts = utt_id.split("-")
        speaker = parts[0] if parts else "unknown"
        chapter = parts[1] if len(parts) > 1 else "unknown"
        utterances.append(
            Utterance(
                path=str(flac),
                speaker=speaker,
                chapter=chapter,
                utterance_id=utt_id,
                text=transcripts.get(utt_id, ""),
            )
        )
    if not utterances:
        raise RuntimeError(f"No FLAC files found under {split_root}")
    return utterances


def write_manifest(
    root: str | Path,
    output: str | Path,
    split: str = "dev-clean",
    max_utts: int | None = None,
) -> None:
    utterances = find_librispeech_utterances(root, split)
    if max_utts is not None:
        utterances = utterances[:max_utts]
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for utt in utterances:
            f.write(json.dumps(utt.__dict__) + "\n")


def read_manifest(path: str | Path) -> list[Utterance]:
    utterances: list[Utterance] = []
    with Path(path).open() as f:
        for line in f:
            if line.strip():
                utterances.append(Utterance(**json.loads(line)))
    return utterances
