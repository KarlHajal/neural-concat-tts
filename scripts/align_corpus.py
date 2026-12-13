#!/usr/bin/env python3
"""Forced-align an English corpus (e.g. LJSpeech) at 10 ms resolution using Charsiu Wav2Vec2."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from tqdm import tqdm

from neural_concat_tts.inventory.forced_align import CharsiuForcedAligner, save_annotated_lab


def load_ljspeech_metadata(path: Path) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        reader = csv.reader(handle, delimiter="|")
        for row in reader:
            if len(row) >= 3:
                items.append((row[0].strip(), row[2].strip()))
            elif len(row) == 2:
                items.append((row[0].strip(), row[1].strip()))
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="10 ms ARPAbet forced aligner.")
    parser.add_argument("--wav-dir", required=True, help="Directory containing WAV files.")
    parser.add_argument("--metadata", required=True, help="Pipe-delimited metadata.csv.")
    parser.add_argument("--output-dir", required=True, help="Output dir for .json alignments.")
    parser.add_argument("--device", default=None, help="cuda or cpu.")
    parser.add_argument("--limit", type=int, default=None, help="Optional max utterances.")
    args = parser.parse_args()

    wav_dir = Path(args.wav_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    items = load_ljspeech_metadata(Path(args.metadata))
    if args.limit is not None:
        items = items[: args.limit]

    aligner = CharsiuForcedAligner(device=args.device)
    aligned_count = 0
    skipped = 0

    for utt_id, text in tqdm(items, desc="Aligning"):
        out_path = out_dir / f"{utt_id}.json"
        if out_path.is_file():
            skipped += 1
            continue
        wav_path = wav_dir / f"{utt_id}.wav"
        if not wav_path.is_file():
            continue
        phones = aligner.align_file(wav_path, text)
        if phones:
            save_annotated_lab(phones, out_path)
            aligned_count += 1

    print(f"Aligned {aligned_count} utterances (skipped {skipped} existing) into {out_dir}")


if __name__ == "__main__":
    main()
