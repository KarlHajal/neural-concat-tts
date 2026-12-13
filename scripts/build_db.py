#!/usr/bin/env python3
"""Build a half-phone UnitDatabase or diphone DiphoneDatabase from an aligned speech corpus.

Supports:
  1. CMU ARCTIC (`--format arctic`): Festival `.lab` alignments + `txt.done.data` + wav/wavlm.
  2. Festival diphone (`--format diphone-est`): `.est` diphone index + wavlm `.pt`/`.npy`.
  3. LJSpeech / TextGrid (`--format textgrid`): Praat `.TextGrid` + `metadata.csv` + wav/wavlm.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from neural_concat_tts.frontend.linguistics import TextFrontend
from neural_concat_tts.inventory.acoustics import extract_acoustics
from neural_concat_tts.inventory.alignment import (
    AlignedPhone,
    annotate_aligned_phones,
    parse_festival_diphone_index,
    parse_festival_lab,
    parse_festival_prompts,
    parse_textgrid,
)
from neural_concat_tts.inventory.diphone_db import DiphoneDatabaseBuilder
from neural_concat_tts.inventory.forced_align import load_annotated_lab
from neural_concat_tts.inventory.unit_db import UnitDatabaseBuilder


def _load_feature_file(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        arr = np.asarray(np.load(path), dtype=np.float32)
    else:
        tensor = torch.load(str(path), map_location="cpu", weights_only=False)
        arr = tensor.detach().cpu().numpy().astype(np.float32)
    if arr.ndim == 3:
        arr = arr.squeeze(0)
    return arr


def _find_feature_file(feats_dir: Path, stem: str) -> Path | None:
    for ext in (".pt", ".npy"):
        candidate = feats_dir / f"{stem}{ext}"
        if candidate.is_file():
            return candidate
    return None


def _load_ljspeech_metadata(path: Path) -> dict[str, str]:
    transcripts: dict[str, str] = {}
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        reader = csv.reader(handle, delimiter="|")
        for row in reader:
            if len(row) >= 3:
                transcripts[row[0].strip()] = row[2].strip()
            elif len(row) == 2:
                transcripts[row[0].strip()] = row[1].strip()
    return transcripts


def build_diphone_est(args: argparse.Namespace) -> None:
    entries = parse_festival_diphone_index(args.index)
    feats_dir = Path(args.feats_dir)

    needed_ids = sorted({e.file_id for e in entries.values()})
    features_by_file: dict[str, np.ndarray] = {}
    feat_dim = None
    for fid in needed_ids:
        fpath = _find_feature_file(feats_dir, fid)
        if fpath is None:
            continue
        arr = _load_feature_file(fpath)
        if arr.ndim == 2 and arr.shape[0] > 0:
            features_by_file[fid] = arr
            feat_dim = arr.shape[1]

    if feat_dim is None:
        raise RuntimeError(f"No matching feature files found in {feats_dir}")

    builder = DiphoneDatabaseBuilder(
        feature_dim=feat_dim,
        storage_dtype=args.dtype,
    )
    added = builder.add_from_festival_index(entries, features_by_file)
    out = builder.save(args.output)
    print(f"Built DiphoneDatabase at {out} ({added} diphones)")
    print((out / "meta.json").read_text(encoding="utf-8"))


def build_aligned_corpus(args: argparse.Namespace) -> None:
    align_dir = Path(args.align_dir)
    feats_dir = Path(args.feats_dir)
    wav_dir = Path(args.wav_dir) if args.wav_dir else None

    transcripts: dict[str, str] = {}
    if args.transcripts:
        tpath = Path(args.transcripts)
        if args.format == "arctic":
            transcripts = parse_festival_prompts(tpath)
        else:
            transcripts = _load_ljspeech_metadata(tpath)

    ext_map = {"arctic": ".lab", "textgrid": ".TextGrid", "annotated-json": ".json"}
    ext = ext_map[args.format]
    align_files = sorted(align_dir.glob(f"*{ext}"))
    if not align_files:
        raise FileNotFoundError(f"No {ext} alignment files found in {align_dir}")

    frontend = TextFrontend()
    max_frames = int(round(args.max_hours * 3600.0 / 0.02)) if args.max_hours else None

    if args.db_type == "diphone":
        utterances_for_diphone = []
        feat_dim = None
        total_frames = 0
        for af in align_files:
            stem = af.stem
            fpath = _find_feature_file(feats_dir, stem)
            if fpath is None:
                continue
            feats = _load_feature_file(fpath)
            if feats.ndim != 2 or feats.shape[0] == 0:
                continue
            if args.format == "arctic":
                aligned = parse_festival_lab(af)
            elif args.format == "textgrid":
                aligned = parse_textgrid(af)
            else:
                ann = load_annotated_lab(af)
                aligned = [
                    AlignedPhone(p.phone, p.phone_id, p.stress, p.start_s, p.end_s) for p in ann
                ]
            if not aligned:
                continue
            feat_dim = feats.shape[1]
            utterances_for_diphone.append((feats, aligned))
            total_frames += feats.shape[0]
            if max_frames is not None and total_frames >= max_frames:
                break

        if feat_dim is None:
            raise RuntimeError("No valid utterances found to build diphone database.")
        dbuilder = DiphoneDatabaseBuilder(feature_dim=feat_dim, storage_dtype=args.dtype)
        added = dbuilder.add_from_aligned_corpus(utterances_for_diphone)
        out = dbuilder.save(args.output)
        print(f"Built representative DiphoneDatabase at {out} ({added} diphones)")
        print((out / "meta.json").read_text(encoding="utf-8"))
        return

    builder: UnitDatabaseBuilder | None = None
    total_frames = 0
    indexed_utts = 0

    for af in align_files:
        stem = af.stem
        fpath = _find_feature_file(feats_dir, stem)
        if fpath is None:
            continue
        feats = _load_feature_file(fpath)
        if feats.ndim != 2 or feats.shape[0] == 0:
            continue

        if args.format == "annotated-json":
            annotated = load_annotated_lab(af)
            if not annotated:
                continue
        else:
            aligned = parse_festival_lab(af) if args.format == "arctic" else parse_textgrid(af)
            if not aligned:
                continue
            ref_tokens = frontend.text_to_phones(transcripts[stem]) if stem in transcripts else None
            annotated = annotate_aligned_phones(aligned, reference_tokens=ref_tokens)

        acoustics = None
        if wav_dir is not None:
            wpath = wav_dir / f"{stem}.wav"
            if wpath.is_file():
                wav, sr = sf.read(str(wpath), dtype="float32")
                if wav.ndim == 2:
                    wav = wav.mean(axis=1)
                acoustics = extract_acoustics(wav, sample_rate=sr, num_frames=feats.shape[0])

        if builder is None:
            builder = UnitDatabaseBuilder(
                feature_dim=feats.shape[1],
                storage_dtype=args.dtype,
            )

        builder.add_utterance(stem, feats, annotated, acoustics=acoustics)
        total_frames += feats.shape[0]
        indexed_utts += 1

        if max_frames is not None and total_frames >= max_frames:
            break

    if builder is None:
        raise RuntimeError("No valid aligned utterances with matching feature files were found.")

    out = builder.save(args.output)
    print(f"Indexed {indexed_utts} utterances into {out}")
    print(json.dumps(json.loads((out / "meta.json").read_text(encoding="utf-8")), indent=2)[:800])


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a neural-concat-tts unit database.")
    parser.add_argument(
        "--format",
        choices=("arctic", "textgrid", "annotated-json", "diphone-est"),
        required=True,
        help="Input corpus alignment format.",
    )
    parser.add_argument(
        "--db-type",
        choices=("half_phone", "diphone"),
        default="half_phone",
        help="Output database type (ignored for diphone-est).",
    )
    parser.add_argument("--feats-dir", required=True, help="Directory of WavLM .pt or .npy files.")
    parser.add_argument("--output", required=True, help="Output database directory.")
    parser.add_argument("--align-dir", default=None, help="Directory of .lab or .TextGrid files.")
    parser.add_argument(
        "--wav-dir", default=None, help="Optional WAV directory for F0/energy extraction."
    )
    parser.add_argument(
        "--transcripts", default=None, help="txt.done.data or LJSpeech metadata.csv."
    )
    parser.add_argument(
        "--index", default=None, help="Festival diphone .est index (for diphone-est)."
    )
    parser.add_argument("--max-hours", type=float, default=None, help="Cap indexed audio duration.")
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    args = parser.parse_args()

    if args.format == "diphone-est":
        if not args.index:
            parser.error("--index is required when --format=diphone-est")
        build_diphone_est(args)
    else:
        if not args.align_dir:
            parser.error("--align-dir is required for --format arctic or textgrid")
        build_aligned_corpus(args)


if __name__ == "__main__":
    main()
