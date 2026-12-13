#!/usr/bin/env python3
"""Benchmark pure-CPU real-time factor and per-stage latency."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from neural_concat_tts import NeuralConcatSynthesizer


def load_sentences(path: Path, limit: int | None = None) -> list[tuple[str, str]]:
    """Load `(utt_id, text)` pairs from a CSV (`text` column) or line-delimited text file."""
    rows: list[tuple[str, str]] = []
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for idx, row in enumerate(reader):
                text = (row.get("text") or row.get("sentence") or "").strip()
                if not text:
                    continue
                uid = (row.get("id") or row.get("utt_id") or f"utt_{idx:04d}").strip()
                rows.append((uid, text))
    else:
        for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            text = line.strip()
            if text:
                rows.append((f"utt_{idx:04d}", text))
    return rows[:limit] if limit is not None else rows


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU RTF benchmark for NC-TTS.")
    parser.add_argument("--db", required=True)
    parser.add_argument("--sentences", required=True)
    parser.add_argument("--vocoder-checkpoint", default=None)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--pool-frames", type=int, default=50000)
    args = parser.parse_args()

    sentences = load_sentences(Path(args.sentences), limit=args.limit)
    synth = NeuralConcatSynthesizer.from_database(
        db_dir=args.db,
        vocoder_checkpoint=args.vocoder_checkpoint,
        device="cpu",
    )
    self_pool = synth.db.sample_frame_pool(max_frames=args.pool_frames)

    synth.synthesize_detailed(sentences[0][1], target_speaker_feats=self_pool, use_knn_vc=True)

    for label, use_vc, ctx_w in (
        ("cpu_no_vc", False, 1),
        ("cpu_knnvc_w1", True, 1),
        ("cpu_knnvc_w3", True, 3),
    ):
        totals: dict[str, float] = {}
        dur_sum = 0.0
        for _, text in sentences:
            out = synth.synthesize_detailed(
                text,
                target_speaker_feats=self_pool,
                use_knn_vc=use_vc,
                context_window=ctx_w,
            )
            dur_sum += out.duration_s
            for k, v in out.timings_s.items():
                totals[k] = totals.get(k, 0.0) + v

        report = {
            "mode": label,
            "n_utts": len(sentences),
            "total_audio_s": round(dur_sum, 2),
            "overall_rtf": round(totals["total"] / max(dur_sum, 1e-6), 4),
            "stage_rtf": {k: round(v / max(dur_sum, 1e-6), 4) for k, v in totals.items()},
        }
        print(json.dumps(report))


if __name__ == "__main__":
    main()
