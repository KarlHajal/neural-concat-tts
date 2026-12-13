"""Command-line interface for neural-concat-tts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from neural_concat_tts.inventory.diphone_db import DiphoneDatabase
from neural_concat_tts.inventory.unit_db import UnitDatabase
from neural_concat_tts.selection.prosody import ProsodyPredictor
from neural_concat_tts.synthesizer import NeuralConcatSynthesizer
from neural_concat_tts.types import SelectionResult


def _cmd_info(args: argparse.Namespace) -> None:
    db_path = Path(args.db)
    meta = json.loads((db_path / "meta.json").read_text(encoding="utf-8"))
    db = DiphoneDatabase(db_path) if meta.get("db_type") == "diphone" else UnitDatabase(db_path)
    print(json.dumps(db.summary(), indent=2))


def _cmd_quantize(args: argparse.Namespace) -> None:
    db = UnitDatabase(args.db)
    if args.pq is not None:
        out, mean_cos = db.export_pq(
            args.output,
            num_subquantizers=args.pq,
            use_opq=not args.no_opq,
            normalize_norms=not args.no_norm_preserve,
        )
        qdb = UnitDatabase(out)
        print(
            json.dumps(
                {
                    "input": db.summary(),
                    "quantized": qdb.summary(),
                    "mean_cosine_sim": round(mean_cos, 5),
                },
                indent=2,
            )
        )
    else:
        out = db.export_quantized(args.output)
        qdb = UnitDatabase(out)
        print(json.dumps({"input": db.summary(), "quantized": qdb.summary()}, indent=2))


def _cmd_train_prosody(args: argparse.Namespace) -> None:
    db = UnitDatabase(args.db)
    predictor = ProsodyPredictor.train_from_database(
        db, epochs=args.epochs, batch_size=args.batch_size, device=args.device
    )
    out_path = Path(args.output) if args.output else Path(args.db) / "prosody_predictor.pt"
    saved = predictor.save(out_path)
    size_kb = round(saved.stat().st_size / 1024.0, 1)
    print(json.dumps({"prosody_checkpoint": str(saved), "size_kb": size_kb}, indent=2))


def _cmd_synth(args: argparse.Namespace) -> None:
    synth = NeuralConcatSynthesizer.from_database(
        db_dir=args.db,
        vocoder_checkpoint=args.vocoder_checkpoint,
        config_path=args.config,
        use_prosody=not args.no_prosody,
        device=args.device,
    )
    out = synth.synthesize_detailed(
        text=args.text,
        target_speaker_feats=args.target_speaker,
        target_speaker_audio=args.target_audio,
        use_knn_vc=not args.no_knn_vc,
        topk=args.topk,
        context_window=args.context_window,
        interpolation_rate=args.interpolation_rate,
        save_path=args.output,
    )
    stats: dict = {
        "output": args.output,
        "duration_s": round(out.duration_s, 3),
        "rtf": round(out.rtf, 4),
        "timings_s": {k: round(v, 4) for k, v in out.timings_s.items()},
    }
    if isinstance(out.selection, SelectionResult):
        stats["num_units"] = len(out.selection.units)
        stats["num_joins"] = out.selection.num_joins
        stats["contiguous_ratio"] = round(out.selection.contiguous_ratio, 3)
        stats["backoff_count"] = out.selection.backoff_count
    else:
        stats["num_diphones"] = len(out.selection.diphone_keys)
        stats["backoff_count"] = out.selection.backoff_count
    print(json.dumps(stats, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="neural-concat-tts",
        description="Concatenative TTS in neural SSL representation space.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Print unit database summary statistics.")
    p_info.add_argument("--db", required=True, help="Path to UnitDatabase or DiphoneDatabase dir.")
    p_info.set_defaults(func=_cmd_info)

    p_quant = sub.add_parser(
        "quantize", help="Export an INT8 or FAISS OPQ+PQ compressed copy of a UnitDatabase."
    )
    p_quant.add_argument("--db", required=True, help="Input UnitDatabase directory.")
    p_quant.add_argument("--output", required=True, help="Output UnitDatabase directory.")
    p_quant.add_argument(
        "--pq",
        type=int,
        default=None,
        help="Optional Product Quantization subquantizers M (e.g. 64, 128, 256). Default: INT8.",
    )
    p_quant.add_argument(
        "--no-opq", action="store_true", help="Disable OPQ orthogonal rotation before PQ."
    )
    p_quant.add_argument(
        "--no-norm-preserve",
        action="store_true",
        help="Disable per-frame L2 norm preservation in PQ.",
    )
    p_quant.set_defaults(func=_cmd_quantize)

    p_pros = sub.add_parser(
        "train-prosody", help="Train a ~75 KB prosody target predictor from a UnitDatabase."
    )
    p_pros.add_argument("--db", required=True, help="Input UnitDatabase directory.")
    p_pros.add_argument(
        "--output", default=None, help="Output .pt path (defaults to <db>/prosody_predictor.pt)."
    )
    p_pros.add_argument("--epochs", type=int, default=12)
    p_pros.add_argument("--batch-size", type=int, default=1024)
    p_pros.add_argument("--device", default=None)
    p_pros.set_defaults(func=_cmd_train_prosody)

    p_synth = sub.add_parser("synth", help="Synthesize speech from text.")
    p_synth.add_argument("--db", required=True, help="Path to UnitDatabase or DiphoneDatabase dir.")
    p_synth.add_argument("--text", required=True, help="Input English text.")
    p_synth.add_argument("--output", required=True, help="Output WAV file path.")
    p_synth.add_argument(
        "--target-speaker", default=None, help="Target speaker WavLM feats dir/file."
    )
    p_synth.add_argument(
        "--target-audio", default=None, help="Target speaker WAV/FLAC for zero-shot enrollment."
    )
    p_synth.add_argument(
        "--vocoder-checkpoint", default=None, help="Local HiFi-GAN checkpoint path."
    )
    p_synth.add_argument("--config", default=None, help="Optional YAML config path.")
    p_synth.add_argument("--no-knn-vc", action="store_true", help="Disable kNN-VC stage.")
    p_synth.add_argument(
        "--no-prosody", action="store_true", help="Disable prosody target predictor."
    )
    p_synth.add_argument("--topk", type=int, default=4, help="kNN-VC neighbors (default: 4).")
    p_synth.add_argument(
        "--context-window", type=int, default=1, help="kNN-VC context window (odd)."
    )
    p_synth.add_argument(
        "--interpolation-rate", type=float, default=1.0, help="Voice morphing rate."
    )
    p_synth.add_argument("--device", default=None, help="Torch device (cpu or cuda).")
    p_synth.set_defaults(func=_cmd_synth)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
