#!/usr/bin/env python3
"""Objective TTS evaluation: UTMOS, Whisper-Large-v3 WER/CER, and ECAPA2 SECS."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from jiwer import cer, process_words
from tqdm import tqdm
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from neural_concat_tts.frontend.normalize import normalize_text


def clean_for_asr(text: str) -> str:
    """Normalize text for WER/CER comparison (lowercase, numbers expanded, punctuation stripped)."""
    norm = normalize_text(text).lower()
    norm = re.sub(r"[^a-z0-9'\s]", " ", norm)
    # Strip stray leading/trailing single quotes while keeping contractions (e.g. "don't").
    tokens = [tok.strip("'") for tok in norm.split()]
    return " ".join(tok for tok in tokens if tok)


@torch.inference_mode()
def score_utmos(audio_paths: list[str], device: str) -> list[float]:
    predictor = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).to(
        device
    )
    predictor.eval()
    scores: list[float] = []
    for path in tqdm(audio_paths, desc="UTMOS"):
        wav, sr = librosa.load(path, sr=None, mono=True)
        tensor = torch.from_numpy(wav).unsqueeze(0).to(device)
        scores.append(float(predictor(tensor, sr).item()))
    return scores


@torch.inference_mode()
def score_whisper(
    audio_paths: list[str],
    references: list[str],
    device: str,
    model_name: str = "openai/whisper-large-v3",
) -> tuple[list[str], list[float], list[float], list[int], list[int]]:
    processor = WhisperProcessor.from_pretrained(model_name)
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    model = WhisperForConditionalGeneration.from_pretrained(model_name, torch_dtype=dtype).to(
        device
    )
    model.eval()

    hyps: list[str] = []
    wers: list[float] = []
    cers: list[float] = []
    word_errors: list[int] = []
    ref_word_counts: list[int] = []

    for path, ref_raw in tqdm(zip(audio_paths, references), total=len(audio_paths), desc="Whisper"):
        wav, sr = librosa.load(path, sr=16000, mono=True)
        inputs = processor(wav, sampling_rate=sr, return_tensors="pt").input_features.to(
            device, dtype=dtype
        )
        pred_ids = model.generate(inputs, language="english", task="transcribe")
        hyp_raw = processor.batch_decode(pred_ids, skip_special_tokens=True)[0]

        ref = clean_for_asr(ref_raw)
        hyp = clean_for_asr(hyp_raw)
        hyps.append(hyp)

        m = process_words(ref, hyp)
        errs = int(m.insertions + m.deletions + m.substitutions)
        n_ref = max(int(m.hits + m.substitutions + m.deletions), 1)
        word_errors.append(errs)
        ref_word_counts.append(n_ref)
        wers.append(100.0 * errs / n_ref)
        cers.append(100.0 * float(cer(ref, hyp)))

    return hyps, wers, cers, word_errors, ref_word_counts


@torch.inference_mode()
def score_ecapa2(
    df: pd.DataFrame,
    ref_dirs: dict[str, str],
    device: str,
    max_ref_wavs: int = 200,
) -> list[float]:
    model_file = hf_hub_download(repo_id="Jenthe/ECAPA2", filename="ecapa2.pt")
    ecapa2 = torch.jit.load(model_file, map_location=device)
    sim_fn = torch.nn.CosineSimilarity(dim=-1, eps=1e-6)

    def _embed(wav_path: str) -> torch.Tensor:
        wav, _ = librosa.load(wav_path, sr=16000, mono=True)
        x = torch.from_numpy(wav).unsqueeze(0).to(device)
        with torch.jit.optimized_execution(False):
            return ecapa2(x).cpu().detach()

    mean_embs: dict[str, torch.Tensor] = {}
    for spk_id, ref_dir in ref_dirs.items():
        wavs = sorted(
            [
                p
                for p in Path(ref_dir).rglob("*")
                if p.is_file() and p.suffix.lower() in (".wav", ".flac")
            ]
        )[:max_ref_wavs]
        if not wavs:
            raise FileNotFoundError(f"No reference WAVs found for {spk_id} in {ref_dir}")
        embs = torch.stack([_embed(str(w)) for w in tqdm(wavs, desc=f"ECAPA2 ref {spk_id}")])
        mean_embs[spk_id] = embs.mean(dim=0)

    scores: list[float] = []
    for row in tqdm(df.itertuples(index=False), total=len(df), desc="ECAPA2 score"):
        spk = str(row.speaker_id)
        if spk not in mean_embs:
            scores.append(float("nan"))
            continue
        emb = _embed(str(row.audio_path))
        scores.append(float(sim_fn(mean_embs[spk], emb).item()))
    return scores


def _ci95(values: np.ndarray) -> float:
    clean = values[~np.isnan(values)]
    if len(clean) <= 1:
        return 0.0
    return float(1.96 * np.std(clean, ddof=1) / np.sqrt(len(clean)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate synthesized speech with UTMOS/WER/SECS.")
    parser.add_argument("--metadata", nargs="+", required=True, help="One or more metadata CSVs.")
    parser.add_argument("--output-dir", required=True, help="Directory for per-utt & summary CSVs.")
    parser.add_argument(
        "--ref-speaker-dir",
        action="append",
        default=[],
        help="Mapping `speaker_id=/path/to/ref/wavs` for ECAPA2 SECS (repeatable).",
    )
    parser.add_argument(
        "--libri-ref-root",
        default=None,
        help="Root directory of `<speaker_id>/wavs/` (or `/wav/`) for multi-speaker SECS.",
    )
    parser.add_argument("--whisper-model", default="openai/whisper-large-v3")
    parser.add_argument("--skip-utmos", action="store_true")
    parser.add_argument("--skip-asr", action="store_true")
    parser.add_argument("--skip-secs", action="store_true")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = [pd.read_csv(p) for p in args.metadata]
    df = pd.concat(frames, ignore_index=True)

    ref_dirs: dict[str, str] = {}
    for item in args.ref_speaker_dir:
        spk, path = item.split("=", 1)
        ref_dirs[spk.strip()] = path.strip()
    if args.libri_ref_root:
        needed_spks = set(df["speaker_id"].astype(str).unique())
        for spk_dir in sorted(Path(args.libri_ref_root).iterdir()):
            if not spk_dir.is_dir() or spk_dir.name not in needed_spks:
                continue
            found = None
            for sub in ("wavs", "wav"):
                if (spk_dir / sub).is_dir():
                    found = str(spk_dir / sub)
                    break
            ref_dirs[spk_dir.name] = found or str(spk_dir)

    if not args.skip_utmos:
        df["utmos"] = score_utmos(df["audio_path"].tolist(), device=device)

    if not args.skip_asr:
        hyps, wers, cers, errs, n_refs = score_whisper(
            df["audio_path"].tolist(),
            df["text"].tolist(),
            device=device,
            model_name=args.whisper_model,
        )
        df["whisper_hyp"] = hyps
        df["wer"] = wers
        df["cer"] = cers
        df["word_errors"] = errs
        df["ref_words"] = n_refs

    if not args.skip_secs and ref_dirs:
        df["secs"] = score_ecapa2(df, ref_dirs=ref_dirs, device=device)

    per_utt_path = out_dir / "per_utterance_metrics.csv"
    df.to_csv(per_utt_path, index=False)

    summary_rows: list[dict] = []
    for system, grp in df.groupby("system", sort=False):
        row: dict = {
            "system": system,
            "n_utts": int(len(grp)),
            "mean_rtf": round(float(grp["rtf"].mean()), 5) if "rtf" in grp else np.nan,
            "contiguous_ratio": (
                round(float(grp["contiguous_ratio"].mean()), 4)
                if "contiguous_ratio" in grp
                else np.nan
            ),
            "mean_joins": round(float(grp["num_joins"].mean()), 2)
            if "num_joins" in grp
            else np.nan,
        }
        if "utmos" in grp:
            row["utmos_mean"] = round(float(grp["utmos"].mean()), 3)
            row["utmos_ci95"] = round(_ci95(grp["utmos"].to_numpy(dtype=float)), 3)
        if "word_errors" in grp:
            global_wer = (
                100.0 * float(grp["word_errors"].sum()) / max(float(grp["ref_words"].sum()), 1.0)
            )
            row["wer_global"] = round(global_wer, 2)
            row["wer_ci95"] = round(_ci95(grp["wer"].to_numpy(dtype=float)), 2)
            row["cer_mean"] = round(float(grp["cer"].mean()), 2)
        if "secs" in grp:
            row["secs_mean"] = round(float(grp["secs"].mean()), 3)
            row["secs_ci95"] = round(_ci95(grp["secs"].to_numpy(dtype=float)), 3)
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = out_dir / "summary_metrics.csv"
    summary_df.to_csv(summary_csv, index=False)
    print(summary_df.to_string(index=False))
    (out_dir / "summary_metrics.json").write_text(
        json.dumps(summary_rows, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
