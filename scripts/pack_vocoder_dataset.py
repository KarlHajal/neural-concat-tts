#!/usr/bin/env python3
"""Pack LibriSpeech-train-clean-100 (wavlm/*.pt + wavs/*.wav) into fast contiguous arrays.

Writes:
  - frames_int8.npy:   [N_frames, 1024] int8 (per-frame symmetric quantization, >0.9995 cosine)
  - frame_scales.npy:  [N_frames] float16
  - audio_int16.npy:   [N_frames * 320] int16
  - index.npz:         per-utterance (spk_id, frame_start, frame_end)

Total size for 100 h is ~30 GB, allowing zero-IO training at 60-100 steps/s on H100.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from tqdm import tqdm


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pack WavLM + WAV dataset for fast vocoder training."
    )
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--hop-length", type=int, default=320)
    parser.add_argument("--max-utts-per-spk", type=int, default=None)
    args = parser.parse_args()

    data_root = Path(args.data_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs: list[tuple[int, Path, Path]] = []
    spk_dirs = sorted([d for d in data_root.iterdir() if d.is_dir()])
    spk_id = 0
    for sd in spk_dirs:
        wlm_dir = sd / "wavlm"
        wav_dir = sd / "wavs"
        if not wlm_dir.is_dir() or not wav_dir.is_dir():
            continue
        pts = sorted(wlm_dir.glob("*.pt"))
        if args.max_utts_per_spk is not None:
            pts = pts[: args.max_utts_per_spk]
        added = 0
        for pt in pts:
            wav = wav_dir / f"{pt.stem}.wav"
            if wav.is_file():
                pairs.append((spk_id, pt, wav))
                added += 1
        if added > 0:
            spk_id += 1

    print(f"Found {len(pairs)} utterances across {spk_id} speakers")

    # First pass: read headers / compute exact frame counts to preallocate memmaps.
    hop = args.hop_length
    valid_records: list[tuple[int, Path, Path, int]] = []
    total_frames = 0
    feat_dim = 1024

    for sid, pt, wav in tqdm(pairs, desc="Pass 1 (sizing)"):
        info = sf.info(str(wav))
        wav_frames = info.frames // hop
        if wav_frames < 16:
            continue
        x = torch.load(str(pt), map_location="cpu", weights_only=False)
        if x.ndim == 3:
            x = x.squeeze(0)
        n_f = min(int(x.shape[0]), wav_frames)
        if n_f < 16:
            continue
        feat_dim = int(x.shape[1])
        valid_records.append((sid, pt, wav, n_f))
        total_frames += n_f

    print(
        f"Packing {len(valid_records)} valid utterances ({total_frames * 0.02 / 3600:.2f} hours)..."
    )

    frames_mm = np.lib.format.open_memmap(
        out_dir / "frames_int8.npy", mode="w+", dtype=np.int8, shape=(total_frames, feat_dim)
    )
    scales_mm = np.lib.format.open_memmap(
        out_dir / "frame_scales.npy", mode="w+", dtype=np.float16, shape=(total_frames,)
    )
    audio_mm = np.lib.format.open_memmap(
        out_dir / "audio_int16.npy", mode="w+", dtype=np.int16, shape=(total_frames * hop,)
    )

    utt_spk = np.empty(len(valid_records), dtype=np.int32)
    utt_start = np.empty(len(valid_records), dtype=np.int64)
    utt_end = np.empty(len(valid_records), dtype=np.int64)

    cursor = 0
    for i, (sid, pt, wav, n_f) in enumerate(tqdm(valid_records, desc="Pass 2 (packing)")):
        x = torch.load(str(pt), map_location="cpu", weights_only=False)
        if x.ndim == 3:
            x = x.squeeze(0)
        f32 = x[:n_f].float().numpy()
        scales = np.maximum(np.max(np.abs(f32), axis=-1), 1e-8) / 127.0
        q = np.clip(np.round(f32 / scales[:, None]), -127, 127).astype(np.int8)

        w_np, _ = sf.read(str(wav), dtype="int16")
        if w_np.ndim == 2:
            w_np = w_np[:, 0]
        w_np = w_np[: n_f * hop]

        frames_mm[cursor : cursor + n_f] = q
        scales_mm[cursor : cursor + n_f] = scales.astype(np.float16)
        audio_mm[cursor * hop : (cursor + n_f) * hop] = w_np

        utt_spk[i] = sid
        utt_start[i] = cursor
        utt_end[i] = cursor + n_f
        cursor += n_f

    frames_mm.flush()
    scales_mm.flush()
    audio_mm.flush()
    np.savez(
        out_dir / "index.npz",
        utt_spk=utt_spk,
        utt_start=utt_start,
        utt_end=utt_end,
        hop_length=np.int32(hop),
    )
    (out_dir / ".packed_ok").write_text("ok\n", encoding="utf-8")
    print(f"Packed dataset written to {out_dir}")


if __name__ == "__main__":
    main()
