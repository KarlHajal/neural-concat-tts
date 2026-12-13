"""Frame-aligned acoustic features (log-F0, voicing, log-RMS energy) for join costs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AcousticContour:
    """50 Hz acoustic side features aligned with WavLM frames."""

    log_f0: np.ndarray  # float32 [T], 0.0 on unvoiced frames
    voiced: np.ndarray  # int8 [T], 1 if voiced else 0
    log_energy: np.ndarray  # float32 [T], log RMS energy


def extract_acoustics(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    num_frames: int | None = None,
    hop_s: float = 0.02,
    win_s: float = 0.04,
    fmin_hz: float = 65.0,
    fmax_hz: float = 450.0,
) -> AcousticContour:
    """Extract frame-level log-F0, voicing, and log-RMS energy aligned to SSL frames.

    Uses a lightweight NumPy normalized autocorrelation pitch estimator so database
    indexing works without optional DSP dependencies.
    """
    wav = np.asarray(waveform, dtype=np.float32).reshape(-1)
    hop = max(int(round(hop_s * sample_rate)), 1)
    win = max(int(round(win_s * sample_rate)), hop)

    if num_frames is None:
        num_frames = max(int(np.floor(len(wav) / hop)), 1)

    # Pad symmetrically so frame centers match WavLM's 20 ms stride.
    pad_left = win // 2
    needed_len = (num_frames - 1) * hop + win
    pad_right = max(needed_len - len(wav) - pad_left, 0)
    padded = np.pad(wav, (pad_left, pad_right), mode="constant")

    # Vectorized framing: [T, win].
    starts = np.arange(num_frames, dtype=np.int64) * hop
    idx = starts[:, None] + np.arange(win, dtype=np.int64)[None, :]
    frames = padded[idx]

    # RMS energy per frame.
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-10).astype(np.float32)
    log_energy = np.log(rms + 1e-6).astype(np.float32)

    # Normalized autocorrelation pitch detection via FFT.
    min_lag = max(int(sample_rate / fmax_hz), 2)
    max_lag = min(int(sample_rate / fmin_hz), win - 2)

    centered = frames - frames.mean(axis=1, keepdims=True)
    n_fft = 1 << int(np.ceil(np.log2(2 * win)))
    spec = np.fft.rfft(centered, n=n_fft, axis=1)
    acf = np.fft.irfft(spec * np.conj(spec), n=n_fft, axis=1)[:, :win]
    zero_lag = acf[:, 0:1] + 1e-10
    nacf = acf / zero_lag

    search = nacf[:, min_lag : max_lag + 1]
    best_rel = np.argmax(search, axis=1)
    best_corr = search[np.arange(num_frames), best_rel]
    best_lag = best_rel + min_lag

    # Require sufficient periodicity and energy above -26 dB of utterance peak.
    energy_floor = max(float(np.percentile(rms, 95)) * 0.05, 1e-4)
    voiced_mask = (best_corr >= 0.45) & (rms > energy_floor)

    f0 = np.where(voiced_mask, sample_rate / np.maximum(best_lag, 1), 0.0).astype(np.float32)
    log_f0 = np.where(voiced_mask, np.log(np.maximum(f0, 1.0)), 0.0).astype(np.float32)
    voiced = voiced_mask.astype(np.int8)

    return AcousticContour(log_f0=log_f0, voiced=voiced, log_energy=log_energy)
