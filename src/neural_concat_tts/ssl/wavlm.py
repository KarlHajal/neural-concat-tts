"""WavLM-Large SSL feature extractor (offline indexing and target-speaker enrollment)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

from neural_concat_tts.ssl._wavlm_arch.WavLM import WavLMConfig, WavLMModel

WAVLM_LARGE_URL = "https://github.com/bshall/knn-vc/releases/download/v0.1/WavLM-Large.pt"


class WavLMExtractor:
    """Extracts 50 Hz WavLM-Large layer 6 representations from 16 kHz audio.

    Not required during text-to-SSL inference when using pre-indexed unit databases
    and pre-extracted target speaker pools.
    """

    sample_rate: int = 16000
    frame_hop_s: float = 0.02
    default_layer: int = 6

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        self.device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if device is None
            else torch.device(device)
        )
        if checkpoint_path is not None:
            ckpt = torch.load(str(checkpoint_path), map_location=self.device, weights_only=False)
        else:
            ckpt = torch.hub.load_state_dict_from_url(
                WAVLM_LARGE_URL, map_location=self.device, progress=True
            )

        cfg = WavLMConfig(ckpt["cfg"])
        self.model = WavLMModel(cfg)
        self.model.load_state_dict(ckpt["model"])
        self.model = self.model.to(self.device).eval()

    @torch.inference_mode()
    def extract_from_array(
        self,
        waveform: np.ndarray | torch.Tensor,
        sample_rate: int = 16000,
        output_layer: int | None = None,
    ) -> np.ndarray:
        """Extract `[T, 1024]` float32 WavLM features from a mono waveform array."""
        wav = torch.as_tensor(waveform, dtype=torch.float32)
        if wav.ndim == 2:
            wav = wav.mean(dim=-1 if wav.shape[-1] <= 2 else 0)
        wav = wav.reshape(1, -1).to(self.device)
        if sample_rate != self.sample_rate:
            wav = torchaudio.functional.resample(wav, sample_rate, self.sample_rate)

        layer = self.default_layer if output_layer is None else int(output_layer)
        feats = self.model.extract_features(wav, output_layer=layer, ret_layer_results=False)[0]
        return feats.squeeze(0).cpu().numpy().astype(np.float32)

    def extract_from_file(
        self,
        audio_path: str | Path,
        output_layer: int | None = None,
    ) -> np.ndarray:
        """Load an audio file and extract `[T, 1024]` float32 WavLM features."""
        wav, sr = sf.read(str(audio_path), dtype="float32")
        return self.extract_from_array(wav, sample_rate=sr, output_layer=output_layer)
