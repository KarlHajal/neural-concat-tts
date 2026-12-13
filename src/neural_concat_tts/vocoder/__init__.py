"""Neural vocoders mapping SSL features to waveforms."""

from pathlib import Path

import torch

from neural_concat_tts.vocoder.hifigan import (
    HIFIGAN_PREMATCH_URL,
    HiFiGANVocoder,
    hifigan_v2_config,
)
from neural_concat_tts.vocoder.vocos import VocosConfig, VocosVocoder, VocosWavLMGenerator


def load_vocoder(
    checkpoint_path: str | Path | None = None,
    device: str | torch.device | None = None,
) -> HiFiGANVocoder | VocosVocoder:
    """Auto-detect and load either a `VocosVocoder` or `HiFiGANVocoder` checkpoint."""
    if checkpoint_path is None:
        return HiFiGANVocoder(checkpoint_path=None, device=device)

    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and ckpt.get("vocoder_type") == "vocos":
        return VocosVocoder(checkpoint_path=checkpoint_path, device=device)
    return HiFiGANVocoder(checkpoint_path=checkpoint_path, device=device)


__all__ = [
    "HIFIGAN_PREMATCH_URL",
    "HiFiGANVocoder",
    "VocosConfig",
    "VocosVocoder",
    "VocosWavLMGenerator",
    "hifigan_v2_config",
    "load_vocoder",
]
