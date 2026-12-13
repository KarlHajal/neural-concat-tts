"""HiFi-GAN (V1 and V2) neural vocoder wrapper for 50 Hz SSL features."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from neural_concat_tts.vocoder._hifigan_arch.models import Generator as HiFiGANGenerator
from neural_concat_tts.vocoder._hifigan_arch.utils import AttrDict

HIFIGAN_PREMATCH_URL = (
    "https://github.com/bshall/knn-vc/releases/download/v0.1/prematch_g_02500000.pt"
)
_DEFAULT_CONFIG = Path(__file__).parent / "_hifigan_arch" / "config_v1_wavlm.json"


def hifigan_v2_config(input_dim: int = 1024, initial_channel: int = 128) -> dict:
    """Return a compact HiFi-GAN V2 config (~1.13M params at ch=128, 20 ms hop at 16 kHz)."""
    return {
        "resblock": "1",
        "upsample_rates": [10, 8, 2, 2],
        "upsample_kernel_sizes": [20, 16, 4, 4],
        "upsample_initial_channel": int(initial_channel),
        "resblock_kernel_sizes": [3, 7, 11],
        "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
        "hubert_dim": int(input_dim),
        "hifi_dim": int(initial_channel),
        "sampling_rate": 16000,
    }


class HiFiGANVocoder:
    """Synthesizes 16 kHz waveforms from `[T, D]` SSL features using HiFi-GAN V1 or V2."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        config_path: str | Path | None = None,
        device: str | torch.device | None = None,
        input_instance_norm: bool | None = None,
    ) -> None:
        self.device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if device is None
            else torch.device(device)
        )

        if checkpoint_path is not None:
            ckpt_p = Path(checkpoint_path)
            state = torch.load(str(ckpt_p), map_location=self.device, weights_only=False)
        else:
            ckpt_p = None
            state = torch.hub.load_state_dict_from_url(
                HIFIGAN_PREMATCH_URL, map_location=self.device, progress=True
            )

        # Auto-resolve config: explicit > embedded ckpt config > sibling config.json > V1 default.
        if config_path is not None:
            cfg_dict = json.loads(Path(config_path).read_text(encoding="utf-8"))
        elif isinstance(state, dict) and isinstance(state.get("config"), dict):
            cfg_dict = state["config"]
        elif ckpt_p is not None and (ckpt_p.parent / "config.json").is_file():
            cfg_dict = json.loads((ckpt_p.parent / "config.json").read_text(encoding="utf-8"))
        else:
            cfg_dict = json.loads(_DEFAULT_CONFIG.read_text(encoding="utf-8"))

        self.h = AttrDict(cfg_dict)
        self.sample_rate: int = int(cfg_dict.get("sampling_rate", 16000))
        self.input_instance_norm: bool = (
            bool(cfg_dict.get("input_instance_norm", False))
            if input_instance_norm is None
            else bool(input_instance_norm)
        )
        self.generator = HiFiGANGenerator(self.h).to(self.device)
        self.generator.load_state_dict(state["generator"])
        self.generator.eval()
        self.generator.remove_weight_norm()

    @torch.inference_mode()
    def __call__(self, features: np.ndarray | torch.Tensor) -> np.ndarray:
        """Decode `[T, D]` SSL features into a 1-D float32 16 kHz waveform."""
        x = torch.as_tensor(features, dtype=torch.float32, device=self.device)
        if x.ndim == 2:
            x = x.unsqueeze(0)
        if x.shape[1] == 0:
            return np.zeros(0, dtype=np.float32)
        if self.input_instance_norm:
            x = F.instance_norm(x.transpose(1, 2)).transpose(1, 2)
        wav = self.generator(x)
        return np.clip(wav.squeeze().detach().cpu().numpy(), -1.0, 1.0).astype(np.float32)

    @staticmethod
    def save_checkpoint(
        generator: HiFiGANGenerator,
        cfg_dict: dict,
        path: str | Path,
        step: int = 0,
        half_precision: bool = False,
    ) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        sd = {
            k: (v.detach().cpu().half() if half_precision else v.detach().cpu().float())
            for k, v in generator.state_dict().items()
        }
        torch.save(
            {
                "vocoder_type": "hifigan",
                "config": cfg_dict,
                "step": step,
                "generator": sd,
            },
            str(out),
        )
        return out
