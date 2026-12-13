"""Lightweight ConvNeXt + iSTFT (Vocos) neural vocoder for 50 Hz WavLM-Large layer 6 features."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class VocosConfig:
    """Architecture hyperparameters for VocosWavLMGenerator."""

    input_dim: int = 1024
    dim: int = 512
    intermediate_dim: int = 1536
    num_layers: int = 8
    kernel_size: int = 7
    n_fft: int = 1024
    hop_length: int = 320  # 20 ms at 16 kHz = exact WavLM frame hop
    sample_rate: int = 16000


class ConvNeXtBlock(nn.Module):
    """1-D depthwise-separable ConvNeXt block operating at 50 Hz frame rate."""

    def __init__(
        self,
        dim: int,
        intermediate_dim: int,
        kernel_size: int = 7,
        layer_scale_init: float = 0.125,
    ) -> None:
        super().__init__()
        self.dwconv = nn.Conv1d(
            dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim
        )
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, intermediate_dim)
        self.pwconv2 = nn.Linear(intermediate_dim, dim)
        self.gamma = nn.Parameter(layer_scale_init * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x)
        x = x.transpose(1, 2)
        x = self.norm(x)
        x = F.gelu(self.pwconv1(x))
        x = self.pwconv2(x)
        x = x * self.gamma
        x = x.transpose(1, 2)
        return residual + x


class VocosWavLMGenerator(nn.Module):
    """Maps `[B, T, 1024]` WavLM-Large layer 6 features to `[B, T * 320]` 16 kHz audio via iSTFT."""

    def __init__(self, cfg: VocosConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or VocosConfig()
        c = self.cfg

        self.input_conv = nn.Conv1d(c.input_dim, c.dim, kernel_size=3, padding=1)
        self.input_norm = nn.LayerNorm(c.dim, eps=1e-6)
        ls_init = 1.0 / max(c.num_layers, 1)
        self.blocks = nn.ModuleList(
            [
                ConvNeXtBlock(
                    dim=c.dim,
                    intermediate_dim=c.intermediate_dim,
                    kernel_size=c.kernel_size,
                    layer_scale_init=ls_init,
                )
                for _ in range(c.num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(c.dim, eps=1e-6)
        self.head = nn.Linear(c.dim, c.n_fft + 2)
        self.register_buffer("window", torch.hann_window(c.n_fft), persistent=False)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Decode `[B, T, D]` SSL features into `[B, T * hop_length]` waveform."""
        t_len = features.shape[1]
        x = features.transpose(1, 2)
        x = self.input_conv(x)
        x = self.input_norm(x.transpose(1, 2)).transpose(1, 2)
        for blk in self.blocks:
            x = blk(x)
        x = self.final_norm(x.transpose(1, 2))

        spec_out = self.head(x).transpose(1, 2)
        # Pad 1 right frame so centered iSTFT outputs exact T * hop_length samples.
        spec_out = F.pad(spec_out, (0, 1), mode="replicate")

        mag_raw, phase_raw = spec_out.chunk(2, dim=1)
        mag = torch.exp(mag_raw.float().clamp(max=7.0))
        phase = phase_raw.float()
        spec_complex = torch.complex(mag * torch.cos(phase), mag * torch.sin(phase))

        wav = torch.istft(
            spec_complex,
            n_fft=self.cfg.n_fft,
            hop_length=self.cfg.hop_length,
            win_length=self.cfg.n_fft,
            window=self.window.to(dtype=torch.float32),
            center=True,
            length=t_len * self.cfg.hop_length,
        )
        return wav

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class VocosVocoder:
    """Inference wrapper for a trained `VocosWavLMGenerator` checkpoint."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str | torch.device | None = None,
    ) -> None:
        self.device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if device is None
            else torch.device(device)
        )
        ckpt = torch.load(str(checkpoint_path), map_location=self.device, weights_only=False)
        cfg = VocosConfig(**ckpt["config"])
        self.cfg = cfg
        self.sample_rate: int = cfg.sample_rate
        self.generator = VocosWavLMGenerator(cfg).to(self.device)
        self.generator.load_state_dict(ckpt["generator"])
        self.generator.eval()

    @torch.inference_mode()
    def __call__(self, features: np.ndarray | torch.Tensor) -> np.ndarray:
        """Decode `[T, 1024]` SSL features into a 1-D float32 16 kHz waveform."""
        x = torch.as_tensor(features, dtype=torch.float32, device=self.device)
        if x.ndim == 2:
            x = x.unsqueeze(0)
        if x.shape[1] == 0:
            return np.zeros(0, dtype=np.float32)
        wav = self.generator(x)
        return wav.squeeze(0).detach().cpu().numpy().astype(np.float32)

    @staticmethod
    def save_checkpoint(
        generator: VocosWavLMGenerator,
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
                "vocoder_type": "vocos",
                "config": asdict(generator.cfg),
                "step": step,
                "generator": sd,
            },
            str(out),
        )
        return out
