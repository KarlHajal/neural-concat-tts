#!/usr/bin/env python3
"""Train a lightweight Vocos (ConvNeXt + iSTFT) vocoder for WavLM-Large layer 6 features.

Loads a RAM-backed packed dataset (`scripts/pack_vocoder_dataset.py`) with GPU-accelerated
same-speaker kNN-4 pre-matching augmentation, balanced MPD+MRD hinge and feature-matching losses
(matching Siuzdak, ICLR 2024), multi-scale magnitude mel L1 loss, and EMA generator weights.
"""

from __future__ import annotations

import argparse
import copy
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torch.nn.utils import weight_norm

from neural_concat_tts.vocoder.vocos import VocosConfig, VocosVocoder, VocosWavLMGenerator


class PeriodDiscriminator(nn.Module):
    def __init__(self, period: int) -> None:
        super().__init__()
        self.period = period
        channels = [1, 32, 128, 512, 1024, 1024]
        self.convs = nn.ModuleList(
            [
                weight_norm(
                    nn.Conv2d(
                        channels[i],
                        channels[i + 1],
                        kernel_size=(5, 1),
                        stride=(3 if i < 4 else 1, 1),
                        padding=(2, 0),
                    )
                )
                for i in range(len(channels) - 1)
            ]
        )
        self.post = weight_norm(nn.Conv2d(1024, 1, kernel_size=(3, 1), padding=(1, 0)))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        b, c, t = x.shape
        if t % self.period != 0:
            pad = self.period - (t % self.period)
            x = F.pad(x, (0, pad), mode="reflect")
            t += pad
        x = x.view(b, c, t // self.period, self.period)

        fmap: list[torch.Tensor] = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            fmap.append(x)
        x = self.post(x)
        fmap.append(x)
        return x.flatten(1, -1), fmap


class MultiPeriodDiscriminator(nn.Module):
    def __init__(self, periods: tuple[int, ...] = (2, 3, 5, 7, 11)) -> None:
        super().__init__()
        self.discriminators = nn.ModuleList([PeriodDiscriminator(p) for p in periods])

    def forward(self, y_real: torch.Tensor, y_fake: torch.Tensor):
        r_outs, f_outs, r_fmaps, f_fmaps = [], [], [], []
        for d in self.discriminators:
            ro, rf = d(y_real)
            fo, ff = d(y_fake)
            r_outs.append(ro)
            f_outs.append(fo)
            r_fmaps.append(rf)
            f_fmaps.append(ff)
        return r_outs, f_outs, r_fmaps, f_fmaps


class ResolutionDiscriminator(nn.Module):
    def __init__(self, n_fft: int, hop_length: int, win_length: int) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.register_buffer("window", torch.hann_window(win_length), persistent=False)
        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv2d(1, 32, (3, 9), padding=(1, 4))),
                weight_norm(nn.Conv2d(32, 32, (3, 9), stride=(1, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(32, 32, (3, 9), stride=(1, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(32, 32, (3, 9), stride=(1, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(32, 32, (3, 3), padding=(1, 1))),
            ]
        )
        self.post = weight_norm(nn.Conv2d(32, 1, (3, 3), padding=(1, 1)))

    def _mag(self, x: torch.Tensor) -> torch.Tensor:
        spec = torch.stft(
            x.squeeze(1).float(),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window.to(x.device, dtype=torch.float32),
            return_complex=True,
        )
        return torch.abs(spec).unsqueeze(1).transpose(2, 3)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        h = self._mag(x)
        fmap: list[torch.Tensor] = []
        for conv in self.convs:
            h = F.leaky_relu(conv(h), 0.1)
            fmap.append(h)
        h = self.post(h)
        fmap.append(h)
        return h.flatten(1, -1), fmap


class MultiResolutionDiscriminator(nn.Module):
    def __init__(
        self,
        resolutions: tuple[tuple[int, int, int], ...] = (
            (512, 128, 512),
            (1024, 256, 1024),
            (2048, 512, 2048),
        ),
    ) -> None:
        super().__init__()
        self.discriminators = nn.ModuleList(
            [ResolutionDiscriminator(n, h, w) for n, h, w in resolutions]
        )

    def forward(self, y_real: torch.Tensor, y_fake: torch.Tensor):
        r_outs, f_outs, r_fmaps, f_fmaps = [], [], [], []
        for d in self.discriminators:
            ro, rf = d(y_real)
            fo, ff = d(y_fake)
            r_outs.append(ro)
            f_outs.append(fo)
            r_fmaps.append(rf)
            f_fmaps.append(ff)
        return r_outs, f_outs, r_fmaps, f_fmaps


class MultiScaleMelLoss(nn.Module):
    """Multi-scale log-magnitude mel L1 loss (`power=1.0`, Slaney scale)."""

    def __init__(self, sample_rate: int = 16000) -> None:
        super().__init__()
        self.mels = nn.ModuleList(
            [
                torchaudio.transforms.MelSpectrogram(
                    sample_rate=sample_rate,
                    n_fft=2048,
                    hop_length=512,
                    n_mels=100,
                    f_min=0.0,
                    f_max=8000.0,
                    power=1.0,
                    norm="slaney",
                    mel_scale="slaney",
                ),
                torchaudio.transforms.MelSpectrogram(
                    sample_rate=sample_rate,
                    n_fft=1024,
                    hop_length=256,
                    n_mels=80,
                    f_min=0.0,
                    f_max=8000.0,
                    power=1.0,
                    norm="slaney",
                    mel_scale="slaney",
                ),
                torchaudio.transforms.MelSpectrogram(
                    sample_rate=sample_rate,
                    n_fft=512,
                    hop_length=128,
                    n_mels=64,
                    f_min=0.0,
                    f_max=8000.0,
                    power=1.0,
                    norm="slaney",
                    mel_scale="slaney",
                ),
            ]
        )

    def forward(self, y_real: torch.Tensor, y_fake: torch.Tensor) -> torch.Tensor:
        loss = torch.tensor(0.0, device=y_real.device)
        for mel in self.mels:
            m_real = torch.log(mel(y_real.float()).clamp(min=1e-5))
            m_fake = torch.log(mel(y_fake.float()).clamp(min=1e-5))
            loss = loss + F.l1_loss(m_fake, m_real)
        return loss / len(self.mels)


class PackedBatchSampler:
    """In-RAM batch sampler over packed INT8 SSL + INT16 audio with GPU pre-matching."""

    def __init__(
        self,
        packed_dir: Path,
        segment_frames: int = 48,
        prematch_prob: float = 0.6,
        prematch_pool_frames: int = 2048,
        prematch_k: int = 4,
        prematch_mode: str = "standard",
        use_dual_layer: bool = False,
        seed: int = 42,
    ) -> None:
        self.segment_frames = segment_frames
        self.prematch_prob = prematch_prob
        self.prematch_pool_frames = prematch_pool_frames
        self.prematch_k = prematch_k
        self.prematch_mode = prematch_mode
        self.rng = np.random.default_rng(seed)

        idx = np.load(packed_dir / "index.npz")
        self.utt_spk = idx["utt_spk"]
        self.utt_start = idx["utt_start"]
        self.utt_end = idx["utt_end"]
        self.hop = int(idx["hop_length"])

        t0 = time.perf_counter()
        self.frames_i8 = np.load(packed_dir / "frames_int8.npy")
        self.scales = np.load(packed_dir / "frame_scales.npy").astype(np.float32)
        self.audio_i16 = np.load(packed_dir / "audio_int16.npy")

        match_path = packed_dir / "match_frames_int8.npy"
        self.match_i8: np.ndarray | None = None
        self.match_scales: np.ndarray | None = None
        if use_dual_layer:
            if not match_path.is_file():
                raise FileNotFoundError(
                    f"Dual-layer pre-matching requested but missing {match_path}"
                )
            self.match_i8 = np.load(match_path)
            self.match_scales = np.load(packed_dir / "match_frame_scales.npy").astype(np.float32)

        print(
            f"Loaded packed dataset into RAM in {time.perf_counter() - t0:.1f}s: "
            f"{len(self.utt_spk)} utts, {len(self.scales) * 0.02 / 3600:.2f} h, "
            f"dim={self.frames_i8.shape[1]}, dual_layer={self.match_i8 is not None}"
        )

        lengths = self.utt_end - self.utt_start
        self.valid_utts = np.where(lengths >= segment_frames)[0]

        self.spk_spans: dict[int, tuple[int, int]] = {}
        for sid in np.unique(self.utt_spk):
            mask = self.utt_spk == sid
            self.spk_spans[int(sid)] = (
                int(self.utt_start[mask].min()),
                int(self.utt_end[mask].max()),
            )

    def sample_batch(
        self, batch_size: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        T = self.segment_frames
        hop = self.hop
        chosen = self.rng.choice(self.valid_utts, size=batch_size, replace=True)

        d_feat = self.frames_i8.shape[1]
        f_i8 = np.empty((batch_size, T, d_feat), dtype=np.int8)
        f_sc = np.empty((batch_size, T), dtype=np.float32)
        w_i16 = np.empty((batch_size, T * hop), dtype=np.int16)

        do_prematch = self.prematch_prob > 0.0
        has_dual = self.match_i8 is not None and self.match_scales is not None
        pool_T = self.prematch_pool_frames
        pm_idx_list: list[int] = []
        pool_i8_list: list[np.ndarray] = []
        pool_sc_list: list[np.ndarray] = []
        q_m_i8_list: list[np.ndarray] = []
        q_m_sc_list: list[np.ndarray] = []
        p_m_i8_list: list[np.ndarray] = []
        p_m_sc_list: list[np.ndarray] = []

        for b, uid in enumerate(chosen):
            s = int(self.utt_start[uid])
            e = int(self.utt_end[uid])
            f0 = int(self.rng.integers(s, e - T + 1))
            f_i8[b] = self.frames_i8[f0 : f0 + T]
            f_sc[b] = self.scales[f0 : f0 + T]
            w_i16[b] = self.audio_i16[f0 * hop : (f0 + T) * hop]

            if do_prematch and self.rng.random() < self.prematch_prob:
                spk_s, spk_e = self.spk_spans[int(self.utt_spk[uid])]
                if spk_e - spk_s > pool_T + T:
                    p0 = int(self.rng.integers(spk_s, spk_e - pool_T))
                    if abs(p0 - f0) < pool_T:
                        p0 = spk_s if f0 - spk_s >= pool_T else spk_e - pool_T
                    pm_idx_list.append(b)
                    pool_i8_list.append(self.frames_i8[p0 : p0 + pool_T])
                    pool_sc_list.append(self.scales[p0 : p0 + pool_T])
                    if has_dual:
                        assert self.match_i8 is not None and self.match_scales is not None
                        q_m_i8_list.append(self.match_i8[f0 : f0 + T])
                        q_m_sc_list.append(self.match_scales[f0 : f0 + T])
                        p_m_i8_list.append(self.match_i8[p0 : p0 + pool_T])
                        p_m_sc_list.append(self.match_scales[p0 : p0 + pool_T])

        feats_t = torch.from_numpy(f_i8).to(device, non_blocking=True).float() * torch.from_numpy(
            f_sc
        ).to(device, non_blocking=True).unsqueeze(-1)
        wav_t = torch.from_numpy(w_i16).to(device, non_blocking=True).float() * (1.0 / 32768.0)

        # Batched GPU same-speaker kNN pre-matching (single-layer or exact dual-layer).
        if pm_idx_list:
            idx_pm = torch.tensor(pm_idx_list, dtype=torch.long, device=device)
            p_i8 = np.stack(pool_i8_list, axis=0)
            p_sc = np.stack(pool_sc_list, axis=0)
            p = torch.from_numpy(p_i8).to(device, non_blocking=True).float() * torch.from_numpy(
                p_sc
            ).to(device, non_blocking=True).unsqueeze(-1)  # [M, P, D_synth]

            if has_dual:
                qm = torch.from_numpy(np.stack(q_m_i8_list, axis=0)).to(
                    device, non_blocking=True
                ).float() * torch.from_numpy(np.stack(q_m_sc_list, axis=0)).to(
                    device, non_blocking=True
                ).unsqueeze(-1)
                pm = torch.from_numpy(np.stack(p_m_i8_list, axis=0)).to(
                    device, non_blocking=True
                ).float() * torch.from_numpy(np.stack(p_m_sc_list, axis=0)).to(
                    device, non_blocking=True
                ).unsqueeze(-1)
                q_n = F.normalize(qm, p=2, dim=-1)
                p_n = F.normalize(pm, p=2, dim=-1)
            else:
                q = feats_t[idx_pm]  # [M, T, D]
                q_n = F.normalize(q, p=2, dim=-1)
                p_n = F.normalize(p, p=2, dim=-1)
            sims = torch.bmm(q_n, p_n.transpose(1, 2))
            top_idx = sims.topk(k=self.prematch_k, dim=-1, largest=True).indices
            m, t_len, k = top_idx.shape
            flat_idx = top_idx.reshape(m, t_len * k, 1).expand(-1, -1, d_feat)
            gathered = torch.gather(p, dim=1, index=flat_idx).reshape(m, t_len, k, d_feat)
            feats_t[idx_pm] = gathered.mean(dim=2)

        return feats_t, wav_t


def hinge_d_loss(r_outs: list[torch.Tensor], f_outs: list[torch.Tensor]) -> torch.Tensor:
    """Summed hinge discriminator loss across sub-discriminators (Vocos / BigVGAN)."""
    loss = torch.tensor(0.0, device=r_outs[0].device)
    for ro, fo in zip(r_outs, f_outs):
        loss = loss + torch.mean(torch.clamp(1.0 - ro, min=0.0))
        loss = loss + torch.mean(torch.clamp(1.0 + fo, min=0.0))
    return loss


def hinge_g_loss(f_outs: list[torch.Tensor]) -> torch.Tensor:
    """Summed clamped hinge generator loss across sub-discriminators (Vocos)."""
    loss = torch.tensor(0.0, device=f_outs[0].device)
    for fo in f_outs:
        loss = loss + torch.mean(torch.clamp(1.0 - fo, min=0.0))
    return loss


def feature_matching_loss(
    r_fmaps: list[list[torch.Tensor]], f_fmaps: list[list[torch.Tensor]]
) -> torch.Tensor:
    """Summed feature-matching L1 loss across sub-discriminators and layers (Vocos)."""
    loss = torch.tensor(0.0, device=r_fmaps[0][0].device)
    for rf_list, ff_list in zip(r_fmaps, f_fmaps):
        for rf, ff in zip(rf_list, ff_list):
            loss = loss + F.l1_loss(ff, rf.detach())
    return loss


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.999) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.mul_(decay).add_(p, alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.copy_(b)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Vocos-WavLM-L6 vocoder.")
    parser.add_argument("--packed-dir", required=True, help="Packed dataset dir.")
    parser.add_argument("--output-dir", required=True, help="Checkpoint output directory.")
    parser.add_argument("--dim", type=int, default=512)
    parser.add_argument("--intermediate-dim", type=int, default=1536)
    parser.add_argument("--num-layers", type=int, default=8)
    parser.add_argument("--steps", type=int, default=250_000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--segment-frames", type=int, default=48)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--prematch-prob", type=float, default=0.6)
    parser.add_argument("--prematch-pool-frames", type=int, default=2048)
    parser.add_argument("--mrd-coeff", type=float, default=0.1)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--resume", default=None, help="Optional train_state.pt to resume from.")
    parser.add_argument("--log-every", type=int, default=2000)
    parser.add_argument("--save-every", type=int, default=25_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sampler = PackedBatchSampler(
        packed_dir=Path(args.packed_dir),
        segment_frames=args.segment_frames,
        prematch_prob=args.prematch_prob,
        prematch_pool_frames=args.prematch_pool_frames,
        seed=args.seed,
    )

    cfg = VocosConfig(
        dim=args.dim,
        intermediate_dim=args.intermediate_dim,
        num_layers=args.num_layers,
    )
    gen = VocosWavLMGenerator(cfg).to(device)
    ema_gen = copy.deepcopy(gen).eval()
    mpd = MultiPeriodDiscriminator().to(device)
    mrd = MultiResolutionDiscriminator().to(device)
    mel_loss_fn = MultiScaleMelLoss(sample_rate=cfg.sample_rate).to(device)
    print(
        f"VocosWavLMGenerator: {gen.num_parameters():,d} params (dim={cfg.dim}, L={cfg.num_layers})"
    )

    opt_g = torch.optim.AdamW(gen.parameters(), lr=args.lr, betas=(0.8, 0.9), weight_decay=1e-2)
    opt_d = torch.optim.AdamW(
        list(mpd.parameters()) + list(mrd.parameters()),
        lr=args.lr,
        betas=(0.8, 0.9),
        weight_decay=1e-2,
    )

    def _lr_lambda(step: int) -> float:
        warmup = 1000
        if step < warmup:
            return float(step + 1) / float(warmup)
        progress = (step - warmup) / max(args.steps - warmup, 1)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    sched_g = torch.optim.lr_scheduler.LambdaLR(opt_g, _lr_lambda)
    sched_d = torch.optim.lr_scheduler.LambdaLR(opt_d, _lr_lambda)

    start_step = 0
    if args.resume and Path(args.resume).is_file():
        st = torch.load(args.resume, map_location=device, weights_only=False)
        gen.load_state_dict(st["generator"])
        if "ema_generator" in st:
            ema_gen.load_state_dict(st["ema_generator"])
        else:
            ema_gen.load_state_dict(st["generator"])
        mpd.load_state_dict(st["mpd"])
        mrd.load_state_dict(st["mrd"])
        opt_g.load_state_dict(st["opt_g"])
        opt_d.load_state_dict(st["opt_d"])
        if "sched_g" in st:
            sched_g.load_state_dict(st["sched_g"])
            sched_d.load_state_dict(st["sched_d"])
        start_step = int(st["step"])
        print(f"Resumed from {args.resume} at step {start_step}")

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    t0 = time.perf_counter()
    running = {"mel": 0.0, "adv": 0.0, "fm": 0.0, "d": 0.0, "n": 0}

    for step in range(start_step + 1, args.steps + 1):
        feats, wav_real = sampler.sample_batch(args.batch_size, device=device)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
            wav_fake = gen(feats)

        # Discriminator update
        opt_d.zero_grad(set_to_none=True)
        y_r = wav_real.unsqueeze(1)
        y_f_det = wav_fake.detach().unsqueeze(1)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
            mpd_r, mpd_f, _, _ = mpd(y_r, y_f_det)
            mrd_r, mrd_f, _, _ = mrd(y_r, y_f_det)
            loss_d = hinge_d_loss(mpd_r, mpd_f) + args.mrd_coeff * hinge_d_loss(mrd_r, mrd_f)
        loss_d.backward()
        torch.nn.utils.clip_grad_norm_(list(mpd.parameters()) + list(mrd.parameters()), 10.0)
        opt_d.step()

        # Generator update (balanced official Vocos scaling)
        opt_g.zero_grad(set_to_none=True)
        y_f = wav_fake.unsqueeze(1)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
            _, mpd_f, mpd_rf, mpd_ff = mpd(y_r, y_f)
            _, mrd_f, mrd_rf, mrd_ff = mrd(y_r, y_f)
            loss_adv = hinge_g_loss(mpd_f) + args.mrd_coeff * hinge_g_loss(mrd_f)
            loss_fm = feature_matching_loss(mpd_rf, mpd_ff) + args.mrd_coeff * (
                feature_matching_loss(mrd_rf, mrd_ff)
            )
        loss_mel = mel_loss_fn(wav_real, wav_fake)
        loss_g = 45.0 * loss_mel + loss_adv + loss_fm
        loss_g.backward()
        torch.nn.utils.clip_grad_norm_(gen.parameters(), 10.0)
        opt_g.step()

        if step <= 2000:
            ema_gen.load_state_dict(gen.state_dict())
        else:
            update_ema(ema_gen, gen, decay=args.ema_decay)

        sched_g.step()
        sched_d.step()

        running["mel"] += float(loss_mel.item())
        running["adv"] += float(loss_adv.item())
        running["fm"] += float(loss_fm.item())
        running["d"] += float(loss_d.item())
        running["n"] += 1

        if step % args.log_every == 0 or step == start_step + 100:
            elapsed = time.perf_counter() - t0
            steps_s = running["n"] / max(elapsed, 1e-6)
            n = running["n"]
            print(
                f"step {step:6d}/{args.steps} | mel={running['mel'] / n:.4f} "
                f"| adv={running['adv'] / n:.3f} | fm={running['fm'] / n:.3f} "
                f"| d={running['d'] / n:.3f} | lr={sched_g.get_last_lr()[0]:.2e} "
                f"| {steps_s:.1f} step/s"
            )
            running = {"mel": 0.0, "adv": 0.0, "fm": 0.0, "d": 0.0, "n": 0}
            t0 = time.perf_counter()

        if step % args.save_every == 0 or step == args.steps:
            ckpt_path = out_dir / f"vocos_step{step:06d}.pt"
            VocosVocoder.save_checkpoint(ema_gen, ckpt_path, step=step, half_precision=False)
            VocosVocoder.save_checkpoint(
                ema_gen, out_dir / "vocos_latest.pt", step=step, half_precision=False
            )
            VocosVocoder.save_checkpoint(
                ema_gen, out_dir / "vocos_latest_fp16.pt", step=step, half_precision=True
            )
            torch.save(
                {
                    "step": step,
                    "generator": gen.state_dict(),
                    "ema_generator": ema_gen.state_dict(),
                    "mpd": mpd.state_dict(),
                    "mrd": mrd.state_dict(),
                    "opt_g": opt_g.state_dict(),
                    "opt_d": opt_d.state_dict(),
                    "sched_g": sched_g.state_dict(),
                    "sched_d": sched_d.state_dict(),
                },
                str(out_dir / "train_state.pt"),
            )
            print(f"Saved EMA checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
