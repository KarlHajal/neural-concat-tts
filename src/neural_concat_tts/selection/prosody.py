"""Lightweight linguistic-to-prosody target predictor (duration, log-F0, energy) for Viterbi."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from neural_concat_tts.frontend.phoneset import NUM_PHONES
from neural_concat_tts.inventory.unit_db import UnitDatabase
from neural_concat_tts.types import HalfPhoneTarget


@dataclass(frozen=True)
class PredictedProsody:
    """Per-slot target prosody contours predicted from discrete linguistic features."""

    duration_z: np.ndarray  # [T] float32
    log_f0: np.ndarray  # [T] float32 (in natural log Hz)
    log_energy: np.ndarray  # [T] float32


class _ProsodyNet(nn.Module):
    """Tiny ~20K-parameter MLP predicting `(duration_z, norm_log_f0, norm_energy)`."""

    def __init__(self, embed_dim: int = 16, hidden_dim: int = 64) -> None:
        super().__init__()
        self.phone_emb = nn.Embedding(NUM_PHONES, embed_dim)
        # 5 phones (prev2, prev, cur, next, next2) * embed_dim + 5 scalar/categorical features.
        in_dim = 5 * embed_dim + 5
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, phone_ids: torch.Tensor, ling_feats: torch.Tensor) -> torch.Tensor:
        emb = self.phone_emb(phone_ids).reshape(phone_ids.shape[0], -1)
        return self.net(torch.cat([emb, ling_feats], dim=-1))


class ProsodyPredictor:
    """Trains on a `UnitDatabase` in seconds and predicts target duration/F0/energy at <0.5 ms."""

    def __init__(
        self,
        model: _ProsodyNet,
        f0_mean: float,
        f0_std: float,
        energy_mean: float,
        energy_std: float,
        device: str | torch.device = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.f0_mean = float(f0_mean)
        self.f0_std = max(float(f0_std), 1e-4)
        self.energy_mean = float(energy_mean)
        self.energy_std = max(float(energy_std), 1e-4)

    @classmethod
    def train_from_database(
        cls,
        db: UnitDatabase,
        epochs: int = 12,
        batch_size: int = 1024,
        lr: float = 3e-3,
        max_units: int = 400_000,
        seed: int = 0,
        device: str | torch.device | None = None,
    ) -> ProsodyPredictor:
        """Fit a lightweight prosody target predictor directly from `db`'s unit metadata."""
        dev = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if device is None
            else torch.device(device)
        )
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)

        n = db.num_units
        if n > max_units:
            idx = np.sort(rng.choice(n, size=max_units, replace=False))
        else:
            idx = np.arange(n, dtype=np.int64)

        phone_ids = np.stack(
            [
                db.prev2_phone_id[idx],
                db.prev_phone_id[idx],
                db.phone_id[idx],
                db.next_phone_id[idx],
                db.next2_phone_id[idx],
            ],
            axis=1,
        ).astype(np.int64)

        ling_feats = np.stack(
            [
                db.half[idx].astype(np.float32),
                (db.stress[idx].astype(np.float32) + 1.0) / 3.0,
                db.word_position[idx].astype(np.float32) / 4.0,
                db.phrase_position[idx].astype(np.float32) / 4.0,
                db.break_after[idx].astype(np.float32) / 3.0,
            ],
            axis=1,
        )

        dur_target = np.clip(db.duration_z[idx], -3.0, 3.0).astype(np.float32)
        v_mask = ((db.voiced_start[idx] == 1) | (db.voiced_end[idx] == 1)).astype(np.float32)
        raw_f0 = np.where(
            (db.voiced_start[idx] == 1) & (db.voiced_end[idx] == 1),
            0.5 * (db.log_f0_start[idx] + db.log_f0_end[idx]),
            np.where(db.voiced_start[idx] == 1, db.log_f0_start[idx], db.log_f0_end[idx]),
        ).astype(np.float32)
        voiced_vals = raw_f0[v_mask > 0.5]
        f0_mean = float(np.mean(voiced_vals)) if len(voiced_vals) > 0 else 5.0
        f0_std = max(float(np.std(voiced_vals)), 1e-4) if len(voiced_vals) > 0 else 0.3
        norm_f0 = np.where(v_mask > 0.5, (raw_f0 - f0_mean) / f0_std, 0.0).astype(np.float32)

        raw_energy = (0.5 * (db.energy_start[idx] + db.energy_end[idx])).astype(np.float32)
        energy_mean = float(np.mean(raw_energy))
        energy_std = max(float(np.std(raw_energy)), 1e-4)
        norm_energy = ((raw_energy - energy_mean) / energy_std).astype(np.float32)

        t_phones = torch.from_numpy(phone_ids).to(dev)
        t_ling = torch.from_numpy(ling_feats).to(dev)
        t_dur = torch.from_numpy(dur_target).to(dev)
        t_f0 = torch.from_numpy(norm_f0).to(dev)
        t_vmask = torch.from_numpy(v_mask).to(dev)
        t_eng = torch.from_numpy(norm_energy).to(dev)

        model = _ProsodyNet().to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        n_samples = len(idx)

        model.train()
        for _ in range(epochs):
            perm = torch.randperm(n_samples, device=dev)
            for start in range(0, n_samples, batch_size):
                b = perm[start : start + batch_size]
                preds = model(t_phones[b], t_ling[b])
                loss_dur = F.smooth_l1_loss(preds[:, 0], t_dur[b])
                loss_eng = F.smooth_l1_loss(preds[:, 2], t_eng[b])
                vm = t_vmask[b]
                if vm.sum() > 0:
                    loss_f0 = (
                        F.smooth_l1_loss(preds[:, 1], t_f0[b], reduction="none") * vm
                    ).sum() / vm.sum()
                else:
                    loss_f0 = torch.tensor(0.0, device=dev)
                loss = loss_dur + loss_f0 + 0.5 * loss_eng
                opt.zero_grad()
                loss.backward()
                opt.step()

        model.eval()
        # Keep inference on CPU by default: <0.5 ms per utterance with zero GPU transfer overhead.
        return cls(
            model=model.cpu(),
            f0_mean=f0_mean,
            f0_std=f0_std,
            energy_mean=energy_mean,
            energy_std=energy_std,
            device="cpu",
        )

    @torch.inference_mode()
    def predict(self, targets: list[HalfPhoneTarget]) -> PredictedProsody:
        """Predict per-slot `(duration_z, log_f0, log_energy)` for `targets`."""
        if not targets:
            empty = np.empty(0, dtype=np.float32)
            return PredictedProsody(duration_z=empty, log_f0=empty, log_energy=empty)

        phone_ids = np.asarray(
            [
                [t.prev2_phone_id, t.prev_phone_id, t.phone_id, t.next_phone_id, t.next2_phone_id]
                for t in targets
            ],
            dtype=np.int64,
        )
        ling_feats = np.asarray(
            [
                [
                    float(t.half),
                    (float(t.stress) + 1.0) / 3.0,
                    float(t.word_position) / 4.0,
                    float(t.phrase_position) / 4.0,
                    float(t.break_after) / 3.0,
                ]
                for t in targets
            ],
            dtype=np.float32,
        )
        preds = (
            self.model(
                torch.from_numpy(phone_ids).to(self.device),
                torch.from_numpy(ling_feats).to(self.device),
            )
            .cpu()
            .numpy()
            .astype(np.float32)
        )
        return PredictedProsody(
            duration_z=preds[:, 0],
            log_f0=preds[:, 1] * self.f0_std + self.f0_mean,
            log_energy=preds[:, 2] * self.energy_std + self.energy_mean,
        )

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "f0_mean": self.f0_mean,
                "f0_std": self.f0_std,
                "energy_mean": self.energy_mean,
                "energy_std": self.energy_std,
            },
            str(out),
        )
        return out

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cpu") -> ProsodyPredictor:
        ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
        model = _ProsodyNet()
        model.load_state_dict(ckpt["state_dict"])
        return cls(
            model=model,
            f0_mean=ckpt["f0_mean"],
            f0_std=ckpt["f0_std"],
            energy_mean=ckpt["energy_mean"],
            energy_std=ckpt["energy_std"],
            device=device,
        )
