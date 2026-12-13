"""Minimal single-instance diphone SSL database for low-resource baselines."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from neural_concat_tts.frontend.phoneset import ID_TO_PHONE, SIL_PHONE
from neural_concat_tts.inventory.alignment import AlignedPhone, DiphoneEntry


@dataclass(frozen=True)
class StoredDiphone:
    """Slice indices inside `DiphoneDatabase.frames` for one diphone."""

    key: str
    start_frame: int
    mid_frame: int
    end_frame: int


class DiphoneDatabaseBuilder:
    """Builds a minimal diphone SSL database from either a Festival `.est` index or alignments."""

    def __init__(
        self,
        feature_dim: int,
        frame_hop_s: float = 0.02,
        sample_rate: int = 16000,
        storage_dtype: str = "float16",
    ) -> None:
        self.feature_dim = int(feature_dim)
        self.frame_hop_s = float(frame_hop_s)
        self.sample_rate = int(sample_rate)
        self.storage_dtype = np.dtype(storage_dtype)

        self._chunks: list[np.ndarray] = []
        self._total_frames: int = 0
        self._entries: dict[str, tuple[int, int, int]] = {}

    def add_diphone(
        self,
        left_phone: str,
        right_phone: str,
        frames: np.ndarray,
        mid_offset: int,
    ) -> None:
        """Store one diphone feature segment `[L, D]` with internal phone boundary `mid_offset`."""
        arr = np.asarray(frames, dtype=self.storage_dtype)
        if arr.ndim != 2 or arr.shape[1] != self.feature_dim or arr.shape[0] == 0:
            return
        key = f"{left_phone}-{right_phone}"
        start = self._total_frames
        end = start + int(arr.shape[0])
        mid = start + int(np.clip(mid_offset, 0, arr.shape[0]))
        self._chunks.append(arr)
        self._total_frames = end
        self._entries[key] = (start, mid, end)

    def add_from_festival_index(
        self,
        entries: dict[str, DiphoneEntry],
        features_by_file: dict[str, np.ndarray],
    ) -> int:
        """Populate diphones directly from a parsed Festival `.est` index and utterance features."""
        added = 0
        for entry in entries.values():
            feats = features_by_file.get(entry.file_id)
            if feats is None or feats.shape[0] == 0:
                continue
            n_frames = feats.shape[0]
            s = max(int(round(entry.start_s / self.frame_hop_s)), 0)
            e = min(int(round(entry.end_s / self.frame_hop_s)), n_frames)
            if e <= s:
                s = min(s, n_frames - 1)
                e = min(s + 1, n_frames)
            m = int(np.clip(int(round(entry.mid_s / self.frame_hop_s)) - s, 0, e - s))
            self.add_diphone(entry.left_phone, entry.right_phone, feats[s:e], mid_offset=m)
            added += 1
        return added

    def add_from_aligned_corpus(
        self,
        utterances: list[tuple[np.ndarray, list[AlignedPhone]]],
    ) -> int:
        """Extract one representative diphone per observed `(left, right)` pair from a corpus.

        Picks the instance whose duration is closest to the median duration of that diphone.
        """
        candidates: dict[str, list[tuple[np.ndarray, int]]] = {}
        for feats, phones in utterances:
            n_frames = feats.shape[0]
            if n_frames == 0 or len(phones) < 2:
                continue
            for i in range(len(phones) - 1):
                p1, p2 = phones[i], phones[i + 1]
                s1 = (
                    0.5 * (p1.start_s + p1.end_s)
                    if p1.phone != SIL_PHONE
                    else max(p1.end_s - 0.06, p1.start_s)
                )
                e2 = (
                    0.5 * (p2.start_s + p2.end_s)
                    if p2.phone != SIL_PHONE
                    else min(p2.start_s + 0.06, p2.end_s)
                )
                mid_s = p1.end_s

                s_f = max(int(round(s1 / self.frame_hop_s)), 0)
                e_f = min(int(round(e2 / self.frame_hop_s)), n_frames)
                if e_f <= s_f:
                    s_f = min(s_f, n_frames - 1)
                    e_f = min(s_f + 1, n_frames)
                m_f = int(np.clip(int(round(mid_s / self.frame_hop_s)) - s_f, 0, e_f - s_f))
                key = f"{p1.phone}-{p2.phone}"
                candidates.setdefault(key, []).append((feats[s_f:e_f], m_f))

        added = 0
        for key, items in candidates.items():
            lengths = np.asarray([seg.shape[0] for seg, _ in items], dtype=np.float32)
            median_len = float(np.median(lengths))
            best_idx = int(np.argmin(np.abs(lengths - median_len)))
            best_seg, best_mid = items[best_idx]
            left, right = key.split("-", 1)
            self.add_diphone(left, right, best_seg, mid_offset=best_mid)
            added += 1
        return added

    def save(self, output_dir: str | Path) -> Path:
        """Write `frames.npy`, `diphones.json`, and `meta.json` to `output_dir`."""
        if not self._entries:
            raise ValueError("Cannot save an empty DiphoneDatabase.")

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        frames = np.concatenate(self._chunks, axis=0)
        np.save(out / "frames.npy", frames)
        (out / "diphones.json").write_text(json.dumps(self._entries, indent=2), encoding="utf-8")

        meta = {
            "db_type": "diphone",
            "feature_dim": self.feature_dim,
            "frame_hop_s": self.frame_hop_s,
            "sample_rate": self.sample_rate,
            "dtype": str(self.storage_dtype),
            "num_diphones": len(self._entries),
            "num_frames": self._total_frames,
            "total_hours": round(self._total_frames * self.frame_hop_s / 3600.0, 4),
        }
        (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return out


class DiphoneDatabase:
    """Read-only memory-mapped diphone SSL inventory."""

    def __init__(self, db_dir: str | Path, mmap: bool = True) -> None:
        self.db_dir = Path(db_dir)
        self.meta: dict = json.loads((self.db_dir / "meta.json").read_text(encoding="utf-8"))
        self.feature_dim: int = int(self.meta["feature_dim"])
        self.frame_hop_s: float = float(self.meta["frame_hop_s"])
        self.sample_rate: int = int(self.meta["sample_rate"])
        self.num_frames: int = int(self.meta["num_frames"])

        self.frames: np.ndarray = np.load(
            self.db_dir / "frames.npy",
            mmap_mode="r" if mmap else None,
        )
        raw_entries: dict[str, list[int]] = json.loads(
            (self.db_dir / "diphones.json").read_text(encoding="utf-8")
        )
        self.entries: dict[str, StoredDiphone] = {
            k: StoredDiphone(key=k, start_frame=v[0], mid_frame=v[1], end_frame=v[2])
            for k, v in raw_entries.items()
        }

    def lookup(self, left_phone: str, right_phone: str) -> tuple[StoredDiphone, bool]:
        """Return `(StoredDiphone, used_backoff)` with phonological fallback if absent."""
        key = f"{left_phone}-{right_phone}"
        if key in self.entries:
            return self.entries[key], False

        # Fall back to closest available diphone sharing at least one phone, else SIL-SIL / first.
        for fallback in (
            f"{left_phone}-{SIL_PHONE}",
            f"{SIL_PHONE}-{right_phone}",
            f"{left_phone}-AH",
            f"AH-{right_phone}",
            "AH-AH",
            f"{SIL_PHONE}-{SIL_PHONE}",
        ):
            if fallback in self.entries:
                return self.entries[fallback], True

        first_key = next(iter(self.entries))
        return self.entries[first_key], True

    def get_frames(self, entry: StoredDiphone) -> np.ndarray:
        """Return float32 frames `[L, D]` for a stored diphone."""
        return np.asarray(self.frames[entry.start_frame : entry.end_frame], dtype=np.float32)

    def sample_frame_pool(self, max_frames: int = 200_000, seed: int = 0) -> np.ndarray:
        """Return float32 frame pool for self-retrieval kNN-VC."""
        if self.num_frames <= max_frames:
            return np.asarray(self.frames, dtype=np.float32)
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(self.num_frames, size=max_frames, replace=False))
        return np.asarray(self.frames[idx], dtype=np.float32)

    def summary(self) -> dict:
        return {
            "db_dir": str(self.db_dir),
            "db_type": "diphone",
            "num_diphones": len(self.entries),
            "num_frames": self.num_frames,
            "total_hours": self.meta["total_hours"],
            "feature_dim": self.feature_dim,
            "frames_size_mb": round((self.db_dir / "frames.npy").stat().st_size / (1024 * 1024), 2),
        }

    @staticmethod
    def diphone_keys_for_phone_ids(phone_ids: list[int]) -> list[tuple[str, str]]:
        return [(ID_TO_PHONE[a], ID_TO_PHONE[b]) for a, b in zip(phone_ids[:-1], phone_ids[1:])]
