"""Memory-mapped half-phone SSL unit database builder and loader."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from neural_concat_tts.frontend.phoneset import NUM_PHONES, SIL_ID
from neural_concat_tts.inventory.acoustics import AcousticContour
from neural_concat_tts.inventory.alignment import AnnotatedAlignedPhone


@dataclass(frozen=True)
class BoundaryVectors:
    """L2-normalized WavLM boundary and continuation vectors for a candidate set."""

    left_edge: np.ndarray  # [K, D] first frame of unit
    right_edge: np.ndarray  # [K, D] last frame of unit
    prev_ctx: np.ndarray  # [K, D] source frame immediately before unit
    next_ctx: np.ndarray  # [K, D] source frame immediately after unit


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, 1e-8)


class UnitDatabaseBuilder:
    """Accumulates aligned utterances + SSL frames and writes a compact `UnitDatabase`."""

    def __init__(
        self,
        feature_dim: int,
        frame_hop_s: float = 0.02,
        sample_rate: int = 16000,
        storage_dtype: str = "float16",
    ) -> None:
        if storage_dtype not in ("float16", "float32", "int8"):
            raise ValueError(f"Unsupported storage_dtype: {storage_dtype!r}")
        self.feature_dim = int(feature_dim)
        self.frame_hop_s = float(frame_hop_s)
        self.sample_rate = int(sample_rate)
        self.storage_dtype_name = storage_dtype
        self.storage_dtype = np.dtype("float16" if storage_dtype == "int8" else storage_dtype)

        self._frame_chunks: list[np.ndarray] = []
        self._total_frames: int = 0
        self._utterance_names: list[str] = []

        # Per-unit metadata lists.
        self._utterance_id: list[int] = []
        self._seq_index: list[int] = []
        self._phone_id: list[int] = []
        self._half: list[int] = []
        self._start_frame: list[int] = []
        self._end_frame: list[int] = []
        self._utt_start_frame: list[int] = []
        self._utt_end_frame: list[int] = []
        self._prev_phone_id: list[int] = []
        self._next_phone_id: list[int] = []
        self._prev2_phone_id: list[int] = []
        self._next2_phone_id: list[int] = []
        self._stress: list[int] = []
        self._word_position: list[int] = []
        self._phrase_position: list[int] = []
        self._break_after: list[int] = []
        self._log_f0_start: list[float] = []
        self._log_f0_end: list[float] = []
        self._voiced_start: list[int] = []
        self._voiced_end: list[int] = []
        self._energy_start: list[float] = []
        self._energy_end: list[float] = []

    def add_utterance(
        self,
        utterance_name: str,
        features: np.ndarray,
        phones: list[AnnotatedAlignedPhone],
        acoustics: AcousticContour | None = None,
    ) -> int:
        """Index all half-phone units of one utterance. Returns the number of units added."""
        feats = np.asarray(features)
        if feats.ndim != 2 or feats.shape[1] != self.feature_dim:
            raise ValueError(
                f"Expected features shape [T, {self.feature_dim}], "
                f"got {feats.shape} for {utterance_name}"
            )
        num_frames = int(feats.shape[0])
        if num_frames == 0 or not phones:
            return 0

        utt_id = len(self._utterance_names)
        utt_start = self._total_frames
        utt_end = utt_start + num_frames
        self._utterance_names.append(utterance_name)
        self._frame_chunks.append(feats.astype(self.storage_dtype, copy=False))
        self._total_frames = utt_end

        if acoustics is not None and len(acoustics.log_f0) >= num_frames:
            log_f0 = acoustics.log_f0[:num_frames]
            voiced = acoustics.voiced[:num_frames]
            log_energy = acoustics.log_energy[:num_frames]
        else:
            log_f0 = np.zeros(num_frames, dtype=np.float32)
            voiced = np.zeros(num_frames, dtype=np.int8)
            log_energy = np.zeros(num_frames, dtype=np.float32)

        added = 0
        seq_idx = 0
        n_phones = len(phones)

        for i, ph in enumerate(phones):
            p_start = max(int(round(ph.start_s / self.frame_hop_s)), 0)
            p_end = min(int(round(ph.end_s / self.frame_hop_s)), num_frames)
            if p_end <= p_start:
                p_start = min(p_start, num_frames - 1)
                p_end = min(p_start + 1, num_frames)

            prev_id = phones[i - 1].phone_id if i > 0 else SIL_ID
            prev2_id = phones[i - 2].phone_id if i > 1 else SIL_ID
            next_id = phones[i + 1].phone_id if i + 1 < n_phones else SIL_ID
            next2_id = phones[i + 2].phone_id if i + 2 < n_phones else SIL_ID

            if ph.phone_id == SIL_ID:
                # Cap overly long leading/trailing silences so a single silence slot is tidy.
                cap = min(p_end, p_start + 15)
                spans = [(0, p_start, max(cap, p_start + 1))]
            else:
                length = p_end - p_start
                if length == 1:
                    # Very short phone (20 ms): both halves reference the single frame.
                    spans = [(0, p_start, p_end), (1, p_start, p_end)]
                else:
                    mid = p_start + length // 2
                    spans = [(0, p_start, mid), (1, mid, p_end)]

            for half, s_local, e_local in spans:
                last_local = max(e_local - 1, s_local)
                self._utterance_id.append(utt_id)
                self._seq_index.append(seq_idx)
                self._phone_id.append(ph.phone_id)
                self._half.append(half)
                self._start_frame.append(utt_start + s_local)
                self._end_frame.append(utt_start + e_local)
                self._utt_start_frame.append(utt_start)
                self._utt_end_frame.append(utt_end)
                self._prev_phone_id.append(prev_id)
                self._next_phone_id.append(next_id)
                self._prev2_phone_id.append(prev2_id)
                self._next2_phone_id.append(next2_id)
                self._stress.append(ph.stress)
                self._word_position.append(int(ph.word_position))
                self._phrase_position.append(int(ph.phrase_position))
                brk = int(ph.break_after) if half == spans[-1][0] else 0
                self._break_after.append(brk)
                self._log_f0_start.append(float(log_f0[s_local]))
                self._log_f0_end.append(float(log_f0[last_local]))
                self._voiced_start.append(int(voiced[s_local]))
                self._voiced_end.append(int(voiced[last_local]))
                self._energy_start.append(float(log_energy[s_local]))
                self._energy_end.append(float(log_energy[last_local]))
                seq_idx += 1
                added += 1

        return added

    def save(self, output_dir: str | Path) -> Path:
        """Write `frames.npy`, `units.npz`, and `meta.json` to `output_dir`."""
        if not self._utterance_id:
            raise ValueError("Cannot save an empty UnitDatabase.")

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        frames = np.concatenate(self._frame_chunks, axis=0)
        if self.storage_dtype_name == "int8":
            f32 = frames.astype(np.float32, copy=False)
            scales = np.maximum(np.max(np.abs(f32), axis=-1), 1e-8) / 127.0
            q_frames = np.clip(np.round(f32 / scales[:, None]), -127, 127).astype(np.int8)
            np.save(out / "frames.npy", q_frames)
            np.save(out / "frame_scales.npy", scales.astype(np.float16))
        else:
            np.save(out / "frames.npy", frames)

        phone_id = np.asarray(self._phone_id, dtype=np.int16)
        half = np.asarray(self._half, dtype=np.int8)
        start_frame = np.asarray(self._start_frame, dtype=np.int32)
        end_frame = np.asarray(self._end_frame, dtype=np.int32)
        durations = (end_frame - start_frame).astype(np.float32)

        # Compute per-(phone, half) duration z-score so Viterbi avoids extreme outlier durations.
        duration_z = np.zeros_like(durations)
        for pid in range(NUM_PHONES):
            for h in (0, 1):
                mask = (phone_id == pid) & (half == h)
                if not np.any(mask):
                    continue
                vals = durations[mask]
                std = float(np.std(vals))
                if std > 1e-4:
                    duration_z[mask] = (vals - float(np.mean(vals))) / std

        np.savez(
            out / "units.npz",
            utterance_id=np.asarray(self._utterance_id, dtype=np.int32),
            seq_index=np.asarray(self._seq_index, dtype=np.int32),
            phone_id=phone_id,
            half=half,
            start_frame=start_frame,
            end_frame=end_frame,
            utt_start_frame=np.asarray(self._utt_start_frame, dtype=np.int32),
            utt_end_frame=np.asarray(self._utt_end_frame, dtype=np.int32),
            prev_phone_id=np.asarray(self._prev_phone_id, dtype=np.int16),
            next_phone_id=np.asarray(self._next_phone_id, dtype=np.int16),
            prev2_phone_id=np.asarray(self._prev2_phone_id, dtype=np.int16),
            next2_phone_id=np.asarray(self._next2_phone_id, dtype=np.int16),
            stress=np.asarray(self._stress, dtype=np.int8),
            word_position=np.asarray(self._word_position, dtype=np.int8),
            phrase_position=np.asarray(self._phrase_position, dtype=np.int8),
            break_after=np.asarray(self._break_after, dtype=np.int8),
            duration_z=duration_z.astype(np.float32),
            log_f0_start=np.asarray(self._log_f0_start, dtype=np.float32),
            log_f0_end=np.asarray(self._log_f0_end, dtype=np.float32),
            voiced_start=np.asarray(self._voiced_start, dtype=np.int8),
            voiced_end=np.asarray(self._voiced_end, dtype=np.int8),
            energy_start=np.asarray(self._energy_start, dtype=np.float32),
            energy_end=np.asarray(self._energy_end, dtype=np.float32),
        )

        meta = {
            "db_type": "half_phone",
            "feature_dim": self.feature_dim,
            "frame_hop_s": self.frame_hop_s,
            "sample_rate": self.sample_rate,
            "dtype": self.storage_dtype_name,
            "num_utterances": len(self._utterance_names),
            "num_units": len(self._utterance_id),
            "num_frames": self._total_frames,
            "total_hours": round(self._total_frames * self.frame_hop_s / 3600.0, 4),
            "utterance_names": self._utterance_names,
        }
        (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return out


class UnitDatabase:
    """Read-only, memory-mapped half-phone SSL unit inventory."""

    def __init__(
        self,
        db_dir: str | Path,
        mmap: bool | None = None,
        preload_max_mb: float = 1024.0,
    ) -> None:
        self.db_dir = Path(db_dir)
        meta_path = self.db_dir / "meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"UnitDatabase metadata not found: {meta_path}")

        self.meta: dict = json.loads(meta_path.read_text(encoding="utf-8"))
        self.feature_dim: int = int(self.meta["feature_dim"])
        self.frame_hop_s: float = float(self.meta["frame_hop_s"])
        self.sample_rate: int = int(self.meta["sample_rate"])
        self.num_units: int = int(self.meta["num_units"])
        self.num_frames: int = int(self.meta["num_frames"])

        self.pq_codes: np.ndarray | None = None
        self._pq_centroids: np.ndarray | None = None
        self._pq_rotation: np.ndarray | None = None
        self._pq_mean: np.ndarray | None = None
        self._pq_norms: np.ndarray | None = None
        self._pq_m_idx: np.ndarray | None = None

        pq_codes_path = self.db_dir / "pq_codes.npy"
        self.is_pq: bool = self.meta.get("dtype") == "pq" or pq_codes_path.is_file()

        if self.is_pq:
            if mmap is None:
                size_mb = pq_codes_path.stat().st_size / (1024.0 * 1024.0)
                use_mmap = size_mb > preload_max_mb
            else:
                use_mmap = mmap
            self.pq_codes = np.load(pq_codes_path, mmap_mode="r" if use_mmap else None)
            self.frames = self.pq_codes
            self.frame_scales = None
            self.is_quantized = False

            cb = np.load(self.db_dir / "pq_codebook.npz")
            self._pq_centroids = cb["centroids"].astype(np.float32)
            self._pq_m_idx = np.arange(self._pq_centroids.shape[0], dtype=np.intp)[None, :]
            self._pq_rotation = cb["rotation"].astype(np.float32) if "rotation" in cb else None
            self._pq_mean = cb["mean"].astype(np.float32) if "mean" in cb else None
            self._pq_mean_rot = (
                (self._pq_mean @ self._pq_rotation.T).astype(np.float32)
                if (self._pq_mean is not None and self._pq_rotation is not None)
                else self._pq_mean
            )
            self._pq_norms = cb["norms"].astype(np.float32) if "norms" in cb else None
        else:
            frames_path = self.db_dir / "frames.npy"
            if mmap is None:
                size_mb = frames_path.stat().st_size / (1024.0 * 1024.0)
                use_mmap = size_mb > preload_max_mb
            else:
                use_mmap = mmap

            self.frames = np.load(
                frames_path,
                mmap_mode="r" if use_mmap else None,
            )
            scales_path = self.db_dir / "frame_scales.npy"
            self.frame_scales = (
                np.load(scales_path).astype(np.float32) if scales_path.is_file() else None
            )
            self.is_quantized = self.frames.dtype == np.int8 and self.frame_scales is not None

        data = np.load(self.db_dir / "units.npz")
        self.utterance_id: np.ndarray = data["utterance_id"]
        self.seq_index: np.ndarray = data["seq_index"]
        self.phone_id: np.ndarray = data["phone_id"]
        self.half: np.ndarray = data["half"]
        self.start_frame: np.ndarray = data["start_frame"]
        self.end_frame: np.ndarray = data["end_frame"]
        self.utt_start_frame: np.ndarray = data["utt_start_frame"]
        self.utt_end_frame: np.ndarray = data["utt_end_frame"]
        self.prev_phone_id: np.ndarray = data["prev_phone_id"]
        self.next_phone_id: np.ndarray = data["next_phone_id"]
        self.prev2_phone_id: np.ndarray = data["prev2_phone_id"]
        self.next2_phone_id: np.ndarray = data["next2_phone_id"]
        self.stress: np.ndarray = data["stress"]
        self.word_position: np.ndarray = data["word_position"]
        self.phrase_position: np.ndarray = data["phrase_position"]
        self.break_after: np.ndarray = data["break_after"]
        self.duration_z: np.ndarray = data["duration_z"]
        self.log_f0_start: np.ndarray = data["log_f0_start"]
        self.log_f0_end: np.ndarray = data["log_f0_end"]
        self.voiced_start: np.ndarray = data["voiced_start"]
        self.voiced_end: np.ndarray = data["voiced_end"]
        self.energy_start: np.ndarray = data["energy_start"]
        self.energy_end: np.ndarray = data["energy_end"]

        # Build fast O(1) lookup buckets by (phone_id, half).
        self.buckets: dict[tuple[int, int], np.ndarray] = {}
        keys = self.phone_id.astype(np.int32) * 2 + self.half.astype(np.int32)
        order = np.argsort(keys, kind="stable")
        sorted_keys = keys[order]
        unique_keys, split_idx = np.unique(sorted_keys, return_index=True)
        splits = np.split(order, split_idx[1:]) if len(unique_keys) > 0 else []
        for k, idxs in zip(unique_keys, splits):
            self.buckets[(int(k // 2), int(k % 2))] = idxs.astype(np.int32)

    def candidates_for(self, phone_id: int, half: int) -> np.ndarray:
        """Return all unit indices matching `(phone_id, half)`, or an empty int32 array."""
        return self.buckets.get((phone_id, half), np.empty(0, dtype=np.int32))

    def _decode_pq_codes(
        self,
        codes: np.ndarray,
        norms: np.ndarray | None = None,
    ) -> np.ndarray:
        """NumPy OPQ + Product Quantization decoder (zero FAISS runtime dependency)."""
        assert self._pq_centroids is not None and self._pq_m_idx is not None
        c = np.asarray(codes, dtype=np.intp)
        if c.ndim == 1:
            c = c[None, :]
        x = self._pq_centroids[self._pq_m_idx, c].reshape(c.shape[0], self.feature_dim)
        if self._pq_rotation is not None:
            x = x @ self._pq_rotation
        if self._pq_mean is not None:
            x = x + self._pq_mean
        if norms is not None:
            x = _l2_normalize(x) * norms[:, None]
        return x.astype(np.float32, copy=False)

    def _decode_indices(self, indices: np.ndarray, apply_norms: bool = True) -> np.ndarray:
        """Fetch float32 frames for arbitrary 1-D integer indices (FP16/INT8/PQ)."""
        if self.is_pq:
            assert self.pq_codes is not None
            norms = (
                self._pq_norms[indices] if (apply_norms and self._pq_norms is not None) else None
            )
            return self._decode_pq_codes(self.pq_codes[indices], norms=norms)
        raw = np.asarray(self.frames[indices], dtype=np.float32)
        if self.is_quantized and self.frame_scales is not None:
            raw *= self.frame_scales[indices, None]
        return raw

    def get_unit_frames(self, unit_idx: int) -> np.ndarray:
        """Return float32 SSL frames `[L, D]` for a single unit."""
        s = int(self.start_frame[unit_idx])
        e = int(self.end_frame[unit_idx])
        return self.get_frame_slice(s, e)

    def get_frame_slice(self, start: int, end: int) -> np.ndarray:
        """Return float32 SSL frames `[end-start, D]` from global frame offsets."""
        if self.is_pq:
            assert self.pq_codes is not None
            norms = self._pq_norms[start:end] if self._pq_norms is not None else None
            return self._decode_pq_codes(self.pq_codes[start:end], norms=norms)
        raw = np.asarray(self.frames[start:end], dtype=np.float32)
        if self.is_quantized and self.frame_scales is not None:
            raw *= self.frame_scales[start:end, None]
        return raw

    def get_frame(self, index: int) -> np.ndarray:
        """Return a single float32 SSL frame `[D]` at global frame `index`."""
        if self.is_pq:
            assert self.pq_codes is not None
            norms = (
                np.array([self._pq_norms[index]], dtype=np.float32)
                if self._pq_norms is not None
                else None
            )
            return self._decode_pq_codes(self.pq_codes[index], norms=norms)[0]
        raw = np.asarray(self.frames[index], dtype=np.float32)
        if self.is_quantized and self.frame_scales is not None:
            raw = raw * float(self.frame_scales[index])
        return raw

    def _decode_pq_rotated(self, indices: np.ndarray) -> np.ndarray:
        """Decode PQ codes in OPQ-rotated space (isometric to unrotated space for cosines)."""
        assert (
            self.pq_codes is not None
            and self._pq_centroids is not None
            and self._pq_m_idx is not None
        )
        c = np.asarray(self.pq_codes[indices], dtype=np.intp)
        x = self._pq_centroids[self._pq_m_idx, c].reshape(c.shape[0], self.feature_dim)
        if self._pq_mean_rot is not None:
            x = x + self._pq_mean_rot
        return x

    def get_boundary_vectors(self, unit_indices: np.ndarray) -> BoundaryVectors:
        """Fetch L2-normalized boundary and continuation frames for `unit_indices`.

        For OPQ+PQ databases, returns vectors in the OPQ-rotated coordinate frame, where
        all inner products and L2 norms are identical to unrotated space (since the OPQ
        rotation is orthogonal) without paying the `[4K, D] @ [D, D]` matmul per Viterbi step.
        """
        s = self.start_frame[unit_indices]
        e = self.end_frame[unit_indices]
        u_s = self.utt_start_frame[unit_indices]
        u_e = self.utt_end_frame[unit_indices]

        right_idx = np.maximum(e - 1, s)
        prev_idx = np.maximum(s - 1, u_s)
        next_idx = np.minimum(e, u_e - 1)

        if self.is_pq:
            n = len(unit_indices)
            stacked = _l2_normalize(
                self._decode_pq_rotated(np.concatenate([s, right_idx, prev_idx, next_idx]))
            )
            left_edge = stacked[:n]
            right_edge = stacked[n : 2 * n]
            prev_ctx = stacked[2 * n : 3 * n]
            next_ctx = stacked[3 * n :]
        else:
            # For symmetric per-frame INT8, L2 normalization is invariant to positive scalar scale.
            left_edge = _l2_normalize(np.asarray(self.frames[s], dtype=np.float32))
            right_edge = _l2_normalize(np.asarray(self.frames[right_idx], dtype=np.float32))
            prev_ctx = _l2_normalize(np.asarray(self.frames[prev_idx], dtype=np.float32))
            next_ctx = _l2_normalize(np.asarray(self.frames[next_idx], dtype=np.float32))

        return BoundaryVectors(
            left_edge=left_edge,
            right_edge=right_edge,
            prev_ctx=prev_ctx,
            next_ctx=next_ctx,
        )

    def sample_frame_pool(self, max_frames: int = 200_000, seed: int = 0) -> np.ndarray:
        """Return a float32 pool of frames sampled as whole contiguous utterances.

        Sampling whole utterances (rather than scattered single frames) preserves temporal
        adjacency required for multi-frame trajectory kNN-VC (`context_window > 1`).
        """
        if self.num_frames <= max_frames:
            return self.get_frame_slice(0, self.num_frames)

        # Identify unique utterance frame spans [utt_start, utt_end).
        _, first_pos = np.unique(self.utterance_id, return_index=True)
        utt_starts = self.utt_start_frame[first_pos]
        utt_ends = self.utt_end_frame[first_pos]

        rng = np.random.default_rng(seed)
        order = rng.permutation(len(first_pos))
        chunks: list[np.ndarray] = []
        collected = 0
        for idx in order:
            s = int(utt_starts[idx])
            e = int(utt_ends[idx])
            if e <= s:
                continue
            chunks.append(self.get_frame_slice(s, e))
            collected += e - s
            if collected >= max_frames:
                break
        if not chunks:
            return self.get_frame_slice(0, min(self.num_frames, max_frames))
        return np.concatenate(chunks, axis=0)[:max_frames]

    def export_quantized(self, output_dir: str | Path, chunk_size: int = 100_000) -> Path:
        """Export an INT8 per-frame quantized copy of this database (50% size of FP16)."""
        import shutil

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.db_dir / "units.npz", out / "units.npz")
        prosody_src = self.db_dir / "prosody_predictor.pt"
        if prosody_src.is_file():
            shutil.copy2(prosody_src, out / "prosody_predictor.pt")

        q_chunks: list[np.ndarray] = []
        s_chunks: list[np.ndarray] = []
        for start in range(0, self.num_frames, chunk_size):
            end = min(start + chunk_size, self.num_frames)
            f32 = self.get_frame_slice(start, end)
            scales = np.maximum(np.max(np.abs(f32), axis=-1), 1e-8) / 127.0
            q = np.clip(np.round(f32 / scales[:, None]), -127, 127).astype(np.int8)
            q_chunks.append(q)
            s_chunks.append(scales.astype(np.float16))

        np.save(out / "frames.npy", np.concatenate(q_chunks, axis=0))
        np.save(out / "frame_scales.npy", np.concatenate(s_chunks, axis=0))

        meta = dict(self.meta)
        meta["dtype"] = "int8"
        (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return out

    def export_pq(
        self,
        output_dir: str | Path,
        num_subquantizers: int = 128,
        use_opq: bool = True,
        opq_niter: int = 20,
        normalize_norms: bool = True,
        train_frames: int = 120_000,
        chunk_size: int = 100_000,
        seed: int = 0,
    ) -> tuple[Path, float]:
        """Export a FAISS OPQ + Product Quantization compressed copy of this database.

        Requires `faiss-cpu` (`uv sync --extra fast-knn`) at export time only; loading and
        decoding the exported database uses NumPy with zero FAISS runtime dependency.
        Returns `(output_path, mean_cosine_similarity)` measured on a random validation sample.
        """
        import shutil

        try:
            import faiss
        except ImportError as exc:
            raise ImportError(
                "faiss-cpu is required for export_pq(). Install with `uv sync --extra fast-knn`."
            ) from exc

        d = self.feature_dim
        m = int(num_subquantizers)
        if d % m != 0:
            raise ValueError(f"feature_dim ({d}) must be divisible by num_subquantizers ({m}).")
        d_sub = d // m

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        # Re-save units.npz compressed so metadata shrinks alongside PQ codes.
        raw_units = np.load(self.db_dir / "units.npz")
        np.savez_compressed(out / "units.npz", **{k: raw_units[k] for k in raw_units.files})
        prosody_src = self.db_dir / "prosody_predictor.pt"
        if prosody_src.is_file():
            shutil.copy2(prosody_src, out / "prosody_predictor.pt")

        # Sample training frames uniformly across the database.
        rng = np.random.default_rng(seed)
        n_train = min(self.num_frames, int(train_frames))
        if n_train < self.num_frames:
            train_idx = np.sort(rng.choice(self.num_frames, size=n_train, replace=False))
            x_train = self._decode_indices(train_idx)
        else:
            x_train = self.get_frame_slice(0, self.num_frames)

        if normalize_norms:
            x_train_unit = _l2_normalize(x_train)
        else:
            x_train_unit = x_train

        mean_vec = x_train_unit.mean(axis=0).astype(np.float32)
        x_train_c = np.ascontiguousarray(x_train_unit - mean_vec, dtype=np.float32)

        opq = None
        rotation: np.ndarray | None = None
        if use_opq:
            opq = faiss.OPQMatrix(d, m)
            opq.niter = int(opq_niter)
            opq.train(x_train_c)
            x_train_rot = np.ascontiguousarray(opq.apply_py(x_train_c), dtype=np.float32)
            rotation = faiss.vector_to_array(opq.A).reshape(d, d).astype(np.float32)
        else:
            x_train_rot = x_train_c

        pq = faiss.ProductQuantizer(d, m, 8)
        pq.train(x_train_rot)
        centroids = faiss.vector_to_array(pq.centroids).reshape(m, 256, d_sub).astype(np.float16)

        # Encode all frames in chunks directly into a memmapped uint8 array.
        codes_mm = np.lib.format.open_memmap(
            out / "pq_codes.npy", mode="w+", dtype=np.uint8, shape=(self.num_frames, m)
        )
        norms_all = np.empty(self.num_frames, dtype=np.float16) if normalize_norms else None

        for start in range(0, self.num_frames, chunk_size):
            end = min(start + chunk_size, self.num_frames)
            f32 = self.get_frame_slice(start, end)
            if normalize_norms and norms_all is not None:
                nrm = np.linalg.norm(f32, axis=-1)
                norms_all[start:end] = nrm.astype(np.float16)
                f_in = f32 / np.maximum(nrm[:, None], 1e-8)
            else:
                f_in = f32
            f_c = np.ascontiguousarray(f_in - mean_vec, dtype=np.float32)
            f_rot = np.ascontiguousarray(opq.apply_py(f_c), dtype=np.float32) if opq else f_c
            codes_mm[start:end] = pq.compute_codes(f_rot)

        codes_mm.flush()

        cb_dict: dict[str, np.ndarray] = {"centroids": centroids, "mean": mean_vec}
        if rotation is not None:
            cb_dict["rotation"] = rotation
        if norms_all is not None:
            cb_dict["norms"] = norms_all
        np.savez_compressed(out / "pq_codebook.npz", **cb_dict)

        meta = dict(self.meta)
        meta["dtype"] = "pq"
        meta["pq_m"] = m
        meta["pq_nbits"] = 8
        meta["pq_use_opq"] = bool(use_opq)
        meta["pq_normalize_norms"] = bool(normalize_norms)
        (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        # Measure exact reconstruction cosine similarity on up to 10k sampled frames.
        qdb = UnitDatabase(out, mmap=True)
        val_n = min(self.num_frames, 10_000)
        val_idx = np.sort(rng.choice(self.num_frames, size=val_n, replace=False))
        orig = self._decode_indices(val_idx)
        rec = qdb._decode_indices(val_idx)
        cos = (orig * rec).sum(axis=-1) / (
            np.maximum(np.linalg.norm(orig, axis=-1) * np.linalg.norm(rec, axis=-1), 1e-8)
        )
        return out, float(np.mean(cos))

    def available_phones(self) -> set[int]:
        """Return set of phone IDs present in this inventory."""
        return {pid for (pid, _) in self.buckets}

    def summary(self) -> dict:
        """Return human-readable inventory summary statistics."""
        if self.is_pq:
            feat_bytes = (self.db_dir / "pq_codes.npy").stat().st_size + (
                self.db_dir / "pq_codebook.npz"
            ).stat().st_size
        else:
            feat_bytes = (self.db_dir / "frames.npy").stat().st_size
            sc_p = self.db_dir / "frame_scales.npy"
            if sc_p.is_file():
                feat_bytes += sc_p.stat().st_size
        total_bytes = sum(p.stat().st_size for p in self.db_dir.iterdir() if p.is_file())
        return {
            "db_dir": str(self.db_dir),
            "db_type": self.meta.get("db_type", "half_phone"),
            "dtype": self.meta.get("dtype", "float16"),
            "num_utterances": self.meta["num_utterances"],
            "num_units": self.num_units,
            "num_frames": self.num_frames,
            "total_hours": self.meta["total_hours"],
            "feature_dim": self.feature_dim,
            "phones_covered": len(self.available_phones()),
            "frames_size_mb": round(feat_bytes / (1024 * 1024), 2),
            "total_size_mb": round(total_bytes / (1024 * 1024), 2),
        }

    def iter_unit_durations(self) -> Iterable[int]:
        """Yield frame length for every unit in the database."""
        return (int(e - s) for s, e in zip(self.start_frame, self.end_frame))
