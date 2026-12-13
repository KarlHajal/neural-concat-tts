"""Diphone baseline synthesizer in SSL representation space."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from neural_concat_tts.inventory.diphone_db import DiphoneDatabase
from neural_concat_tts.types import PhoneToken


@dataclass
class DiphoneSynthesisResult:
    """Output of a diphone baseline synthesis pass."""

    features: np.ndarray
    diphone_keys: list[str]
    backoff_count: int


class DiphoneSelector:
    """Concatenates single-instance diphone SSL segments with optional overlap crossfade."""

    def __init__(
        self,
        db: DiphoneDatabase,
        crossfade_frames: int = 1,
    ) -> None:
        self.db = db
        self.crossfade_frames = max(int(crossfade_frames), 0)

    def synthesize_features(self, phones: list[PhoneToken]) -> DiphoneSynthesisResult:
        """Generate a `[T, D]` SSL feature sequence from a phone sequence."""
        if len(phones) < 2:
            return DiphoneSynthesisResult(
                features=np.zeros((0, self.db.feature_dim), dtype=np.float32),
                diphone_keys=[],
                backoff_count=0,
            )

        keys: list[str] = []
        segments: list[np.ndarray] = []
        backoffs = 0

        for left_tok, right_tok in zip(phones[:-1], phones[1:]):
            entry, backed_off = self.db.lookup(left_tok.phone, right_tok.phone)
            if backed_off:
                backoffs += 1
            keys.append(entry.key)
            seg = self.db.get_frames(entry)
            if seg.shape[0] > 0:
                segments.append(seg)

        if not segments:
            return DiphoneSynthesisResult(
                features=np.zeros((0, self.db.feature_dim), dtype=np.float32),
                diphone_keys=keys,
                backoff_count=backoffs,
            )

        stitched = self._concat_with_crossfade(segments)
        return DiphoneSynthesisResult(
            features=stitched,
            diphone_keys=keys,
            backoff_count=backoffs,
        )

    def _concat_with_crossfade(self, segments: list[np.ndarray]) -> np.ndarray:
        if self.crossfade_frames <= 0 or len(segments) == 1:
            return np.concatenate(segments, axis=0)

        out = segments[0].copy()
        for nxt in segments[1:]:
            overlap = min(self.crossfade_frames, out.shape[0], nxt.shape[0])
            if overlap <= 0:
                out = np.concatenate([out, nxt], axis=0)
                continue
            weights = np.linspace(0.0, 1.0, overlap + 2, dtype=np.float32)[1:-1, None]
            blended = (1.0 - weights) * out[-overlap:] + weights * nxt[:overlap]
            out = np.concatenate([out[:-overlap], blended, nxt[overlap:]], axis=0)
        return out
