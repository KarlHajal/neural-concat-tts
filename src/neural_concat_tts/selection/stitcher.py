"""SSL feature-domain stitching with contiguous span merging, splice search, and crossfading."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from neural_concat_tts.inventory.unit_db import UnitDatabase
from neural_concat_tts.types import SelectionResult


@dataclass
class _Span:
    """A maximal contiguous source segment merged from one or more selected units."""

    start_frame: int
    end_frame: int
    utt_start: int
    utt_end: int


def _cosine_dist(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 1.0
    return float(1.0 - np.dot(a, b) / (na * nb))


class FeatureStitcher:
    """Concatenates selected units into a smooth `[T, D]` SSL feature sequence.

    Contiguous units from the same source utterance are sliced as a single unbroken
    block. Non-contiguous joins optionally search +/- `splice_search_radius` frames
    to minimize bidirectional SSL continuation distance, then apply a duration-preserving
    raised-cosine blend over `crossfade_frames` using source boundary context.
    """

    def __init__(
        self,
        splice_search_radius: int = 1,
        crossfade_frames: int = 1,
    ) -> None:
        self.splice_search_radius = max(int(splice_search_radius), 0)
        self.crossfade_frames = max(int(crossfade_frames), 0)

    def stitch(self, db: UnitDatabase, selection: SelectionResult) -> np.ndarray:
        """Build the concatenated `[T, D]` float32 feature trajectory from `selection`."""
        if not selection.units:
            return np.zeros((0, db.feature_dim), dtype=np.float32)

        # 1. Collapse consecutive contiguous units into maximal unbroken source spans.
        spans: list[_Span] = []
        for u in selection.units:
            u_s = int(db.utt_start_frame[u.unit_idx])
            u_e = int(db.utt_end_frame[u.unit_idx])
            if spans and u.contiguous_with_prev and u.start_frame >= spans[-1].start_frame:
                spans[-1].end_frame = max(spans[-1].end_frame, u.end_frame)
            else:
                spans.append(_Span(u.start_frame, u.end_frame, u_s, u_e))

        # 2. Optimal splice-point refinement at each non-contiguous join.
        if self.splice_search_radius > 0 and len(spans) > 1:
            self._refine_splices(db, spans)

        # 3. Extract span frames and apply duration-preserving join-only crossfade.
        segments: list[np.ndarray] = []
        for idx, span in enumerate(spans):
            seg = db.get_frame_slice(span.start_frame, span.end_frame).copy()
            if seg.shape[0] == 0:
                continue

            if idx > 0 and self.crossfade_frames > 0 and segments:
                prev_span = spans[idx - 1]
                self._blend_join(db, segments[-1], prev_span, seg, span)

            segments.append(seg)

        if not segments:
            return np.zeros((0, db.feature_dim), dtype=np.float32)
        return np.concatenate(segments, axis=0)

    def _refine_splices(self, db: UnitDatabase, spans: list[_Span]) -> None:
        """Adjust adjacent span boundaries by +/- radius to minimize SSL continuation distance."""
        r = self.splice_search_radius
        for i in range(len(spans) - 1):
            left = spans[i]
            right = spans[i + 1]

            best_score = float("inf")
            best_end = left.end_frame
            best_start = right.start_frame

            for d_end in range(-r, r + 1):
                cand_end = left.end_frame + d_end
                if cand_end <= left.start_frame or cand_end > left.utt_end:
                    continue
                left_last = db.get_frame(cand_end - 1)
                left_next = db.get_frame(min(cand_end, left.utt_end - 1))

                for d_start in range(-r, r + 1):
                    cand_start = right.start_frame + d_start
                    if cand_start >= right.end_frame or cand_start < right.utt_start:
                        continue
                    right_first = db.get_frame(cand_start)
                    right_prev = db.get_frame(max(cand_start - 1, right.utt_start))

                    # Prefer small shifts slightly when distances tie so durations stay faithful.
                    shift_reg = 0.01 * (abs(d_end) + abs(d_start))
                    score = (
                        0.5
                        * (
                            _cosine_dist(left_next, right_first)
                            + _cosine_dist(left_last, right_prev)
                        )
                        + shift_reg
                    )
                    if score < best_score:
                        best_score = score
                        best_end = cand_end
                        best_start = cand_start

            left.end_frame = best_end
            right.start_frame = best_start

    def _blend_join(
        self,
        db: UnitDatabase,
        prev_seg: np.ndarray,
        prev_span: _Span,
        curr_seg: np.ndarray,
        curr_span: _Span,
    ) -> None:
        """Duration-preserving raised-cosine blend across a non-contiguous splice.

        Blends the tail of `prev_seg` with source pre-context of `curr_span` and the head
        of `curr_seg` with source post-context of `prev_span`, smoothing discontinuities
        without shortening short phones.
        """
        c = min(self.crossfade_frames, prev_seg.shape[0], curr_seg.shape[0])
        if c <= 0:
            return

        # Raised-cosine weights across 2*c positions spanning [prev tail | curr head].
        t = np.linspace(0.0, np.pi, 2 * c + 2, dtype=np.float32)[1:-1]
        alpha_curr = 0.5 * (1.0 - np.cos(t))  # rises smoothly from ~0 to ~1

        # Left side (tail of prev_seg): blend with pre-context frames before curr_span.
        for k in range(c):
            ctx_idx = max(curr_span.start_frame - (c - k), curr_span.utt_start)
            ctx_frame = db.get_frame(ctx_idx)
            w = float(alpha_curr[k]) * 0.5  # gentle blend keeps left-side phonetic identity intact
            prev_seg[-c + k] = (1.0 - w) * prev_seg[-c + k] + w * ctx_frame

        # Right side (head of curr_seg): blend with post-context frames after prev_span.
        for k in range(c):
            ctx_idx = min(prev_span.end_frame + k, prev_span.utt_end - 1)
            ctx_frame = db.get_frame(ctx_idx)
            w = float(1.0 - alpha_curr[c + k]) * 0.5
            curr_seg[k] = (1.0 - w) * curr_seg[k] + w * ctx_frame
