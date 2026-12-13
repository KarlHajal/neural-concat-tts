"""Linguistic target costs and SSL-native continuation join costs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from neural_concat_tts.frontend.phoneset import (
    PHONOLOGICAL_DIST,
    SIL_ID,
    UNSTABLE_MIDPOINT_IDS,
)
from neural_concat_tts.inventory.unit_db import BoundaryVectors, UnitDatabase
from neural_concat_tts.types import HalfPhoneTarget


@dataclass
class TargetWeights:
    """Weights for linguistic and prosodic target cost terms."""

    phone_mismatch: float = 100.0
    left_phone: float = 2.5
    right_phone: float = 2.5
    half_context_bias: float = 0.5
    left2_phone: float = 0.5
    right2_phone: float = 0.5
    stress: float = 1.2
    word_position: float = 0.8
    phrase_position: float = 0.8
    break_after: float = 1.5
    duration_z: float = 0.3
    pred_duration_z: float = 0.5
    pred_log_f0: float = 1.0
    pred_log_energy: float = 0.2


@dataclass
class JoinWeights:
    """Weights for SSL-domain and acoustic join cost terms."""

    ssl_continuation: float = 4.0
    ssl_direct: float = 1.0
    f0_continuity: float = 0.6
    voicing_mismatch: float = 0.8
    energy_continuity: float = 0.3
    boundary_type_penalty: float = 0.5
    unstable_midpoint_penalty: float = 1.5


def compute_target_costs(
    db: UnitDatabase,
    cand_indices: np.ndarray,
    target: HalfPhoneTarget,
    weights: TargetWeights,
    pred_duration_z: float | None = None,
    pred_log_f0: float | None = None,
    pred_log_energy: float | None = None,
) -> np.ndarray:
    """Compute vectorized target cost `[K]` for candidate units against `target`."""
    k = len(cand_indices)
    if k == 0:
        return np.empty(0, dtype=np.float32)

    costs = np.zeros(k, dtype=np.float32)

    # Phone identity mismatch (nonzero only during rare phonological backoff).
    c_phone = db.phone_id[cand_indices]
    if weights.phone_mismatch > 0.0:
        costs += weights.phone_mismatch * PHONOLOGICAL_DIST[c_phone, target.phone_id]

    # Graded triphone and quinphone context distances via articulatory feature matrix.
    # Half-phones coarticulate most strongly with their adjacent boundary (left for half 0,
    # right for half 1), so shift immediate-neighbor emphasis toward that side.
    bias = float(np.clip(weights.half_context_bias, 0.0, 1.0))
    left_scale = (1.0 + bias) if target.half == 0 else (1.0 - bias)
    right_scale = (1.0 - bias) if target.half == 0 else (1.0 + bias)

    if weights.left_phone > 0.0:
        costs += (
            weights.left_phone
            * left_scale
            * PHONOLOGICAL_DIST[db.prev_phone_id[cand_indices], target.prev_phone_id]
        )
    if weights.right_phone > 0.0:
        costs += (
            weights.right_phone
            * right_scale
            * PHONOLOGICAL_DIST[db.next_phone_id[cand_indices], target.next_phone_id]
        )
    if weights.left2_phone > 0.0:
        costs += (
            weights.left2_phone
            * PHONOLOGICAL_DIST[db.prev2_phone_id[cand_indices], target.prev2_phone_id]
        )
    if weights.right2_phone > 0.0:
        costs += (
            weights.right2_phone
            * PHONOLOGICAL_DIST[db.next2_phone_id[cand_indices], target.next2_phone_id]
        )

    # Lexical stress match on vowels.
    if weights.stress > 0.0 and target.stress >= 0:
        c_stress = db.stress[cand_indices]
        stress_pen = np.where(
            c_stress == target.stress,
            0.0,
            np.where((c_stress > 0) & (target.stress > 0), 0.4, 1.0),
        ).astype(np.float32)
        costs += weights.stress * stress_pen

    # Word and phrase positions.
    if weights.word_position > 0.0:
        costs += weights.word_position * (
            db.word_position[cand_indices] != int(target.word_position)
        )
    if weights.phrase_position > 0.0:
        costs += weights.phrase_position * (
            db.phrase_position[cand_indices] != int(target.phrase_position)
        )

    # Prosodic break level after this unit (captures pre-pausal lengthening and phrase finality).
    if weights.break_after > 0.0:
        brk_diff = np.abs(
            db.break_after[cand_indices].astype(np.float32) - float(target.break_after)
        )
        costs += weights.break_after * (brk_diff / 3.0)

    # Penalize extreme outlier durations (> 1.5 std from phone-half mean) to avoid noisy alignments.
    if weights.duration_z > 0.0:
        excess = np.maximum(np.abs(db.duration_z[cand_indices]) - 1.5, 0.0)
        costs += weights.duration_z * excess

    # Optional predicted prosody target matching (when ProsodyPredictor is enabled).
    if pred_duration_z is not None and weights.pred_duration_z > 0.0:
        costs += weights.pred_duration_z * np.abs(db.duration_z[cand_indices] - pred_duration_z)

    if pred_log_f0 is not None and weights.pred_log_f0 > 0.0 and target.phone_id != SIL_ID:
        v_s = db.voiced_start[cand_indices] == 1
        v_e = db.voiced_end[cand_indices] == 1
        voiced = v_s | v_e
        cand_f0 = np.where(
            v_s & v_e,
            0.5 * (db.log_f0_start[cand_indices] + db.log_f0_end[cand_indices]),
            np.where(v_s, db.log_f0_start[cand_indices], db.log_f0_end[cand_indices]),
        )
        costs += weights.pred_log_f0 * np.where(voiced, np.abs(cand_f0 - pred_log_f0), 0.0)

    if pred_log_energy is not None and weights.pred_log_energy > 0.0 and target.phone_id != SIL_ID:
        cand_eng = 0.5 * (db.energy_start[cand_indices] + db.energy_end[cand_indices])
        costs += weights.pred_log_energy * np.abs(cand_eng - pred_log_energy)

    return costs


def compute_join_matrix(
    db: UnitDatabase,
    prev_indices: np.ndarray,
    curr_indices: np.ndarray,
    prev_bvecs: BoundaryVectors,
    curr_bvecs: BoundaryVectors,
    prev_target: HalfPhoneTarget,
    curr_target: HalfPhoneTarget,
    weights: JoinWeights,
) -> np.ndarray:
    """Compute `[K_prev, K_curr]` join cost matrix with zero-cost contiguous spans."""
    k_prev = len(prev_indices)
    k_curr = len(curr_indices)
    join = np.zeros((k_prev, k_curr), dtype=np.float32)

    # Bidirectional SSL continuation distance:
    # compares source continuation after prev against start of curr, and end of prev against
    # source predecessor before curr. Equals 0 when acoustic/contextual trajectories agree.
    if weights.ssl_continuation > 0.0:
        fwd_sim = prev_bvecs.next_ctx @ curr_bvecs.left_edge.T
        bwd_sim = prev_bvecs.right_edge @ curr_bvecs.prev_ctx.T
        ssl_cont = 0.5 * ((1.0 - fwd_sim) + (1.0 - bwd_sim))
        np.clip(ssl_cont, 0.0, 2.0, out=ssl_cont)
        join += weights.ssl_continuation * ssl_cont

    # Direct boundary-frame cosine distance.
    if weights.ssl_direct > 0.0:
        direct = 1.0 - (prev_bvecs.right_edge @ curr_bvecs.left_edge.T)
        np.clip(direct, 0.0, 2.0, out=direct)
        join += weights.ssl_direct * direct

    involving_silence = prev_target.phone_id == SIL_ID or curr_target.phone_id == SIL_ID

    if not involving_silence:
        # F0 and voicing continuity across non-silence joins.
        v_prev = db.voiced_end[prev_indices][:, None]
        v_curr = db.voiced_start[curr_indices][None, :]
        both_voiced = (v_prev == 1) & (v_curr == 1)

        if weights.f0_continuity > 0.0:
            f0_diff = np.abs(
                db.log_f0_end[prev_indices][:, None] - db.log_f0_start[curr_indices][None, :]
            )
            join += weights.f0_continuity * np.where(both_voiced, f0_diff, 0.0)

        if weights.voicing_mismatch > 0.0:
            join += weights.voicing_mismatch * (v_prev != v_curr).astype(np.float32)

        if weights.energy_continuity > 0.0:
            e_diff = np.abs(
                db.energy_end[prev_indices][:, None] - db.energy_start[curr_indices][None, :]
            )
            join += weights.energy_continuity * e_diff

        # Structural join-point priors:
        # 1. Phone-boundary joins (half 1 -> half 0) break coarticulation more than mid-phone joins.
        if prev_target.half == 1 and curr_target.half == 0 and weights.boundary_type_penalty > 0.0:
            join += weights.boundary_type_penalty

        # 2. Mid-phone joins inside stops/affricates split closure from burst; discourage strongly.
        if (
            prev_target.half == 0
            and curr_target.half == 1
            and prev_target.phone_id in UNSTABLE_MIDPOINT_IDS
            and weights.unstable_midpoint_penalty > 0.0
        ):
            join += weights.unstable_midpoint_penalty
    else:
        # Silence boundaries naturally tolerate splices with lower penalty.
        join *= 0.25

    # Exact contiguous source adjacency always has zero join cost.
    is_contiguous = (
        db.utterance_id[prev_indices][:, None] == db.utterance_id[curr_indices][None, :]
    ) & (db.seq_index[prev_indices][:, None] + 1 == db.seq_index[curr_indices][None, :])
    join = np.where(is_contiguous, 0.0, join).astype(np.float32)
    return join
