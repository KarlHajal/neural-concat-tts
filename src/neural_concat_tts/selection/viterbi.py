"""Vectorized beam-pruned Viterbi search for half-phone SSL unit selection."""

from __future__ import annotations

import numpy as np

from neural_concat_tts.frontend.phoneset import ID_TO_PHONE, PHONOLOGICAL_DIST
from neural_concat_tts.inventory.unit_db import UnitDatabase
from neural_concat_tts.selection.costs import (
    JoinWeights,
    TargetWeights,
    compute_join_matrix,
    compute_target_costs,
)
from neural_concat_tts.selection.prosody import ProsodyPredictor
from neural_concat_tts.types import HalfPhoneTarget, SelectedUnit, SelectionResult


class HalfPhoneViterbiSelector:
    """Selects an optimal half-phone unit path using linguistic target and SSL join costs."""

    def __init__(
        self,
        db: UnitDatabase,
        target_weights: TargetWeights | None = None,
        join_weights: JoinWeights | None = None,
        prosody_predictor: ProsodyPredictor | None = None,
        max_candidates: int = 64,
        top_beam: int = 32,
    ) -> None:
        self.db = db
        self.target_weights = target_weights or TargetWeights()
        self.join_weights = join_weights or JoinWeights()
        self.prosody_predictor = prosody_predictor
        self.max_candidates = max(int(max_candidates), 1)
        self.top_beam = max(int(top_beam), 0)
        self._available_phones = sorted(db.available_phones())
        if not self._available_phones:
            raise ValueError("UnitDatabase contains no phone buckets.")

    def _lookup_bucket(self, target: HalfPhoneTarget) -> tuple[np.ndarray, bool]:
        """Return `(candidate_unit_indices, used_backoff)` for `target`."""
        cands = self.db.candidates_for(target.phone_id, target.half)
        if len(cands) > 0:
            return cands, False

        # Try the other half of the same phone before backing off to another phone.
        other_half = 1 - target.half
        cands = self.db.candidates_for(target.phone_id, other_half)
        if len(cands) > 0:
            return cands, True

        # Phonological backoff: nearest available phone in articulatory feature space.
        avail = np.asarray(self._available_phones, dtype=np.int32)
        dists = PHONOLOGICAL_DIST[avail, target.phone_id]
        best_phone = int(avail[int(np.argmin(dists))])
        cands = self.db.candidates_for(best_phone, target.half)
        if len(cands) == 0:
            cands = self.db.candidates_for(best_phone, other_half)
        return cands, True

    def _select_candidates_with_continuity(
        self,
        bucket: np.ndarray,
        target: HalfPhoneTarget,
        prev_survivors: np.ndarray | None,
        pred_dur: float | None = None,
        pred_f0: float | None = None,
        pred_eng: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Pre-filter `bucket` to top-K by target cost while preserving contiguous continuations."""
        raw_tcosts = compute_target_costs(
            self.db,
            bucket,
            target,
            self.target_weights,
            pred_duration_z=pred_dur,
            pred_log_f0=pred_f0,
            pred_log_energy=pred_eng,
        )

        if len(bucket) <= self.max_candidates:
            order = np.argsort(raw_tcosts)
            return bucket[order], raw_tcosts[order]

        # O(N) top-K selection by target cost.
        k = self.max_candidates
        part = np.argpartition(raw_tcosts, k - 1)[:k]
        selected_pos = part[np.argsort(raw_tcosts[part])]
        selected_ids = bucket[selected_pos]
        selected_costs = raw_tcosts[selected_pos]

        # Explicitly retain contiguous successors (unit_idx + 1) of previous survivors if they
        # match this target's (phone_id, half) so long natural spans are never prematurely pruned.
        if prev_survivors is not None and len(prev_survivors) > 0:
            next_ids = prev_survivors + 1
            valid = next_ids < self.db.num_units
            next_ids = next_ids[valid]
            if len(next_ids) > 0:
                prev_matched = prev_survivors[valid]
                same_utt = self.db.utterance_id[next_ids] == self.db.utterance_id[prev_matched]
                same_seq = self.db.seq_index[next_ids] == (self.db.seq_index[prev_matched] + 1)
                same_phone = self.db.phone_id[next_ids] == target.phone_id
                same_half = self.db.half[next_ids] == target.half
                cont_ids = next_ids[same_utt & same_seq & same_phone & same_half]
                if len(cont_ids) > 0:
                    existing = set(selected_ids.tolist())
                    extra = np.asarray(
                        [uid for uid in cont_ids.tolist() if uid not in existing],
                        dtype=np.int32,
                    )
                    if len(extra) > 0:
                        extra_costs = compute_target_costs(
                            self.db,
                            extra,
                            target,
                            self.target_weights,
                            pred_duration_z=pred_dur,
                            pred_log_f0=pred_f0,
                            pred_log_energy=pred_eng,
                        )
                        selected_ids = np.concatenate([selected_ids, extra])
                        selected_costs = np.concatenate([selected_costs, extra_costs])

        return selected_ids, selected_costs

    def select(self, targets: list[HalfPhoneTarget]) -> SelectionResult:
        """Run Viterbi search over `targets` and return the optimal `SelectionResult`."""
        if not targets:
            return SelectionResult()

        prosody = (
            self.prosody_predictor.predict(targets) if self.prosody_predictor is not None else None
        )

        n_steps = len(targets)
        step_candidates: list[np.ndarray] = []
        step_tcosts: list[np.ndarray] = []
        backpointers: list[np.ndarray] = []
        chosen_join_costs: list[np.ndarray] = []
        backoff_count = 0

        prev_cands: np.ndarray | None = None
        prev_scores: np.ndarray | None = None
        prev_bvecs = None

        for t, target in enumerate(targets):
            bucket, backed_off = self._lookup_bucket(target)
            if backed_off:
                backoff_count += 1

            p_dur = float(prosody.duration_z[t]) if prosody is not None else None
            p_f0 = float(prosody.log_f0[t]) if prosody is not None else None
            p_eng = float(prosody.log_energy[t]) if prosody is not None else None

            cands, tcosts = self._select_candidates_with_continuity(
                bucket, target, prev_cands, pred_dur=p_dur, pred_f0=p_f0, pred_eng=p_eng
            )
            bvecs = self.db.get_boundary_vectors(cands)

            if t == 0:
                scores = tcosts.copy()
                bptr = np.full(len(cands), -1, dtype=np.int32)
                jcost_chosen = np.zeros(len(cands), dtype=np.float32)
            else:
                assert prev_cands is not None and prev_scores is not None and prev_bvecs is not None
                join_mat = compute_join_matrix(
                    db=self.db,
                    prev_indices=prev_cands,
                    curr_indices=cands,
                    prev_bvecs=prev_bvecs,
                    curr_bvecs=bvecs,
                    prev_target=targets[t - 1],
                    curr_target=target,
                    weights=self.join_weights,
                )
                total_mat = prev_scores[:, None] + join_mat
                bptr = np.argmin(total_mat, axis=0).astype(np.int32)
                col_idx = np.arange(len(cands))
                jcost_chosen = join_mat[bptr, col_idx]
                scores = total_mat[bptr, col_idx] + tcosts

            # Optional Viterbi beam pruning on cumulative scores.
            if self.top_beam > 0 and len(cands) > self.top_beam:
                keep = np.argpartition(scores, self.top_beam - 1)[: self.top_beam]
                keep = keep[np.argsort(scores[keep])]
                cands = cands[keep]
                tcosts = tcosts[keep]
                scores = scores[keep]
                bptr = bptr[keep]
                jcost_chosen = jcost_chosen[keep]
                bvecs = self.db.get_boundary_vectors(cands)

            step_candidates.append(cands)
            step_tcosts.append(tcosts)
            backpointers.append(bptr)
            chosen_join_costs.append(jcost_chosen)

            prev_cands = cands
            prev_scores = scores
            prev_bvecs = bvecs

        # Backtrack best path.
        assert prev_scores is not None
        best_idx = int(np.argmin(prev_scores))
        total_cost = float(prev_scores[best_idx])

        path_positions = [0] * n_steps
        cur = best_idx
        for t in range(n_steps - 1, -1, -1):
            path_positions[t] = cur
            if t > 0:
                cur = int(backpointers[t][cur])

        units: list[SelectedUnit] = []
        total_tcost = 0.0
        total_jcost = 0.0
        num_joins = 0
        num_contiguous = 0

        for t, pos in enumerate(path_positions):
            uid = int(step_candidates[t][pos])
            tc = float(step_tcosts[t][pos])
            jc = float(chosen_join_costs[t][pos])
            utt_id = int(self.db.utterance_id[uid])
            seq_idx = int(self.db.seq_index[uid])

            contiguous = False
            if t > 0:
                prev_u = units[-1]
                contiguous = utt_id == prev_u.utterance_id and seq_idx == prev_u.seq_index + 1
                if contiguous:
                    num_contiguous += 1
                else:
                    num_joins += 1

            total_tcost += tc
            total_jcost += jc
            units.append(
                SelectedUnit(
                    unit_idx=uid,
                    utterance_id=utt_id,
                    seq_index=seq_idx,
                    phone=ID_TO_PHONE[int(self.db.phone_id[uid])],
                    half=int(self.db.half[uid]),
                    start_frame=int(self.db.start_frame[uid]),
                    end_frame=int(self.db.end_frame[uid]),
                    target_cost=tc,
                    join_cost=jc,
                    contiguous_with_prev=contiguous,
                )
            )

        return SelectionResult(
            units=units,
            total_cost=total_cost,
            total_target_cost=total_tcost,
            total_join_cost=total_jcost,
            num_joins=num_joins,
            num_contiguous_links=num_contiguous,
            backoff_count=backoff_count,
        )
