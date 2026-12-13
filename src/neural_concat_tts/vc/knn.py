"""Zero-shot voice conversion in SSL space: standard kNN-VC, dual-layer, and Viterbi-kNN-VC."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class ViterbiVCResult:
    """Output of `viterbi_knn_vc`, including retrieved features and contiguity stats."""

    features: np.ndarray
    indices: np.ndarray
    contiguous_ratio: float
    num_jumps: int


def load_speaker_pool(
    path: str | Path | Iterable[str | Path],
    max_files: int = 1000,
    max_frames: int | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Load pre-extracted SSL features (`.pt`, `.npy`, or INT8 `.npz`) into `[N, D]` float32."""
    if isinstance(path, (str, Path)):
        p = Path(path)
        if p.is_file():
            files = [p]
        elif p.is_dir():
            files = sorted(
                [f for f in p.iterdir() if f.suffix in (".pt", ".npy", ".npz") and f.is_file()]
            )[:max_files]
        else:
            raise FileNotFoundError(f"Speaker feature path does not exist: {p}")
    else:
        files = [Path(f) for f in path][:max_files]

    if not files:
        raise ValueError(f"No .pt, .npy, or .npz feature files found in {path}")

    chunks: list[np.ndarray] = []
    for f in files:
        if f.suffix == ".npz":
            data = np.load(f)
            arr = np.asarray(data["frames"], dtype=np.float32)
            if "scales" in data:
                arr *= np.asarray(data["scales"], dtype=np.float32)[:, None]
        elif f.suffix == ".npy":
            arr = np.asarray(np.load(f), dtype=np.float32)
        else:
            tensor = torch.load(str(f), map_location="cpu", weights_only=False)
            arr = tensor.detach().cpu().numpy().astype(np.float32)
        if arr.ndim == 3:
            arr = arr.squeeze(0)
        if arr.ndim == 2 and arr.shape[0] > 0:
            chunks.append(arr)

    if not chunks:
        raise ValueError(f"Loaded feature files contained zero frames: {path}")

    pool = np.concatenate(chunks, axis=0)
    if max_frames is not None and pool.shape[0] > max_frames:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(pool.shape[0], size=max_frames, replace=False))
        pool = pool[idx]
    return pool


def _stack_context_windows(feats: torch.Tensor, window: int) -> torch.Tensor:
    """Concatenate `[t-r, ..., t, ..., t+r]` along feature dim with edge replication."""
    if window <= 1:
        return feats
    if window % 2 == 0:
        raise ValueError(f"context_window must be odd, got {window}")
    radius = window // 2
    padded = F.pad(feats.T.unsqueeze(0), (radius, radius), mode="replicate").squeeze(0).T
    t_len = feats.shape[0]
    slices = [padded[offset : offset + t_len] for offset in range(window)]
    return torch.cat(slices, dim=-1)


def _z_normalize(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Per-speaker / per-pool feature standardization to suppress global speaker offset."""
    return (x - x.mean(dim=0, keepdim=True)) / (x.std(dim=0, keepdim=True) + eps)


@torch.inference_mode()
def knn_vc(
    source_frames: np.ndarray | torch.Tensor,
    target_pool: np.ndarray | torch.Tensor,
    topk: int = 4,
    weighted_average: bool = False,
    context_window: int = 1,
    interpolation_rate: float = 1.0,
    chunk_size: int = 65536,
    device: str | torch.device | None = None,
    source_match_frames: np.ndarray | torch.Tensor | None = None,
    target_match_pool: np.ndarray | torch.Tensor | None = None,
    z_norm_match: bool = False,
) -> np.ndarray:
    """Convert `[T, D]` source SSL frames to a target speaker via chunked cosine kNN retrieval.

    Supports single-layer kNN-VC and dual-layer retrieval (`source_match_frames` /
    `target_match_pool` for matching, `target_pool` for synthesis).
    """
    src_np = np.asarray(source_frames, dtype=np.float32)
    if src_np.shape[0] == 0:
        return src_np.copy()

    if interpolation_rate <= 0.0:
        return src_np.copy()

    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device is None
        else torch.device(device)
    )
    src = torch.as_tensor(src_np, dtype=torch.float32, device=dev)
    pool_synth = torch.as_tensor(target_pool, dtype=torch.float32, device=dev)

    src_m = (
        src
        if source_match_frames is None
        else torch.as_tensor(source_match_frames, dtype=torch.float32, device=dev)
    )
    pool_m = (
        pool_synth
        if target_match_pool is None
        else torch.as_tensor(target_match_pool, dtype=torch.float32, device=dev)
    )

    if z_norm_match:
        src_m = _z_normalize(src_m)
        pool_m = _z_normalize(pool_m)

    k = min(max(int(topk), 1), int(pool_m.shape[0]))
    src_key = F.normalize(_stack_context_windows(src_m, context_window), p=2, dim=-1)

    t_len = src.shape[0]
    n_pool = pool_m.shape[0]

    best_sims = torch.full((t_len, k), -2.0, dtype=torch.float32, device=dev)
    best_idx = torch.zeros((t_len, k), dtype=torch.long, device=dev)

    pool_ctx_all = _stack_context_windows(pool_m, context_window) if context_window > 1 else pool_m

    for start in range(0, n_pool, chunk_size):
        end = min(start + chunk_size, n_pool)
        chunk_key = F.normalize(pool_ctx_all[start:end], p=2, dim=-1)
        sims = src_key @ chunk_key.T
        c_k = min(k, end - start)
        chunk_sims, chunk_local_idx = torch.topk(sims, k=c_k, dim=-1, largest=True)
        chunk_global_idx = chunk_local_idx + start

        merged_sims = torch.cat([best_sims, chunk_sims], dim=-1)
        merged_idx = torch.cat([best_idx, chunk_global_idx], dim=-1)
        best_sims, top_pos = torch.topk(merged_sims, k=k, dim=-1, largest=True)
        best_idx = torch.gather(merged_idx, dim=-1, index=top_pos)

    retrieved = pool_synth[best_idx]  # [T, k, D_synth]
    if weighted_average:
        dists = (1.0 - best_sims).clamp(min=1e-6)
        weights = 1.0 / dists
        weights = weights / weights.sum(dim=-1, keepdim=True)
        converted = (retrieved * weights.unsqueeze(-1)).sum(dim=1)
    else:
        converted = retrieved.mean(dim=1)

    if interpolation_rate < 1.0 and converted.shape == src.shape:
        alpha = float(interpolation_rate)
        converted = (1.0 - alpha) * src + alpha * converted

    return converted.cpu().numpy().astype(np.float32)


@torch.inference_mode()
def viterbi_knn_vc(
    source_match: np.ndarray | torch.Tensor,
    target_match: np.ndarray | torch.Tensor,
    target_synth: np.ndarray | torch.Tensor,
    target_utt_ids: np.ndarray | None = None,
    beam_k: int = 16,
    jump_penalty: float = 0.15,
    synth_join_weight: float = 0.5,
    z_norm_match: bool = True,
    context_window: int = 1,
    crossfade_jumps: int = 0,
    device: str | torch.device | None = None,
) -> ViterbiVCResult:
    """On-manifold `k=1` smooth-path Viterbi kNN-VC for phase-sensitive SSL features.

    Matches source frames against `target_match`, preserves contiguous successors `(j + 1)`
    within the same target utterance at zero transition cost, and minimizes match distance plus
    jump cost in `target_synth` space.
    """
    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device is None
        else torch.device(device)
    )
    src_m = torch.as_tensor(source_match, dtype=torch.float32, device=dev)
    tgt_m = torch.as_tensor(target_match, dtype=torch.float32, device=dev)
    tgt_s = torch.as_tensor(target_synth, dtype=torch.float32, device=dev)

    t_len = int(src_m.shape[0])
    n_pool = int(tgt_m.shape[0])
    if t_len == 0:
        return ViterbiVCResult(
            features=np.zeros((0, int(tgt_s.shape[1])), dtype=np.float32),
            indices=np.zeros(0, dtype=np.int64),
            contiguous_ratio=1.0,
            num_jumps=0,
        )

    if z_norm_match:
        src_m = _z_normalize(src_m)
        tgt_m = _z_normalize(tgt_m)

    src_key = F.normalize(_stack_context_windows(src_m, context_window), p=2, dim=-1)
    tgt_key = F.normalize(_stack_context_windows(tgt_m, context_window), p=2, dim=-1)
    tgt_s_norm = F.normalize(tgt_s, p=2, dim=-1)

    k = min(max(int(beam_k), 1), n_pool)

    top_sims = torch.full((t_len, k), -2.0, dtype=torch.float32, device=dev)
    top_idx = torch.zeros((t_len, k), dtype=torch.long, device=dev)
    chunk_size = 65536
    for start in range(0, n_pool, chunk_size):
        end = min(start + chunk_size, n_pool)
        sims = src_key @ tgt_key[start:end].T
        c_k = min(k, end - start)
        cs, ci = torch.topk(sims, k=c_k, dim=-1, largest=True)
        ci = ci + start
        ms = torch.cat([top_sims, cs], dim=-1)
        mi = torch.cat([top_idx, ci], dim=-1)
        top_sims, pos = torch.topk(ms, k=k, dim=-1, largest=True)
        top_idx = torch.gather(mi, dim=-1, index=pos)

    utt_ids = (
        torch.zeros(n_pool, dtype=torch.long, device=dev)
        if target_utt_ids is None
        else torch.as_tensor(target_utt_ids, dtype=torch.long, device=dev)
    )

    step_cands: list[torch.Tensor] = []
    backpointers: list[torch.Tensor] = []

    prev_cands = top_idx[0]
    prev_scores = 1.0 - top_sims[0]
    step_cands.append(prev_cands)
    backpointers.append(torch.full_like(prev_cands, -1))

    for t in range(1, t_len):
        base_cands = top_idx[t]
        base_emit = 1.0 - top_sims[t]

        # Retain contiguous successors (prev_j + 1) inside the same target utterance.
        succ = prev_cands + 1
        valid = succ < n_pool
        if valid.any():
            succ = succ[valid]
            same_utt = utt_ids[succ] == utt_ids[prev_cands[valid]]
            succ = succ[same_utt]
        else:
            succ = succ[:0]

        if succ.numel() > 0:
            # Exclude successors already in base_cands.
            is_dup = (succ[:, None] == base_cands[None, :]).any(dim=1)
            extra = succ[~is_dup]
            if extra.numel() > 0:
                extra_emit = 1.0 - (src_key[t : t + 1] @ tgt_key[extra].T).squeeze(0)
                cands = torch.cat([base_cands, extra], dim=0)
                emit = torch.cat([base_emit, extra_emit], dim=0)
            else:
                cands = base_cands
                emit = base_emit
        else:
            cands = base_cands
            emit = base_emit

        # Transition matrix [K_prev, K_curr]
        is_cont = (prev_cands[:, None] + 1 == cands[None, :]) & (
            utt_ids[prev_cands][:, None] == utt_ids[cands][None, :]
        )
        if synth_join_weight > 0.0:
            # Compare expected continuation (prev_j + 1 clamped) vs curr candidate in synth space.
            prev_next = torch.clamp(prev_cands + 1, max=n_pool - 1)
            same_next = utt_ids[prev_next] == utt_ids[prev_cands]
            prev_ref = torch.where(same_next, prev_next, prev_cands)
            s_dist = (1.0 - (tgt_s_norm[prev_ref] @ tgt_s_norm[cands].T)).clamp(min=0.0)
            trans = jump_penalty + synth_join_weight * s_dist
        else:
            trans = torch.full(
                (prev_cands.shape[0], cands.shape[0]),
                jump_penalty,
                dtype=torch.float32,
                device=dev,
            )
        trans = torch.where(is_cont, torch.zeros_like(trans), trans)

        total = prev_scores[:, None] + trans
        best_prev_scores, bptr = total.min(dim=0)
        scores = best_prev_scores + emit

        if cands.shape[0] > k:
            keep = torch.topk(scores, k=k, largest=False).indices
            cands = cands[keep]
            scores = scores[keep]
            bptr = bptr[keep]

        step_cands.append(cands)
        backpointers.append(bptr)
        prev_cands = cands
        prev_scores = scores

    best_pos = int(torch.argmin(prev_scores).item())
    chosen_idx = torch.empty(t_len, dtype=torch.long, device=dev)
    cur = best_pos
    for t in range(t_len - 1, -1, -1):
        chosen_idx[t] = step_cands[t][cur]
        if t > 0:
            cur = int(backpointers[t][cur].item())

    out_feats = tgt_s[chosen_idx].clone()
    idx_np = chosen_idx.cpu().numpy()
    utt_np = utt_ids.cpu().numpy()

    cont_count = 0
    jumps: list[int] = []
    for t in range(1, t_len):
        if idx_np[t] == idx_np[t - 1] + 1 and utt_np[idx_np[t]] == utt_np[idx_np[t - 1]]:
            cont_count += 1
        else:
            jumps.append(t)

    # Optional 1-frame gentle smoothing ONLY at non-contiguous jumps.
    if crossfade_jumps > 0 and jumps:
        for jt in jumps:
            j_prev = int(idx_np[jt - 1])
            j_curr = int(idx_np[jt])
            if j_prev + 1 < n_pool and utt_np[j_prev + 1] == utt_np[j_prev]:
                out_feats[jt] = 0.75 * out_feats[jt] + 0.25 * tgt_s[j_prev + 1]
            if j_curr - 1 >= 0 and utt_np[j_curr - 1] == utt_np[j_curr]:
                out_feats[jt - 1] = 0.75 * out_feats[jt - 1] + 0.25 * tgt_s[j_curr - 1]

    cont_ratio = cont_count / max(t_len - 1, 1) if t_len > 1 else 1.0
    return ViterbiVCResult(
        features=out_feats.cpu().numpy().astype(np.float32),
        indices=idx_np,
        contiguous_ratio=float(cont_ratio),
        num_jumps=len(jumps),
    )
