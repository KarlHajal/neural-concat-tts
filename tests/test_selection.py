"""Tests for SSL-native half-phone Viterbi unit selection and feature stitching."""

from pathlib import Path

import numpy as np

from neural_concat_tts.frontend import PHONE_TO_ID, TextFrontend
from neural_concat_tts.inventory import UnitDatabase, UnitDatabaseBuilder, annotate_aligned_phones
from neural_concat_tts.inventory.alignment import AlignedPhone
from neural_concat_tts.selection import FeatureStitcher, HalfPhoneViterbiSelector, JoinWeights


def _make_aligned_from_tokens(tokens, phone_dur_s: float = 0.08) -> list[AlignedPhone]:
    out = []
    t = 0.0
    for tok in tokens:
        out.append(
            AlignedPhone(
                phone=tok.phone,
                phone_id=tok.phone_id,
                stress=tok.stress,
                start_s=t,
                end_s=t + phone_dur_s,
            )
        )
        t += phone_dur_s
    return out


def test_viterbi_recovers_exact_contiguous_span(tmp_path: Path):
    fe = TextFrontend()
    sentence = "the cat sat"
    phones, targets = fe.text_to_targets(sentence)

    rng = np.random.default_rng(7)
    builder = UnitDatabaseBuilder(feature_dim=16, storage_dtype="float32")

    # Add 5 distractor utterances with random features and slightly shifted contexts.
    for i in range(5):
        aligned = _make_aligned_from_tokens(phones)
        annotated = annotate_aligned_phones(aligned, phones)
        n_frames = int(round(aligned[-1].end_s / 0.02))
        builder.add_utterance(
            f"dist_{i}", rng.standard_normal((n_frames, 16)).astype(np.float32), annotated
        )

    # Add the exact target utterance as utt 5.
    aligned = _make_aligned_from_tokens(phones)
    annotated = annotate_aligned_phones(aligned, phones)
    n_frames = int(round(aligned[-1].end_s / 0.02))
    target_feats = rng.standard_normal((n_frames, 16)).astype(np.float32)
    builder.add_utterance("exact", target_feats, annotated)

    db = UnitDatabase(builder.save(tmp_path / "db"))
    # Even with a tight candidate cap, continuity preservation must keep an unbroken path.
    selector = HalfPhoneViterbiSelector(db, max_candidates=2, top_beam=8)
    result = selector.select(targets)

    assert result.backoff_count == 0
    assert result.num_joins == 0
    assert result.contiguous_ratio == 1.0

    stitcher = FeatureStitcher(splice_search_radius=1, crossfade_frames=1)
    stitched = stitcher.stitch(db, result)
    assert stitched.shape[1] == 16
    assert stitched.shape[0] > 0


def test_bidirectional_ssl_continuation_prefers_matching_trajectory(tmp_path: Path):
    """When two candidate right-halves have identical linguistic context, Viterbi must choose
    the one whose WavLM trajectory matches the previous unit's continuation frame."""
    dim = 16
    builder = UnitDatabaseBuilder(feature_dim=dim, storage_dtype="float32")

    # Create a smooth unit vector trajectory u0 -> u1 -> u2.
    u_a = np.zeros(dim, dtype=np.float32)
    u_a[0] = 1.0
    u_b = np.zeros(dim, dtype=np.float32)
    u_b[1] = 1.0
    u_bad = np.zeros(dim, dtype=np.float32)
    u_bad[2] = 1.0

    fe = TextFrontend()
    # Utterance 0 has SIL + AA (left=u_a, right=u_b -> next_ctx of left half is u_b!) + SIL
    toks0 = fe.text_to_phones("ah")
    al0 = _make_aligned_from_tokens(toks0, phone_dur_s=0.08)
    an0 = annotate_aligned_phones(al0, toks0)
    f0 = np.zeros((12, dim), dtype=np.float32)
    f0[:] = u_a
    f0[6:8] = u_b  # right half of AA starts with u_b
    builder.add_utterance("utt0", f0, an0)

    # Utterance 1 has identical phone sequence, but AA right half starts with u_bad.
    f1 = np.zeros((12, dim), dtype=np.float32)
    f1[:] = u_a
    f1[6:8] = u_bad
    builder.add_utterance("utt1", f1, an0)

    # Utterance 2 has AA right half with u_b, and pre-context u_a, to test cross-utterance join.
    f2 = np.zeros((12, dim), dtype=np.float32)
    f2[:] = u_bad
    f2[5] = u_a  # prev_ctx before right half (frame 6)
    f2[6:8] = u_b  # left_edge of right half matches u_b
    builder.add_utterance("utt2", f2, an0)

    db = UnitDatabase(builder.save(tmp_path / "traj_db"))
    _, targets = fe.text_to_targets("ah")
    # Test join matrix between utt0's AA-left and {utt1, utt2}'s AA-right.
    from neural_concat_tts.selection.costs import compute_join_matrix

    aa_id = PHONE_TO_ID["AA"]
    left_cands = db.candidates_for(aa_id, 0)
    right_cands = db.candidates_for(aa_id, 1)
    u0_left = left_cands[db.utterance_id[left_cands] == 0]
    u1_right = right_cands[db.utterance_id[right_cands] == 1]
    u2_right = right_cands[db.utterance_id[right_cands] == 2]
    pair_right = np.concatenate([u1_right, u2_right])

    jmat = compute_join_matrix(
        db=db,
        prev_indices=u0_left,
        curr_indices=pair_right,
        prev_bvecs=db.get_boundary_vectors(u0_left),
        curr_bvecs=db.get_boundary_vectors(pair_right),
        prev_target=targets[1],
        curr_target=targets[2],
        weights=JoinWeights(
            ssl_continuation=4.0,
            ssl_direct=0.0,
            f0_continuity=0.0,
            voicing_mismatch=0.0,
            energy_continuity=0.0,
        ),
    )
    # utt2 right half matches both forward and backward continuations -> lower join cost.
    assert jmat[0, 1] < jmat[0, 0]


def test_phonological_backoff_on_missing_phone(tmp_path: Path):
    fe = TextFrontend()
    phones, _ = fe.text_to_targets("cat")
    al = _make_aligned_from_tokens(phones)
    an = annotate_aligned_phones(al, phones)
    builder = UnitDatabaseBuilder(feature_dim=8, storage_dtype="float32")
    builder.add_utterance("u0", np.ones((int(round(al[-1].end_s / 0.02)), 8), dtype=np.float32), an)
    db = UnitDatabase(builder.save(tmp_path / "tiny_db"))

    # Synthesize a word with unseen phones ("vision" contains V, IH, ZH, AH, N).
    _, targets = fe.text_to_targets("vision")
    selector = HalfPhoneViterbiSelector(db)
    res = selector.select(targets)
    assert len(res.units) == len(targets)
    assert res.backoff_count > 0


def test_prosody_predictor_train_save_load_and_select(tmp_path: Path):
    from neural_concat_tts.selection import ProsodyPredictor

    fe = TextFrontend()
    rng = np.random.default_rng(11)
    builder = UnitDatabaseBuilder(feature_dim=16, storage_dtype="float32")
    for i, sent in enumerate(["hello world", "the cat sat", "quick brown fox"]):
        toks = fe.text_to_phones(sent)
        al = _make_aligned_from_tokens(toks)
        an = annotate_aligned_phones(al, toks)
        n_frames = int(round(al[-1].end_s / 0.02))
        builder.add_utterance(f"u{i}", rng.standard_normal((n_frames, 16)).astype(np.float32), an)

    db_dir = builder.save(tmp_path / "pros_db")
    db = UnitDatabase(db_dir)

    predictor = ProsodyPredictor.train_from_database(db, epochs=3, batch_size=32, device="cpu")
    ckpt = predictor.save(db_dir / "prosody_predictor.pt")
    loaded = ProsodyPredictor.load(ckpt, device="cpu")

    _, targets = fe.text_to_targets("hello cat")
    pred = loaded.predict(targets)
    assert pred.duration_z.shape == (len(targets),)
    assert np.isfinite(pred.log_f0).all()

    selector = HalfPhoneViterbiSelector(db, prosody_predictor=loaded)
    res = selector.select(targets)
    assert len(res.units) == len(targets)


def test_half_phone_context_bias_prefers_adjacent_neighbor(tmp_path: Path):
    from neural_concat_tts.selection.costs import TargetWeights, compute_target_costs

    fe = TextFrontend()
    builder = UnitDatabaseBuilder(feature_dim=8, storage_dtype="float32")
    # "coo" has K-UW-SIL; "doze" has D-OW-Z; use "cool" (K-UW-L) vs "loose" (L-UW-S)
    for name, text in [("cool", "cool"), ("loose", "loose")]:
        toks = fe.text_to_phones(text)
        al = _make_aligned_from_tokens(toks)
        an = annotate_aligned_phones(al, toks)
        n_frames = int(round(al[-1].end_s / 0.02))
        builder.add_utterance(name, np.ones((n_frames, 8), dtype=np.float32), an)
    db = UnitDatabase(builder.save(tmp_path / "bias_db"))

    # Target K-UW-S ("coos"): UW.0 should prefer K-UW-L (matching left neighbor K),
    # while UW.1 should prefer L-UW-S (matching right neighbor S).
    _, targets = fe.text_to_targets("coos")
    uw0 = next(t for t in targets if t.phone == "UW" and t.half == 0)
    uw1 = next(t for t in targets if t.phone == "UW" and t.half == 1)

    c0 = db.candidates_for(PHONE_TO_ID["UW"], 0)
    c1 = db.candidates_for(PHONE_TO_ID["UW"], 1)
    w = TargetWeights(
        stress=0.0,
        word_position=0.0,
        phrase_position=0.0,
        break_after=0.0,
        duration_z=0.0,
        left2_phone=0.0,
        right2_phone=0.0,
    )
    costs0 = compute_target_costs(db, c0, uw0, w)
    costs1 = compute_target_costs(db, c1, uw1, w)
    assert int(db.prev_phone_id[c0[int(np.argmin(costs0))]]) == PHONE_TO_ID["K"]
    assert int(db.next_phone_id[c1[int(np.argmin(costs1))]]) == PHONE_TO_ID["S"]
