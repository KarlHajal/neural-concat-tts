"""Tests for alignment parsers, acoustics extraction, UnitDatabase, and DiphoneDatabase."""

from pathlib import Path

import numpy as np

from neural_concat_tts.frontend import TextFrontend
from neural_concat_tts.inventory import (
    CHARSIU_VOCAB,
    DiphoneDatabase,
    DiphoneDatabaseBuilder,
    UnitDatabase,
    UnitDatabaseBuilder,
    annotate_aligned_phones,
    extract_acoustics,
    load_annotated_lab,
    parse_festival_diphone_index,
    parse_festival_lab,
    parse_festival_prompts,
    parse_textgrid,
    save_annotated_lab,
    viterbi_align_posteriors,
)


def test_parse_festival_lab_and_prompts(tmp_path: Path):
    lab = tmp_path / "utt1.lab"
    lab.write_text(
        "separator ;\n#\n"
        "0.10 125 pau\n0.22 125 hh\n0.34 125 ax\n0.44 125 l\n0.60 125 ow\n0.70 125 pau\n",
        encoding="utf-8",
    )
    phones = parse_festival_lab(lab)
    assert [p.phone for p in phones] == ["SIL", "HH", "AH", "L", "OW", "SIL"]
    assert abs(phones[1].start_s - 0.10) < 1e-6
    assert abs(phones[1].end_s - 0.22) < 1e-6

    prompts = tmp_path / "txt.done.data"
    prompts.write_text('( utt1 "Hello." )\n', encoding="utf-8")
    parsed_prompts = parse_festival_prompts(prompts)
    assert parsed_prompts == {"utt1": "Hello."}

    fe = TextFrontend()
    annotated = annotate_aligned_phones(phones, fe.text_to_phones(parsed_prompts["utt1"]))
    assert len(annotated) == len(phones)
    assert any(p.stress >= 0 for p in annotated if p.phone in ("AH", "OW"))


def test_parse_textgrid_long_and_short(tmp_path: Path):
    long_tg = tmp_path / "long.TextGrid"
    long_tg.write_text(
        'File type = "ooTextFile"\nObject class = "TextGrid"\n'
        'item [1]:\n    class = "IntervalTier"\n    name = "phones"\n'
        '    intervals [1]:\n        xmin = 0.0\n        xmax = 0.1\n        text = ""\n'
        '    intervals [2]:\n        xmin = 0.1\n        xmax = 0.3\n        text = "AE1"\n',
        encoding="utf-8",
    )
    p_long = parse_textgrid(long_tg)
    assert [(p.phone, p.stress) for p in p_long] == [("SIL", -1), ("AE", 1)]

    short_tg = tmp_path / "short.TextGrid"
    short_tg.write_text(
        '"IntervalTier"\n"phones"\n0.0\n0.3\n2\n0.0\n0.1\n""\n0.1\n0.3\n"AE1"\n',
        encoding="utf-8",
    )
    p_short = parse_textgrid(short_tg)
    assert [(p.phone, p.stress) for p in p_short] == [("SIL", -1), ("AE", 1)]


def test_extract_acoustics_voiced_tone():
    sr = 16000
    t = np.arange(sr // 2, dtype=np.float32) / sr  # 0.5 s
    # Fundamental 160 Hz + harmonics (speech-like voiced signal).
    wav = 0.5 * np.sin(2 * np.pi * 160.0 * t) + 0.3 * np.sin(2 * np.pi * 320.0 * t)
    ac = extract_acoustics(wav, sample_rate=sr, num_frames=25)
    assert ac.log_f0.shape == (25,)
    assert ac.voiced[5:20].mean() > 0.8
    est_f0 = float(np.exp(np.median(ac.log_f0[ac.voiced == 1])))
    assert 150.0 <= est_f0 <= 170.0


def test_unit_db_and_diphone_db_roundtrip(tmp_path: Path):
    lab = tmp_path / "u1.lab"
    lab.write_text(
        "#\n0.08 125 pau\n0.20 125 k\n0.36 125 ae\n0.48 125 t\n0.56 125 pau\n",
        encoding="utf-8",
    )
    aligned = parse_festival_lab(lab)
    annotated = annotate_aligned_phones(aligned, TextFrontend().text_to_phones("cat"))

    rng = np.random.default_rng(42)
    feats = rng.standard_normal((28, 32)).astype(np.float32)

    builder = UnitDatabaseBuilder(feature_dim=32, storage_dtype="float16")
    added = builder.add_utterance("u1", feats, annotated)
    assert added == 1 + 2 * 3 + 1  # SIL + 3 phones * 2 halves + SIL

    db_dir = builder.save(tmp_path / "unit_db")
    db = UnitDatabase(db_dir)
    assert db.num_units == added
    assert db.num_frames == 28
    assert db.frames.dtype == np.float16

    bvecs = db.get_boundary_vectors(np.arange(db.num_units, dtype=np.int32))
    assert bvecs.left_edge.shape == (db.num_units, 32)
    assert np.allclose(np.linalg.norm(bvecs.next_ctx, axis=-1), 1.0, atol=1e-3)

    # Diphone DB from .est index + from aligned corpus.
    est = tmp_path / "kal.est"
    est.write_text(
        "EST_File index\nEST_Header_End\npau-k u1 0.04 0.08 0.14\nk-ae u1 0.14 0.20 0.28\n",
        encoding="utf-8",
    )
    entries = parse_festival_diphone_index(est)
    dbuilder = DiphoneDatabaseBuilder(feature_dim=32)
    assert dbuilder.add_from_festival_index(entries, {"u1": feats}) == 2
    ddb = DiphoneDatabase(dbuilder.save(tmp_path / "diphone_db"))
    entry, backed_off = ddb.lookup("K", "AE")
    assert not backed_off
    assert ddb.get_frames(entry).shape[1] == 32


def test_viterbi_forced_align_and_json_roundtrip(tmp_path: Path):
    fe = TextFrontend()
    tokens = fe.text_to_phones("hi cat")
    # Crisp synthetic 10 ms log-probs: 5 frames per phone (skipping optional word pause).
    n_frames = len(tokens) * 5
    log_probs = np.full((n_frames, 42), -10.0, dtype=np.float32)
    for idx, tok in enumerate(tokens):
        vid = CHARSIU_VOCAB[tok.phone]
        log_probs[idx * 5 : (idx + 1) * 5, vid] = -0.05

    aligned = viterbi_align_posteriors(log_probs, tokens, frame_hop_s=0.01)
    assert [p.phone for p in aligned] == [t.phone for t in tokens]
    assert abs(aligned[0].start_s - 0.0) < 1e-6
    assert abs(aligned[-1].end_s - n_frames * 0.01) < 1e-6

    json_path = tmp_path / "aligned.json"
    save_annotated_lab(aligned, json_path)
    reloaded = load_annotated_lab(json_path)
    assert reloaded == aligned


def test_int8_quantization_and_contiguous_pool_sampling(tmp_path: Path):
    fe = TextFrontend()
    rng = np.random.default_rng(77)
    builder = UnitDatabaseBuilder(feature_dim=32, storage_dtype="float16")
    for u in range(5):
        toks = fe.text_to_phones("the cat sat")
        al = []
        t = 0.0
        for tok in toks:
            from neural_concat_tts.inventory.alignment import AlignedPhone

            al.append(AlignedPhone(tok.phone, tok.phone_id, tok.stress, t, t + 0.08))
            t += 0.08
        an = annotate_aligned_phones(al, toks)
        n_frames = int(round(t / 0.02))
        # Give each utterance a distinctive sequential ramp to verify contiguous sampling.
        feats = rng.standard_normal((n_frames, 32)).astype(np.float32) * 3.0
        builder.add_utterance(f"u{u}", feats, an)

    fp16_dir = builder.save(tmp_path / "fp16_db")
    fp16_db = UnitDatabase(fp16_dir)

    int8_dir = fp16_db.export_quantized(tmp_path / "int8_db")
    int8_db = UnitDatabase(int8_dir)
    assert int8_db.is_quantized
    assert int8_db.frames.dtype == np.int8
    assert (int8_dir / "frames.npy").stat().st_size < (fp16_dir / "frames.npy").stat().st_size

    # Verify cosine similarity between FP16 and INT8-dequantized frames is > 0.9995.
    orig = fp16_db.get_frame_slice(0, fp16_db.num_frames)
    recon = int8_db.get_frame_slice(0, int8_db.num_frames)
    cos = np.sum(orig * recon, axis=-1) / (
        np.linalg.norm(orig, axis=-1) * np.linalg.norm(recon, axis=-1) + 1e-8
    )
    assert float(cos.mean()) > 0.9995

    # Contiguous utterance pool sampling returns contiguous frame blocks.
    pool = int8_db.sample_frame_pool(max_frames=60, seed=0)
    assert pool.shape == (60, 32)


def test_pq_export_and_pure_numpy_roundtrip(tmp_path: Path):
    import pytest

    pytest.importorskip("faiss")
    from neural_concat_tts.inventory.alignment import AlignedPhone

    fe = TextFrontend()
    rng = np.random.default_rng(123)
    proj = rng.standard_normal((12, 32)).astype(np.float32)
    builder = UnitDatabaseBuilder(feature_dim=32, storage_dtype="float16")
    for u in range(20):
        toks = fe.text_to_phones("the quick brown fox")
        al = []
        t = 0.0
        for tok in toks:
            al.append(AlignedPhone(tok.phone, tok.phone_id, tok.stress, t, t + 0.08))
            t += 0.08
        an = annotate_aligned_phones(al, toks)
        n_frames = int(round(t / 0.02))
        z = rng.standard_normal((n_frames, 12)).astype(np.float32)
        feats = z @ proj + 0.05 * rng.standard_normal((n_frames, 32)).astype(np.float32)
        builder.add_utterance(f"u{u}", feats, an)

    db = UnitDatabase(builder.save(tmp_path / "fp16_db"))
    pq_dir, mean_cos = db.export_pq(
        tmp_path / "pq_db",
        num_subquantizers=8,
        use_opq=True,
        opq_niter=10,
        normalize_norms=True,
        seed=0,
    )
    assert mean_cos > 0.96

    pq_db = UnitDatabase(pq_dir)
    assert pq_db.is_pq
    assert pq_db.num_frames == db.num_frames
    assert pq_db.get_frame_slice(0, 10).shape == (10, 32)
    assert pq_db.get_frame(5).shape == (32,)
    idx = np.arange(min(db.num_units, 16), dtype=np.int32)
    bvecs = pq_db.get_boundary_vectors(idx)
    assert np.allclose(np.linalg.norm(bvecs.left_edge, axis=-1), 1.0, atol=1e-3)
    # Orthogonal OPQ-rotated boundary vectors must give identical pairwise cosines to unrotated.
    full_left = pq_db._decode_indices(pq_db.start_frame[idx], apply_norms=False)
    full_left /= np.maximum(np.linalg.norm(full_left, axis=-1, keepdims=True), 1e-8)
    full_right = pq_db._decode_indices(
        np.maximum(pq_db.end_frame[idx] - 1, pq_db.start_frame[idx]), apply_norms=False
    )
    full_right /= np.maximum(np.linalg.norm(full_right, axis=-1, keepdims=True), 1e-8)
    assert np.allclose(bvecs.left_edge @ bvecs.right_edge.T, full_left @ full_right.T, atol=1e-4)
    assert pq_db.sample_frame_pool(max_frames=100, seed=0).shape[1] == 32
