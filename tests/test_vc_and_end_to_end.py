"""Tests for kNN-VC, NeuralConcatSynthesizer end-to-end, and CLI."""

from pathlib import Path

import numpy as np
import soundfile as sf

from neural_concat_tts import (
    DiphoneDatabase,
    DiphoneDatabaseBuilder,
    NeuralConcatSynthesizer,
    TextFrontend,
    UnitDatabase,
    UnitDatabaseBuilder,
    knn_vc,
)
from neural_concat_tts.cli import main as cli_main
from neural_concat_tts.inventory import annotate_aligned_phones
from neural_concat_tts.inventory.alignment import AlignedPhone


def _dummy_vocoder(feats: np.ndarray) -> np.ndarray:
    """Produces 320 samples (20 ms at 16 kHz) per SSL frame."""
    n = feats.shape[0]
    return np.zeros(n * 320, dtype=np.float32)


def test_knn_vc_chunking_context_window_and_interpolation():
    rng = np.random.default_rng(123)
    src = rng.standard_normal((20, 16)).astype(np.float32)
    pool = rng.standard_normal((100, 16)).astype(np.float32)

    # Chunked retrieval must match unchunked retrieval numerically.
    out_full = knn_vc(src, pool, topk=4, chunk_size=1000, device="cpu")
    out_chunked = knn_vc(src, pool, topk=4, chunk_size=17, device="cpu")
    assert out_full.shape == src.shape
    assert np.allclose(out_full, out_chunked, atol=1e-5)

    # Trajectory window=3 and weighted averaging return valid shapes.
    out_ctx = knn_vc(src, pool, topk=4, context_window=3, weighted_average=True, device="cpu")
    assert out_ctx.shape == src.shape
    assert np.isfinite(out_ctx).all()

    # Interpolation rate 0 returns source unchanged; 0.5 averages source and converted.
    out_zero = knn_vc(src, pool, topk=4, interpolation_rate=0.0, device="cpu")
    assert np.allclose(out_zero, src)
    out_half = knn_vc(src, pool, topk=4, interpolation_rate=0.5, device="cpu")
    assert np.allclose(out_half, 0.5 * src + 0.5 * out_full, atol=1e-5)


def test_end_to_end_half_phone_and_diphone_synthesizer(tmp_path: Path):
    fe = TextFrontend()
    corpus = ["hello world", "the quick brown fox", "concatenative speech synthesis"]
    rng = np.random.default_rng(99)

    ubuilder = UnitDatabaseBuilder(feature_dim=16, storage_dtype="float16")
    aligned_pairs = []
    for i, text in enumerate(corpus):
        phones = fe.text_to_phones(text)
        t = 0.0
        al = []
        for tok in phones:
            al.append(AlignedPhone(tok.phone, tok.phone_id, tok.stress, t, t + 0.08))
            t += 0.08
        an = annotate_aligned_phones(al, phones)
        n_frames = int(round(t / 0.02))
        feats = rng.standard_normal((n_frames, 16)).astype(np.float32)
        ubuilder.add_utterance(f"u{i}", feats, an)
        aligned_pairs.append((feats, al))

    udb_dir = ubuilder.save(tmp_path / "half_phone_db")
    udb = UnitDatabase(udb_dir)

    synth = NeuralConcatSynthesizer(db=udb, vocoder=_dummy_vocoder, device="cpu")
    wav_path = tmp_path / "out.wav"
    out = synth.synthesize_detailed(
        "Hello, quick speech.",
        use_knn_vc=True,
        context_window=3,
        save_path=wav_path,
    )
    assert out.audio.shape[0] == out.converted_features.shape[0] * 320
    assert out.duration_s > 0.0
    assert wav_path.is_file()
    loaded, sr = sf.read(str(wav_path))
    assert sr == 16000 and len(loaded) == len(out.audio)

    # Also test DiphoneDatabase baseline end-to-end.
    dbuilder = DiphoneDatabaseBuilder(feature_dim=16, storage_dtype="float16")
    dbuilder.add_from_aligned_corpus(aligned_pairs)
    ddb = DiphoneDatabase(dbuilder.save(tmp_path / "diphone_db"))
    dsynth = NeuralConcatSynthesizer(db=ddb, vocoder=_dummy_vocoder, device="cpu")
    dout = dsynth.synthesize_detailed("Hello world", use_knn_vc=True)
    assert dout.audio.shape[0] > 0

    # Verify CLI `info` works cleanly on saved database.
    cli_main(["info", "--db", str(udb_dir)])


def test_vocos_wavlm_generator_shape_and_save_load(tmp_path: Path):
    from neural_concat_tts.vocoder import (
        VocosConfig,
        VocosVocoder,
        VocosWavLMGenerator,
        load_vocoder,
    )

    cfg = VocosConfig(input_dim=1024, dim=128, intermediate_dim=256, num_layers=2)
    gen = VocosWavLMGenerator(cfg).eval()
    ckpt = VocosVocoder.save_checkpoint(gen, tmp_path / "vocos_test.pt", step=10)

    voc = load_vocoder(ckpt, device="cpu")
    assert isinstance(voc, VocosVocoder)
    feats = np.random.default_rng(0).standard_normal((50, 1024)).astype(np.float32)
    wav = voc(feats)
    assert wav.shape == (50 * 320,)
    assert np.isfinite(wav).all()


def test_hifigan_v2_save_load_auto_config(tmp_path: Path):
    from neural_concat_tts.vocoder import HiFiGANVocoder, hifigan_v2_config, load_vocoder
    from neural_concat_tts.vocoder._hifigan_arch.models import Generator as HiFiGANGenerator
    from neural_concat_tts.vocoder._hifigan_arch.utils import AttrDict

    cfg = hifigan_v2_config(input_dim=1024, initial_channel=128)
    gen = HiFiGANGenerator(AttrDict(cfg)).eval()
    ckpt = HiFiGANVocoder.save_checkpoint(
        gen, cfg, tmp_path / "hifigan_v2_fp16.pt", step=100, half_precision=True
    )

    voc = load_vocoder(ckpt, device="cpu")
    assert isinstance(voc, HiFiGANVocoder)
    assert voc.h.upsample_initial_channel == 128
    feats = np.random.default_rng(1).standard_normal((12, 1024)).astype(np.float32)
    wav = voc(feats)
    assert wav.shape == (12 * 320,)
    assert np.isfinite(wav).all()

    # Verify OLIVE-J style per-utterance instance normalization path.
    voc_in = HiFiGANVocoder(ckpt, device="cpu", input_instance_norm=True)
    wav_in = voc_in(feats * 5.0 + 3.0)
    assert wav_in.shape == (12 * 320,)
    assert np.isfinite(wav_in).all()


def test_viterbi_knn_vc_contiguity_and_dual_layer():
    from neural_concat_tts.vc import viterbi_knn_vc

    rng = np.random.default_rng(7)
    # Two distinct target utterances in dual-layer space (match dim=32, synth dim=16).
    tgt_m = rng.standard_normal((80, 32)).astype(np.float32)
    tgt_s = rng.standard_normal((80, 16)).astype(np.float32)
    utt_ids = np.array([0] * 40 + [1] * 40, dtype=np.int64)

    # Query equals target frames [10:30] with tiny noise; Viterbi must recover exact contiguous run.
    src_m = tgt_m[10:30] + 0.02 * rng.standard_normal((20, 32)).astype(np.float32)
    res = viterbi_knn_vc(
        source_match=src_m,
        target_match=tgt_m,
        target_synth=tgt_s,
        target_utt_ids=utt_ids,
        beam_k=8,
        jump_penalty=0.15,
        z_norm_match=False,
        device="cpu",
    )
    assert res.features.shape == (20, 16)
    assert res.contiguous_ratio == 1.0
    assert res.num_jumps == 0
    assert np.array_equal(res.indices, np.arange(10, 30))
    assert np.allclose(res.features, tgt_s[10:30])

    # Spliced query across two utterances with jump crossfade should stay finite and valid.
    src_splice = np.concatenate([tgt_m[5:15], tgt_m[50:60]], axis=0)
    res_xf = viterbi_knn_vc(
        source_match=src_splice,
        target_match=tgt_m,
        target_synth=tgt_s,
        target_utt_ids=utt_ids,
        beam_k=8,
        jump_penalty=0.15,
        z_norm_match=False,
        crossfade_jumps=1,
        device="cpu",
    )
    assert res_xf.features.shape == (20, 16)
    assert res_xf.num_jumps == 1
    assert np.isfinite(res_xf.features).all()


def test_load_speaker_pool_int8_npz(tmp_path: Path):
    from neural_concat_tts.vc.knn import load_speaker_pool

    rng = np.random.default_rng(1)
    raw = rng.standard_normal((40, 32)).astype(np.float32)
    scales = np.maximum(np.max(np.abs(raw), axis=-1), 1e-8) / 127.0
    q = np.clip(np.round(raw / scales[:, None]), -127, 127).astype(np.int8)
    npz_path = tmp_path / "spk.npz"
    np.savez_compressed(npz_path, frames=q, scales=scales.astype(np.float16))

    loaded = load_speaker_pool(npz_path)
    assert loaded.shape == (40, 32)
    assert loaded.dtype == np.float32
    cos = (raw * loaded).sum(-1) / (np.linalg.norm(raw, axis=-1) * np.linalg.norm(loaded, axis=-1))
    assert float(np.mean(cos)) > 0.999
