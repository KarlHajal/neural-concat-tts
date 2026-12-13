"""Interactive Gradio HuggingFace Space for NC-TTS."""

from __future__ import annotations

import html
import os
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
import soundfile as sf
import torch

from neural_concat_tts.hub import (
    DEFAULT_HF_REPO,
    download_speaker_from_hub,
    download_vocoder_from_hub,
    download_voice_from_hub,
)
from neural_concat_tts.inventory import UnitDatabase
from neural_concat_tts.selection.prosody import ProsodyPredictor
from neural_concat_tts.synthesizer import NeuralConcatSynthesizer
from neural_concat_tts.types import SelectionResult
from neural_concat_tts.vc.knn import load_speaker_pool
from neural_concat_tts.vocoder import load_vocoder

APP_DIR = Path(__file__).resolve().parent
EXAMPLES_DIR = APP_DIR / "examples"

HF_REPO_ID = os.environ.get("NC_TTS_REPO_ID", DEFAULT_HF_REPO)
HF_TOKEN = os.environ.get("HF_TOKEN") or None
LOCAL_DB_DIR = os.environ.get("NC_TTS_LOCAL_DB_DIR")
LOCAL_SPEAKERS_DIR = os.environ.get("NC_TTS_LOCAL_SPEAKERS_DIR")
LOCAL_VOCOS_CKPT = os.environ.get("NC_TTS_VOCOS_CKPT")
LOCAL_HIFIGAN_CKPT = os.environ.get("NC_TTS_HIFIGAN_CKPT")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SELF_POOL_MAX_FRAMES = 50_000

PRESETS: dict[str, tuple[str, str]] = {
    "Best quality (333 MB)": ("lj_24h_pq64", "hifigan-v1"),
    "Compact (45 MB)": ("slt_pq64", "vocos-base-v2"),
}

VOICE_CHOICES: list[tuple[str, str]] = [
    ("LJSpeech 24h (300 MB, PQ64)", "lj_24h_pq64"),
    ("CMU Arctic SLT 56m (16 MB, PQ64)", "slt_pq64"),
    ("LJSpeech 24h (563 MB, PQ128)", "lj_24h_pq128"),
]

LOCAL_VOICE_ALIASES: dict[str, tuple[str, ...]] = {
    "slt_pq64": ("slt_pq64", "slt_opq_pq64"),
    "lj_24h_pq64": ("lj_24h_pq64", "lj_24h_opq_pq64"),
    "lj_24h_pq128": ("lj_24h_pq128", "lj_24h_opq_pq128"),
}

VOCODER_CHOICES: list[tuple[str, str]] = [
    ("HiFi-GAN V1", "hifigan-v1"),
    ("Vocos-Base v2 (29 MB)", "vocos-base-v2"),
]

TARGET_SPEAKERS: dict[str, tuple[str | None, Path | None]] = {
    "Default voice": (None, None),
    "LibriSpeech 1089 (Male)": (
        "librispeech_1089_male",
        EXAMPLES_DIR / "librispeech_1089_male.flac",
    ),
    "LibriSpeech 121 (Female)": (
        "librispeech_121_female",
        EXAMPLES_DIR / "librispeech_121_female.flac",
    ),
    "LibriSpeech 1188 (Male)": (
        "librispeech_1188_male",
        EXAMPLES_DIR / "librispeech_1188_male.flac",
    ),
}

EXAMPLE_SENTENCES: list[str] = [
    "Concatenative synthesis works directly in neural speech representation space.",
    "The quick brown fox jumps over the lazy dog near the quiet river at sunrise.",
    "One hour of speech fits in sixteen megabytes after product quantization.",
    "This voice is generated without training an acoustic model.",
]

CUSTOM_CSS = """
.gradio-container {
    max-width: 1080px !important;
    margin: 0 auto !important;
    padding-top: 24px !important;
}
.nc-hero {
    background: var(--background-fill-secondary);
    border: 1px solid var(--border-color-primary);
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 18px;
}
.nc-hero-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 8px;
}
.nc-hero-title {
    font-size: 21px;
    font-weight: 650;
    letter-spacing: -0.025em;
    color: var(--body-text-color);
    margin: 0;
}
.nc-hero-sub {
    font-size: 13.5px;
    color: var(--body-text-color-subdued);
    line-height: 1.55;
    margin: 0;
    max-width: 820px;
}
.nc-hero-sub b {
    color: var(--body-text-color);
    font-weight: 600;
}
.nc-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
}
.nc-pill {
    font-family: var(--font-mono);
    font-size: 11px;
    font-weight: 500;
    padding: 3px 9px;
    border-radius: 999px;
    background: var(--background-fill-primary);
    border: 1px solid var(--border-color-primary);
    color: var(--body-text-color-subdued);
    white-space: nowrap;
}
.nc-pill-accent {
    color: #0f766e;
    border-color: rgba(15, 118, 110, 0.32);
    background: rgba(15, 118, 110, 0.06);
}
.dark .nc-pill-accent {
    color: #5eead4;
    border-color: rgba(94, 234, 212, 0.28);
    background: rgba(94, 234, 212, 0.08);
}
.nc-pill-link {
    color: var(--body-text-color) !important;
    text-decoration: none !important;
}
.nc-pill-link:hover {
    border-color: var(--body-text-color-subdued);
}
.nc-synth-btn {
    font-weight: 600 !important;
    min-height: 42px !important;
    letter-spacing: -0.01em !important;
}
.nc-empty-state {
    border: 1px dashed var(--border-color-primary);
    border-radius: 10px;
    padding: 28px 20px;
    text-align: center;
    color: var(--body-text-color-subdued);
    font-size: 13px;
    line-height: 1.55;
}
.nc-metrics-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 8px;
    margin-bottom: 12px;
}
@media (max-width: 640px) {
    .nc-metrics-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}
.nc-stat-card {
    padding: 10px 12px;
    border-radius: 8px;
    border: 1px solid var(--border-color-primary);
    background: var(--background-fill-secondary);
}
.nc-stat-k {
    font-size: 10.5px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--body-text-color-subdued);
    margin-bottom: 3px;
}
.nc-stat-v {
    font-family: var(--font-mono);
    font-size: 15px;
    font-weight: 650;
    color: var(--body-text-color);
    font-variant-numeric: tabular-nums;
}
.nc-stat-sub {
    font-size: 11px;
    color: var(--body-text-color-subdued);
    margin-top: 2px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.nc-stage-bar {
    height: 7px;
    border-radius: 999px;
    overflow: hidden;
    display: flex;
    background: var(--border-color-primary);
    margin-bottom: 8px;
}
.nc-stage-legend {
    display: flex;
    flex-wrap: wrap;
    gap: 6px 14px;
    font-size: 11.5px;
    color: var(--body-text-color-subdued);
}
.nc-stage-legend b {
    font-family: var(--font-mono);
    color: var(--body-text-color);
    font-weight: 600;
}
.nc-timeline-wrap {
    margin-top: 4px;
    padding: 12px 14px;
    border-radius: 10px;
    border: 1px solid var(--border-color-primary);
    background: var(--background-fill-secondary);
}
.nc-timeline-hdr {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 8px;
    font-size: 12px;
    color: var(--body-text-color);
}
.nc-timeline-track {
    display: flex;
    width: 100%;
    border-radius: 6px;
    overflow: hidden;
    border: 1px solid var(--border-color-primary);
}
.nc-phone-box {
    margin-top: 9px;
    padding: 8px 10px;
    border-radius: 6px;
    background: var(--background-fill-primary);
    border: 1px solid var(--border-color-primary);
    font-family: var(--font-mono);
    font-size: 11px;
    color: var(--body-text-color-subdued);
    line-height: 1.55;
    word-break: break-word;
}
"""

HERO_HTML = """
<div class="nc-hero">
  <div class="nc-hero-top">
    <div class="nc-hero-title">NC-TTS &middot; Neural Concatenative Text-to-Speech</div>
    <div class="nc-pills">
      <span class="nc-pill">0 acoustic params</span>
      <span class="nc-pill nc-pill-accent">45 MB compact</span>
      <span class="nc-pill nc-pill-accent">~10x RT CPU</span>
      <a class="nc-pill nc-pill-link" href="https://github.com/KarlHajal/neural-concat-tts"
         target="_blank" rel="noopener">GitHub &nearr;</a>
      <a class="nc-pill nc-pill-link" href="https://huggingface.co/karlhajal/neural-concat-tts"
         target="_blank" rel="noopener">Models &nearr;</a>
    </div>
  </div>
  <p class="nc-hero-sub">
    Concatenative synthesis in <b>WavLM-Large layer 6</b> space, paired with <b>kNN-VC</b> and
    <b>HiFi-GAN V1</b> or <b>Vocos-Base v2</b> vocoding.
  </p>
</div>
"""

EMPTY_METRICS_HTML = """
<div class="nc-empty-state">
  Click <b>Synthesize</b> to see latency and concatenated source spans.
</div>
"""

_LOCK = threading.Lock()
_DB_CACHE: dict[str, tuple[UnitDatabase, ProsodyPredictor | None, np.ndarray]] = {}
_VOCODER_CACHE: dict[str, Any] = {}
_SPEAKER_POOL_CACHE: dict[str, np.ndarray] = {}
_OUTPUT_DIR = Path(tempfile.gettempdir()) / "nc_tts_space_outputs"


def _write_unique_wav(audio: np.ndarray, sample_rate: int) -> str:
    """Write 16-bit PCM WAV to a unique path so browser/Gradio never serves cached audio."""
    _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    now = time.time()
    for old in _OUTPUT_DIR.glob("nc_tts_*.wav"):
        try:
            if now - old.stat().st_mtime > 1800:
                old.unlink(missing_ok=True)
        except OSError:
            pass
    out_path = _OUTPUT_DIR / f"nc_tts_{uuid.uuid4().hex}.wav"
    sf.write(str(out_path), np.clip(audio, -1.0, 1.0), int(sample_rate), subtype="PCM_16")
    return str(out_path)


def _resolve_db_path(voice: str) -> Path:
    if LOCAL_DB_DIR:
        base = Path(LOCAL_DB_DIR)
        for alias in LOCAL_VOICE_ALIASES.get(voice, (voice,)):
            cand = base / alias
            if (cand / "meta.json").is_file():
                return cand
    return download_voice_from_hub(repo_id=HF_REPO_ID, voice=voice, token=HF_TOKEN)


def _get_db_bundle(voice: str) -> tuple[UnitDatabase, ProsodyPredictor | None, np.ndarray]:
    with _LOCK:
        cached = _DB_CACHE.get(voice)
        if cached is not None:
            return cached

    db_dir = _resolve_db_path(voice)
    db = UnitDatabase(db_dir)
    prosody_path = db_dir / "prosody_predictor.pt"
    prosody = ProsodyPredictor.load(prosody_path) if prosody_path.is_file() else None
    self_pool = db.sample_frame_pool(max_frames=SELF_POOL_MAX_FRAMES, seed=0)

    with _LOCK:
        _DB_CACHE[voice] = (db, prosody, self_pool)
        return _DB_CACHE[voice]


def _get_vocoder(vocoder_name: str) -> Any:
    with _LOCK:
        cached = _VOCODER_CACHE.get(vocoder_name)
        if cached is not None:
            return cached

    ckpt_path: Path | None
    if vocoder_name == "vocos-base-v2":
        if LOCAL_VOCOS_CKPT and Path(LOCAL_VOCOS_CKPT).is_file():
            ckpt_path = Path(LOCAL_VOCOS_CKPT)
        else:
            ckpt_path = download_vocoder_from_hub(
                vocoder="vocos-base-v2", repo_id=HF_REPO_ID, token=HF_TOKEN
            )
    else:
        ckpt_path = (
            Path(LOCAL_HIFIGAN_CKPT)
            if (LOCAL_HIFIGAN_CKPT and Path(LOCAL_HIFIGAN_CKPT).is_file())
            else None
        )

    vocoder = load_vocoder(checkpoint_path=ckpt_path, device=DEVICE)
    with _LOCK:
        _VOCODER_CACHE[vocoder_name] = vocoder
        return vocoder


def _get_speaker_pool(speaker_key: str) -> tuple[np.ndarray, float, bool]:
    """Load a pre-extracted full ~8-min target speaker WavLM pool from local dir or HF Hub."""
    with _LOCK:
        cached = _SPEAKER_POOL_CACHE.get(speaker_key)
        if cached is not None:
            return cached, 0.0, True

    t0 = time.perf_counter()
    pool_path: Path | None = None
    if LOCAL_SPEAKERS_DIR:
        cand = Path(LOCAL_SPEAKERS_DIR) / f"{speaker_key}.npz"
        if cand.is_file():
            pool_path = cand
    if pool_path is None:
        pool_path = download_speaker_from_hub(
            speaker=speaker_key, repo_id=HF_REPO_ID, token=HF_TOKEN
        )

    pool = load_speaker_pool(pool_path)
    elapsed = time.perf_counter() - t0
    with _LOCK:
        _SPEAKER_POOL_CACHE[speaker_key] = pool
    return pool, elapsed, False


def _render_metrics_html(
    duration_s: float,
    timings: dict[str, float],
    sel: SelectionResult,
    db_summary: dict[str, Any],
    pool_frames: int,
    load_s: float,
    speaker_label: str,
) -> str:
    total_s = timings.get("total", 0.0)
    rtf = total_s / max(duration_s, 1e-6)
    rt_mult = duration_s / max(total_s, 1e-6)
    contig_pct = 100.0 * sel.contiguous_ratio

    stages = [
        ("Frontend", timings.get("frontend", 0.0), "#64748b"),
        ("Viterbi", timings.get("selection", 0.0), "#0369a1"),
        ("Stitch", timings.get("stitching", 0.0), "#0f766e"),
        ("kNN-VC", timings.get("knn_vc", 0.0), "#b45309"),
        ("Vocoder", timings.get("vocoder", 0.0), "#15803d"),
    ]
    stage_sum = max(sum(s[1] for s in stages), 1e-6)

    bar_parts = []
    legend_parts = []
    for label, sec, color in stages:
        pct = 100.0 * sec / stage_sum
        if pct > 0.5:
            bar_parts.append(
                f'<div style="width:{pct:.1f}%;background:{color};height:100%;" '
                f'title="{label}: {sec * 1000:.1f} ms"></div>'
            )
        dot = (
            f'<span style="width:8px;height:8px;border-radius:2px;'
            f'background:{color};display:inline-block;"></span>'
        )
        legend_parts.append(
            f'<span style="display:inline-flex;align-items:center;gap:5px;">'
            f"{dot}{label}: <b>{sec * 1000:.0f} ms</b></span>"
        )

    load_note = (
        f"<span>&middot; Speaker pool loaded in <b>{load_s:.2f} s</b></span>"
        if load_s > 0
        else ""
    )
    dur_lat = f"{duration_s:.2f}s / {total_s * 1000:.0f}ms"
    rtf_str = f"RTF {rtf:.3f} ({rt_mult:.1f}x RT · {DEVICE.upper()})"
    splice_str = f"{sel.num_joins} splices / {len(sel.units)} half-phones"
    db_meta = f'{db_summary["total_hours"]:.2f} h &middot; {db_summary["dtype"].upper()}'
    pool_min = pool_frames * 0.02 / 60.0
    pool_sub = (
        f"kNN pool: {pool_min:.1f} min ({pool_frames:,} fr)" if pool_frames > 0 else "No kNN-VC"
    )

    return f"""
    <div>
      <div class="nc-metrics-grid">
        <div class="nc-stat-card">
          <div class="nc-stat-k">Audio / Latency</div>
          <div class="nc-stat-v">{dur_lat}</div>
          <div class="nc-stat-sub">{rtf_str}</div>
        </div>
        <div class="nc-stat-card">
          <div class="nc-stat-k">Contiguous Spans</div>
          <div class="nc-stat-v">{contig_pct:.1f}%</div>
          <div class="nc-stat-sub">{splice_str}</div>
        </div>
        <div class="nc-stat-card">
          <div class="nc-stat-k">Unit Database</div>
          <div class="nc-stat-v">{db_summary["total_size_mb"]:.1f} MB</div>
          <div class="nc-stat-sub">{db_meta}</div>
        </div>
        <div class="nc-stat-card">
          <div class="nc-stat-k">Target Voice</div>
          <div class="nc-stat-v" style="font-size:13.5px;">{html.escape(speaker_label)}</div>
          <div class="nc-stat-sub">{pool_sub}</div>
        </div>
      </div>
      <div class="nc-stage-bar">{"".join(bar_parts)}</div>
      <div class="nc-stage-legend">{"".join(legend_parts)}{load_note}</div>
    </div>
    """


def _render_unit_timeline_html(sel: SelectionResult) -> str:
    """Visualize contiguous concatenated spans pulled from the unit database."""
    if not sel.units:
        return ""

    spans: list[dict[str, Any]] = []
    for u in sel.units:
        dur_frames = max(u.end_frame - u.start_frame, 1)
        if spans and u.contiguous_with_prev and spans[-1]["utt_id"] == u.utterance_id:
            sp = spans[-1]
            sp["frames"] += dur_frames
            sp["n_units"] += 1
            if not sp["phones"] or sp["phones"][-1] != u.phone or u.half == 0:
                sp["phones"].append(u.phone)
        else:
            spans.append(
                {
                    "utt_id": u.utterance_id,
                    "frames": dur_frames,
                    "n_units": 1,
                    "phones": [u.phone],
                    "join_cost": u.join_cost,
                }
            )

    palette = [
        "#334155",
        "#0f766e",
        "#0369a1",
        "#475569",
        "#115e59",
        "#1d4ed8",
        "#3f6212",
        "#1e293b",
    ]
    total_frames = max(sum(s["frames"] for s in spans), 1)
    blocks = []
    for i, sp in enumerate(spans):
        width_pct = max(100.0 * sp["frames"] / total_frames, 0.9)
        color = palette[i % len(palette)]
        dur_ms = sp["frames"] * 20
        phones_str = " ".join(p for p in sp["phones"] if p != "SIL") or "SIL"
        label = phones_str if width_pct >= 5.5 else (sp["phones"][0] if width_pct >= 2.2 else "")
        tooltip = (
            f"Span #{i + 1} | Source utterance #{sp['utt_id']} | "
            f"{sp['n_units']} half-phones ({dur_ms} ms) | Phones: {phones_str} | "
            f"Join cost: {sp['join_cost']:.3f}"
        )
        blocks.append(
            f'<div title="{html.escape(tooltip)}" '
            f'style="width:{width_pct:.2f}%;background:{color};color:#fff;'
            f"font-size:10.5px;font-weight:600;padding:8px 3px;text-align:center;"
            f"overflow:hidden;white-space:nowrap;text-overflow:ellipsis;"
            f'border-right:2px solid rgba(255,255,255,0.75);box-sizing:border-box;">'
            f"{html.escape(label)}</div>"
        )

    phone_seq = " ".join(u.phone for u in sel.units if u.half == 0)
    return f"""
    <div class="nc-timeline-wrap">
      <div class="nc-timeline-hdr">
        <span style="font-weight:600;">Concatenated source spans ({len(spans)} chunks)</span>
        <span style="opacity:0.68;font-size:11.5px;">Hover any block for source utterance</span>
      </div>
      <div class="nc-timeline-track">{"".join(blocks)}</div>
      <div class="nc-phone-box"><b>Phones:</b> {html.escape(phone_seq)}</div>
    </div>
    """


def synthesize_ui(
    text: str,
    preset_name: str,
    last_preset: str,
    voice: str,
    vocoder_name: str,
    target_speaker: str,
    use_knn_vc: bool,
    use_prosody: bool,
    context_window: int,
    topk: int,
) -> tuple[str, str, str, str, str, str]:
    text = (text or "").strip()
    if not text:
        raise gr.Error("Enter some English text to synthesize.")
    if len(text) > 600:
        raise gr.Error("Please keep input text under 600 characters for the interactive demo.")

    # Resolve Preset race-free: if Preset changed since last run (including via Examples),
    # always apply its (voice, vocoder) even if Settings accordion has not synced yet.
    if preset_name in PRESETS and preset_name != last_preset:
        voice, vocoder_name = PRESETS[preset_name]
        last_preset = preset_name

    db, prosody, self_pool = _get_db_bundle(voice)
    vocoder = _get_vocoder(vocoder_name)
    synth = NeuralConcatSynthesizer(
        db=db,
        vocoder=vocoder,
        prosody_predictor=prosody if use_prosody else None,
        device=DEVICE,
    )

    target_pool: np.ndarray = self_pool
    load_s = 0.0
    speaker_label = "Self-retrieval" if use_knn_vc else "Raw stitched SSL"

    if use_knn_vc:
        spk_key, _ = TARGET_SPEAKERS.get(target_speaker, (None, None))
        if spk_key is not None:
            target_pool, load_s, _ = _get_speaker_pool(spk_key)
            speaker_label = target_speaker.split(" (")[0]

    out = synth.synthesize_detailed(
        text=text,
        target_speaker_feats=target_pool,
        use_knn_vc=use_knn_vc,
        topk=int(topk),
        context_window=int(context_window),
    )

    wav_path = _write_unique_wav(out.audio, out.sample_rate)

    assert isinstance(out.selection, SelectionResult)
    metrics_html = _render_metrics_html(
        duration_s=out.duration_s,
        timings=out.timings_s,
        sel=out.selection,
        db_summary=db.summary(),
        pool_frames=len(target_pool) if use_knn_vc else 0,
        load_s=load_s,
        speaker_label=speaker_label,
    )
    timeline_html = _render_unit_timeline_html(out.selection)
    return wav_path, metrics_html, timeline_html, voice, vocoder_name, last_preset


def _on_preset_change(preset_name: str) -> tuple[str, str, str]:
    voice, vocoder = PRESETS[preset_name]
    return voice, vocoder, preset_name


def _clear_audio() -> None:
    return None


def _on_speaker_change(speaker_name: str) -> Any:
    _, preview = TARGET_SPEAKERS.get(speaker_name, (None, None))
    if preview is not None and preview.is_file():
        return gr.update(value=str(preview), visible=True)
    return gr.update(value=None, visible=False)


def build_demo() -> gr.Blocks:
    default_preset = "Best quality (333 MB)"
    default_voice, default_vocoder = PRESETS[default_preset]

    with gr.Blocks(title="NC-TTS: Neural Concatenative TTS") as demo:
        last_preset_state = gr.State(default_preset)
        gr.HTML(HERO_HTML)

        with gr.Row(equal_height=False):
            with gr.Column(scale=5, elem_classes=["nc-panel"]):
                text_in = gr.Textbox(
                    label="Text",
                    value=EXAMPLE_SENTENCES[0],
                    lines=3,
                    placeholder="Type an English sentence...",
                )
                preset_mode_in = gr.Radio(
                    choices=list(PRESETS.keys()),
                    value=default_preset,
                    label="Preset",
                )
                speaker_in = gr.Dropdown(
                    choices=list(TARGET_SPEAKERS.keys()),
                    value="Default voice",
                    label="Speaker",
                )
                preview_audio = gr.Audio(
                    label="Target speaker preview",
                    type="filepath",
                    interactive=False,
                    visible=False,
                )
                run_btn = gr.Button(
                    "Synthesize",
                    variant="primary",
                    elem_classes=["nc-synth-btn"],
                )

                with gr.Accordion("Settings", open=False):
                    voice_in = gr.Dropdown(
                        choices=VOICE_CHOICES,
                        value=default_voice,
                        label="Unit database",
                    )
                    vocoder_in = gr.Radio(
                        choices=VOCODER_CHOICES,
                        value=default_vocoder,
                        label="Vocoder",
                    )
                    with gr.Row():
                        use_vc_in = gr.Checkbox(value=True, label="kNN-VC")
                        use_prosody_in = gr.Checkbox(value=True, label="Prosody predictor")
                    with gr.Row():
                        ctx_in = gr.Radio(
                            choices=[1, 3],
                            value=1,
                            label="Context window",
                        )
                        topk_in = gr.Slider(
                            minimum=1,
                            maximum=8,
                            value=4,
                            step=1,
                            label="Top-k",
                        )

            with gr.Column(scale=6, elem_classes=["nc-panel"]):
                audio_out = gr.Audio(
                    label="Output (16 kHz)",
                    type="filepath",
                    interactive=False,
                    autoplay=False,
                )
                metrics_out = gr.HTML(value=EMPTY_METRICS_HTML)
                timeline_out = gr.HTML()

        gr.Examples(
            examples=[
                [
                    EXAMPLE_SENTENCES[0],
                    "Best quality (333 MB)",
                    "Default voice",
                ],
                [
                    EXAMPLE_SENTENCES[1],
                    "Best quality (333 MB)",
                    "Default voice",
                ],
                [
                    EXAMPLE_SENTENCES[2],
                    "Compact (45 MB)",
                    "Default voice",
                ],
                [
                    EXAMPLE_SENTENCES[3],
                    "Best quality (333 MB)",
                    "LibriSpeech 1089 (Male)",
                ],
            ],
            inputs=[text_in, preset_mode_in, speaker_in],
            label="Examples",
        )

        preset_mode_in.change(
            fn=_on_preset_change,
            inputs=[preset_mode_in],
            outputs=[voice_in, vocoder_in, last_preset_state],
            queue=False,
        )
        speaker_in.change(
            fn=_on_speaker_change,
            inputs=[speaker_in],
            outputs=[preview_audio],
            queue=False,
        )
        run_btn.click(
            fn=_clear_audio,
            inputs=None,
            outputs=[audio_out],
            queue=False,
        ).then(
            fn=synthesize_ui,
            inputs=[
                text_in,
                preset_mode_in,
                last_preset_state,
                voice_in,
                vocoder_in,
                speaker_in,
                use_vc_in,
                use_prosody_in,
                ctx_in,
                topk_in,
            ],
            outputs=[
                audio_out,
                metrics_out,
                timeline_out,
                voice_in,
                vocoder_in,
                last_preset_state,
            ],
        )

    return demo


if __name__ == "__main__":
    demo = build_demo()
    theme = gr.themes.Base(
        primary_hue=gr.themes.colors.teal,
        secondary_hue=gr.themes.colors.slate,
        neutral_hue=gr.themes.colors.zinc,
        font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
        radius_size="md",
    ).set(
        button_primary_background_fill="*neutral_900",
        button_primary_background_fill_hover="*neutral_800",
        button_primary_text_color="white",
        button_primary_background_fill_dark="*neutral_100",
        button_primary_background_fill_hover_dark="white",
        button_primary_text_color_dark="*neutral_950",
        block_shadow="none",
        block_border_width="1px",
    )
    _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    demo.launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        theme=theme,
        css=CUSTOM_CSS,
        allowed_paths=[str(_OUTPUT_DIR)],
    )
