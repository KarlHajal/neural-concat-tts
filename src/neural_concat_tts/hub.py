"""HuggingFace Hub download helpers for NC-TTS unit inventories, vocoders, and speaker pools."""

from __future__ import annotations

from pathlib import Path

DEFAULT_HF_REPO = "karlhajal/neural-concat-tts"

HUB_VOICES: dict[str, str] = {
    "lj_24h_pq64": "LJSpeech (23.9 h, 300 MB OPQ+PQ64, best quality default)",
    "slt_pq64": "CMU Arctic SLT (0.94 h, 16 MB OPQ+PQ64, compact edge voice)",
    "lj_24h_pq128": "LJSpeech (23.9 h, 563 MB OPQ+PQ128, higher-precision PQ)",
}

HUB_VOCODER_FILES: dict[str, str] = {
    "vocos-base-v2": "vocoders/vocos_base_v2_fp16.pt",
}

HUB_SPEAKER_FILES: dict[str, str] = {
    "librispeech_1089_male": "speakers/librispeech_1089_male.npz",
    "librispeech_121_female": "speakers/librispeech_121_female.npz",
    "librispeech_1188_male": "speakers/librispeech_1188_male.npz",
}


def download_voice_from_hub(
    repo_id: str = DEFAULT_HF_REPO,
    voice: str | None = None,
    revision: str | None = None,
    cache_dir: str | Path | None = None,
    token: str | bool | None = None,
) -> Path:
    """Download a voice database directory from a HuggingFace Hub repository.

    If `voice` is provided, downloads only `{voice}/*` and returns the subfolder path.
    Otherwise downloads the repository root as a single database directory.
    """
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ImportError(
            "huggingface-hub is required for `from_pretrained`. "
            "Install it with `pip install huggingface-hub`."
        ) from exc

    allow = [f"{voice}/*"] if voice else None
    local_root = Path(
        snapshot_download(
            repo_id=repo_id,
            revision=revision,
            allow_patterns=allow,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
            token=token,
        )
    )
    db_dir = local_root / voice if voice else local_root
    if not (db_dir / "meta.json").is_file():
        raise FileNotFoundError(f"Downloaded HF Hub path does not contain meta.json: {db_dir}")
    return db_dir


def download_vocoder_from_hub(
    vocoder: str | None = None,
    repo_id: str = DEFAULT_HF_REPO,
    revision: str | None = None,
    cache_dir: str | Path | None = None,
    token: str | bool | None = None,
) -> Path | None:
    """Resolve a named vocoder (`hifigan-v1`, `vocos-base-v2`) to a local checkpoint path.

    Returns `None` for `hifigan-v1` (which triggers the default HiFi-GAN V1 loader).
    """
    if vocoder is None or vocoder in ("hifigan-v1", "hifigan"):
        return None

    local_candidate = Path(vocoder)
    if local_candidate.is_file():
        return local_candidate

    filename = HUB_VOCODER_FILES.get(vocoder, vocoder)
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "huggingface-hub is required to download vocoders from HuggingFace Hub."
        ) from exc

    return Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
            token=token,
        )
    )


def download_speaker_from_hub(
    speaker: str,
    repo_id: str = DEFAULT_HF_REPO,
    revision: str | None = None,
    cache_dir: str | Path | None = None,
    token: str | bool | None = None,
) -> Path:
    """Download a pre-extracted full-speaker WavLM pool (`.npz`) from HuggingFace Hub."""
    local_candidate = Path(speaker)
    if local_candidate.is_file():
        return local_candidate

    filename = HUB_SPEAKER_FILES.get(speaker, speaker)
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "huggingface-hub is required to download speaker pools from HuggingFace Hub."
        ) from exc

    return Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
            token=token,
        )
    )
