"""High-level API for neural concatenative text-to-speech."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf
import torch
import yaml

from neural_concat_tts.frontend.linguistics import TextFrontend
from neural_concat_tts.hub import (
    DEFAULT_HF_REPO,
    download_vocoder_from_hub,
    download_voice_from_hub,
)
from neural_concat_tts.inventory.diphone_db import DiphoneDatabase
from neural_concat_tts.inventory.unit_db import UnitDatabase
from neural_concat_tts.selection.costs import JoinWeights, TargetWeights
from neural_concat_tts.selection.diphone import DiphoneSelector, DiphoneSynthesisResult
from neural_concat_tts.selection.prosody import ProsodyPredictor
from neural_concat_tts.selection.stitcher import FeatureStitcher
from neural_concat_tts.selection.viterbi import HalfPhoneViterbiSelector
from neural_concat_tts.types import SelectionResult
from neural_concat_tts.vc.knn import knn_vc, load_speaker_pool
from neural_concat_tts.vocoder import load_vocoder as load_vocoder_model


@dataclass
class SynthesisOutput:
    """Waveform and diagnostic metadata from one synthesis call."""

    audio: np.ndarray
    sample_rate: int
    raw_features: np.ndarray
    converted_features: np.ndarray
    selection: SelectionResult | DiphoneSynthesisResult
    timings_s: dict[str, float] = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        return len(self.audio) / float(self.sample_rate) if self.sample_rate > 0 else 0.0

    @property
    def rtf(self) -> float:
        """Real-time factor (total synthesis time / audio duration)."""
        total = self.timings_s.get("total", 0.0)
        return total / self.duration_s if self.duration_s > 0 else 0.0


class NeuralConcatSynthesizer:
    """End-to-end Text -> Concatenative SSL -> kNN-VC -> Vocoder synthesizer."""

    def __init__(
        self,
        db: UnitDatabase | DiphoneDatabase,
        vocoder: Callable[[np.ndarray], np.ndarray] | None = None,
        frontend: TextFrontend | None = None,
        target_weights: TargetWeights | None = None,
        join_weights: JoinWeights | None = None,
        prosody_predictor: ProsodyPredictor | None = None,
        max_candidates: int = 64,
        top_beam: int = 32,
        splice_search_radius: int = 1,
        crossfade_frames: int = 1,
        sample_rate: int = 16000,
        device: str | None = None,
        wavlm_checkpoint: str | Path | None = None,
    ) -> None:
        self.db = db
        self.vocoder = vocoder
        self.frontend = frontend or TextFrontend()
        self.sample_rate = int(sample_rate)
        self.device = device
        self._wavlm_checkpoint = wavlm_checkpoint
        self._wavlm_extractor = None
        self._self_pool_cache: np.ndarray | None = None

        if isinstance(db, UnitDatabase):
            self.selector: HalfPhoneViterbiSelector | DiphoneSelector = HalfPhoneViterbiSelector(
                db=db,
                target_weights=target_weights,
                join_weights=join_weights,
                prosody_predictor=prosody_predictor,
                max_candidates=max_candidates,
                top_beam=top_beam,
            )
            self.stitcher: FeatureStitcher | None = FeatureStitcher(
                splice_search_radius=splice_search_radius,
                crossfade_frames=crossfade_frames,
            )
        else:
            self.selector = DiphoneSelector(db=db, crossfade_frames=crossfade_frames)
            self.stitcher = None

    @classmethod
    def from_database(
        cls,
        db_dir: str | Path,
        vocoder_checkpoint: str | Path | None = None,
        config_path: str | Path | None = None,
        prosody_checkpoint: str | Path | None = None,
        use_prosody: bool = True,
        load_vocoder: bool = True,
        device: str | None = None,
        wavlm_checkpoint: str | Path | None = None,
    ) -> NeuralConcatSynthesizer:
        """Load a `UnitDatabase` or `DiphoneDatabase`, optional prosody predictor, and vocoder."""
        db_path = Path(db_dir)
        meta = json.loads((db_path / "meta.json").read_text(encoding="utf-8"))
        db_type = meta.get("db_type", "half_phone")
        db: UnitDatabase | DiphoneDatabase = (
            DiphoneDatabase(db_path) if db_type == "diphone" else UnitDatabase(db_path)
        )

        cfg: dict = {}
        if config_path is not None:
            cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}

        tw = TargetWeights(**cfg.get("target_weights", {})) if cfg.get("target_weights") else None
        jw = JoinWeights(**cfg.get("join_weights", {})) if cfg.get("join_weights") else None
        sel_cfg = cfg.get("selector", {})
        st_cfg = cfg.get("stitching", {})

        prosody = None
        if use_prosody and isinstance(db, UnitDatabase):
            p_path = (
                Path(prosody_checkpoint)
                if prosody_checkpoint is not None
                else db_path / "prosody_predictor.pt"
            )
            if p_path.is_file():
                prosody = ProsodyPredictor.load(p_path, device="cpu")

        vocoder = (
            load_vocoder_model(checkpoint_path=vocoder_checkpoint, device=device)
            if load_vocoder
            else None
        )
        return cls(
            db=db,
            vocoder=vocoder,
            target_weights=tw,
            join_weights=jw,
            prosody_predictor=prosody,
            max_candidates=int(sel_cfg.get("max_candidates", 64)),
            top_beam=int(sel_cfg.get("top_beam", 32)),
            splice_search_radius=int(st_cfg.get("splice_search_radius", 1)),
            crossfade_frames=int(st_cfg.get("crossfade_frames", 1)),
            sample_rate=db.sample_rate,
            device=device,
            wavlm_checkpoint=wavlm_checkpoint,
        )

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = DEFAULT_HF_REPO,
        voice: str | None = "slt_pq64",
        vocoder: str | None = None,
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        vocoder_checkpoint: str | Path | None = None,
        use_prosody: bool = True,
        device: str | None = None,
        token: str | bool | None = None,
    ) -> NeuralConcatSynthesizer:
        """Download a pretrained NC-TTS unit database and optional vocoder from HF Hub."""
        db_dir = download_voice_from_hub(
            repo_id=repo_id,
            voice=voice,
            revision=revision,
            cache_dir=cache_dir,
            token=token,
        )
        resolved_vocoder = vocoder_checkpoint
        if resolved_vocoder is None and vocoder is not None:
            resolved_vocoder = download_vocoder_from_hub(
                vocoder=vocoder,
                repo_id=repo_id,
                revision=revision,
                cache_dir=cache_dir,
                token=token,
            )
        return cls.from_database(
            db_dir=db_dir,
            vocoder_checkpoint=resolved_vocoder,
            use_prosody=use_prosody,
            device=device,
        )

    def enroll_speaker_audio(self, audio_paths: str | Path | list[str | Path]) -> np.ndarray:
        """Lazily load WavLM-Large and extract a target speaker feature pool from raw WAV/FLAC."""
        if self._wavlm_extractor is None:
            from neural_concat_tts.ssl.wavlm import WavLMExtractor

            self._wavlm_extractor = WavLMExtractor(
                checkpoint_path=self._wavlm_checkpoint, device=self.device
            )
        paths = [audio_paths] if isinstance(audio_paths, (str, Path)) else list(audio_paths)
        chunks = [self._wavlm_extractor.extract_from_file(p) for p in paths]
        return np.concatenate(chunks, axis=0)

    def _get_self_pool(self, max_frames: int = 200_000) -> np.ndarray:
        if self._self_pool_cache is None:
            self._self_pool_cache = self.db.sample_frame_pool(max_frames=max_frames)
        return self._self_pool_cache

    def text_to_features(
        self, text: str
    ) -> tuple[np.ndarray, SelectionResult | DiphoneSynthesisResult, dict[str, float]]:
        """Run frontend + concatenative selection + stitching without kNN-VC or vocoding."""
        timings: dict[str, float] = {}

        t0 = time.perf_counter()
        phones, targets = self.frontend.text_to_targets(text)
        timings["frontend"] = time.perf_counter() - t0

        t1 = time.perf_counter()
        if isinstance(self.selector, HalfPhoneViterbiSelector):
            assert isinstance(self.db, UnitDatabase) and self.stitcher is not None
            sel = self.selector.select(targets)
            timings["selection"] = time.perf_counter() - t1

            t2 = time.perf_counter()
            feats = self.stitcher.stitch(self.db, sel)
            timings["stitching"] = time.perf_counter() - t2
            return feats, sel, timings

        diphone_res = self.selector.synthesize_features(phones)
        timings["selection"] = time.perf_counter() - t1
        timings["stitching"] = 0.0
        return diphone_res.features, diphone_res, timings

    def synthesize_detailed(
        self,
        text: str,
        target_speaker_feats: np.ndarray | torch.Tensor | str | Path | None = None,
        target_speaker_audio: str | Path | list[str | Path] | None = None,
        use_knn_vc: bool = True,
        topk: int = 4,
        weighted_average: bool = False,
        context_window: int = 1,
        interpolation_rate: float = 1.0,
        save_path: str | Path | None = None,
    ) -> SynthesisOutput:
        """Synthesize `text` and return waveform, features, selection metadata, and timings.

        When `use_knn_vc=True`:
          - Uses `target_speaker_audio` (extracting WavLM features lazily) if provided,
          - Else uses `target_speaker_feats` if provided,
          - Else runs kNN-VC self-retrieval against the unit database's own frame pool.
        """
        t_total = time.perf_counter()
        raw_feats, sel, timings = self.text_to_features(text)

        t_vc = time.perf_counter()
        if use_knn_vc and raw_feats.shape[0] > 0:
            if target_speaker_audio is not None:
                pool = self.enroll_speaker_audio(target_speaker_audio)
            elif target_speaker_feats is None:
                pool = self._get_self_pool()
            elif isinstance(target_speaker_feats, (str, Path)):
                pool: np.ndarray | torch.Tensor = load_speaker_pool(target_speaker_feats)
            elif isinstance(target_speaker_feats, torch.Tensor):
                pool = target_speaker_feats
            else:
                pool = np.asarray(target_speaker_feats, dtype=np.float32)

            conv_feats = knn_vc(
                source_frames=raw_feats,
                target_pool=pool,
                topk=topk,
                weighted_average=weighted_average,
                context_window=context_window,
                interpolation_rate=interpolation_rate,
                device=self.device,
            )
        else:
            conv_feats = raw_feats
        timings["knn_vc"] = time.perf_counter() - t_vc

        t_voc = time.perf_counter()
        if self.vocoder is None:
            audio = np.zeros(0, dtype=np.float32)
        else:
            audio = np.asarray(self.vocoder(conv_feats), dtype=np.float32)
        timings["vocoder"] = time.perf_counter() - t_voc
        timings["total"] = time.perf_counter() - t_total

        if save_path is not None and audio.size > 0:
            out_path = Path(save_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_path), audio, self.sample_rate)

        return SynthesisOutput(
            audio=audio,
            sample_rate=self.sample_rate,
            raw_features=raw_feats,
            converted_features=conv_feats,
            selection=sel,
            timings_s=timings,
        )

    def synthesize(
        self,
        text: str,
        target_speaker_feats: np.ndarray | torch.Tensor | str | Path | None = None,
        target_speaker_audio: str | Path | list[str | Path] | None = None,
        use_knn_vc: bool = True,
        topk: int = 4,
        context_window: int = 1,
        interpolation_rate: float = 1.0,
        save_path: str | Path | None = None,
    ) -> np.ndarray:
        """Synthesize `text` and return a 1-D float32 16 kHz waveform."""
        out = self.synthesize_detailed(
            text=text,
            target_speaker_feats=target_speaker_feats,
            target_speaker_audio=target_speaker_audio,
            use_knn_vc=use_knn_vc,
            topk=topk,
            context_window=context_window,
            interpolation_rate=interpolation_rate,
            save_path=save_path,
        )
        return out.audio
