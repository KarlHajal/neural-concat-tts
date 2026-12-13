"""10 ms ARPAbet forced alignment using Charsiu Wav2Vec2 frame classification."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

from neural_concat_tts.frontend.linguistics import TextFrontend
from neural_concat_tts.frontend.phoneset import PHONE_TO_ID, SIL_ID, SIL_PHONE
from neural_concat_tts.inventory.alignment import AnnotatedAlignedPhone
from neural_concat_tts.types import BreakLevel, PhoneToken, Position

DEFAULT_ALIGNER_MODEL = "charsiu/en_w2v2_fc_10ms"

# Exact vocabulary of `charsiu/tokenizer_en_cmu` (42 classes, 10 ms hop).
CHARSIU_VOCAB: dict[str, int] = {
    SIL_PHONE: 0,
    "NG": 1,
    "F": 2,
    "M": 3,
    "AE": 4,
    "R": 5,
    "UW": 6,
    "N": 7,
    "IY": 8,
    "AW": 9,
    "V": 10,
    "UH": 11,
    "OW": 12,
    "AA": 13,
    "ER": 14,
    "HH": 15,
    "Z": 16,
    "K": 17,
    "CH": 18,
    "W": 19,
    "EY": 20,
    "ZH": 21,
    "T": 22,
    "EH": 23,
    "Y": 24,
    "AH": 25,
    "B": 26,
    "P": 27,
    "TH": 28,
    "DH": 29,
    "AO": 30,
    "G": 31,
    "L": 32,
    "JH": 33,
    "OY": 34,
    "SH": 35,
    "D": 36,
    "AY": 37,
    "S": 38,
    "IH": 39,
}


def viterbi_align_posteriors(
    log_probs: np.ndarray,
    tokens: list[PhoneToken],
    frame_hop_s: float = 0.01,
    allow_word_pauses: bool = True,
) -> list[AnnotatedAlignedPhone]:
    """Monotonic Viterbi forced alignment of `tokens` against `[T, V]` frame log-probabilities.

    Inserts optional silence states at word boundaries so actual speaker pauses are
    captured without forcing a pause where the speaker spoke continuously.
    """
    t_len = int(log_probs.shape[0])
    if t_len == 0 or not tokens:
        return []

    # Build state sequence: each state is (vocab_id, token_or_None_for_opt_sil, is_optional).
    states: list[tuple[int, PhoneToken | None, bool]] = []
    for i, tok in enumerate(tokens):
        vid = CHARSIU_VOCAB.get(tok.phone, 0)
        is_opt_sil = tok.phone_id == SIL_ID and 0 < i < len(tokens) - 1
        states.append((vid, tok, is_opt_sil))

        # Allow an optional silence between words when no explicit silence follows.
        if (
            allow_word_pauses
            and tok.phone_id != SIL_ID
            and tok.break_after >= BreakLevel.WORD
            and i + 1 < len(tokens)
            and tokens[i + 1].phone_id != SIL_ID
        ):
            states.append((CHARSIU_VOCAB[SIL_PHONE], None, True))

    n_states = len(states)
    # Emit matrix: [T, S]
    state_vids = np.asarray([s[0] for s in states], dtype=np.int64)
    emit = log_probs[:, state_vids].astype(np.float64)

    neg_inf = -1e18
    dp = np.full((t_len, n_states), neg_inf, dtype=np.float64)
    bptr = np.full((t_len, n_states), -1, dtype=np.int32)

    # Start at state 0 (or state 1 if state 0 is optional silence).
    dp[0, 0] = emit[0, 0]
    if n_states > 1 and states[0][2]:
        dp[0, 1] = emit[0, 1]

    # Precompute valid predecessor states for each state s.
    preds: list[list[int]] = [[] for _ in range(n_states)]
    for s in range(n_states):
        preds[s].append(s)  # self-loop
        if s > 0:
            preds[s].append(s - 1)
            # If state s-1 is optional silence, allow skipping it from s-2.
            if states[s - 1][2] and s >= 2:
                preds[s].append(s - 2)

    # Forward Viterbi pass.
    for t in range(1, t_len):
        prev_row = dp[t - 1]
        cur_row = dp[t]
        cur_bp = bptr[t]
        e_row = emit[t]
        for s in range(n_states):
            best_val = neg_inf
            best_p = -1
            for p in preds[s]:
                val = prev_row[p]
                if val > best_val:
                    best_val = val
                    best_p = p
            if best_p >= 0:
                cur_row[s] = best_val + e_row[s]
                cur_bp[s] = best_p

    # End at final state (or second-to-last if final state is optional).
    end_state = n_states - 1
    if n_states >= 2 and states[-1][2] and dp[t_len - 1, n_states - 2] > dp[t_len - 1, end_state]:
        end_state = n_states - 2
    if dp[t_len - 1, end_state] <= neg_inf / 2:
        # Degenerate case (very short audio < number of required phones): pick best reachable end.
        end_state = int(np.argmax(dp[t_len - 1]))

    path = np.empty(t_len, dtype=np.int32)
    cur = end_state
    for t in range(t_len - 1, -1, -1):
        path[t] = cur
        if t > 0:
            nxt = int(bptr[t, cur])
            cur = nxt if nxt >= 0 else cur

    # Collapse contiguous runs of the same state into timestamped AnnotatedAlignedPhones.
    segments: list[AnnotatedAlignedPhone] = []
    run_start = 0
    for t in range(1, t_len + 1):
        if t == t_len or path[t] != path[run_start]:
            s_idx = int(path[run_start])
            _, tok, _ = states[s_idx]
            start_s = round(run_start * frame_hop_s, 4)
            end_s = round(t * frame_hop_s, 4)

            if tok is None or tok.phone_id == SIL_ID:
                if segments and segments[-1].phone_id == SIL_ID:
                    prev = segments[-1]
                    segments[-1] = AnnotatedAlignedPhone(
                        phone=SIL_PHONE,
                        phone_id=SIL_ID,
                        stress=-1,
                        start_s=prev.start_s,
                        end_s=end_s,
                        word_position=Position.SILENCE,
                        phrase_position=Position.SILENCE,
                        break_after=BreakLevel.MAJOR if t == t_len else BreakLevel.MINOR,
                    )
                else:
                    # Upgrade break_after on the phone right before an actual silence.
                    if segments and segments[-1].break_after < BreakLevel.MINOR:
                        prev = segments[-1]
                        segments[-1] = AnnotatedAlignedPhone(
                            phone=prev.phone,
                            phone_id=prev.phone_id,
                            stress=prev.stress,
                            start_s=prev.start_s,
                            end_s=prev.end_s,
                            word_position=prev.word_position,
                            phrase_position=prev.phrase_position,
                            break_after=BreakLevel.MAJOR if t == t_len else BreakLevel.MINOR,
                        )
                    segments.append(
                        AnnotatedAlignedPhone(
                            phone=SIL_PHONE,
                            phone_id=SIL_ID,
                            stress=-1,
                            start_s=start_s,
                            end_s=end_s,
                            word_position=Position.SILENCE,
                            phrase_position=Position.SILENCE,
                            break_after=BreakLevel.MAJOR if t == t_len else BreakLevel.MINOR,
                        )
                    )
            else:
                segments.append(
                    AnnotatedAlignedPhone(
                        phone=tok.phone,
                        phone_id=PHONE_TO_ID[tok.phone],
                        stress=tok.stress,
                        start_s=start_s,
                        end_s=end_s,
                        word_position=tok.word_position,
                        phrase_position=tok.phrase_position,
                        break_after=tok.break_after,
                    )
                )
            run_start = t

    return segments


class CharsiuForcedAligner:
    """10 ms English ARPAbet forced aligner backed by `charsiu/en_w2v2_fc_10ms`."""

    sample_rate: int = 16000
    frame_hop_s: float = 0.01

    def __init__(
        self,
        model_id: str = DEFAULT_ALIGNER_MODEL,
        device: str | torch.device | None = None,
        frontend: TextFrontend | None = None,
    ) -> None:
        from transformers import Wav2Vec2ForCTC

        self.device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if device is None
            else torch.device(device)
        )
        self.model = Wav2Vec2ForCTC.from_pretrained(model_id).to(self.device)
        self.model.eval()
        self.frontend = frontend or TextFrontend()

    @torch.inference_mode()
    def align_waveform(
        self,
        waveform: np.ndarray,
        sample_rate: int,
        text: str,
    ) -> list[AnnotatedAlignedPhone]:
        """Align a mono waveform and its transcript into 10 ms `AnnotatedAlignedPhone`s."""
        tokens = self.frontend.text_to_phones(text)
        if not tokens:
            return []

        wav = torch.as_tensor(waveform, dtype=torch.float32)
        if wav.ndim == 2:
            wav = wav.mean(dim=-1 if wav.shape[-1] <= 2 else 0)
        wav = wav.reshape(1, -1)
        if sample_rate != self.sample_rate:
            wav = torchaudio.functional.resample(wav, sample_rate, self.sample_rate)

        # Standard Wav2Vec2 zero-mean unit-variance normalization.
        wav = (wav - wav.mean(dim=-1, keepdim=True)) / (wav.std(dim=-1, keepdim=True) + 1e-7)
        logits = self.model(wav.to(self.device)).logits
        log_probs = torch.log_softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        return viterbi_align_posteriors(log_probs, tokens, frame_hop_s=self.frame_hop_s)

    def align_file(self, audio_path: str | Path, text: str) -> list[AnnotatedAlignedPhone]:
        """Load an audio file and align it to `text`."""
        wav, sr = sf.read(str(audio_path), dtype="float32")
        return self.align_waveform(wav, sample_rate=sr, text=text)


def save_annotated_lab(phones: list[AnnotatedAlignedPhone], path: str | Path) -> None:
    """Save aligned phones in extended `.lab` JSON-lines or Festival-compatible `.lab` format."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {
            "phone": p.phone,
            "stress": p.stress,
            "start_s": round(p.start_s, 4),
            "end_s": round(p.end_s, 4),
            "word_position": int(p.word_position),
            "phrase_position": int(p.phrase_position),
            "break_after": int(p.break_after),
        }
        for p in phones
    ]
    out.write_text(json.dumps(payload), encoding="utf-8")


def load_annotated_lab(path: str | Path) -> list[AnnotatedAlignedPhone]:
    """Load `AnnotatedAlignedPhone`s saved by `save_annotated_lab`."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        AnnotatedAlignedPhone(
            phone=item["phone"],
            phone_id=PHONE_TO_ID[item["phone"]],
            stress=int(item["stress"]),
            start_s=float(item["start_s"]),
            end_s=float(item["end_s"]),
            word_position=Position(int(item["word_position"])),
            phrase_position=Position(int(item["phrase_position"])),
            break_after=BreakLevel(int(item["break_after"])),
        )
        for item in raw
    ]
