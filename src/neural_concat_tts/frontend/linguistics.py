"""Linguistic frontend converting raw text into phone tokens and half-phone targets."""

from __future__ import annotations

import re

from neural_concat_tts.frontend.g2p import EnglishG2P
from neural_concat_tts.frontend.normalize import normalize_text
from neural_concat_tts.frontend.phoneset import PHONE_TO_ID, SIL_ID, SIL_PHONE
from neural_concat_tts.types import BreakLevel, HalfPhoneTarget, PhoneToken, Position

_TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|[,;:.!?]")
_MINOR_PUNCT = frozenset({",", ";", ":"})
_MAJOR_PUNCT = frozenset({".", "!", "?"})


def _position_for_index(idx: int, length: int) -> Position:
    if length <= 1:
        return Position.SINGLE
    if idx == 0:
        return Position.INITIAL
    if idx == length - 1:
        return Position.FINAL
    return Position.MEDIAL


class TextFrontend:
    """Text analysis frontend for concatenative synthesis."""

    def __init__(
        self,
        g2p: EnglishG2P | None = None,
        add_boundary_silences: bool = True,
        insert_pause_at_minor_break: bool = True,
    ) -> None:
        self.g2p = g2p or EnglishG2P()
        self.add_boundary_silences = add_boundary_silences
        self.insert_pause_at_minor_break = insert_pause_at_minor_break

    def text_to_phones(self, text: str) -> list[PhoneToken]:
        """Convert raw English text into a contextual `PhoneToken` sequence."""
        normalized = normalize_text(text)
        raw_tokens = _TOKEN_RE.findall(normalized)

        # Group words into prosodic phrases split by punctuation.
        phrases: list[tuple[list[str], BreakLevel]] = []
        current_words: list[str] = []
        for tok in raw_tokens:
            if tok in _MINOR_PUNCT:
                if current_words:
                    phrases.append((current_words, BreakLevel.MINOR))
                    current_words = []
            elif tok in _MAJOR_PUNCT:
                if current_words:
                    phrases.append((current_words, BreakLevel.MAJOR))
                    current_words = []
            else:
                current_words.append(tok)
        if current_words:
            phrases.append((current_words, BreakLevel.MAJOR))

        phones: list[PhoneToken] = []

        def _append_sil(phrase_idx: int, brk: BreakLevel) -> None:
            phones.append(
                PhoneToken(
                    phone=SIL_PHONE,
                    phone_id=SIL_ID,
                    stress=-1,
                    word_index=-1,
                    phone_in_word=0,
                    phones_in_word=1,
                    word_position=Position.SILENCE,
                    phrase_index=phrase_idx,
                    phrase_position=Position.SILENCE,
                    break_after=brk,
                )
            )

        if self.add_boundary_silences:
            _append_sil(0, BreakLevel.NONE)

        global_word_idx = 0
        for p_idx, (words, phrase_break) in enumerate(phrases):
            n_words = len(words)
            for w_in_phrase, word in enumerate(words):
                word_phones = self.g2p.word_to_phones(word)
                if not word_phones:
                    continue
                phrase_pos = _position_for_index(w_in_phrase, n_words)
                n_ph = len(word_phones)
                is_last_word_in_phrase = w_in_phrase == n_words - 1

                for ph_idx, (ph, stress) in enumerate(word_phones):
                    word_pos = _position_for_index(ph_idx, n_ph)
                    if ph_idx < n_ph - 1:
                        brk = BreakLevel.NONE
                    elif is_last_word_in_phrase:
                        brk = phrase_break
                    else:
                        brk = BreakLevel.WORD

                    phones.append(
                        PhoneToken(
                            phone=ph,
                            phone_id=PHONE_TO_ID[ph],
                            stress=stress,
                            word_index=global_word_idx,
                            phone_in_word=ph_idx,
                            phones_in_word=n_ph,
                            word_position=word_pos,
                            phrase_index=p_idx,
                            phrase_position=phrase_pos,
                            break_after=brk,
                        )
                    )
                global_word_idx += 1

            is_last_phrase = p_idx == len(phrases) - 1
            if not is_last_phrase and (
                phrase_break == BreakLevel.MAJOR or self.insert_pause_at_minor_break
            ):
                _append_sil(p_idx, phrase_break)

        if self.add_boundary_silences and (not phones or phones[-1].phone_id != SIL_ID):
            _append_sil(max(len(phrases) - 1, 0), BreakLevel.MAJOR)

        return phones

    def phones_to_half_phone_targets(self, phones: list[PhoneToken]) -> list[HalfPhoneTarget]:
        """Expand a `PhoneToken` list into left/right `HalfPhoneTarget` slots.

        Each non-silence phone expands to two half-phones (left=0, right=1).
        Silence tokens keep a single slot (half=0) to avoid arbitrary mid-silence cuts.
        """
        targets: list[HalfPhoneTarget] = []
        n = len(phones)
        for i, tok in enumerate(phones):
            prev_id = phones[i - 1].phone_id if i > 0 else SIL_ID
            prev2_id = phones[i - 2].phone_id if i > 1 else SIL_ID
            next_id = phones[i + 1].phone_id if i + 1 < n else SIL_ID
            next2_id = phones[i + 2].phone_id if i + 2 < n else SIL_ID

            halves = (0,) if tok.phone_id == SIL_ID else (0, 1)
            for half in halves:
                targets.append(
                    HalfPhoneTarget(
                        phone=tok.phone,
                        phone_id=tok.phone_id,
                        half=half,
                        prev_phone_id=prev_id,
                        next_phone_id=next_id,
                        prev2_phone_id=prev2_id,
                        next2_phone_id=next2_id,
                        stress=tok.stress,
                        word_position=tok.word_position,
                        phrase_position=tok.phrase_position,
                        break_after=tok.break_after if half == halves[-1] else BreakLevel.NONE,
                    )
                )
        return targets

    def text_to_targets(self, text: str) -> tuple[list[PhoneToken], list[HalfPhoneTarget]]:
        """Run full text analysis returning `(phones, half_phone_targets)`."""
        phones = self.text_to_phones(text)
        return phones, self.phones_to_half_phone_targets(phones)
