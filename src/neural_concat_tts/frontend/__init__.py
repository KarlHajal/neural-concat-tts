"""English linguistic frontend."""

from neural_concat_tts.frontend.g2p import EnglishG2P
from neural_concat_tts.frontend.linguistics import TextFrontend
from neural_concat_tts.frontend.normalize import normalize_text
from neural_concat_tts.frontend.phoneset import (
    ID_TO_PHONE,
    NUM_PHONES,
    PHONE_TO_ID,
    PHONES,
    PHONOLOGICAL_DIST,
    SIL_ID,
    SIL_PHONE,
    VOWELS,
    is_vowel,
    normalize_phone,
    phone_to_id,
)

__all__ = [
    "EnglishG2P",
    "ID_TO_PHONE",
    "NUM_PHONES",
    "PHONES",
    "PHONE_TO_ID",
    "PHONOLOGICAL_DIST",
    "SIL_ID",
    "SIL_PHONE",
    "TextFrontend",
    "VOWELS",
    "is_vowel",
    "normalize_phone",
    "normalize_text",
    "phone_to_id",
]
