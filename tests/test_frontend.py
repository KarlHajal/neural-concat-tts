"""Tests for text normalization, phoneset, G2P, and linguistic target generation."""

import numpy as np

from neural_concat_tts.frontend import (
    PHONOLOGICAL_DIST,
    SIL_ID,
    EnglishG2P,
    TextFrontend,
    normalize_phone,
    normalize_text,
)
from neural_concat_tts.types import BreakLevel


def test_normalize_text_numbers_and_abbreviations():
    out = normalize_text("Dr. Smith paid $12.50 on the 21st of May, 2024 (50%).")
    assert "doctor" in out.lower()
    assert "twelve dollars and fifty cents" in out
    assert "twenty first" in out
    assert "twenty twenty four" in out
    assert "fifty percent" in out
    # Unicode diacritics must fold to ASCII rather than splitting words.
    assert normalize_text("sámi and haldarsvík") == "sami and haldarsvik"


def test_normalize_text_structured_entities():
    assert "minus three point five degrees celsius" in normalize_text("The temperature is -3.5°C.")
    assert "nine to five" in normalize_text("We are open 9-5, Monday to Friday.")
    assert "A B four four seven one Z" in normalize_text("Booking AB-4471-Z.")
    assert "fourteenth of march twenty twenty six" in normalize_text("On 14/03/2026 at 10:00.")
    assert "ten o'clock" in normalize_text("On 14/03/2026 at 10:00.")
    assert "seven oh five" in normalize_text("Train leaves at 07:05 from gate B12.")
    assert "B twelve" in normalize_text("Train leaves at 07:05 from gate B12.")
    assert "four eight two one three nine zero seven" in normalize_text("Order 48213907.")
    assert "zero two zero" in normalize_text("Call 020 7946 0018.")
    assert "V three dot P D F" in normalize_text("File report_final_v3.pdf.")
    assert "gradium dot S H slash docs" in normalize_text("Go to gradium.sh/docs.")
    assert "V two point four point one" in normalize_text("Update to v2.4.1.")
    assert "number one" in normalize_text("We are #1.")
    assert "two point four kilograms" in normalize_text("Weighs 2.4 kg.")
    assert "plus or minus two millimeters" in normalize_text("Margin is ±2 mm.")
    assert "three by four" in normalize_text("Room is 3 × 4 metres.")
    assert "Main Street" in normalize_text("Office is on Main St.")
    assert "saint Patrick" in normalize_text("St. Patrick.")
    assert normalize_text("kid?Always") == "kid? Always"
    assert normalize_text("more than 2,000 years") == "more than two thousand years"
    assert normalize_text("over 5,000 plant species") == "over five thousand plant species"
    assert "dot X L S X" in normalize_text("Export sales_2026-Q3.xlsx.")
    assert "SAVE twenty" in normalize_text("Use promo code SAVE-20 at checkout.")


def test_phoneset_normalization_and_distance_properties():
    assert normalize_phone("AE1") == ("AE", 1)
    assert normalize_phone("ax") == ("AH", -1)
    assert normalize_phone("pau") == ("SIL", -1)
    assert normalize_phone("#") == ("SIL", -1)
    assert normalize_phone("dx") == ("D", -1)

    # Distance matrix must be symmetric, zero on diagonal, and graded by articulatory similarity.
    assert np.allclose(PHONOLOGICAL_DIST, PHONOLOGICAL_DIST.T)
    assert np.allclose(np.diag(PHONOLOGICAL_DIST), 0.0)
    from neural_concat_tts.frontend import PHONE_TO_ID

    d_pb = PHONOLOGICAL_DIST[PHONE_TO_ID["P"], PHONE_TO_ID["B"]]
    d_paa = PHONOLOGICAL_DIST[PHONE_TO_ID["P"], PHONE_TO_ID["AA"]]
    assert 0.0 < d_pb < d_paa


def test_g2p_known_acronym_inflection_and_oov():
    g2p = EnglishG2P()
    hello = [p for p, _ in g2p.word_to_phones("hello")]
    assert len(hello) >= 3

    acronym = [p for p, _ in g2p.word_to_phones("TTS")]
    assert acronym[:2] == ["T", "IY"]

    concat_phones = [p for p, _ in g2p.word_to_phones("concatenative")]
    assert concat_phones == ["K", "AH", "N", "K", "AE", "T", "AH", "N", "AH", "T", "IH", "V"]

    oov = g2p.word_to_phones("blorptastic")
    assert len(oov) >= 5
    assert any(s == 1 for _, s in oov)


def test_text_frontend_targets_and_breaks():
    fe = TextFrontend()
    phones, targets = fe.text_to_targets("Hello, world.")
    assert phones[0].phone_id == SIL_ID
    assert phones[-1].phone_id == SIL_ID

    # Punctuation comma should create a MINOR break and an intermediate pause.
    minor_breaks = [p for p in phones if p.break_after == BreakLevel.MINOR and p.phone_id != SIL_ID]
    assert len(minor_breaks) >= 1

    # Non-silence phones expand into 2 half-phones; silences expand into 1.
    expected_targets = sum(1 if p.phone_id == SIL_ID else 2 for p in phones)
    assert len(targets) == expected_targets
    assert targets[0].phone_id == SIL_ID and targets[0].half == 0
