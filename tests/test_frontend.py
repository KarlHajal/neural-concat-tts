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
    assert "A B, four four seven one, Z" in normalize_text("Booking AB-4471-Z.")
    assert "fourteenth of march twenty twenty six" in normalize_text("On 14/03/2026 at 10:00.")
    assert "ten o'clock" in normalize_text("On 14/03/2026 at 10:00.")
    assert "seven oh five" in normalize_text("Train leaves at 07:05 from gate B12.")
    assert "B twelve" in normalize_text("Train leaves at 07:05 from gate B12.")
    assert "four eight two one, three nine zero seven" in normalize_text("Order 48213907.")
    assert "zero two zero, seven nine four six, zero zero one eight" in normalize_text(
        "Call 020 7946 0018."
    )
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


def test_normalize_text_extended_english_entities():
    assert normalize_text("Revenue hit $2.3B in the quarter.") == (
        "Revenue hit two point three billion dollars in the quarter."
    )
    assert normalize_text("The budget is US$4.2 million.") == (
        "The budget is four point two million U S dollars."
    )
    assert normalize_text("We raised €3.5bn last year.") == (
        "We raised three point five billion euros last year."
    )
    assert normalize_text("She earns $85k a year.") == (
        "She earns eighty five thousand dollars a year."
    )
    assert normalize_text("It costs 50¢ per item.") == "It costs fifty cents per item."
    assert normalize_text("Your last login was 2026-10-11.") == (
        "Your last login was october eleventh twenty twenty six."
    )
    assert normalize_text("The deadline is 15.11.2026.") == (
        "The deadline is the fifteenth of november twenty twenty six."
    )
    assert normalize_text("Only 1/4 of the seats are left.") == (
        "Only one quarter of the seats are left."
    )
    assert normalize_text("Add 1½ cups of flour.") == "Add one and a half cups of flour."
    assert normalize_text("Shipped on 09/10/2026, arriving 12/10.") == (
        "Shipped on the ninth of october twenty twenty six, arriving the twelfth of october."
    )
    assert normalize_text("Lunch is served 12:00-14:00.") == (
        "Lunch is served twelve hundred to fourteen hundred."
    )
    assert normalize_text("Your shift is 22:00 to 06:00.") == (
        "Your shift is twenty two hundred to oh six hundred."
    )
    assert normalize_text("Delivery Mon.-Fri., 8am to 6pm.") == (
        "Delivery Monday to Friday, eight a m to six p m."
    )
    assert normalize_text("Check-in is after 3 p.m.") == "Check in is after three p m."
    assert normalize_text("Keep it ≤ 5 kg.") == "Keep it less than or equal to five kilograms."
    assert normalize_text("7 − 3 = 4, as expected.") == (
        "seven minus three equals four, as expected."
    )
    assert normalize_text("The sum 12 + 8 = 20 is correct.") == (
        "The sum twelve plus eight equals twenty is correct."
    )
    assert normalize_text("Divide 48 ÷ 6 to get 8.") == (
        "Divide forty eight divided by six to get eight."
    )
    assert normalize_text("The garden is 120 m².") == (
        "The garden is one hundred twenty square meters."
    )
    assert normalize_text("The battery is 5,000 mAh.") == (
        "The battery is five thousand milliamp hours."
    )
    assert normalize_text("The speed limit is 80-100 km/h.") == (
        "The speed limit is eighty to one hundred kilometers per hour."
    )
    assert normalize_text("ETA 10-15 min.") == "ETA ten to fifteen minutes."
    assert normalize_text("It is 30 min. by bus.") == "It is thirty minutes by bus."
    assert normalize_text("Use 2 tsp of salt.") == "Use two teaspoons of salt."
    assert normalize_text("The plot is 0.4 ha.") == "The plot is zero point four hectares."
    assert normalize_text("Louis XIV built Versailles.") == "Louis the fourteenth built Versailles."
    assert normalize_text("Chapter IV is the hardest.") == "Chapter four is the hardest."
    assert normalize_text("World War I and World War II.") == "World War one and World War two."
    assert normalize_text("Her birthday is on 22 February.") == (
        "Her birthday is on the twenty second of February."
    )
    assert normalize_text("The driver version is 535.129.03.") == (
        "The driver version is five three five point one two nine point zero three."
    )
    assert normalize_text("His direct line is +44 7700 900 456.") == (
        "His direct line is plus four four, seven seven zero zero, nine zero zero, four five six."
    )
    assert normalize_text("Reach him at +1 (415) 555-0132.") == (
        "Reach him at plus one, four one five, five five five, zero one three two."
    )
    assert normalize_text("The delivery note is 71 002 4489.") == (
        "The delivery note is seven one, zero zero two, four four eight nine."
    )
    assert normalize_text("The house sold for £3.2m.") == (
        "The house sold for three point two million pounds."
    )
    assert normalize_text("The ratio is 16:9 and the scale is 1:25,000.") == (
        "The ratio is sixteen to nine and the scale is one to twenty five thousand."
    )
    assert normalize_text("A 3:1 mix with 4:3 aspect ratio.") == (
        "A three to one mix with four to three aspect ratio."
    )
    assert normalize_text("Dock no. 5 is for pickups.") == "Dock number five is for pickups."
    assert normalize_text("Visit www.example.org/help to reset it.") == (
        "Visit www dot example dot org slash help to reset it."
    )
    assert normalize_text("Excavated in the 1920s with a 4x4.") == (
        "Excavated in the nineteen twenties with a four by four."
    )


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
