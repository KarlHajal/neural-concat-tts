"""Canonical ARPAbet phoneset, external label normalization, and phonological distances."""

from __future__ import annotations

import numpy as np

SIL_PHONE = "SIL"

# 39 standard CMUdict ARPAbet phones + silence.
PHONES: tuple[str, ...] = (
    SIL_PHONE,
    # Vowels (15)
    "AA",
    "AE",
    "AH",
    "AO",
    "AW",
    "AY",
    "EH",
    "ER",
    "EY",
    "IH",
    "IY",
    "OW",
    "OY",
    "UH",
    "UW",
    # Stops (6)
    "B",
    "D",
    "G",
    "K",
    "P",
    "T",
    # Affricates (2)
    "CH",
    "JH",
    # Fricatives (9)
    "DH",
    "F",
    "HH",
    "S",
    "SH",
    "TH",
    "V",
    "Z",
    "ZH",
    # Nasals (3)
    "M",
    "N",
    "NG",
    # Liquids & Glides (4)
    "L",
    "R",
    "W",
    "Y",
)

PHONE_TO_ID: dict[str, int] = {p: i for i, p in enumerate(PHONES)}
ID_TO_PHONE: tuple[str, ...] = PHONES
SIL_ID: int = PHONE_TO_ID[SIL_PHONE]
NUM_PHONES: int = len(PHONES)

VOWELS: frozenset[str] = frozenset(
    {
        "AA",
        "AE",
        "AH",
        "AO",
        "AW",
        "AY",
        "EH",
        "ER",
        "EY",
        "IH",
        "IY",
        "OW",
        "OY",
        "UH",
        "UW",
    }
)

STOPS: frozenset[str] = frozenset({"B", "D", "G", "K", "P", "T"})
AFFRICATES: frozenset[str] = frozenset({"CH", "JH"})
FRICATIVES: frozenset[str] = frozenset({"DH", "F", "HH", "S", "SH", "TH", "V", "Z", "ZH"})
NASALS: frozenset[str] = frozenset({"M", "N", "NG"})
LIQUIDS: frozenset[str] = frozenset({"L", "R"})
GLIDES: frozenset[str] = frozenset({"W", "Y"})

# Steady-state / continuant phones tolerate midpoint splices well; stops and affricates do not.
UNSTABLE_MIDPOINT_PHONES: frozenset[str] = STOPS | AFFRICATES
UNSTABLE_MIDPOINT_IDS: frozenset[int] = frozenset(PHONE_TO_ID[p] for p in UNSTABLE_MIDPOINT_PHONES)

# Mapping from Festival/Radio/TIMIT/MFA phone symbols to canonical ARPAbet.
_LABEL_ALIASES: dict[str, str] = {
    "": SIL_PHONE,
    "#": SIL_PHONE,
    "PAU": SIL_PHONE,
    "SIL": SIL_PHONE,
    "SP": SIL_PHONE,
    "SPN": SIL_PHONE,
    "BRTH": SIL_PHONE,
    "NSN": SIL_PHONE,
    "H#": SIL_PHONE,
    "EPI": SIL_PHONE,
    "AX": "AH",
    "AX-H": "AH",
    "AXR": "ER",
    "IX": "IH",
    "UX": "UW",
    "DX": "D",
    "NX": "N",
    "EL": "L",
    "EM": "M",
    "EN": "N",
    "ENG": "NG",
    "HV": "HH",
    "Q": SIL_PHONE,
    "BCL": "B",
    "DCL": "D",
    "GCL": "G",
    "KCL": "K",
    "PCL": "P",
    "TCL": "T",
    "WH": "W",
}


def normalize_phone(raw_phone: str) -> tuple[str, int]:
    """Normalize a raw phone symbol to `(canonical_phone, stress)`.

    Stress is `0`, `1`, or `2` for stressed/unstressed vowels when encoded on the
    symbol (e.g. `AE1`), and `-1` otherwise. Unknown labels map to `SIL`.
    """
    token = raw_phone.strip().upper()
    if not token:
        return SIL_PHONE, -1

    stress = -1
    if token[-1] in ("0", "1", "2") and len(token) > 1:
        stress = int(token[-1])
        token = token[:-1]

    if token in PHONE_TO_ID:
        if token not in VOWELS:
            stress = -1
        return token, stress

    mapped = _LABEL_ALIASES.get(token)
    if mapped is not None:
        if mapped not in VOWELS:
            stress = -1
        return mapped, stress

    return SIL_PHONE, -1


def phone_to_id(phone: str) -> int:
    """Convert a raw or canonical phone symbol to its integer ID."""
    canonical, _ = normalize_phone(phone)
    return PHONE_TO_ID[canonical]


def is_vowel(phone: str) -> bool:
    """Return True if the canonical phone is a vowel."""
    canonical, _ = normalize_phone(phone)
    return canonical in VOWELS


# Articulatory feature specification used to build a graded phonological distance matrix.
# Dimensions:
#   0: silence, 1: vowel, 2: voiced, 3: stop, 4: fricative, 5: affricate, 6: nasal,
#   7: liquid, 8: glide,
#   9: labial, 10: dental, 11: alveolar, 12: postalveolar, 13: palatal, 14: velar, 15: glottal,
#   16: v_high, 17: v_mid, 18: v_low, 19: v_front, 20: v_central, 21: v_back,
#   22: v_round, 23: v_diphthong, 24: v_rhotic
_RAW_FEATURES: dict[str, tuple[int, ...]] = {
    "SIL": (0,),
    # Vowels
    "AA": (1, 2, 18, 21),
    "AE": (1, 2, 18, 19),
    "AH": (1, 2, 17, 20),
    "AO": (1, 2, 17, 21, 22),
    "AW": (1, 2, 18, 21, 22, 23),
    "AY": (1, 2, 18, 19, 23),
    "EH": (1, 2, 17, 19),
    "ER": (1, 2, 17, 20, 24),
    "EY": (1, 2, 17, 19, 23),
    "IH": (1, 2, 16, 19),
    "IY": (1, 2, 16, 19),
    "OW": (1, 2, 17, 21, 22, 23),
    "OY": (1, 2, 17, 21, 22, 23),
    "UH": (1, 2, 16, 21, 22),
    "UW": (1, 2, 16, 21, 22),
    # Stops
    "B": (2, 3, 9),
    "P": (3, 9),
    "D": (2, 3, 11),
    "T": (3, 11),
    "G": (2, 3, 14),
    "K": (3, 14),
    # Affricates
    "CH": (5, 12),
    "JH": (2, 5, 12),
    # Fricatives
    "F": (4, 9),
    "V": (2, 4, 9),
    "TH": (4, 10),
    "DH": (2, 4, 10),
    "S": (4, 11),
    "Z": (2, 4, 11),
    "SH": (4, 12),
    "ZH": (2, 4, 12),
    "HH": (4, 15),
    # Nasals
    "M": (2, 6, 9),
    "N": (2, 6, 11),
    "NG": (2, 6, 14),
    # Liquids & Glides
    "L": (2, 7, 11),
    "R": (2, 7, 12, 24),
    "W": (2, 8, 9, 14, 22),
    "Y": (2, 8, 13),
}

_NUM_FEATURES = 25


def _build_feature_and_distance_matrices() -> tuple[np.ndarray, np.ndarray]:
    feat = np.zeros((NUM_PHONES, _NUM_FEATURES), dtype=np.float32)
    for phone, active in _RAW_FEATURES.items():
        idx = PHONE_TO_ID[phone]
        for f in active:
            feat[idx, f] = 1.0

    # Weighted Jaccard-like phonological distance in [0, 1] with exact-match = 0.0.
    dist = np.zeros((NUM_PHONES, NUM_PHONES), dtype=np.float32)
    for i in range(NUM_PHONES):
        for j in range(NUM_PHONES):
            if i == j:
                dist[i, j] = 0.0
                continue
            inter = float(np.minimum(feat[i], feat[j]).sum())
            union = float(np.maximum(feat[i], feat[j]).sum())
            base = 1.0 - (inter / union) if union > 0 else 1.0
            # Keep non-identical phones strictly > 0 (e.g. IH vs IY share coarse features).
            dist[i, j] = max(base, 0.15)
    return feat, dist


PHONE_FEATURES, PHONOLOGICAL_DIST = _build_feature_and_distance_matrices()
