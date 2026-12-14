"""English grapheme-to-phoneme conversion with CMUdict and rule-based fallback."""

from __future__ import annotations

import importlib.util
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np

from neural_concat_tts.frontend.phoneset import VOWELS, normalize_phone

# Letter names for acronyms and single-letter fallbacks.
_LETTER_PHONES: dict[str, tuple[tuple[str, int], ...]] = {
    "a": (("EY", 1),),
    "b": (("B", -1), ("IY", 1)),
    "c": (("S", -1), ("IY", 1)),
    "d": (("D", -1), ("IY", 1)),
    "e": (("IY", 1),),
    "f": (("EH", 1), ("F", -1)),
    "g": (("JH", -1), ("IY", 1)),
    "h": (("EY", 1), ("CH", -1)),
    "i": (("AY", 1),),
    "j": (("JH", -1), ("EY", 1)),
    "k": (("K", -1), ("EY", 1)),
    "l": (("EH", 1), ("L", -1)),
    "m": (("EH", 1), ("M", -1)),
    "n": (("EH", 1), ("N", -1)),
    "o": (("OW", 1),),
    "p": (("P", -1), ("IY", 1)),
    "q": (("K", -1), ("Y", -1), ("UW", 1)),
    "r": (("AA", 1), ("R", -1)),
    "s": (("EH", 1), ("S", -1)),
    "t": (("T", -1), ("IY", 1)),
    "u": (("Y", -1), ("UW", 1)),
    "v": (("V", -1), ("IY", 1)),
    "w": (("D", -1), ("AH", 1), ("B", -1), ("AH", 0), ("L", -1), ("Y", -1), ("UW", 0)),
    "x": (("EH", 1), ("K", -1), ("S", -1)),
    "y": (("W", -1), ("AY", 1)),
    "z": (("Z", -1), ("IY", 1)),
}

# Ordered multi-character and single-character English LTS rules for OOV words.
_LTS_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("tion", ("SH", "AH", "N")),
    ("sion", ("ZH", "AH", "N")),
    ("tial", ("SH", "AH", "L")),
    ("cial", ("SH", "AH", "L")),
    ("ough", ("OW",)),
    ("igh", ("AY",)),
    ("tch", ("CH",)),
    ("dge", ("JH",)),
    ("sch", ("S", "K")),
    ("qu", ("K", "W")),
    ("ch", ("CH",)),
    ("sh", ("SH",)),
    ("th", ("TH",)),
    ("ph", ("F",)),
    ("wh", ("W",)),
    ("ng", ("NG",)),
    ("ck", ("K",)),
    ("kn", ("N",)),
    ("wr", ("R",)),
    ("ee", ("IY",)),
    ("ea", ("IY",)),
    ("oo", ("UW",)),
    ("ou", ("AW",)),
    ("ow", ("OW",)),
    ("ai", ("EY",)),
    ("ay", ("EY",)),
    ("oi", ("OY",)),
    ("oy", ("OY",)),
    ("au", ("AO",)),
    ("aw", ("AO",)),
    ("ie", ("IY",)),
    ("ei", ("EY",)),
    ("ar", ("AA", "R")),
    ("er", ("ER",)),
    ("ir", ("ER",)),
    ("ur", ("ER",)),
    ("or", ("AO", "R")),
    ("a", ("AE",)),
    ("b", ("B",)),
    ("c", ("K",)),
    ("d", ("D",)),
    ("e", ("EH",)),
    ("f", ("F",)),
    ("g", ("G",)),
    ("h", ("HH",)),
    ("i", ("IH",)),
    ("j", ("JH",)),
    ("k", ("K",)),
    ("l", ("L",)),
    ("m", ("M",)),
    ("n", ("N",)),
    ("o", ("AA",)),
    ("p", ("P",)),
    ("q", ("K",)),
    ("r", ("R",)),
    ("s", ("S",)),
    ("t", ("T",)),
    ("u", ("AH",)),
    ("v", ("V",)),
    ("w", ("W",)),
    ("x", ("K", "S")),
    ("y", ("IY",)),
    ("z", ("Z",)),
)

_VOICELESS_OBSTRUENTS = frozenset({"P", "T", "K", "F", "TH", "S", "SH", "CH"})
_SIBILANTS = frozenset({"S", "Z", "SH", "ZH", "CH", "JH"})


@lru_cache(maxsize=1)
def _load_cmudict() -> dict[str, list[tuple[str, int]]]:
    """Load CMUdict entries into `{word: [(phone, stress), ...]}`."""
    try:
        import cmudict  # type: ignore[import-untyped]
    except ImportError:
        return {}

    raw = cmudict.dict()
    lexicon: dict[str, list[tuple[str, int]]] = {}
    for word, prons in raw.items():
        if not prons:
            continue
        lexicon[word.lower()] = [normalize_phone(p) for p in prons[0]]
    return lexicon


_G2P_EN_GRAPHEMES = ["<pad>", "<unk>", "</s>"] + list("abcdefghijklmnopqrstuvwxyz")
_G2P_EN_PHONEMES = [
    "<pad>",
    "<unk>",
    "<s>",
    "</s>",
    "AA0",
    "AA1",
    "AA2",
    "AE0",
    "AE1",
    "AE2",
    "AH0",
    "AH1",
    "AH2",
    "AO0",
    "AO1",
    "AO2",
    "AW0",
    "AW1",
    "AW2",
    "AY0",
    "AY1",
    "AY2",
    "B",
    "CH",
    "D",
    "DH",
    "EH0",
    "EH1",
    "EH2",
    "ER0",
    "ER1",
    "ER2",
    "EY0",
    "EY1",
    "EY2",
    "F",
    "G",
    "HH",
    "IH0",
    "IH1",
    "IH2",
    "IY0",
    "IY1",
    "IY2",
    "JH",
    "K",
    "L",
    "M",
    "N",
    "NG",
    "OW0",
    "OW1",
    "OW2",
    "OY0",
    "OY1",
    "OY2",
    "P",
    "R",
    "S",
    "SH",
    "T",
    "TH",
    "UH0",
    "UH1",
    "UH2",
    "UW",
    "UW0",
    "UW1",
    "UW2",
    "V",
    "W",
    "Y",
    "Z",
    "ZH",
]


@lru_cache(maxsize=1)
def _load_optional_neural_g2p() -> Callable[[str], list[tuple[str, int]]] | None:
    """Load the `g2p_en` NumPy GRU checkpoint directly without invoking NLTK downloads."""
    spec = importlib.util.find_spec("g2p_en")
    if spec is None or not spec.submodule_search_locations:
        return None
    ckpt_path = Path(spec.submodule_search_locations[0]) / "checkpoint20.npz"
    if not ckpt_path.is_file():
        return None

    v = np.load(ckpt_path)
    enc_emb = v["enc_emb"]
    enc_w_ih, enc_w_hh = v["enc_w_ih"], v["enc_w_hh"]
    enc_b_ih, enc_b_hh = v["enc_b_ih"], v["enc_b_hh"]
    dec_emb = v["dec_emb"]
    dec_w_ih, dec_w_hh = v["dec_w_ih"], v["dec_w_hh"]
    dec_b_ih, dec_b_hh = v["dec_b_ih"], v["dec_b_hh"]
    fc_w, fc_b = v["fc_w"], v["fc_b"]
    g2idx = {g: idx for idx, g in enumerate(_G2P_EN_GRAPHEMES)}

    def _grucell(x, h, w_ih, w_hh, b_ih, b_hh):
        rzn_ih = x @ w_ih.T + b_ih
        rzn_hh = h @ w_hh.T + b_hh
        split = rzn_ih.shape[-1] * 2 // 3
        rz = 1.0 / (1.0 + np.exp(-(rzn_ih[:, :split] + rzn_hh[:, :split])))
        r, z = np.split(rz, 2, axis=-1)
        n = np.tanh(rzn_ih[:, split:] + r * rzn_hh[:, split:])
        return (1.0 - z) * n + z * h

    def _run(word: str) -> list[tuple[str, int]]:
        clean = "".join(ch for ch in word.lower() if ch.isalpha())
        if not clean:
            return []
        ids = [g2idx.get(ch, 1) for ch in clean] + [2]  # 2: </s>
        x = enc_emb[ids]
        h = np.zeros((1, enc_w_hh.shape[-1]), dtype=np.float32)
        for t in range(x.shape[0]):
            h = _grucell(x[t : t + 1], h, enc_w_ih, enc_w_hh, enc_b_ih, enc_b_hh)

        dec = dec_emb[2:3]  # 2: <s>
        out: list[tuple[str, int]] = []
        for _ in range(24):
            h = _grucell(dec, h, dec_w_ih, dec_w_hh, dec_b_ih, dec_b_hh)
            pred = int(np.argmax(h @ fc_w.T + fc_b))
            if pred == 3:  # 3: </s>
                break
            sym = _G2P_EN_PHONEMES[pred]
            if sym[0].isalpha():
                out.append(normalize_phone(sym))
            dec = dec_emb[pred : pred + 1]
        return out

    return _run


def _rule_based_lts(word: str) -> list[tuple[str, int]]:
    """Deterministic English letter-to-sound fallback for OOV words."""
    w = "".join(ch for ch in word.lower() if ch.isalpha())
    if not w:
        return []

    # Silent trailing 'e' after a consonant (e.g. "bake", "concatenative").
    silent_e = len(w) > 2 and w.endswith("e") and w[-2] not in "aeiouy"
    scan = w[:-1] if silent_e else w

    raw_phones: list[str] = []
    i = 0
    while i < len(scan):
        # Context-sensitive soft c / g before e, i, y.
        if scan[i] == "c" and i + 1 < len(scan) and scan[i + 1] in "eiy":
            raw_phones.append("S")
            i += 1
            continue
        if scan[i] == "g" and i + 1 < len(scan) and scan[i + 1] in "eiy":
            raw_phones.append("JH")
            i += 1
            continue
        # Collapse doubled consonants (e.g. "tt" -> "T").
        if i + 1 < len(scan) and scan[i] == scan[i + 1] and scan[i] not in "eo":
            i += 1
            continue

        matched = False
        for grapheme, phones in _LTS_RULES:
            if scan.startswith(grapheme, i):
                raw_phones.extend(phones)
                i += len(grapheme)
                matched = True
                break
        if not matched:
            i += 1

    # Assign primary stress to the first vowel and 0 to remaining vowels.
    out: list[tuple[str, int]] = []
    assigned_primary = False
    for p in raw_phones:
        if p in VOWELS:
            stress = 0 if assigned_primary else 1
            assigned_primary = True
            out.append((p, stress))
        else:
            out.append((p, -1))
    return out


class EnglishG2P:
    """Converts English words into canonical ARPAbet phone/stress sequences."""

    def __init__(
        self,
        custom_lexicon: dict[str, list[str]] | None = None,
        use_neural_fallback: bool = True,
    ) -> None:
        self._lexicon = dict(_load_cmudict())
        # Common modern words missing from classic CMUdict.
        for word, phones in (
            ("wifi", ["W", "AY1", "F", "AY2"]),
            ("covid", ["K", "OW1", "V", "IH0", "D"]),
            ("podcast", ["P", "AA1", "D", "K", "AE2", "S", "T"]),
            ("podcasts", ["P", "AA1", "D", "K", "AE2", "S", "T", "S"]),
            ("smartphone", ["S", "M", "AA1", "R", "T", "F", "OW2", "N"]),
            ("smartphones", ["S", "M", "AA1", "R", "T", "F", "OW2", "N", "Z"]),
            ("app", ["AE1", "P"]),
            ("apps", ["AE1", "P", "S"]),
            (
                "concatenative",
                ["K", "AH0", "N", "K", "AE1", "T", "AH0", "N", "AH0", "T", "IH0", "V"],
            ),
            (
                "concatenation",
                ["K", "AH0", "N", "K", "AE2", "T", "AH0", "N", "EY1", "SH", "AH0", "N"],
            ),
            ("vocoder", ["V", "OW0", "K", "OW1", "D", "ER0"]),
            ("vocoders", ["V", "OW0", "K", "OW1", "D", "ER0", "Z"]),
            ("vocoding", ["V", "OW0", "K", "OW1", "D", "IH0", "NG"]),
            ("wavlm", ["W", "EY1", "V", "EH2", "L", "EH1", "M"]),
            ("librispeech", ["L", "IY1", "B", "R", "IH0", "S", "P", "IY2", "CH"]),
            ("nginx", ["EH1", "N", "JH", "IH0", "N", "EH2", "K", "S"]),
        ):
            self._lexicon.setdefault(word, [normalize_phone(p) for p in phones])
        if custom_lexicon:
            for word, phones in custom_lexicon.items():
                self._lexicon[word.lower()] = [normalize_phone(p) for p in phones]
        self._neural_g2p = _load_optional_neural_g2p() if use_neural_fallback else None

    def word_to_phones(self, word: str) -> list[tuple[str, int]]:
        """Convert a single word token into `[(canonical_phone, stress), ...]`."""
        cleaned = word.strip()
        if not cleaned:
            return []

        lower = cleaned.lower()
        if lower in self._lexicon:
            return list(self._lexicon[lower])

        # Spell out short all-caps acronyms (e.g. "TTS", "SSL", "KNN") not in CMUdict.
        if cleaned.isupper() and cleaned.isalpha() and 1 < len(cleaned) <= 5:
            spelled: list[tuple[str, int]] = []
            for ch in lower:
                spelled.extend(_LETTER_PHONES[ch])
            return spelled

        # Handle possessives (both known stems and OOV proper nouns like "addenbrooke's").
        if lower.endswith("'s") and len(lower) > 2:
            stem = self.word_to_phones(lower[:-2])
            return self._append_s_suffix(stem)
        if lower.endswith("s") and len(lower) > 3 and lower[:-1] in self._lexicon:
            stem = list(self._lexicon[lower[:-1]])
            return self._append_s_suffix(stem)
        if lower.endswith("ed") and len(lower) > 4:
            for stem_word in (lower[:-2], lower[:-1]):
                if stem_word in self._lexicon:
                    return self._append_ed_suffix(list(self._lexicon[stem_word]))
        if lower.endswith("ing") and len(lower) > 5:
            for stem_word in (lower[:-3], lower[:-3] + "e"):
                if stem_word in self._lexicon:
                    return list(self._lexicon[stem_word]) + [("IH", 0), ("NG", -1)]

        if self._neural_g2p is not None:
            neural_out = self._neural_g2p(lower)
            if neural_out:
                return neural_out

        return _rule_based_lts(lower)

    @staticmethod
    def _append_s_suffix(stem: list[tuple[str, int]]) -> list[tuple[str, int]]:
        if not stem:
            return [("S", -1)]
        last = stem[-1][0]
        if last in _SIBILANTS:
            return stem + [("IH", 0), ("Z", -1)]
        if last in _VOICELESS_OBSTRUENTS:
            return stem + [("S", -1)]
        return stem + [("Z", -1)]

    @staticmethod
    def _append_ed_suffix(stem: list[tuple[str, int]]) -> list[tuple[str, int]]:
        if not stem:
            return [("D", -1)]
        last = stem[-1][0]
        if last in ("T", "D"):
            return stem + [("IH", 0), ("D", -1)]
        if last in _VOICELESS_OBSTRUENTS:
            return stem + [("T", -1)]
        return stem + [("D", -1)]
