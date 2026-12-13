"""Deterministic English text normalization for concatenative TTS."""

from __future__ import annotations

import re
import unicodedata

_ABBREVIATIONS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bMr\.", re.IGNORECASE), "mister"),
    (re.compile(r"\bMrs\.", re.IGNORECASE), "misess"),
    (re.compile(r"\bMs\.", re.IGNORECASE), "miss"),
    (re.compile(r"\bDr\.", re.IGNORECASE), "doctor"),
    (re.compile(r"\bProf\.", re.IGNORECASE), "professor"),
    (re.compile(r"\bJr\.", re.IGNORECASE), "junior"),
    (re.compile(r"\bSr\.", re.IGNORECASE), "senior"),
    (re.compile(r"\bvs\.", re.IGNORECASE), "versus"),
    (re.compile(r"\betc\.", re.IGNORECASE), "etcetera"),
    (re.compile(r"\be\.g\.", re.IGNORECASE), "for example"),
    (re.compile(r"\bi\.e\.", re.IGNORECASE), "that is"),
    (re.compile(r"\bU\.S\.A\.?", re.IGNORECASE), "U S A"),
    (re.compile(r"\bU\.S\.?", re.IGNORECASE), "U S"),
    (re.compile(r"\bU\.K\.?", re.IGNORECASE), "U K"),
]

_MONTHS = (
    "",
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
)

_UNITS: dict[str, tuple[str, str]] = {
    "km/h": ("kilometer per hour", "kilometers per hour"),
    "kph": ("kilometer per hour", "kilometers per hour"),
    "mph": ("mile per hour", "miles per hour"),
    "kg": ("kilogram", "kilograms"),
    "mg": ("milligram", "milligrams"),
    "g": ("gram", "grams"),
    "km": ("kilometer", "kilometers"),
    "cm": ("centimeter", "centimeters"),
    "mm": ("millimeter", "millimeters"),
    "m": ("meter", "meters"),
    "ml": ("milliliter", "milliliters"),
    "gb": ("gigabyte", "gigabytes"),
    "mb": ("megabyte", "megabytes"),
    "kb": ("kilobyte", "kilobytes"),
    "tb": ("terabyte", "terabytes"),
    "ghz": ("gigahertz", "gigahertz"),
    "mhz": ("megahertz", "megahertz"),
    "khz": ("kilohertz", "kilohertz"),
    "hz": ("hertz", "hertz"),
    "ms": ("millisecond", "milliseconds"),
}

_SPELL_EXTS = frozenset(
    {
        "pdf",
        "csv",
        "txt",
        "sh",
        "io",
        "ai",
        "py",
        "js",
        "ts",
        "html",
        "xml",
        "json",
        "zip",
        "png",
        "jpg",
        "jpeg",
        "svg",
        "gif",
        "xlsx",
        "docx",
        "pptx",
        "yaml",
        "yml",
        "toml",
        "mp3",
        "mp4",
        "wav",
        "flac",
        "tar",
        "gz",
        "md",
        "rs",
        "cpp",
    }
)

_ONES = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_ORDINAL_IRREGULAR = {
    "one": "first",
    "two": "second",
    "three": "third",
    "five": "fifth",
    "eight": "eighth",
    "nine": "ninth",
    "twelve": "twelfth",
}


def int_to_words(n: int) -> str:
    """Convert an integer into English words."""
    if n < 0:
        return f"minus {int_to_words(-n)}"
    if n < 20:
        return _ONES[n]
    if n < 100:
        tens, rem = divmod(n, 10)
        return _TENS[tens] if rem == 0 else f"{_TENS[tens]} {_ONES[rem]}"
    if n < 1000:
        hundreds, rem = divmod(n, 100)
        prefix = f"{_ONES[hundreds]} hundred"
        return prefix if rem == 0 else f"{prefix} {int_to_words(rem)}"

    for scale, label in (
        (1_000_000_000, "billion"),
        (1_000_000, "million"),
        (1_000, "thousand"),
    ):
        if n >= scale:
            high, rem = divmod(n, scale)
            prefix = f"{int_to_words(high)} {label}"
            return prefix if rem == 0 else f"{prefix} {int_to_words(rem)}"
    return str(n)


def ordinal_to_words(n: int) -> str:
    """Convert an integer ordinal (e.g. 21 -> 'twenty first') into English words."""
    words = int_to_words(n).split()
    last = words[-1]
    if last in _ORDINAL_IRREGULAR:
        words[-1] = _ORDINAL_IRREGULAR[last]
    elif last.endswith("y"):
        words[-1] = last[:-1] + "ieth"
    else:
        words[-1] = last + "th"
    return " ".join(words)


def _digits_to_words(raw: str) -> str:
    return " ".join(_ONES[int(ch)] for ch in raw if ch.isdigit())


def _year_to_words(value: int) -> str:
    if 1100 <= value <= 2099 and value != 2000:
        century, year = divmod(value, 100)
        if year == 0:
            return f"{int_to_words(century)} hundred"
        if year < 10:
            return f"{int_to_words(century)} oh {int_to_words(year)}"
        return f"{int_to_words(century)} {int_to_words(year)}"
    return int_to_words(value)


def _expand_number_str(raw: str, allow_year: bool = True) -> str:
    sign = ""
    if raw.startswith("-"):
        sign = "minus "
        raw = raw[1:]
    elif raw.startswith("+"):
        sign = "plus "
        raw = raw[1:]

    cleaned = raw.replace(",", "")
    if "." in cleaned:
        whole_str, frac_str = cleaned.split(".", 1)
        whole = int_to_words(int(whole_str)) if whole_str else "zero"
        digits = _digits_to_words(frac_str)
        return f"{sign}{whole} point {digits}"
    value = int(cleaned)
    if allow_year and len(cleaned) == 4 and not sign:
        return _year_to_words(value)
    return f"{sign}{int_to_words(value)}"


def _expand_currency(match: re.Match[str]) -> str:
    symbol = match.group(1)
    raw = match.group(2).replace(",", "")
    unit_singular, unit_plural = {
        "$": ("dollar", "dollars"),
        "€": ("euro", "euros"),
        "£": ("pound", "pounds"),
    }[symbol]
    if "." in raw:
        whole_str, frac_str = raw.split(".", 1)
        whole = int(whole_str) if whole_str else 0
        cents = int((frac_str + "00")[:2])
        parts = []
        if whole > 0 or cents == 0:
            parts.append(f"{int_to_words(whole)} {unit_singular if whole == 1 else unit_plural}")
        if cents > 0:
            sub_s, sub_p = ("penny", "pence") if symbol == "£" else ("cent", "cents")
            parts.append(f"{int_to_words(cents)} {sub_s if cents == 1 else sub_p}")
        return " and ".join(parts)
    whole = int(raw)
    return f"{int_to_words(whole)} {unit_singular if whole == 1 else unit_plural}"


def _expand_temperature(match: re.Match[str]) -> str:
    num = _expand_number_str(match.group(1), allow_year=False)
    scale = "celsius" if match.group(2).upper() == "C" else "fahrenheit"
    return f"{num} degrees {scale}"


def _expand_url_or_file(match: re.Match[str]) -> str:
    token = match.group(0)
    trailing = ""
    if token.endswith("."):
        trailing = "."
        token = token[:-1]
    token = re.sub(r"^https?://", "", token, flags=re.IGNORECASE)
    parts: list[str] = []
    for seg_idx, seg in enumerate(token.split("/")):
        if seg_idx > 0:
            parts.append("slash")
        if not seg:
            continue
        sub_dots = seg.split(".")
        for dot_idx, piece in enumerate(sub_dots):
            if dot_idx > 0:
                parts.append("dot")
            if not piece:
                continue
            low = piece.lower()
            if dot_idx > 0 and low in _SPELL_EXTS:
                parts.append(" ".join(ch.upper() for ch in low))
            else:
                parts.append(piece.replace("_", " "))
    return " ".join(parts) + trailing


def _expand_email(match: re.Match[str]) -> str:
    user, domain = match.group(1), match.group(2)
    dom_parts = []
    for i, piece in enumerate(domain.split(".")):
        if i > 0:
            dom_parts.append("dot")
        if piece.lower() in _SPELL_EXTS:
            dom_parts.append(" ".join(ch.upper() for ch in piece.upper()))
        else:
            dom_parts.append(piece)
    return f"{user.replace('.', ' dot ').replace('_', ' ')} at {' '.join(dom_parts)}"


def _expand_date_full(match: re.Match[str]) -> str:
    a, b, year = int(match.group(1)), int(match.group(2)), int(match.group(3))
    if a > 12 and 1 <= b <= 12:
        day, month = a, b
    elif b > 12 and 1 <= a <= 12:
        month, day = a, b
    elif 1 <= a <= 31 and 1 <= b <= 12:
        day, month = a, b
    else:
        return match.group(0)
    return f"the {ordinal_to_words(day)} of {_MONTHS[month]} {_year_to_words(year)}"


def _expand_date_short(match: re.Match[str]) -> str:
    a, b = int(match.group(1)), int(match.group(2))
    if 1 <= a <= 31 and 1 <= b <= 12:
        return f"the {ordinal_to_words(a)} of {_MONTHS[b]}"
    if 1 <= b <= 31 and 1 <= a <= 12:
        return f"{_MONTHS[a]} {ordinal_to_words(b)}"
    return match.group(0)


def _expand_time(match: re.Match[str]) -> str:
    hour = int(match.group(1))
    minute = int(match.group(2))
    meridiem = (match.group(3) or "").replace(".", "").lower()
    if hour > 23 or minute > 59:
        return match.group(0)
    h_words = int_to_words(hour)
    if minute == 0:
        if meridiem:
            base = f"{h_words} {'a m' if meridiem == 'am' else 'p m'}"
        else:
            base = f"{h_words} o'clock"
    elif minute < 10:
        base = f"{h_words} oh {int_to_words(minute)}"
        if meridiem:
            base += " a m" if meridiem == "am" else " p m"
    else:
        base = f"{h_words} {int_to_words(minute)}"
        if meridiem:
            base += " a m" if meridiem == "am" else " p m"
    return base


def _expand_version(match: re.Match[str]) -> str:
    prefix = match.group(1)
    ver = match.group(2)
    segs = [int_to_words(int(p)) for p in ver.split(".")]
    prefix_out = "V " if prefix.lower() == "v" else prefix
    return f"{prefix_out}{' point '.join(segs)}"


def _expand_alnum_code(match: re.Match[str]) -> str:
    token = match.group(0)
    out: list[str] = []
    for part in token.split("-"):
        for run in re.findall(r"[A-Za-z]+|\d+", part):
            if run.isalpha():
                # Spell short letter codes (AB, BA, KT); keep 4+ letter words (SAVE, FREE).
                if len(run) <= 3:
                    out.append(" ".join(ch.upper() for ch in run))
                else:
                    out.append(run)
            else:
                val = int(run)
                if len(run) == 4 and 1900 <= val <= 2099 and len(token.split("-")) == 2 and any(
                    len(p) >= 4 and p.isalpha() for p in token.split("-")
                ):
                    out.append(_year_to_words(val))
                elif len(run) <= 2 and not run.startswith("0"):
                    out.append(int_to_words(val))
                else:
                    out.append(_digits_to_words(run))
    return " ".join(out)


def _expand_short_alnum(match: re.Match[str]) -> str:
    token = match.group(0)
    out: list[str] = []
    for run in re.findall(r"[A-Za-z]+|\d+", token):
        if run.isalpha():
            out.append(" ".join(ch.upper() for ch in run))
        else:
            val = int(run)
            if len(run) <= 2 and not run.startswith("0"):
                out.append(int_to_words(val))
            else:
                out.append(_digits_to_words(run))
    return " ".join(out)


def _expand_hash_number(match: re.Match[str]) -> str:
    raw = match.group(1)
    if len(raw) >= 4:
        return f"number {_digits_to_words(raw)}"
    return f"number {int_to_words(int(raw))}"


def _expand_unit(match: re.Match[str]) -> str:
    raw_num = match.group(1)
    unit_key = match.group(2).lower()
    singular, plural = _UNITS[unit_key]
    num_words = _expand_number_str(raw_num, allow_year=False)
    try:
        is_one = abs(float(raw_num.replace(",", ""))) == 1.0
    except ValueError:
        is_one = False
    return f"{num_words} {singular if is_one else plural}"


def _expand_range(match: re.Match[str]) -> str:
    a = _expand_number_str(match.group(1), allow_year=False)
    b = _expand_number_str(match.group(2), allow_year=False)
    return f"{a} to {b}"


def _expand_percent(match: re.Match[str]) -> str:
    return f"{_expand_number_str(match.group(1), allow_year=False)} percent"


def _expand_ordinal(match: re.Match[str]) -> str:
    return ordinal_to_words(int(match.group(1)))


def _expand_phone_or_long_digits(match: re.Match[str]) -> str:
    return _digits_to_words(match.group(0))


def _expand_number(match: re.Match[str]) -> str:
    return _expand_number_str(match.group(0))


def normalize_text(text: str) -> str:
    """Normalize English text while preserving clause and sentence punctuation."""
    s = text.strip()
    if not s:
        return ""

    s = (
        s.replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2014", ", ")
        .replace("...", ".")
        .replace("&", " and ")
    )
    # En-dash between digits marks a numeric range; elsewhere treat as a pause.
    s = re.sub(r"(?<=\d)\u2013(?=\d)", "-", s)
    s = s.replace("\u2013", ", ")

    # Expand Unicode symbols before ASCII NFKD folding strips them.
    s = re.sub(r"([+-]?\d[\d,]*(?:\.\d+)?)\s*°\s*([CFcf])\b", _expand_temperature, s)
    s = s.replace("±", " plus or minus ")
    s = re.sub(r"(?<=\d)\s*×\s*(?=\d)", " by ", s)
    s = s.replace("×", " times ")
    s = s.replace("°", " degrees ")
    s = re.sub(r"([$€£])(\d[\d,]*(?:\.\d+)?)", _expand_currency, s)

    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")

    # Emails, URLs, and filenames with lowercase extensions (e.g. report_final_v3.pdf).
    s = re.sub(r"\b([A-Za-z0-9._%+-]+)@([A-Za-z0-9.-]+\.[a-z]{2,})\b", _expand_email, s)
    s = re.sub(
        r"\b(?:https?://)?[A-Za-z0-9][A-Za-z0-9_-]*\.[a-z]{2,4}(?:/[A-Za-z0-9._/-]*)?\.?",
        _expand_url_or_file,
        s,
    )

    # Disambiguate "Main St." (Street) vs "St. Patrick" (Saint).
    s = re.sub(r"\b([A-Z][a-z]+)\s+St\.", r"\1 Street", s)
    s = re.sub(r"\b(\d+(?:st|nd|rd|th))\s+St\.", r"\1 Street", s, flags=re.IGNORECASE)
    s = re.sub(r"\bSt\.", "saint", s, flags=re.IGNORECASE)

    for pattern, repl in _ABBREVIATIONS:
        s = pattern.sub(repl, s)

    # Dates and times.
    s = re.sub(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", _expand_date_full, s)
    s = re.sub(r"\b(\d{1,2})/(\d{1,2})\b", _expand_date_short, s)
    month_pat = "|".join(_MONTHS[1:])
    s = re.sub(
        rf"\b({month_pat})\s+(\d{{1,2}})\b(?!\s*(?:st|nd|rd|th))",
        lambda m: f"{m.group(1)} {ordinal_to_words(int(m.group(2)))}",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(
        r"\b(\d{1,2}):(\d{2})(?:\s*(am|pm|a\.m\.|p\.m\.))?\b",
        _expand_time,
        s,
        flags=re.IGNORECASE,
    )

    # Software versions (v2.4.1, Version 3.10, v3) before general decimals/alnum codes.
    s = re.sub(r"\b(version\s+|v)(\d+(?:\.\d+)+)\b", _expand_version, s, flags=re.IGNORECASE)
    s = re.sub(r"\bv(\d{1,3})\b", lambda m: f"V {int_to_words(int(m.group(1)))}", s)

    # Measurements and units before alphanumeric codes so "12GB" stays "twelve gigabytes".
    s = re.sub(
        r"([+-]?\d[\d,]*(?:\.\d+)?)\s*"
        r"(km/h|kph|mph|kg|mg|km|cm|mm|ml|gb|mb|kb|tb|ghz|mhz|khz|hz|ms|m|g)\b",
        _expand_unit,
        s,
        flags=re.IGNORECASE,
    )

    # Hyphenated alphanumeric IDs (AB-4471-Z, BA-2490) and compact codes (B12, 1Z, AA1).
    s = re.sub(
        r"\b(?=[A-Za-z0-9-]*[A-Z])(?=[A-Za-z0-9-]*\d)[A-Z0-9]+(?:-[A-Z0-9]+)+\b",
        _expand_alnum_code,
        s,
    )
    s = re.sub(
        r"\b(?:[A-Z]{1,3}\d{1,4}|\d{1,2}[A-Z]{1,3})\b",
        _expand_short_alnum,
        s,
    )

    # Hash numbers (#1, #4471).
    s = re.sub(r"#(\d+)\b", _expand_hash_number, s)

    # Numeric ranges (9-5, 3-5, 12-18) before signed-number expansion.
    s = re.sub(r"\b(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)\b", _expand_range, s)

    s = re.sub(r"([+-]?\d[\d,]*(?:\.\d+)?)%", _expand_percent, s)
    s = re.sub(r"\b(\d+)(?:st|nd|rd|th)\b", _expand_ordinal, s, flags=re.IGNORECASE)

    # Comma-formatted numbers (2,000, 1,234.56) before phone/leading-zero rules.
    s = re.sub(r"\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b", _expand_number, s)

    # Phone numbers (leading-zero blocks like 020 7946 0018) and long IDs (>=7 digits).
    s = re.sub(r"(?<![,\d])0\d{2,}(?:\s+\d{3,})+\b", _expand_phone_or_long_digits, s)
    s = re.sub(r"(?<![,\d])0\d{2,}\b|\b\d{7,}\b", _expand_phone_or_long_digits, s)

    # Signed numbers (-3.5, +12) and all remaining decimals / integers / years.
    s = re.sub(
        r"(?<!\w)[+-]\d[\d,]*(?:\.\d+)?|\b\d+(?:\.\d+)?\b",
        _expand_number,
        s,
    )

    # Insert missing space after sentence punctuation (e.g. "kid?Always").
    s = re.sub(r"([.!?])([A-Za-z])", r"\1 \2", s)
    s = re.sub(r"[-/]+", " ", s)
    s = re.sub(r'["()\[\]{}]', " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s
