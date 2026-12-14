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
    (re.compile(r"\bCapt\.", re.IGNORECASE), "captain"),
    (re.compile(r"\bSgt\.", re.IGNORECASE), "sergeant"),
    (re.compile(r"\bGen\.", re.IGNORECASE), "general"),
    (re.compile(r"\bCol\.", re.IGNORECASE), "colonel"),
    (re.compile(r"\bLt\.", re.IGNORECASE), "lieutenant"),
    (re.compile(r"\bRev\.", re.IGNORECASE), "reverend"),
    (re.compile(r"\bGov\.", re.IGNORECASE), "governor"),
    (re.compile(r"\bSen\.", re.IGNORECASE), "senator"),
    (re.compile(r"\bRep\.", re.IGNORECASE), "representative"),
    (re.compile(r"\bHon\.", re.IGNORECASE), "honorable"),
    (re.compile(r"\bJr\.", re.IGNORECASE), "junior"),
    (re.compile(r"\bSr\.", re.IGNORECASE), "senior"),
    (re.compile(r"\bMt\.", re.IGNORECASE), "mount"),
    (re.compile(r"\bAve\.", re.IGNORECASE), "avenue"),
    (re.compile(r"\bBlvd\.", re.IGNORECASE), "boulevard"),
    (re.compile(r"\bRd\.", re.IGNORECASE), "road"),
    (re.compile(r"\bLn\.", re.IGNORECASE), "lane"),
    (re.compile(r"\bDept\.", re.IGNORECASE), "department"),
    (re.compile(r"\bVol\.", re.IGNORECASE), "volume"),
    (re.compile(r"\bFig\.", re.IGNORECASE), "figure"),
    (re.compile(r"\bRef\.", re.IGNORECASE), "reference"),
    (re.compile(r"\bApprox\.", re.IGNORECASE), "approximately"),
    (re.compile(r"\bMax\.", re.IGNORECASE), "maximum"),
    (re.compile(r"\bTel\.", re.IGNORECASE), "telephone"),
    (re.compile(r"\bExt\.", re.IGNORECASE), "extension"),
    (re.compile(r"\bInc\.", re.IGNORECASE), "incorporated"),
    (re.compile(r"\bLtd\.", re.IGNORECASE), "limited"),
    (re.compile(r"\bCorp\.", re.IGNORECASE), "corporation"),
    (re.compile(r"\bCo\."), "company"),
    (re.compile(r"\bvs\.", re.IGNORECASE), "versus"),
    (re.compile(r"\betc\.", re.IGNORECASE), "etcetera"),
    (re.compile(r"\be\.g\.", re.IGNORECASE), "for example"),
    (re.compile(r"\bi\.e\.", re.IGNORECASE), "that is"),
    (re.compile(r"\bU\.S\.A\.?", re.IGNORECASE), "U S A"),
    (re.compile(r"\bU\.S\.?", re.IGNORECASE), "U S"),
    (re.compile(r"\bU\.K\.?", re.IGNORECASE), "U K"),
]

_DAYS_ABBR: dict[str, str] = {
    "mon": "Monday",
    "tue": "Tuesday",
    "tues": "Tuesday",
    "wed": "Wednesday",
    "thu": "Thursday",
    "thurs": "Thursday",
    "fri": "Friday",
    "sat": "Saturday",
    "sun": "Sunday",
}

_MONTHS_ABBR: dict[str, str] = {
    "jan": "January",
    "feb": "February",
    "mar": "March",
    "apr": "April",
    "aug": "August",
    "sep": "September",
    "sept": "September",
    "oct": "October",
    "nov": "November",
    "dec": "December",
}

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

_VULGAR_FRACTIONS: dict[str, tuple[str, str]] = {
    "½": ("a half", "one half"),
    "⅓": ("a third", "one third"),
    "⅔": ("two thirds", "two thirds"),
    "¼": ("a quarter", "one quarter"),
    "¾": ("three quarters", "three quarters"),
    "⅕": ("a fifth", "one fifth"),
    "⅖": ("two fifths", "two fifths"),
    "⅗": ("three fifths", "three fifths"),
    "⅘": ("four fifths", "four fifths"),
    "⅙": ("a sixth", "one sixth"),
    "⅚": ("five sixths", "five sixths"),
    "⅛": ("an eighth", "one eighth"),
    "⅜": ("three eighths", "three eighths"),
    "⅝": ("five eighths", "five eighths"),
    "⅞": ("seven eighths", "seven eighths"),
}

_AREA_UNITS: dict[str, tuple[str, str]] = {
    "km": ("kilometer", "kilometers"),
    "cm": ("centimeter", "centimeters"),
    "mm": ("millimeter", "millimeters"),
    "ft": ("foot", "feet"),
    "yd": ("yard", "yards"),
    "mi": ("mile", "miles"),
    "in": ("inch", "inches"),
    "m": ("meter", "meters"),
}

_UNITS: dict[str, tuple[str, str]] = {
    "km/h": ("kilometer per hour", "kilometers per hour"),
    "kph": ("kilometer per hour", "kilometers per hour"),
    "mph": ("mile per hour", "miles per hour"),
    "mbps": ("megabit per second", "megabits per second"),
    "gbps": ("gigabit per second", "gigabits per second"),
    "kbps": ("kilobit per second", "kilobits per second"),
    "mah": ("milliamp hour", "milliamp hours"),
    "kwh": ("kilowatt hour", "kilowatt hours"),
    "kw": ("kilowatt", "kilowatts"),
    "mw": ("megawatt", "megawatts"),
    "kcal": ("kilocalorie", "kilocalories"),
    "kg": ("kilogram", "kilograms"),
    "mg": ("milligram", "milligrams"),
    "g": ("gram", "grams"),
    "km": ("kilometer", "kilometers"),
    "cm": ("centimeter", "centimeters"),
    "mm": ("millimeter", "millimeters"),
    "m": ("meter", "meters"),
    "ml": ("milliliter", "milliliters"),
    "cl": ("centiliter", "centiliters"),
    "dl": ("deciliter", "deciliters"),
    "gb": ("gigabyte", "gigabytes"),
    "mb": ("megabyte", "megabytes"),
    "kb": ("kilobyte", "kilobytes"),
    "tb": ("terabyte", "terabytes"),
    "ghz": ("gigahertz", "gigahertz"),
    "mhz": ("megahertz", "megahertz"),
    "khz": ("kilohertz", "kilohertz"),
    "hz": ("hertz", "hertz"),
    "ms": ("millisecond", "milliseconds"),
    "tsp": ("teaspoon", "teaspoons"),
    "tbsp": ("tablespoon", "tablespoons"),
    "ha": ("hectare", "hectares"),
    "hp": ("horsepower", "horsepower"),
    "oz": ("ounce", "ounces"),
    "lbs": ("pound", "pounds"),
    "lb": ("pound", "pounds"),
    "ft": ("foot", "feet"),
    "yds": ("yard", "yards"),
    "yd": ("yard", "yards"),
    "mi": ("mile", "miles"),
    "db": ("decibel", "decibels"),
    "fps": ("frame per second", "frames per second"),
    "rpm": ("revolution per minute", "revolutions per minute"),
    "hrs": ("hour", "hours"),
    "hr": ("hour", "hours"),
    "min": ("minute", "minutes"),
}

_CURRENCY_PREFIXES: dict[str, str] = {
    "US": "U S",
    "CA": "Canadian",
    "AU": "Australian",
    "NZ": "New Zealand",
    "HK": "Hong Kong",
    "S": "Singapore",
}

_SCALE_WORDS: dict[str, str] = {
    "k": "thousand",
    "thousand": "thousand",
    "m": "million",
    "mn": "million",
    "million": "million",
    "b": "billion",
    "bn": "billion",
    "billion": "billion",
    "t": "trillion",
    "trillion": "trillion",
}

_FRACTION_DENOMS = frozenset({2, 3, 4, 5, 6, 8, 10, 12, 16})
_DATE_CUE_RE = re.compile(
    r"(?:\b(?:on|by|from|until|since|before|after|due|shipped|delivered|arriving|dated|expires|date)|:)\s*$",
    re.IGNORECASE,
)

_ROMAN_VALUES = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}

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


def _roman_to_int(raw: str) -> int:
    total = 0
    prev = 0
    for ch in reversed(raw.upper()):
        val = _ROMAN_VALUES.get(ch, 0)
        if val < prev:
            total -= val
        else:
            total += val
            prev = val
    return total


def _expand_currency(match: re.Match[str]) -> str:
    prefix = match.group(1)
    symbol = match.group(2)
    raw = match.group(3).replace(",", "")
    scale_raw = match.group(4) or match.group(5)

    unit_singular, unit_plural = {
        "$": ("dollar", "dollars"),
        "€": ("euro", "euros"),
        "£": ("pound", "pounds"),
        "¥": ("yen", "yen"),
    }[symbol]
    prefix_words = f"{_CURRENCY_PREFIXES[prefix]} " if prefix else ""

    if scale_raw:
        scale_word = _SCALE_WORDS[scale_raw.lower()]
        num_words = _expand_number_str(raw, allow_year=False)
        return f"{num_words} {scale_word} {prefix_words}{unit_plural}"

    if "." in raw:
        whole_str, frac_str = raw.split(".", 1)
        whole = int(whole_str) if whole_str else 0
        cents = int((frac_str + "00")[:2])
        parts = []
        if whole > 0 or cents == 0:
            unit = unit_singular if whole == 1 else unit_plural
            parts.append(f"{int_to_words(whole)} {prefix_words}{unit}")
        if cents > 0:
            sub_s, sub_p = ("penny", "pence") if symbol == "£" else ("cent", "cents")
            parts.append(f"{int_to_words(cents)} {sub_s if cents == 1 else sub_p}")
        return " and ".join(parts)

    whole = int(raw)
    unit = unit_singular if whole == 1 else unit_plural
    return f"{int_to_words(whole)} {prefix_words}{unit}"


def _expand_cents(match: re.Match[str]) -> str:
    raw = match.group(1)
    num_words = _expand_number_str(raw, allow_year=False)
    try:
        is_one = abs(float(raw.replace(",", ""))) == 1.0
    except ValueError:
        is_one = False
    return f"{num_words} {'cent' if is_one else 'cents'}"


def _expand_area_or_volume_unit(match: re.Match[str], modifier: str) -> str:
    raw_num = match.group(1)
    singular, plural = _AREA_UNITS[match.group(2).lower()]
    num_words = _expand_number_str(raw_num, allow_year=False)
    try:
        is_one = abs(float(raw_num.replace(",", ""))) == 1.0
    except ValueError:
        is_one = False
    return f"{num_words} {modifier} {singular if is_one else plural}"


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


def _expand_iso_date(match: re.Match[str]) -> str:
    year, month, day = int(match.group(1)), int(match.group(2)), int(match.group(3))
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return match.group(0)
    return f"{_MONTHS[month]} {ordinal_to_words(day)} {_year_to_words(year)}"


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


def _fraction_to_words(num: int, den: int) -> str:
    if den == 2:
        unit = "half" if num == 1 else "halves"
    elif den == 4:
        unit = "quarter" if num == 1 else "quarters"
    else:
        ord_w = ordinal_to_words(den)
        unit = ord_w if num == 1 else f"{ord_w}s"
    return f"{int_to_words(num)} {unit}"


def _expand_slash_pair(match: re.Match[str]) -> str:
    a_str, b_str = match.group(1), match.group(2)
    a, b = int(a_str), int(b_str)
    prefix = match.string[: match.start()]
    is_date_cue = bool(_DATE_CUE_RE.search(prefix))
    has_leading_zero = a_str.startswith("0") or b_str.startswith("0")

    if not is_date_cue and not has_leading_zero and 1 <= a < b and b in _FRACTION_DENOMS:
        return _fraction_to_words(a, b)
    if 1 <= a <= 31 and 1 <= b <= 12:
        return f"the {ordinal_to_words(a)} of {_MONTHS[b]}"
    if 1 <= b <= 31 and 1 <= a <= 12:
        return f"{_MONTHS[a]} {ordinal_to_words(b)}"
    return match.group(0)


def _format_time_parts(
    h_str: str,
    m_str: str,
    meridiem: str = "",
    force_24h: bool = False,
) -> str | None:
    hour = int(h_str)
    minute = int(m_str)
    if hour > 23 or minute > 59:
        return None
    h_words = int_to_words(hour)
    is_24h = force_24h or hour >= 13 or hour == 0 or (len(h_str) == 2 and h_str.startswith("0"))
    if minute == 0:
        if meridiem:
            return f"{h_words} {'a m' if meridiem == 'am' else 'p m'}"
        if is_24h:
            if len(h_str) == 2 and h_str.startswith("0") and hour > 0:
                return f"oh {h_words} hundred"
            return f"{h_words} hundred"
        return f"{h_words} o'clock"
    if minute < 10:
        base = f"{h_words} oh {int_to_words(minute)}"
    else:
        base = f"{h_words} {int_to_words(minute)}"
    if meridiem:
        base += " a m" if meridiem == "am" else " p m"
    return base


def _expand_time_range(match: re.Match[str]) -> str:
    h1, m1, h2, m2 = match.group(1), match.group(2), match.group(3), match.group(4)
    force_24h = (
        int(h1) >= 13
        or int(h2) >= 13
        or int(h1) == 0
        or int(h2) == 0
        or (len(h1) == 2 and h1.startswith("0"))
        or (len(h2) == 2 and h2.startswith("0"))
    )
    t1 = _format_time_parts(h1, m1, force_24h=force_24h)
    t2 = _format_time_parts(h2, m2, force_24h=force_24h)
    if t1 is None or t2 is None:
        return match.group(0)
    return f"{t1} to {t2}"


def _expand_time(match: re.Match[str]) -> str:
    raw_mer = match.group(3) or ""
    meridiem = raw_mer.replace(".", "").lower()
    formatted = _format_time_parts(match.group(1), match.group(2), meridiem=meridiem)
    if formatted is None:
        return match.group(0)
    trailing = "." if raw_mer.endswith(".") and match.end() == len(match.string) else ""
    return formatted + trailing


def _expand_hour_meridiem(match: re.Match[str]) -> str:
    hour = int(match.group(1))
    raw_mer = match.group(2)
    meridiem = "a m" if raw_mer.lower().startswith("a") else "p m"
    trailing = "." if raw_mer.endswith(".") and match.end() == len(match.string) else ""
    return f"{int_to_words(hour)} {meridiem}{trailing}"


def _expand_version_segment(seg: str) -> str:
    if seg.startswith("0") and len(seg) > 1:
        return _digits_to_words(seg)
    if len(seg) >= 3:
        return _digits_to_words(seg)
    return int_to_words(int(seg))


def _expand_version(match: re.Match[str]) -> str:
    prefix = match.group(1)
    ver = match.group(2)
    segs = [_expand_version_segment(p) for p in ver.split(".")]
    prefix_out = "V " if prefix.lower() == "v" else prefix
    return f"{prefix_out}{' point '.join(segs)}"


def _expand_bare_version(match: re.Match[str]) -> str:
    ver = match.group(1)
    segs = [_expand_version_segment(p) for p in ver.split(".")]
    return " point ".join(segs)


def _expand_alnum_code(match: re.Match[str]) -> str:
    token = match.group(0)
    parts = token.split("-")
    group_texts: list[str] = []
    for part in parts:
        out: list[str] = []
        for run in re.findall(r"[A-Za-z]+|\d+", part):
            if run.isalpha():
                # Spell short letter codes (AB, BA, KT); keep 4+ letter words (SAVE, FREE).
                if len(run) <= 3:
                    out.append(" ".join(ch.upper() for ch in run))
                else:
                    out.append(run)
            else:
                val = int(run)
                if (
                    len(run) == 4
                    and 1900 <= val <= 2099
                    and len(parts) == 2
                    and any(len(p) >= 4 and p.isalpha() for p in parts)
                ):
                    out.append(_year_to_words(val))
                elif len(run) <= 2 and not run.startswith("0"):
                    out.append(int_to_words(val))
                else:
                    out.append(_digits_to_words(run))
        group_texts.append(" ".join(out))
    # Keep 2-part word+number promo codes fluid ("SAVE twenty"); pause between code groups.
    if len(parts) == 2 and len(parts[0]) >= 4 and parts[0].isalpha():
        return " ".join(group_texts)
    return ", ".join(group_texts)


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


def _grouped_digits_to_words(raw: str) -> str:
    """Spell digit groups with comma pauses between explicit or 4-digit chunks."""
    groups = re.findall(r"\d+", raw)
    if len(groups) > 1:
        return ", ".join(_digits_to_words(g) for g in groups)
    digits = groups[0] if groups else ""
    if len(digits) >= 7:
        split_at = len(digits) // 2
        return f"{_digits_to_words(digits[:split_at])}, {_digits_to_words(digits[split_at:])}"
    return _digits_to_words(digits)


def _expand_hash_number(match: re.Match[str]) -> str:
    raw = match.group(1)
    digits_only = raw.replace("-", "")
    if "-" in raw or len(digits_only) >= 4:
        return f"number {_grouped_digits_to_words(raw)}"
    return f"number {int_to_words(int(raw))}"


def _expand_unit(match: re.Match[str]) -> str:
    raw_num = match.group(1)
    unit_key = match.group(2).rstrip(".").lower()
    singular, plural = _UNITS[unit_key]
    num_words = _expand_number_str(raw_num, allow_year=False)
    try:
        is_one = abs(float(raw_num.replace(",", ""))) == 1.0
    except ValueError:
        is_one = False
    trailing = "." if match.group(2).endswith(".") and match.end() == len(match.string) else ""
    return f"{num_words} {singular if is_one else plural}{trailing}"


def _expand_liter_unit(match: re.Match[str]) -> str:
    raw_num = match.group(1)
    num_words = _expand_number_str(raw_num, allow_year=False)
    try:
        is_one = abs(float(raw_num.replace(",", ""))) == 1.0
    except ValueError:
        is_one = False
    return f"{num_words} {'liter' if is_one else 'liters'}"


def _expand_range(match: re.Match[str]) -> str:
    a = _expand_number_str(match.group(1), allow_year=False)
    b = _expand_number_str(match.group(2), allow_year=False)
    return f"{a} to {b}"


def _expand_percent(match: re.Match[str]) -> str:
    return f"{_expand_number_str(match.group(1), allow_year=False)} percent"


def _expand_ordinal(match: re.Match[str]) -> str:
    return ordinal_to_words(int(match.group(1)))


def _expand_phone_or_long_digits(match: re.Match[str]) -> str:
    return _grouped_digits_to_words(match.group(0))


def _expand_intl_phone(match: re.Match[str]) -> str:
    return f"plus {_grouped_digits_to_words(match.group(0))}"


def _expand_decade(match: re.Match[str]) -> str:
    raw = match.group(1)
    val = int(raw)
    words = _year_to_words(val) if len(raw) == 4 else int_to_words(val)
    if words.endswith("y"):
        return words[:-1] + "ies"
    return words + "s"


def _expand_number(match: re.Match[str]) -> str:
    return _expand_number_str(match.group(0))


def _expand_day_range(match: re.Match[str]) -> str:
    d1 = _DAYS_ABBR[match.group(1).lower()]
    d2 = _DAYS_ABBR[match.group(2).lower()]
    trailing = "." if match.group(0).endswith(".") and match.end() == len(match.string) else ""
    return f"{d1} to {d2}{trailing}"


def _expand_roman_cardinal(match: re.Match[str]) -> str:
    label, roman = match.group(1), match.group(2)
    val = _roman_to_int(roman)
    return f"{label} {int_to_words(val)}" if val > 0 else match.group(0)


def _expand_roman_monarch(match: re.Match[str]) -> str:
    name, roman = match.group(1), match.group(2)
    val = _roman_to_int(roman)
    return f"{name} the {ordinal_to_words(val)}" if val > 0 else match.group(0)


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

    # Expand Unicode vulgar fractions, area/volume powers, math, and currency before NFKD.
    vulgar_pat = "".join(_VULGAR_FRACTIONS)
    s = re.sub(
        rf"(\d+)\s*([{vulgar_pat}])",
        lambda m: f"{int_to_words(int(m.group(1)))} and {_VULGAR_FRACTIONS[m.group(2)][0]}",
        s,
    )
    s = re.sub(rf"([{vulgar_pat}])", lambda m: f" {_VULGAR_FRACTIONS[m.group(1)][1]} ", s)

    s = re.sub(
        r"([+-]?\d[\d,]*(?:\.\d+)?)\s*(km|cm|mm|ft|yd|mi|in|m)[\u00b2]",
        lambda m: _expand_area_or_volume_unit(m, "square"),
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(
        r"([+-]?\d[\d,]*(?:\.\d+)?)\s*(km|cm|mm|ft|yd|mi|in|m)[\u00b3]",
        lambda m: _expand_area_or_volume_unit(m, "cubic"),
        s,
        flags=re.IGNORECASE,
    )
    s = s.replace("\u00b2", " squared").replace("\u00b3", " cubed")

    s = re.sub(r"([+-]?\d[\d,]*(?:\.\d+)?)\s*°\s*([CFcf])\b", _expand_temperature, s)
    s = (
        s.replace("≤", " less than or equal to ")
        .replace("≥", " greater than or equal to ")
        .replace("≠", " not equal to ")
        .replace("≈", " approximately ")
        .replace("±", " plus or minus ")
        .replace("÷", " divided by ")
        .replace("\u2212", " minus ")
    )
    s = re.sub(r"(?<=\d)\s*×\s*(?=\d)", " by ", s)
    s = s.replace("×", " times ")
    s = s.replace("°", " degrees ")
    s = re.sub(
        r"(?:\b(US|CA|AU|NZ|HK|S))?([$€£¥])(\d[\d,]*(?:\.\d+)?)"
        r"(?:(?:\s*(bn|mn|trillion|billion|million|thousand)\b)|([KMBTkmbt])\b)?",
        _expand_currency,
        s,
    )
    s = re.sub(r"(\d[\d,]*(?:\.\d+)?)\s*¢", _expand_cents, s)

    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")

    # Emails, URLs, and filenames with lowercase extensions (e.g. report_final_v3.pdf).
    s = re.sub(r"\b([A-Za-z0-9._%+-]+)@([A-Za-z0-9.-]+\.[a-z]{2,})\b", _expand_email, s)
    s = re.sub(
        r"\b(?:https?://)?(?:[A-Za-z0-9][A-Za-z0-9_-]*\.)+[a-z]{2,5}(?:/[A-Za-z0-9._/-]*)?\.?",
        _expand_url_or_file,
        s,
    )

    # ASCII comparison and math operators (spaced +, -, =, <=, >=, !=, <, >).
    s = s.replace("<=", " less than or equal to ").replace(">=", " greater than or equal to ")
    s = s.replace("!=", " not equal to ")
    s = re.sub(r"(?<!\w)<(?=\s*[+-]?\d|\s+[A-Za-z])", " less than ", s)
    s = re.sub(r"(?<!\w)>(?=\s*[+-]?\d|\s+[A-Za-z])", " greater than ", s)
    s = re.sub(r"(?<=\w)\s*=\s*(?=[+-]?\w)", " equals ", s)
    s = re.sub(r"(?<=\S)\s+\+\s+(?=\S)", " plus ", s)
    s = re.sub(r"(?<=\d)\s+-\s+(?=\d)", " minus ", s)

    # Disambiguate "Main St." (Street) vs "St. Patrick" (Saint), preserving final period.
    s = re.sub(
        r"\b([A-Z][a-z]+)\s+St\.",
        lambda m: f"{m.group(1)} Street{'.' if m.end() == len(m.string) else ''}",
        s,
    )
    s = re.sub(
        r"\b(\d+(?:st|nd|rd|th))\s+St\.",
        lambda m: f"{m.group(1)} Street{'.' if m.end() == len(m.string) else ''}",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(r"\bSt\.", "saint", s, flags=re.IGNORECASE)

    # Context-sensitive abbreviations: "no. 5", "Est. 1995" vs "Est. arrival", "3rd fl.".
    s = re.sub(r"\bno\.\s*(?=\d)", "number ", s, flags=re.IGNORECASE)
    s = re.sub(r"\bEst\.\s*(?=(?:1\d|20)\d{2}\b)", "established ", s, flags=re.IGNORECASE)
    s = re.sub(r"\bEst\.", "estimated", s, flags=re.IGNORECASE)
    s = re.sub(
        r"\b(\d+(?:st|nd|rd|th))\s+fl\.",
        lambda m: f"{m.group(1)} floor{'.' if m.end() == len(m.string) else ''}",
        s,
        flags=re.IGNORECASE,
    )

    # Weekday ranges (Mon.-Fri.) and dotted day/month abbreviations.
    day_pat = "|".join(_DAYS_ABBR)
    s = re.sub(
        rf"\b({day_pat})\.?\s*-\s*({day_pat})\.?",
        _expand_day_range,
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(
        rf"\b({day_pat})\.",
        lambda m: _DAYS_ABBR[m.group(1).lower()]
        + ("." if m.end() == len(m.string) else ""),
        s,
        flags=re.IGNORECASE,
    )
    month_abbr_pat = "|".join(_MONTHS_ABBR)
    s = re.sub(
        rf"\b({month_abbr_pat})\.",
        lambda m: _MONTHS_ABBR[m.group(1).lower()],
        s,
        flags=re.IGNORECASE,
    )

    for pattern, repl in _ABBREVIATIONS:
        s = pattern.sub(
            lambda m, r=repl: r
            + ("." if m.group(0).endswith(".") and m.end() == len(m.string) else ""),
            s,
        )

    # Roman numerals in clear chapter/war/monarch contexts.
    s = re.sub(
        r"\b(Chapter|Part|Section|Act|Volume|Book|Stage|Phase|Type|Grade|Level|Class|"
        r"World War|Episode|Series|Mark|Apollo|Super Bowl)\s+"
        r"(M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3}))\b",
        _expand_roman_cardinal,
        s,
    )
    s = re.sub(
        r"\b(King|Queen|Pope|Emperor|Empress|Tsar|Czar|Duke|Prince|Princess)\s+"
        r"(X{0,3}(?:IX|IV|V?I{1,3}|V))\b",
        _expand_roman_monarch,
        s,
    )
    s = re.sub(
        r"\b(Louis|Henry|Charles|George|Edward|Philip|Richard|William|James|Elizabeth|"
        r"Victoria|Frederick|Alexander|Nicholas|Catherine|Peter|Paul|John|Benedict|"
        r"Francis|Pius|Leo|Gregory)\s+"
        r"(X{1,3}(?:IX|IV|V?I{0,3})|IX|IV|VI{0,3}|V|I{2,3})\b",
        _expand_roman_monarch,
        s,
    )

    # Dates: ISO (2026-10-11), dot (15.11.2026), slash full (14/03/2026), slash pair / fraction.
    s = re.sub(r"\b((?:19|20)\d{2})-(0?[1-9]|1[0-2])-(0?[1-9]|[12]\d|3[01])\b", _expand_iso_date, s)
    s = re.sub(
        r"\b(0?[1-9]|[12]\d|3[01])\.(0?[1-9]|1[0-2])\.((?:19|20)\d{2})\b",
        _expand_date_full,
        s,
    )
    s = re.sub(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", _expand_date_full, s)
    s = re.sub(
        r"\b(\d+)\s+(\d{1,2})/(\d{1,2})\b",
        lambda m: (
            f"{int_to_words(int(m.group(1)))} and "
            f"{_fraction_to_words(int(m.group(2)), int(m.group(3)))}"
            if 1 <= int(m.group(2)) < int(m.group(3)) and int(m.group(3)) in _FRACTION_DENOMS
            else m.group(0)
        ),
        s,
    )
    s = re.sub(r"\b(\d{1,2})/(\d{1,2})\b", _expand_slash_pair, s)

    month_cap_pat = "|".join(m.capitalize() for m in _MONTHS[1:])
    s = re.sub(
        rf"\b({month_cap_pat})\s+(\d{{1,2}})\b(?!\s*(?:st|nd|rd|th))",
        lambda m: f"{m.group(1)} {ordinal_to_words(int(m.group(2)))}",
        s,
    )
    s = re.sub(
        rf"(?<!\bthe\s)\b([1-9]|[12]\d|3[01])\s+({month_cap_pat})\b",
        lambda m: f"the {ordinal_to_words(int(m.group(1)))} of {m.group(2)}",
        s,
    )

    # Time ranges (12:00-14:00), clock times (07:05, 14:30, 22:00), ratios (16:9, 1:25,000).
    s = re.sub(r"\b(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})\b", _expand_time_range, s)
    s = re.sub(
        r"\b(\d{1,2}):(\d{2})(?:\s*(a\.m\.|p\.m\.|am|pm))?(?![\w,])",
        _expand_time,
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(
        r"\b(\d{1,3}):(\d{1,3}(?:,\d{3})+|\d{1,6})\b",
        lambda m: (
            f"{_expand_number_str(m.group(1), allow_year=False)} to "
            f"{_expand_number_str(m.group(2), allow_year=False)}"
        ),
        s,
    )
    s = re.sub(
        r"\b(1[0-2]|0?[1-9])\s*(a\.m\.|p\.m\.|am|pm)(?!\w)",
        _expand_hour_meridiem,
        s,
        flags=re.IGNORECASE,
    )

    # Compact durations like "2h 15" or "3h".
    s = re.sub(
        r"\b(\d{1,2})h(?:\s+(\d{1,2}))?\b",
        lambda m: (
            f"{int_to_words(int(m.group(1)))} {'hour' if int(m.group(1)) == 1 else 'hours'}"
            + (f" {int_to_words(int(m.group(2)))}" if m.group(2) else "")
        ),
        s,
    )

    # Software versions (v2.4.1, Version 3.10, bare 535.129.03, v3).
    s = re.sub(r"\b(version\s+|v)(\d+(?:\.\d+)+)\b", _expand_version, s, flags=re.IGNORECASE)
    s = re.sub(r"\b(\d+\.\d+(?:\.\d+)+)\b", _expand_bare_version, s)
    s = re.sub(r"\bv(\d{1,3})\b", lambda m: f"V {int_to_words(int(m.group(1)))}", s)

    # Measurements and units before alphanumeric codes so "12GB" stays "twelve gigabytes".
    unit_pat = "|".join(re.escape(k) for k in sorted(_UNITS, key=len, reverse=True))
    s = re.sub(
        rf"\b(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)\s*((?:{unit_pat})\.?)(?!\w)",
        lambda m: (
            f"{_expand_number_str(m.group(1), allow_year=False)} to "
            f"{_expand_number_str(m.group(2), allow_year=False)} "
            f"{_UNITS[m.group(3).rstrip('.').lower()][1]}"
            + ("." if m.group(3).endswith(".") and m.end() == len(m.string) else "")
        ),
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(
        r"(?<!\w)((?:(?<!\d)[+-])?\d[\d,]*(?:\.\d+)?)\s*L\b",
        _expand_liter_unit,
        s,
    )
    s = re.sub(
        rf"(?<!\w)((?:(?<!\d)[+-])?\d[\d,]*(?:\.\d+)?)\s*((?:{unit_pat})\.?)(?!\w)",
        _expand_unit,
        s,
        flags=re.IGNORECASE,
    )

    # International phone numbers (+44 7700 900 456, +1 (415) 555-0132).
    s = re.sub(
        r"(?<!\w)\+(\d{1,3})[\s-](?:\((\d{2,4})\)[\s-]?)?(\d{2,5}(?:[\s-]\d{2,5})+)\b",
        _expand_intl_phone,
        s,
    )

    # Hyphenated alphanumeric IDs (AB-4471-Z, BA-2490) and compact codes (B12, 1Z, AA1, 3kTx9Q).
    s = re.sub(
        r"\b(?=[A-Za-z0-9-]*[A-Z])(?=[A-Za-z0-9-]*\d)[A-Z0-9]+(?:-[A-Z0-9]+)+\b",
        _expand_alnum_code,
        s,
    )
    s = re.sub(
        r"\b(?:[A-Z]{1,3}\d{1,4}|\d{1,2}[A-Z]{1,3}|(?=[A-Za-z0-9]*[A-Z])(?=[A-Za-z0-9]*\d)[A-Za-z0-9]{4,8})\b",
        _expand_short_alnum,
        s,
    )
    s = re.sub(
        r"\b(\d{1,2})([a-z])\b",
        lambda m: f"{int_to_words(int(m.group(1)))} {m.group(2).upper()}",
        s,
    )

    # Hash numbers (#1, #4471, #2026-0417).
    s = re.sub(r"#(\d+(?:-\d+)*)\b", _expand_hash_number, s)

    # 3+ part hyphenated numeric IDs (2026-118-4409, 65-882-1904) before 2-part ranges.
    s = re.sub(r"\b\d{2,4}(?:-\d{2,4}){2,}\b", _expand_phone_or_long_digits, s)

    # Numeric ranges (9-5, 3-5, 12-18) before signed-number expansion.
    s = re.sub(r"\b(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)\b", _expand_range, s)

    s = re.sub(r"([+-]?\d[\d,]*(?:\.\d+)?)%", _expand_percent, s)
    s = re.sub(r"\b(\d+)(?:st|nd|rd|th)\b", _expand_ordinal, s, flags=re.IGNORECASE)
    s = re.sub(
        r"\b(\d{1,3})x(\d{1,3})\b",
        lambda m: f"{int_to_words(int(m.group(1)))} by {int_to_words(int(m.group(2)))}",
        s,
    )
    s = re.sub(r"\b((?:1\d|20)?[0-9]0)s\b", _expand_decade, s)

    # Comma-formatted numbers (2,000, 1,234.56) before phone/leading-zero rules.
    s = re.sub(r"\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b", _expand_number, s)

    # Multi-block numeric IDs (71 002 4489), phone numbers, and long IDs (>=7 digits).
    s = re.sub(r"(?<![,\d])\b\d{2,4}(?:\s+\d{3,4}){2,}\b", _expand_phone_or_long_digits, s)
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
