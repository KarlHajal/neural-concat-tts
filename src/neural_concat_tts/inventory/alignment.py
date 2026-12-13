"""Alignment parsers (Festival .lab, Praat .TextGrid, diphone .est) and label alignment."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from neural_concat_tts.frontend.phoneset import PHONE_TO_ID, SIL_ID, SIL_PHONE, normalize_phone
from neural_concat_tts.types import BreakLevel, PhoneToken, Position


@dataclass(frozen=True)
class AlignedPhone:
    """A time-aligned phone interval in seconds."""

    phone: str
    phone_id: int
    stress: int
    start_s: float
    end_s: float


@dataclass(frozen=True)
class AnnotatedAlignedPhone:
    """A time-aligned phone enriched with word/phrase/break linguistic annotations."""

    phone: str
    phone_id: int
    stress: int
    start_s: float
    end_s: float
    word_position: Position
    phrase_position: Position
    break_after: BreakLevel


@dataclass(frozen=True)
class DiphoneEntry:
    """One diphone record from a diphone index (`p1-p2 -> file_id, start_s, mid_s, end_s`)."""

    name: str
    left_phone: str
    right_phone: str
    file_id: str
    start_s: float
    mid_s: float
    end_s: float


def parse_festival_lab(path: str | Path) -> list[AlignedPhone]:
    """Parse a Festival / XWaves `.lab` phone alignment file.

    Expected format: header lines terminated by `#`, followed by `<end_s> <color> <phone>`.
    """
    path = Path(path)
    phones: list[AlignedPhone] = []
    in_body = False
    prev_end = 0.0

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            if not in_body:
                if stripped.startswith("#"):
                    in_body = True
                continue
            parts = stripped.split()
            if len(parts) < 3:
                continue
            end_s = float(parts[0])
            canonical, stress = normalize_phone(parts[2])
            if end_s <= prev_end:
                continue
            phones.append(
                AlignedPhone(
                    phone=canonical,
                    phone_id=PHONE_TO_ID[canonical],
                    stress=stress,
                    start_s=prev_end,
                    end_s=end_s,
                )
            )
            prev_end = end_s
    return _merge_adjacent_silences(phones)


def parse_textgrid(
    path: str | Path,
    phone_tier_names: tuple[str, ...] = ("phones", "phone", "phonemes", "segments"),
) -> list[AlignedPhone]:
    """Parse a Praat `.TextGrid` (long or short format) and return the phone tier."""
    content = Path(path).read_text(encoding="utf-8", errors="replace")
    tiers = _extract_textgrid_tiers(content)
    if not tiers:
        raise ValueError(f"No IntervalTier found in TextGrid: {path}")

    chosen = None
    lower_names = {n.lower() for n in phone_tier_names}
    for name, intervals in tiers:
        if name.lower() in lower_names:
            chosen = intervals
            break
    if chosen is None:
        # Fallback to the last tier (MFA stores [words, phones]).
        chosen = tiers[-1][1]

    phones: list[AlignedPhone] = []
    for start_s, end_s, raw_label in chosen:
        if end_s <= start_s:
            continue
        canonical, stress = normalize_phone(raw_label)
        phones.append(
            AlignedPhone(
                phone=canonical,
                phone_id=PHONE_TO_ID[canonical],
                stress=stress,
                start_s=start_s,
                end_s=end_s,
            )
        )
    return _merge_adjacent_silences(phones)


def _extract_textgrid_tiers(content: str) -> list[tuple[str, list[tuple[float, float, str]]]]:
    """Extract `(tier_name, [(xmin, xmax, text), ...])` from long or short TextGrid."""
    tiers: list[tuple[str, list[tuple[float, float, str]]]] = []

    # Long format: item [k]: class = "IntervalTier" name = "..." intervals [m]: xmin = ...
    long_tier_re = re.compile(
        r'class\s*=\s*"IntervalTier"\s+name\s*=\s*"([^"]*)"(.*?)(?=item\s*\[\d+\]:|\Z)',
        re.DOTALL,
    )
    long_iv_re = re.compile(
        r'xmin\s*=\s*([0-9eE.+-]+)\s+xmax\s*=\s*([0-9eE.+-]+)\s+text\s*=\s*"([^"]*)"',
        re.DOTALL,
    )
    for m in long_tier_re.finditer(content):
        tier_name = m.group(1)
        body = m.group(2)
        intervals = [
            (float(iv.group(1)), float(iv.group(2)), iv.group(3).strip())
            for iv in long_iv_re.finditer(body)
        ]
        if intervals:
            tiers.append((tier_name, intervals))
    if tiers:
        return tiers

    # Short format: "IntervalTier"\n"<name>"\n<xmin>\n<xmax>\n<size>\n(<xmin>\n<xmax>\n"<text>")*
    lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
    i = 0
    while i < len(lines):
        if lines[i] == '"IntervalTier"' and i + 4 < len(lines):
            tier_name = lines[i + 1].strip('"')
            n_intervals = int(lines[i + 4])
            i += 5
            intervals = []
            for _ in range(n_intervals):
                if i + 2 >= len(lines):
                    break
                xmin = float(lines[i])
                xmax = float(lines[i + 1])
                label = lines[i + 2].strip('"')
                intervals.append((xmin, xmax, label))
                i += 3
            tiers.append((tier_name, intervals))
        else:
            i += 1
    return tiers


def parse_festival_diphone_index(path: str | Path) -> dict[str, DiphoneEntry]:
    """Parse a Festival EST diphone index (`dic/*.est`) into canonical diphone entries."""
    path = Path(path)
    entries: dict[str, DiphoneEntry] = {}
    in_body = False

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            if not in_body:
                if stripped == "EST_Header_End":
                    in_body = True
                continue
            parts = stripped.split()
            if len(parts) < 5 or "-" not in parts[0]:
                continue
            raw_left, raw_right = parts[0].split("-", 1)
            left, _ = normalize_phone(raw_left)
            right, _ = normalize_phone(raw_right)
            key = f"{left}-{right}"
            # Keep the first entry if multiple Festival aliases collapse to the same key.
            if key not in entries:
                entries[key] = DiphoneEntry(
                    name=key,
                    left_phone=left,
                    right_phone=right,
                    file_id=parts[1],
                    start_s=float(parts[2]),
                    mid_s=float(parts[3]),
                    end_s=float(parts[4]),
                )
    if not entries:
        raise ValueError(f"No diphone entries parsed from {path}")
    return entries


def parse_festival_prompts(path: str | Path) -> dict[str, str]:
    """Parse CMU ARCTIC `txt.done.data` into `{file_id: text}`."""
    prompts: dict[str, str] = {}
    pattern = re.compile(r'^\(\s*(\S+)\s+"(.*)"\s*\)$')
    with Path(path).open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            m = pattern.match(line.strip())
            if m:
                prompts[m.group(1)] = m.group(2).replace('\\"', '"')
    return prompts


def _merge_adjacent_silences(phones: list[AlignedPhone]) -> list[AlignedPhone]:
    merged: list[AlignedPhone] = []
    for ph in phones:
        if merged and ph.phone_id == SIL_ID and merged[-1].phone_id == SIL_ID:
            prev = merged[-1]
            merged[-1] = AlignedPhone(
                phone=SIL_PHONE,
                phone_id=SIL_ID,
                stress=-1,
                start_s=prev.start_s,
                end_s=ph.end_s,
            )
        else:
            merged.append(ph)
    return merged


def annotate_aligned_phones(
    aligned: list[AlignedPhone],
    reference_tokens: list[PhoneToken] | None = None,
) -> list[AnnotatedAlignedPhone]:
    """Attach linguistic annotations (`stress`, word/phrase positions, breaks) to aligned phones.

    When `reference_tokens` (from `TextFrontend.text_to_phones(transcript)`) is provided,
    aligns the two phone sequences via Needleman-Wunsch DP so corpus units carry the same
    prosodic and lexical context features used at inference time.
    """
    if not aligned:
        return []

    if not reference_tokens:
        return _heuristic_annotate(aligned)

    # Align non-silence aligned phones to non-silence reference tokens via DP.
    a_indices = [i for i, p in enumerate(aligned) if p.phone_id != SIL_ID]
    r_indices = [i for i, t in enumerate(reference_tokens) if t.phone_id != SIL_ID]
    mapping = _dp_align_phone_ids(
        [aligned[i].phone_id for i in a_indices],
        [reference_tokens[i].phone_id for i in r_indices],
    )

    aligned_to_ref: dict[int, PhoneToken] = {}
    for a_pos, r_pos in mapping.items():
        aligned_to_ref[a_indices[a_pos]] = reference_tokens[r_indices[r_pos]]

    out: list[AnnotatedAlignedPhone] = []
    n = len(aligned)
    for i, ph in enumerate(aligned):
        if ph.phone_id == SIL_ID:
            brk = BreakLevel.MAJOR if i == n - 1 else BreakLevel.MINOR
            out.append(
                AnnotatedAlignedPhone(
                    phone=ph.phone,
                    phone_id=ph.phone_id,
                    stress=-1,
                    start_s=ph.start_s,
                    end_s=ph.end_s,
                    word_position=Position.SILENCE,
                    phrase_position=Position.SILENCE,
                    break_after=brk,
                )
            )
            continue

        ref = aligned_to_ref.get(i)
        if ref is not None:
            stress = ph.stress if ph.stress >= 0 else ref.stress
            brk = ref.break_after
            # Upgrade break_after if followed directly by an actual pause in audio.
            if i + 1 < n and aligned[i + 1].phone_id == SIL_ID and brk < BreakLevel.MINOR:
                brk = BreakLevel.MAJOR if i + 1 == n - 1 else BreakLevel.MINOR
            out.append(
                AnnotatedAlignedPhone(
                    phone=ph.phone,
                    phone_id=ph.phone_id,
                    stress=stress,
                    start_s=ph.start_s,
                    end_s=ph.end_s,
                    word_position=ref.word_position,
                    phrase_position=ref.phrase_position,
                    break_after=brk,
                )
            )
        else:
            next_is_sil = i + 1 < n and aligned[i + 1].phone_id == SIL_ID
            out.append(
                AnnotatedAlignedPhone(
                    phone=ph.phone,
                    phone_id=ph.phone_id,
                    stress=ph.stress,
                    start_s=ph.start_s,
                    end_s=ph.end_s,
                    word_position=Position.MEDIAL,
                    phrase_position=Position.MEDIAL,
                    break_after=BreakLevel.MINOR if next_is_sil else BreakLevel.NONE,
                )
            )
    return out


def _heuristic_annotate(aligned: list[AlignedPhone]) -> list[AnnotatedAlignedPhone]:
    """Fallback annotations when no transcript is available."""
    out: list[AnnotatedAlignedPhone] = []
    n = len(aligned)
    for i, ph in enumerate(aligned):
        if ph.phone_id == SIL_ID:
            out.append(
                AnnotatedAlignedPhone(
                    phone=ph.phone,
                    phone_id=ph.phone_id,
                    stress=-1,
                    start_s=ph.start_s,
                    end_s=ph.end_s,
                    word_position=Position.SILENCE,
                    phrase_position=Position.SILENCE,
                    break_after=BreakLevel.MAJOR if i == n - 1 else BreakLevel.MINOR,
                )
            )
        else:
            prev_sil = i == 0 or aligned[i - 1].phone_id == SIL_ID
            next_sil = i == n - 1 or aligned[i + 1].phone_id == SIL_ID
            if prev_sil and next_sil:
                ppos = Position.SINGLE
            elif prev_sil:
                ppos = Position.INITIAL
            elif next_sil:
                ppos = Position.FINAL
            else:
                ppos = Position.MEDIAL
            brk = BreakLevel.MINOR if next_sil else BreakLevel.NONE
            out.append(
                AnnotatedAlignedPhone(
                    phone=ph.phone,
                    phone_id=ph.phone_id,
                    stress=ph.stress,
                    start_s=ph.start_s,
                    end_s=ph.end_s,
                    word_position=ppos,
                    phrase_position=ppos,
                    break_after=brk,
                )
            )
    return out


def _dp_align_phone_ids(seq_a: list[int], seq_b: list[int]) -> dict[int, int]:
    """Global alignment mapping indices in `seq_a` to matching indices in `seq_b`."""
    m, n = len(seq_a), len(seq_b)
    if m == 0 or n == 0:
        return {}

    # Score: +2 exact match, -1 mismatch, -1 gap.
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        dp[i][0] = -i
    for j in range(1, n + 1):
        dp[0][j] = -j

    for i in range(1, m + 1):
        ai = seq_a[i - 1]
        row = dp[i]
        prev_row = dp[i - 1]
        for j in range(1, n + 1):
            sub = prev_row[j - 1] + (2 if ai == seq_b[j - 1] else -1)
            delete = prev_row[j] - 1
            insert = row[j - 1] - 1
            row[j] = (
                sub if sub >= delete and sub >= insert else (delete if delete >= insert else insert)
            )

    mapping: dict[int, int] = {}
    i, j = m, n
    while i > 0 and j > 0:
        score = dp[i][j]
        diag = dp[i - 1][j - 1] + (2 if seq_a[i - 1] == seq_b[j - 1] else -1)
        if score == diag:
            mapping[i - 1] = j - 1
            i -= 1
            j -= 1
        elif score == dp[i - 1][j] - 1:
            i -= 1
        else:
            j -= 1
    return mapping
