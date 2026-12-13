"""Core data structures shared across frontend, inventory, selection, and synthesis."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum


class Position(IntEnum):
    """Position of a phone within a word or a word within a prosodic phrase."""

    SILENCE = 0
    SINGLE = 1
    INITIAL = 2
    MEDIAL = 3
    FINAL = 4


class BreakLevel(IntEnum):
    """Prosodic boundary strength following a phone."""

    NONE = 0  # Inside a word
    WORD = 1  # Word boundary within a phrase
    MINOR = 2  # Clause boundary (comma, semicolon, colon, dash)
    MAJOR = 3  # Utterance or sentence boundary


@dataclass(frozen=True)
class PhoneToken:
    """A single phone in a linguistic target sequence."""

    phone: str
    phone_id: int
    stress: int  # -1 for consonants/silence, 0/1/2 for vowels
    word_index: int
    phone_in_word: int
    phones_in_word: int
    word_position: Position
    phrase_index: int
    phrase_position: Position
    break_after: BreakLevel


@dataclass(frozen=True)
class HalfPhoneTarget:
    """Target specification for one half-phone slot in unit selection."""

    phone: str
    phone_id: int
    half: int  # 0 = left half of phone, 1 = right half of phone
    prev_phone_id: int
    next_phone_id: int
    prev2_phone_id: int
    next2_phone_id: int
    stress: int
    word_position: Position
    phrase_position: Position
    break_after: BreakLevel


@dataclass(frozen=True)
class SelectedUnit:
    """A database unit chosen by a concatenative selector."""

    unit_idx: int
    utterance_id: int
    seq_index: int
    phone: str
    half: int  # 0/1 for half-phones, -1 for full diphones
    start_frame: int
    end_frame: int
    target_cost: float
    join_cost: float
    contiguous_with_prev: bool


@dataclass
class SelectionResult:
    """Full output of a unit-selection pass for one utterance."""

    units: list[SelectedUnit] = field(default_factory=list)
    total_cost: float = 0.0
    total_target_cost: float = 0.0
    total_join_cost: float = 0.0
    num_joins: int = 0
    num_contiguous_links: int = 0
    backoff_count: int = 0

    @property
    def contiguous_ratio(self) -> float:
        """Fraction of transitions that kept adjacent source units without a splice."""
        total_transitions = max(len(self.units) - 1, 0)
        if total_transitions == 0:
            return 1.0
        return self.num_contiguous_links / total_transitions
