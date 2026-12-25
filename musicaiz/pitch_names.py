"""Conversions between MIDI note numbers and names such as ``C#4``."""

import re

_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_SEMITONES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_PATTERN = re.compile(r"([A-Ga-g])([#b]*)([+-]?\d+)")


def note_number_to_name(number: int) -> str:
    """60 -> C4"""
    number = int(round(number))
    return f"{_NAMES[number % 12]}{number // 12 - 1}"


def note_name_to_number(name: str) -> int:
    """C4 -> 60"""
    match = _PATTERN.fullmatch(name)
    if match is None:
        raise ValueError(f"Improper note format: {name}")
    step, accidentals, octave = match.groups()
    alter = accidentals.count("#") - accidentals.count("b")
    return 12 * (int(octave) + 1) + _SEMITONES[step.upper()] + alter
