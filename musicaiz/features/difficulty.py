"""How difficult a score is to play, and why.

The idea of adding a few descriptions of the score, so that each one says how much it adds to the result, is the one of
RubricNet: Ramoneda, P., Eremenko, V., D'Hooge, A., Parada-Cabaleiro, E., & Serra, X. (2024). Towards explainable and
interpretable musical difficulty estimation: A parameter-efficient approach. arXiv:2408.00473. The descriptions, the way
of adding them, the separation of the hands and the data are different here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence

import numpy as np

from musicaiz._results import AsDict

if TYPE_CHECKING:
    from musicaiz.loaders import Musa
    from musicaiz.structure import Note


GRID = 24  # steps of a quarter note
LEVELS = ("beginner", "intermediate", "advanced")
CAUSES = {
    "speed": ("speed",),
    "movement": ("movement",),
    "chords": ("chords", "stretch"),
    "hands": ("second hand", "independence"),
    "rhythm": ("rhythm", "off the beat"),
    "keys": ("black keys", "accidentals"),
    "range": ("range",),
}
# What is easy, what is difficult, and how much each measure adds. scripts/train_difficulty.py writes them
MEASURES = {
    "speed": (2.022, 9.856, 7.1),
    "movement": (6.667, 64.993, 6.4),
    "chords": (1.0, 2.113, 4.2),
    "stretch": (0.0, 12.0, 10.7),
    "second hand": (0.0, 4.375, 12.4),
    "independence": (0.0, 0.913, 11.2),
    "rhythm": (0.606, 2.909, 2.9),
    "off the beat": (0.0, 0.698, 12.0),
    "black keys": (0.031, 0.75, 3.5),
    "accidentals": (0.0, 0.233, 11.5),
    "range": (14.084, 59.493, 18.2),
}
LIMITS = (34.7, 65.1)  # scores where the second and the third level start
# in an instrument of one line, three octaves are a wide range
RANGE_OF_ONE_LINE = (10.0, 36.0)
ONLY_KEYBOARD = ("second hand", "independence", "black keys")
MIN_ATTACKS, WINDOW = 8, 8
HAND, NARROW = 12, 14  # semitones that a hand takes without effort, and that it can take


@dataclass
class PartDifficulty(AsDict):
    """
    The difficulty of what one instrument plays.

    ``causes`` say how many points of the ``score`` come from each thing: speed, movement, chords, hands, rhythm, keys and
    range. ``measures`` are the numbers of the music that they come from.
    """
    name: str
    instruments: List[int]
    score: float
    level: str
    causes: Dict[str, float]
    measures: Dict[str, float] = field(repr=False)


@dataclass
class Difficulty(AsDict):
    """The difficulty of a piece, which is the one of its hardest part. The score goes from 0 to 100."""
    parts: List[PartDifficulty]

    _properties = ("score", "level")

    @property
    def hardest(self) -> PartDifficulty:
        return max(self.parts, key=lambda part: part.score)

    @property
    def score(self) -> float:
        return self.hardest.score

    @property
    def level(self) -> str:
        return self.hardest.level


def _high(values: np.ndarray, percent: float = 85) -> float:
    return float(np.percentile(values, percent))


def split_hands(chords: Sequence[Sequence[int]]) -> List[int]:
    """
    How many of the lowest notes of each chord are for the left hand.

    It is the division where the hands move and open less in the whole piece, found with dynamic programming.
    """
    states = {0: (0.0, 48.0, 67.0)}  # cost, and where each hand is
    steps = []
    for chord in chords:
        following, previous = {}, {}
        for k in range(len(chord) + 1):
            hands = chord[:k], chord[k:]
            cost = sum(2 * max(0, h[-1] - h[0] - HAND) + 20 * max(0, len(h) - 5) for h in hands if h)
            if hands[0]:
                cost += 0.15 * max(0, hands[0][-1] - 67)
            if hands[1]:
                cost += 0.15 * max(0, 53 - hands[1][0])
            center = [(h[0] + h[-1]) / 2 if h else None for h in hands]
            best = None
            for state, (total, left, right) in states.items():
                total += cost
                if center[0] is not None:
                    total += 0.5 * abs(center[0] - left)
                if center[1] is not None:
                    total += 0.5 * abs(center[1] - right)
                if best is None or total < best[0]:
                    best = (total, state, left if center[0] is None else center[0], right if center[1] is None else center[1])
            following[k], previous[k] = (best[0], best[2], best[3]), best[1]
        states = following
        steps.append(previous)
    k = min(states, key=lambda s: states[s][0])
    result = []
    for previous in reversed(steps):
        result.append(k)
        k = previous[k]
    return result[::-1]


def measure_part(
    start: np.ndarray, seconds: np.ndarray, pitch: np.ndarray, keyboard: bool, left: Optional[np.ndarray] = None,
) -> Optional[Dict[str, float]]:
    """
    What makes a part difficult, in numbers. It is None if there are too few notes.

    ``start`` is in quarter notes. ``left`` says which notes are for the left hand, if it is known.
    """
    order = np.lexsort((pitch, start))
    start, seconds, pitch = start[order], seconds[order], pitch[order]
    grid, first = np.unique(np.round(start * GRID), return_index=True)
    if len(grid) < MIN_ATTACKS:
        return None
    times = seconds[first]
    limits = [*first, len(start)]
    if keyboard and left is not None:
        left = left[order]
        hands = [
            [np.unique(pitch[a:b][left[a:b] == side]) for a, b in zip(limits, limits[1:])] for side in (True, False)
        ]
    else:
        chords = [np.unique(pitch[a:b]) for a, b in zip(limits, limits[1:])]
        hands = [chords]
        if keyboard:
            division = split_hands([c.tolist() for c in chords])
            hands = [[c[:k] for c, k in zip(chords, division)], [c[k:] for c, k in zip(chords, division)]]

    speeds, movements, sizes, spans = [], [], [], []
    for hand in hands:
        played = [i for i, chord in enumerate(hand) if len(chord)]
        if len(played) < MIN_ATTACKS:
            continue
        when = times[played]
        lowest, highest = np.array([hand[i][0] for i in played]), np.array([hand[i][-1] for i in played])
        # attacks in a second
        speeds.append((WINDOW - 1) / np.maximum(when[WINDOW - 1:] - when[:len(when) - WINDOW + 1], 0.1))
        movements.append(np.abs(np.diff((lowest + highest) / 2)) / np.maximum(np.diff(when), 0.03))
        sizes += [len(hand[i]) for i in played]
        spans.append(highest - lowest)
    if not speeds:
        return None
    second = independence = 0.0
    if len(speeds) == 2:
        plays = np.array([[len(chord) > 0 for chord in hand] for hand in hands])
        independence = 2 * plays.mean(1).min() * (plays[0] != plays[1]).mean()
        second = min(_high(s, 50) for s in speeds)
    lengths = np.unique(np.diff(grid), return_counts=True)[1] / (len(grid) - 1)
    classes = np.bincount(pitch % 12, minlength=12) / len(pitch)
    scales = [classes[[(k + i) % 12 for i in (0, 2, 4, 5, 7, 9, 11)]].sum() for k in range(12)]
    return {
        "speed": max(_high(s) for s in speeds),
        "movement": max(_high(m) for m in movements),
        "chords": float(np.mean(sizes)),
        "stretch": max(_high(s) for s in spans),
        "second hand": second,
        "independence": float(independence),
        "rhythm": float(-(lengths * np.log2(lengths)).sum()),
        "off the beat": float(np.mean(grid % (GRID // 2) != 0)),
        "black keys": float(classes[[1, 3, 6, 8, 10]].sum()),
        "accidentals": float(1 - max(scales)),
        "range": _high(pitch, 99) - _high(pitch, 1),
    }


def rate(measures: Dict[str, float], keyboard: bool) -> Dict[str, float]:
    """The points of each measure. All of them together are 100 at most."""
    points = {}
    for name, (easy, hard, weight) in MEASURES.items():
        if not keyboard:
            if name in ONLY_KEYBOARD:
                continue
            if name == "range":
                easy, hard = RANGE_OF_ONE_LINE
        points[name] = weight * float(np.clip((measures[name] - easy) / (hard - easy), 0, 1))
    # an instrument of one line is compared with the hardest that it can play
    total = sum(MEASURES[name][2] for name in points)
    return {name: 100 * value / total for name, value in points.items()}


def _is_keyboard(program: Optional[int]) -> bool:
    return program is not None and 0 <= program < 24


def _parts(musa: Musa) -> List[tuple]:
    """Instruments, notes and left hand of each part. Two tracks of piano can be the two hands."""
    tracks: Dict[int, List[Note]] = {}
    for note in musa.notes:
        if not note.is_drum:
            tracks.setdefault(note.instrument_idx or 0, []).append(note)
    keyboards = [t for t in tracks if _is_keyboard(musa.instruments[t].program)]
    if len(keyboards) == 2:
        one, other = sorted(keyboards, key=lambda t: np.mean([n.pitch for n in tracks[t]]))
        if musa.instruments[one].program == musa.instruments[other].program and all(_one_hand(tracks[t]) for t in keyboards):
            left = [True] * len(tracks[one]) + [False] * len(tracks[other])
            parts = [(sorted(keyboards), tracks[one] + tracks[other], np.array(left))]
            return parts + [([t], notes, None) for t, notes in tracks.items() if t not in keyboards]
    return [([t], notes, None) for t, notes in tracks.items()]


def _one_hand(notes: List[Note]) -> bool:
    chords: Dict[int, List[int]] = {}
    for note in notes:
        chords.setdefault(note.start_ticks, []).append(note.pitch)
    return np.mean([max(c) - min(c) <= NARROW for c in chords.values()]) >= 0.9


def find_difficulty(musa: Musa) -> Difficulty:
    """
    How difficult each instrument is, from 0 to 100, and what makes it difficult.

    The levels are learned from pieces for piano. For other instruments the score uses the things that they have in common,
    so it is good to compare parts and pieces for the same instrument, but its level has not been checked.
    The speed is the one of the tempos of the file.

    Parameters
    ----------

    musa: Musa
        A score, or a performance after :func:`~musicaiz.rhythm.align`.

    Raises
    ------

    ValueError
        If no instrument has 8 notes or chords. The drums are not analyzed.

    Returns
    -------

    difficulty: Difficulty
    """
    result = []
    for instruments, notes, left in _parts(musa):
        keyboard = _is_keyboard(musa.instruments[instruments[0]].program)
        measures = measure_part(
            np.array([n.start_ticks for n in notes]) / musa.resolution, np.array([n.start_sec for n in notes], dtype=float),
            np.array([n.pitch for n in notes], dtype=int), keyboard, left,
        )
        if measures is None:
            continue
        points = rate(measures, keyboard)
        score = sum(points.values())
        causes = {cause: sum(points.get(m, 0.0) for m in names) for cause, names in CAUSES.items()}
        first = musa.instruments[instruments[0]]
        result.append(PartDifficulty(
            first.name or f"Track {instruments[0] + 1}", instruments, score, LEVELS[sum(score >= limit for limit in LIMITS)],
            causes, measures,
        ))
    if not result:
        raise ValueError(f"No instrument has {MIN_ATTACKS} notes or more to know how difficult it is.")
    return Difficulty(sorted(result, key=lambda part: part.instruments))
