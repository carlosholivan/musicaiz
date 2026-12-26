"""Finds the places where some notes appear again, transposed or with changes. Fugues and motifs use it."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Optional, Tuple

import numpy as np

from musicaiz._results import AsDict

if TYPE_CHECKING:
    from musicaiz.loaders import Musa
    from musicaiz.structure import Note


GRID = 24  # steps of a quarter note
MAX_INTERVAL = 36  # semitones that a pattern can be transposed
# how much a note counts when it is some semitones away. One is a change of mode, and two a tonal answer
NEAR = ((2, 0.4), (1, 0.9), (0, 1.0))
SAME_VOICE = 0.6  # share of the notes that must be in one voice


@dataclass
class Occurrence(AsDict):
    """
    Where a theme appears.

    In a fugue, ``form`` is ``subject``, ``answer``, ``countersubject``, ``inverted``, ``augmented`` or ``diminished``. In a
    motif it is ``same``, ``transposed``, ``varied`` or ``inverted``.
    ``interval`` are the semitones from the first time that the theme appears, and ``likeness`` the share of
    its notes that are equal.
    ``voice`` is counted from 0, the highest one.
    """
    theme: str
    form: str
    start_tick: int
    end_tick: int
    start_bar: int
    voice: int
    interval: int
    likeness: float
    notes: List[Note] = field(repr=False)
    start_sec: float = 0.0
    end_sec: float = 0.0
    end_bar: int = 0  # included


@dataclass
class Match:
    start: int
    interval: int
    voice: int
    likeness: float
    each: np.ndarray  # of each note of the pattern


class PatternFinder:
    """Finds a pattern of notes in a piece, transposed or with some notes changed."""

    def __init__(self, notes: np.ndarray):
        """Start, end, pitch and voice of each note. The times are steps of the grid."""
        self.start, self.end, self.pitch, self.voice = notes.T
        self.n_voices = self.voice.max() + 1
        self.near = np.zeros((self.end.max() + 1, 3 * 128))
        self.who = np.full(self.near.shape, -1)
        for distance, value in NEAR:
            for shift in (128 - distance, 128 + distance):
                pitch = self.pitch + shift
                better = self.near[self.start, pitch] <= value
                self.near[self.start[better], pitch[better]] = value
                self.who[self.start[better], pitch[better]] = self.voice[better]

    def pattern(self, notes: np.ndarray, origin: Optional[int] = None, inverted: bool = False, stretch: float = 1):
        """Times and pitches of some notes, from the first one."""
        origin = self.start[notes[0]] if origin is None else origin
        times = np.round((self.start[notes] - origin) * stretch).astype(int)
        pitches = self.pitch[notes] - self.pitch[notes[0]]
        return times, self.pitch[notes[0]] + (-pitches if inverted else pitches)

    def compare(self, pattern, starts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """How much each note is there, and its voice, for each start and interval."""
        times = starts[:, None] + pattern[0]
        inside = (times >= 0) & (times < len(self.near))
        times = np.where(inside, times, 0)[:, None]
        pitches = np.clip(128 + pattern[1] + np.arange(-MAX_INTERVAL, MAX_INTERVAL + 1)[:, None], 0, 383)[None]
        return self.near[times, pitches] * inside[:, None], np.where(inside[:, None], self.who[times, pitches], -1)

    def main_voice(self, voices: np.ndarray, share: float = SAME_VOICE) -> int:
        """The voice that has most of the notes, or -1."""
        counts = np.bincount(voices[voices >= 0], minlength=1)
        return int(counts.argmax()) if counts.max() >= share * len(voices) else -1

    def find(self, pattern, minimum: float) -> List[Match]:
        """Where the pattern is, without repeating the same place."""
        length = max(pattern[0][-1], 1)
        # the first note can be different, so it can also start before the notes that there are
        starts = np.unique(np.concatenate([self.start, self.start - pattern[0][1]]))
        starts = starts[starts >= -length // 3]
        each, voices = self.compare(pattern, starts)
        likeness = each.mean(-1)
        rows, columns = np.where(likeness >= minimum)
        found: List[Match] = []
        for k in np.argsort(-likeness[rows, columns], kind="stable"):
            i, j = rows[k], columns[k]
            start, interval, voice = int(starts[i]), int(j) - MAX_INTERVAL, self.main_voice(voices[i, j])
            if voice < 0 or any(
                (abs(start - m.start) < 0.5 * length and abs(interval - m.interval) <= 2)
                or (voice == m.voice and abs(start - m.start) < 0.75 * length) for m in found
            ):
                continue
            found.append(Match(start, interval, voice, float(likeness[i, j]), each[i, j]))
        return sorted(found, key=lambda m: m.start)


class ThemeFinder(PatternFinder):
    """The voices of a piece, to look for its themes."""

    def __init__(self, musa: Musa, voices: List[List[Note]]):
        self.step = musa.resolution / GRID
        self.notes = [n for v in voices for n in v]
        numbers = [i for i, v in enumerate(voices) for _ in v]
        super().__init__(np.array([
            (round(n.start_ticks / self.step), round(n.end_ticks / self.step), n.pitch, v)
            for n, v in zip(self.notes, numbers)
        ]))
        lines = [np.flatnonzero(self.voice == v) for v in range(len(voices))]
        self.lines = [line[np.argsort(self.start[line], kind="stable")] for line in lines]
        self.musa = musa
        self.bars = np.array([bar.start_ticks for bar in musa.bars])

    def occurrence(self, theme: str, form: str, pattern, match: Match) -> Occurrence:
        """The notes of the piece that are in a match."""
        times = match.start + pattern[0]
        chosen, intervals = [], []
        for i in self.lines[match.voice]:
            distances = (self.pitch[i] - pattern[1])[times == self.start[i]]
            if len(distances) and abs(distances[0] - match.interval) <= NEAR[0][0]:
                chosen.append(i)
                intervals.append(int(distances[0]))
        # when some notes change, the interval of most of them is the one that counts
        interval = max(sorted(set(intervals)), key=intervals.count)
        # the first and the last notes can be the ones that change
        start = min(max(round(times[0] * self.step), 0), self.notes[chosen[0]].start_ticks)
        end = max(round(times[-1] * self.step), self.notes[chosen[-1]].end_ticks)
        return self.place(theme, form, start, end, match.voice, interval, match.likeness, [self.notes[i] for i in chosen])

    def place(
        self, theme: str, form: str, start: int, end: int, voice: int, interval: int, likeness: float, notes: List[Note],
    ) -> Occurrence:
        """An occurrence with its seconds and its bars."""
        start_sec, end_sec = self.musa.tick_to_sec([start, end])
        return Occurrence(
            theme, form, start, end, self.bar(start), voice, interval, likeness, notes, start_sec, end_sec, self.bar(end - 1))

    def bar(self, tick: int) -> int:
        """The bar of a tick, counted from 0."""
        return max(int(np.searchsorted(self.bars, tick, side="right")) - 1, 0)
