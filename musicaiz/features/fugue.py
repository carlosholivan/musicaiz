"""The subject of a fugue, its entries, its countersubjects and its episodes.

It follows the idea of Giraud, M., Groult, R., Leguy, E., & Levé, F. (2015). Computational Fugue Analysis.
Computer Music Journal, 39(2), 77-96: the subject is what the voices repeat when they enter, and its
occurrences are found by comparing intervals and rhythm. The way of comparing them here is different:
each note of the pattern is looked for in its exact time and near its pitch, among all the voices.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import numpy as np

from .voices import separate_voices

if TYPE_CHECKING:
    from musicaiz.loaders import Musa
    from musicaiz.structure import Note


GRID = 24  # steps of a quarter note
MAX_INTERVAL = 36  # semitones that a pattern can be transposed
# how much a note counts when it is some semitones away. One is a change of mode, and two a tonal answer
NEAR = ((2, 0.4), (1, 0.9), (0, 1.0))
# All of these were chosen with the 12 fugues of book I with an even BWV number
FOUND = 0.72  # to look for the end of the subject, the share of its notes that an entry must have
ENTRY = 0.84  # and to be an entry in the result
CHANGED = 0.86  # inverted, augmented or diminished
COUNTERSUBJECT = 0.8
SAME_VOICE = 0.6  # share of the notes that must be in one voice
AGREE_EXPOSITION, AGREE_ALL, AGREE_COUNTERSUBJECT = 0.78, 0.7, 0.65  # to continue a pattern with one more note
MIN_NOTES, MIN_NOTES_CHANGED = 4, 6


@dataclass
class Occurrence:
    """
    Where a theme appears.

    ``form`` is ``subject``, ``answer``, ``countersubject``, ``inverted``, ``augmented`` or ``diminished``.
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


@dataclass
class Fugue:
    """
    The parts of a fugue. The bars are counted from 0.

    In a ``tonal_answer`` some notes move a tone more or less than the others, to stay in the key. If not, it is a real one.
    """
    entries: List[Occurrence]
    countersubjects: List[List[Occurrence]]
    transformed: List[Occurrence]
    tonal_answer: bool
    voices: List[List[Note]] = field(repr=False)
    episodes: List[Tuple[int, int]] = field(default_factory=list)

    @property
    def subject(self) -> List[Note]:
        """The notes of the subject, the first time that it appears."""
        return self.entries[0].notes

    @property
    def strettos(self) -> List[Tuple[Occurrence, Occurrence]]:
        """The entries that start before the previous one has ended, when there is more than a beat in common."""
        entries = sorted(self.entries + self.transformed, key=lambda e: e.start_tick)
        return [
            (a, b) for a, b in zip(entries, entries[1:])
            if a.voice != b.voice and a.end_tick - b.start_tick > 0.25 * (a.end_tick - a.start_tick)
        ]

    def occurrences(self) -> List[Occurrence]:
        """Everything that was found, in order. It is what ``score.plot("fugue.png", fugue=True)`` draws."""
        found = self.entries + self.transformed + [o for c in self.countersubjects for o in c]
        return sorted(found, key=lambda o: (o.start_tick, o.voice))


@dataclass
class _Match:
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

    def find(self, pattern, minimum: float) -> List[_Match]:
        """Where the pattern is, without repeating the same place."""
        length = max(pattern[0][-1], 1)
        # the first note can be different, so it can also start before the notes that there are
        starts = np.unique(np.concatenate([self.start, self.start - pattern[0][1]]))
        starts = starts[starts >= -length // 3]
        each, voices = self.compare(pattern, starts)
        likeness = each.mean(-1)
        rows, columns = np.where(likeness >= minimum)
        found: List[_Match] = []
        for k in np.argsort(-likeness[rows, columns], kind="stable"):
            i, j = rows[k], columns[k]
            start, interval, voice = int(starts[i]), int(j) - MAX_INTERVAL, self.main_voice(voices[i, j])
            if voice < 0 or any(
                (abs(start - m.start) < 0.5 * length and abs(interval - m.interval) <= 2)
                or (voice == m.voice and abs(start - m.start) < 0.75 * length) for m in found
            ):
                continue
            found.append(_Match(start, interval, voice, float(likeness[i, j]), each[i, j]))
        return sorted(found, key=lambda m: m.start)


def _best_range(agreement: np.ndarray, needed: float, least: int, from_start: bool = True) -> Tuple[int, int]:
    """The notes where the occurrences agree more than what is needed."""
    total = np.concatenate([[0], np.cumsum(agreement - needed)])
    best, answer = -np.inf, (0, least)
    for first in range(1 if from_start else max(len(agreement) - least, 0) + 1):
        for last in range(first + least, len(agreement) + 1):
            if total[last] - total[first] > best + 1e-9:
                best, answer = total[last] - total[first], (first, last)
    return answer


def _subject_size(finder: PatternFinder, lines: List[np.ndarray], order: List[int]) -> int:
    """How many notes of the first voice are the subject."""
    line, start = lines[order[0]], finder.start[lines[order[0]][0]]
    answer = finder.start[lines[order[1]][0]] - start
    # what the first voice plays, also after the answer starts
    size = max(np.searchsorted(finder.start[line], start + 1.7 * answer), MIN_NOTES)
    pattern = finder.pattern(line[:size])
    head = max(MIN_NOTES, np.searchsorted(pattern[0], 0.6 * answer))
    agreement = []
    for v in order[1:]:
        enters = finder.start[lines[v][0]]
        each, _ = finder.compare(pattern, np.arange(enters - GRID, enters + GRID + 1, GRID // 4))
        likeness = each[..., :head].mean(-1)
        if likeness.max() >= FOUND:
            agreement.append(each[np.unravel_index(likeness.argmax(), likeness.shape)])
    if len(line) < MIN_NOTES or answer < 1 or not agreement:
        raise ValueError("It does not look like a fugue: no voice repeats what the first one plays alone.")
    _, size = _best_range(np.mean(agreement, axis=0), AGREE_EXPOSITION, MIN_NOTES)
    for _ in range(3):
        others = [m.each for m in finder.find(finder.pattern(line[:size]), FOUND) if m.start != start]
        shorter = _best_range(np.mean(others, axis=0), AGREE_ALL, MIN_NOTES)[1] if others else size
        if shorter == size:
            break
        size = shorter
    return size


def _find_subject(finder: PatternFinder, lines: List[np.ndarray], size: Optional[int]) -> Tuple[np.ndarray, List[_Match]]:
    """The notes of the subject, and its entries."""
    order = sorted(range(len(lines)), key=lambda v: finder.start[lines[v][0]])
    line = lines[order[0]]
    if size is None:
        size = _subject_size(finder, lines, order)
    elif not MIN_NOTES <= size <= len(line):
        raise ValueError(f"The subject must have from {MIN_NOTES} to {len(line)} notes.")
    entries = finder.find(finder.pattern(line[:size]), ENTRY)
    if len({m.voice for m in entries}) < 2:
        raise ValueError("It does not look like a fugue: the subject is only in one voice.")
    return line[:size], entries


def _find_countersubjects(finder: PatternFinder, lines: List[np.ndarray], entries: List[_Match], length: int):
    """What another voice plays against several entries: its notes, the entry where it starts, and the other ones."""
    found = []
    subject = {(m.voice, m.start): m.start + length for m in entries}

    def in_subject(voice: int, times: np.ndarray) -> np.ndarray:
        inside = [(start <= times) & (times <= end) for (v, start), end in subject.items() if v == voice]
        return np.any(inside, axis=0) if inside else np.zeros(len(times), dtype=bool)

    for entry in entries[1:4]:
        for line in lines:
            voice, times = finder.voice[line[0]], finder.start[line]
            against = (times >= entry.start - GRID // 4) & (times <= entry.start + length) & ~in_subject(voice, times)
            notes = line[against]
            if voice == entry.voice or len(notes) < 5 or any(np.isin(notes, f[0]).mean() > 0.4 for f in found):
                continue
            pattern = finder.pattern(notes, origin=entry.start)
            others = [m for m in entries if m is not entry]
            each, voices = finder.compare(pattern, np.array([m.start for m in others]))
            columns = each.mean(-1).argmax(-1)
            each, voices = each[np.arange(len(others)), columns], voices[np.arange(len(others)), columns]
            similar = each.mean(-1) >= 0.8 * COUNTERSUBJECT
            if similar.sum() < 2:
                continue
            first, last = _best_range(each[similar].mean(0), AGREE_COUNTERSUBJECT, 5, from_start=False)
            times = pattern[0][first:last]
            if times[-1] - times[0] < 0.5 * length:
                continue
            matches = []
            for m, column, likeness, who in zip(others, columns, each[:, first:last].mean(-1), voices[:, first:last]):
                other = finder.main_voice(who)
                if likeness >= COUNTERSUBJECT and other not in (-1, m.voice) and in_subject(other, m.start + times).mean() <= 0.3:
                    matches.append(_Match(int(m.start + times[0]), int(column) - MAX_INTERVAL, other, float(likeness), who))
            if len(matches) >= max(2, 0.25 * (len(entries) - 1)):
                own = _Match(int(entry.start + times[0]), 0, int(voice), 1.0, None)
                matches = sorted([own, *matches], key=lambda m: m.start)
                # the same countersubject can be found again from other entry
                if not any(_same_places(matches, other, 0.5 * length) for _, other in found):
                    found.append((notes[first:last], matches))
    return sorted(found, key=lambda f: f[1][0].start)


def _same_places(one: List[_Match], other: List[_Match], distance: float) -> bool:
    """If half of the matches of the shortest list are in the other one."""
    short, long = sorted([one, other], key=len)
    shared = [any(a.voice == b.voice and abs(a.start - b.start) < distance for b in long) for a in short]
    return sum(shared) >= 0.5 * len(short)


def _voices(musa: Musa) -> List[List[Note]]:
    """The tracks, if each one is a voice. If not, the voices are separated."""
    tracks: Dict[int, List[Note]] = {}
    for note in musa.notes:
        if not note.is_drum:
            tracks.setdefault(note.instrument_idx or 0, []).append(note)
    step = musa.resolution / GRID
    # a voice can have a chord at the end, or divide for a moment
    if len(tracks) > 1 and all(
        sum(b.start_ticks < a.end_ticks - step for a, b in zip(t, t[1:])) <= 0.05 * len(t) for t in tracks.values()
    ):
        return sorted(tracks.values(), key=lambda voice: -np.mean([n.pitch for n in voice]))
    return separate_voices(musa)


def find_fugue(musa: Musa, subject_notes: Optional[int] = None) -> Fugue:
    """
    Finds the subject, the countersubjects and the episodes of a fugue.

    The first voice must start alone with the subject. If each track is a voice they are used, and if not, they
    are separated with :func:`~musicaiz.features.separate_voices`.

    Parameters
    ----------

    musa: Musa

    subject_notes: Optional[int]
        How many notes the subject has, if you know it. By default it is found.

    Raises
    ------

    ValueError
        If no other voice repeats what the first one plays.

    Returns
    -------

    fugue: Fugue
        ``entries`` are the subject and its answers, ``countersubjects`` the melodies that go with
        them, ``transformed`` the entries that are inverted, augmented or diminished, and ``episodes`` the
        ticks where there is no subject for a bar or more.
    """
    step = musa.resolution / GRID
    # the notes of the ornaments are not in the pattern
    voices = [[n for n in v if n.end_ticks - n.start_ticks > step] for v in _voices(musa)]
    voices = [v for v in voices if v]
    if len(voices) < 2:
        raise ValueError("It does not look like a fugue: it has less than two voices.")
    notes = [n for v in voices for n in v]
    numbers = [i for i, v in enumerate(voices) for _ in v]
    finder = PatternFinder(np.array([
        (round(n.start_ticks / step), round(n.end_ticks / step), n.pitch, v) for n, v in zip(notes, numbers)
    ]))
    lines = [np.flatnonzero(finder.voice == v) for v in range(len(voices))]
    lines = [line[np.argsort(finder.start[line], kind="stable")] for line in lines]

    subject, entries = _find_subject(finder, lines, subject_notes)
    length = int(finder.start[subject[-1]] - finder.start[subject[0]])
    bars = np.array([bar.start_ticks for bar in musa.bars])

    def occurrence(theme: str, form: str, pattern, match: _Match) -> Occurrence:
        times = match.start + pattern[0]
        chosen, intervals = [], []
        for i in lines[match.voice]:
            distances = (finder.pitch[i] - pattern[1])[times == finder.start[i]]
            if len(distances) and abs(distances[0] - match.interval) <= NEAR[0][0]:
                chosen.append(notes[i])
                intervals.append(int(distances[0]))
        # when some notes change, the interval of most of them is the one that counts
        interval = max(sorted(set(intervals)), key=intervals.count)
        # the first and the last notes can be the ones that change
        start = min(max(round(times[0] * step), 0), chosen[0].start_ticks)
        end = max(round(times[-1] * step), chosen[-1].end_ticks)
        bar = max(int(np.searchsorted(bars, start, side="right")) - 1, 0)
        return Occurrence(theme, form, start, end, bar, match.voice, interval, match.likeness, chosen)

    pattern = finder.pattern(subject)
    result = [
        occurrence("subject", "subject", pattern, match) for match in entries
    ]
    for entry in result:
        if entry.interval % 12 in (5, 7):  # a fourth or a fifth
            entry.form = "answer"
    transformed = []
    # a few notes are always somewhere if they can also change
    for form, options in (
        ("inverted", {"inverted": True}), ("augmented", {"stretch": 2}), ("diminished", {"stretch": 0.5}),
    ) if len(subject) >= MIN_NOTES_CHANGED else ():
        changed = finder.pattern(subject, **options)
        for match in finder.find(changed, CHANGED):
            taken = entries + [m for m, _ in transformed]
            if not any(m.voice == match.voice and abs(m.start - match.start) < 0.6 * length for m in taken):
                transformed.append((match, occurrence("subject", form, changed, match)))
    countersubjects = [
        [occurrence(f"countersubject {i + 1}", "countersubject", finder.pattern(found), match) for match in matches]
        for i, (found, matches) in enumerate(_find_countersubjects(finder, lines, entries, length))
    ]
    for found in countersubjects:
        first = found[0].interval
        for o in found:
            o.interval -= first
    first_answer = next(e for e in result if e.voice != result[0].voice)
    beginning = {n.start_ticks - result[0].start_tick: n.pitch for n in result[0].notes}
    changes = [
        n.pitch - beginning.get(n.start_ticks - first_answer.start_tick, np.nan) - first_answer.interval
        for n in first_answer.notes
    ]
    fugue = Fugue(
        entries=result,
        countersubjects=countersubjects,
        transformed=sorted((o for _, o in transformed), key=lambda o: o.start_tick),
        tonal_answer=any(abs(change) == 2 for change in changes),
        voices=voices,
    )
    covered = 0
    limits = [(o.start_tick, o.end_tick) for o in sorted(result + fugue.transformed, key=lambda o: o.start_tick)]
    bar_ticks = musa.bars[0].end_ticks - musa.bars[0].start_ticks
    for start, end in [*limits, (max(n.end_ticks for n in notes), 0)]:
        if start - covered >= bar_ticks and covered:
            fugue.episodes.append((covered, start))
        covered = max(covered, end)
    return fugue
