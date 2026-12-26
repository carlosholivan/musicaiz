"""The motifs of a piece, with all the times that each one appears.

A motif is a short melody of one voice that comes back. The best ones are those that explain more of the piece with
fewer notes, which is the idea of Meredith, D., Lemström, K., & Wiggins, G. A. (2002). Algorithms for discovering repeated
patterns in multidimensional representations of polyphonic music. Journal of New Music Research, 31(4), 321-345,
and of its later versions that compress the piece. Here the amount of information of each note also counts.
"""

from __future__ import annotations

import heapq
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, Iterator, List

import numpy as np

from musicaiz._results import AsDict

from .patterns import GRID, NEAR, Match, Occurrence, ThemeFinder
from .voices import voice_labels

if TYPE_CHECKING:
    from musicaiz.loaders import Musa
    from musicaiz.structure import Note


# All of these were chosen with the 16 sonatas of Beethoven with an even number
MIN_NOTES, MAX_NOTES = 3, 16
MAX_LENGTH, MAX_GAP = 12, 4  # quarter notes of a motif, and between two of its notes
MIN_OCCURRENCES = 3
MAX_CHANGE, SAME_INTERVALS = 2, 0.75  # semitones that an interval can change, and share of them that must be like that
FOUND = 0.75  # share of the notes that an occurrence in other place must have
FREE = 0.5  # share of the notes of an occurrence that cannot be of other motif
# to look for inverted motifs
INVERTED, MIN_NOTES_INVERTED = 0.86, 6
# if there are more versions of a rhythm, only the most frequent ones are compared
MAX_VERSIONS, MAX_GROUPS = 1500, 4


@dataclass
class Motif(AsDict):
    """
    A motif and the places where it is.

    The ``form`` of an occurrence is ``same`` or ``transposed`` if its notes are like the ones of the first time, with a
    semitone of difference at most, and ``varied`` if not. The inverted ones are in ``inverted``.
    """
    name: str
    occurrences: List[Occurrence]
    inverted: List[Occurrence] = field(default_factory=list)

    @property
    def notes(self) -> List[Note]:
        """The notes of the first time that it appears."""
        return self.occurrences[0].notes

    def __len__(self) -> int:
        return len(self.occurrences)


@dataclass
class _Candidate:
    places: np.ndarray  # notes of each occurrence
    bits: np.ndarray  # information of each note


def _voices(musa: Musa) -> List[List[Note]]:
    """The voices of each track."""
    tracks: Dict[int, List[Note]] = {}
    for note in musa.notes:
        if not note.is_drum:
            tracks.setdefault(note.instrument_idx or 0, []).append(note)
    voices = []
    for _, notes in sorted(tracks.items()):
        notes = sorted(notes, key=lambda n: (n.start_ticks, n.pitch))
        times = np.array([(n.start_ticks, n.end_ticks, n.pitch) for n in notes], dtype=float)
        times[:, :2] /= musa.resolution
        times[:, 1] = np.maximum(times[:, 1], times[:, 0] + 1e-3)
        labels = voice_labels(times)
        voices += [[notes[i] for i in np.flatnonzero(labels == v)] for v in range(labels.max() + 1)]
    return voices


def _information(finder: ThemeFinder):
    """A function with the bits of each note of a melody: the rare intervals and rhythms have more."""
    times = Counter(np.concatenate([np.diff(finder.start[line]) for line in finder.lines]).tolist())
    intervals = Counter(np.concatenate([np.diff(finder.pitch[line]) for line in finder.lines]).tolist())
    total = sum(times.values())

    def bits(notes: np.ndarray) -> np.ndarray:
        steps = zip(np.diff(finder.start[notes]).tolist(), np.diff(finder.pitch[notes]).tolist())
        found = np.array([-np.log2(times[t] / total) - np.log2(intervals[i] / total) for t, i in steps])
        return np.concatenate([[found.mean()], found])

    return bits


def _same_rhythm(finder: ThemeFinder) -> Iterator[np.ndarray]:
    """The notes of the melodies that have the same rhythm and start in the same part of the beat."""
    places = defaultdict(list)
    for line in finder.lines:
        steps = np.diff(finder.start[line])
        total = np.concatenate([[0], np.cumsum(steps)])
        valid = (steps > 0) & (steps <= MAX_GAP * GRID)
        # how many steps are possible from each note
        after = np.zeros(len(line), dtype=int)
        for i in range(len(steps) - 1, -1, -1):
            after[i] = after[i + 1] + 1 if valid[i] else 0
        for size in range(MIN_NOTES, MAX_NOTES + 1):
            for i in np.flatnonzero(after >= size - 1):
                if total[i + size - 1] - total[i] <= MAX_LENGTH * GRID:
                    places[size, int(finder.start[line[i]] % GRID), steps[i:i + size - 1].tobytes()].append(line[i:i + size])
    for found in places.values():
        if len(found) >= MIN_OCCURRENCES:
            yield np.array(found)


def _candidates(finder: ThemeFinder) -> Iterator[_Candidate]:
    """Melodies with the same rhythm and similar intervals."""
    bits_of = _information(finder)
    before, after = np.full(len(finder.start), 4 * GRID), np.full(len(finder.start), 4 * GRID)
    for line in finder.lines:
        before[line[1:]] = after[line[:-1]] = np.maximum(np.diff(finder.start[line]), 1)
    for places in _same_rhythm(finder):
        versions, which, count = np.unique(np.diff(finder.pitch[places], axis=1), axis=0, return_inverse=True, return_counts=True)
        which = which.ravel()
        if len(versions) > MAX_VERSIONS:
            chosen = np.sort(np.argsort(-count, kind="stable")[:MAX_VERSIONS])
            position = np.full(len(versions), -1)
            position[chosen] = np.arange(MAX_VERSIONS)
            versions, count, which = versions[chosen], count[chosen], position[which]
        similar = (abs(versions[:, None] - versions[None]) <= MAX_CHANGE).mean(-1) >= SAME_INTERVALS
        left = np.ones(len(versions), dtype=bool)
        for _ in range(MAX_GROUPS):
            frequency = (similar * left * count).sum(1) * left
            center = frequency.argmax()
            if frequency[center] < MIN_OCCURRENCES:
                break
            members = similar[center] & left
            left &= ~members
            found = places[members[which] & (which >= 0)]
            # a motif is better if there is more time around it than between its notes
            inside = np.diff(finder.start[found], axis=1).mean(1)
            apart = sum(np.clip(np.log2(gap / inside), -1, 1) for gap in (before[found[:, 0]], after[found[:, -1]]))
            bits = bits_of(places[np.flatnonzero(which == center)[0]]) * max(1 + apart.mean() / 2, 0.05)
            yield _Candidate(found[np.argsort(finder.start[found[:, 0]], kind="stable")], bits)


def _select(finder: ThemeFinder, number: int) -> Iterator[List[np.ndarray]]:
    """One by one, the melodies that explain more notes of the ones that are left."""
    free = np.ones(len(finder.start))
    place_bits = np.log2(len(free))  # what it takes to say where an occurrence is
    where = {(t, p): i for i, (t, p) in enumerate(zip(finder.start.tolist(), finder.pitch.tolist()))}

    def saved(candidate: _Candidate) -> float:
        each = (free[candidate.places] * candidate.bits).sum(1) - place_bits
        return each[each > 0].sum() - candidate.bits.sum()

    candidates = list(_candidates(finder))
    queue = [(-saved(c), i) for i, c in enumerate(candidates)]
    heapq.heapify(queue)
    while queue and number:
        _, i = heapq.heappop(queue)
        now = saved(candidates[i])
        if now <= 0:
            continue
        if queue and -queue[0][0] > now + 1e-9:
            heapq.heappush(queue, (-now, i))
            continue
        found = []
        for notes in candidates[i].places:
            if free[notes].mean() >= FREE:
                found.append(notes)
                free[notes] = 0
        if len(found) < MIN_OCCURRENCES:
            continue
        # also where the rhythm is part of other one, or the voice changes
        times, pitches = pattern = finder.pattern(found[0])
        have = [(finder.voice[notes[0]], finder.start[notes[0]]) for notes in found]
        for match in finder.find(pattern, FOUND):
            if any(voice == match.voice and abs(match.start - start) < 0.5 * times[-1] for voice, start in have):
                continue
            near = [
                next((where[t, p + d] for d in (0, 1, -1, 2, -2) if (t, p + d) in where), None)
                for t, p in zip((match.start + times).tolist(), (pitches + match.interval).tolist())
            ]
            notes = np.array(sorted({n for n in near if n is not None}, key=lambda n: finder.start[n]))
            if len(notes) >= FOUND * len(times) and free[notes].mean() >= FREE:
                found.append(notes)
                free[notes] = 0
        number -= 1
        yield sorted(found, key=lambda notes: (finder.start[notes[0]], finder.voice[notes[0]]))


def _occurrence(finder: ThemeFinder, name: str, first: np.ndarray, notes: np.ndarray) -> Occurrence:
    """Compares an occurrence with the first one."""
    times = dict(zip((finder.start[first] - finder.start[first[0]]).tolist(), finder.pitch[first].tolist()))
    start = finder.start[notes[0]]
    # if the first note is not there, the times are not from the start
    shift = max(times, key=lambda t: sum(s - start + t in times for s in finder.start[notes].tolist()))
    changes = [
        p - times[s - start + shift] for s, p in zip(finder.start[notes].tolist(), finder.pitch[notes].tolist())
        if s - start + shift in times
    ]
    interval = max(sorted(set(changes), key=abs), key=changes.count)
    weights = {d: value for d, value in NEAR}
    likeness = sum(weights.get(abs(c - interval), 0) for c in changes) / len(first)
    if len(changes) < len(first) or any(abs(c - interval) > 1 for c in changes):
        form = "varied"
    else:
        form = "transposed" if interval else "same"
    chosen = [finder.notes[i] for i in notes]
    tick = chosen[0].start_ticks
    voice = int(np.bincount(finder.voice[notes]).argmax())
    return finder.place(name, form, tick, max(n.end_ticks for n in chosen), voice, int(interval), float(likeness), chosen)


def find_motifs(musa: Musa, number: int = 10) -> List[Motif]:
    """
    Finds the motifs of a piece, and all the times that each one appears.

    A motif has from 3 to 16 notes of one voice, and it is at least three times in the piece, also with other pitches.
    A note is only in one motif, except some that are shared at the start or the end.

    Parameters
    ----------

    musa: Musa
        A score, or a performance after :func:`~musicaiz.rhythm.align`.

    number: int
        How many motifs to look for. There can be fewer.

    Returns
    -------

    motifs: List[Motif]
        The first one is the one that explains more of the piece.
    """
    if number < 1:
        raise ValueError("number must be 1 or more.")
    voices = [v for v in _voices(musa) if len(v) >= MIN_NOTES]
    if not voices:
        return []
    finder = ThemeFinder(musa, voices)
    motifs = []
    for k, found in enumerate(_select(finder, number)):
        name = _name(k)
        motif = Motif(name, [_occurrence(finder, name, found[0], notes) for notes in found])
        if len(found[0]) >= MIN_NOTES_INVERTED:
            pattern = finder.pattern(found[0], inverted=True)
            for match in finder.find(pattern, INVERTED):
                if not _overlaps(finder, match, found):
                    motif.inverted.append(finder.occurrence(name, "inverted", pattern, match))
        motifs.append(motif)
    return motifs


def _overlaps(finder: ThemeFinder, match: Match, found: List[np.ndarray]) -> bool:
    """If the match is in the place of an occurrence."""
    return any(
        finder.voice[notes[0]] == match.voice
        and abs(finder.start[notes[0]] - match.start) < 0.6 * (finder.start[notes[-1]] - finder.start[notes[0]])
        for notes in found
    )


def _name(k: int) -> str:
    """a, b, ..., z, aa, ab..."""
    name = ""
    while k >= 0:
        name = chr(ord("a") + k % 26) + name
        k = k // 26 - 1
    return name
