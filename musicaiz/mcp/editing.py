"""Changes to a score, and the errors that it can have.

Every function that changes something works on the ``ScoreData`` of a piece. The bars and the tracks are counted from 1,
as people do, and a beat is the one of the time signature: an eighth note in 6/8.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from collections import defaultdict
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

from musicaiz.io.repeats import AT_END
from musicaiz.io.score_data import DEFAULT_BPM, STEPS, NoteEvent, ScoreData, spell

if TYPE_CHECKING:
    from musicaiz.loaders import Musa

MAX_NEW_BARS = 1000  # after the last one, so a wrong number does not make an endless piece
Spelling = Tuple[str, int, int]


def note_id(track: int, note: NoteEvent) -> str:
    """The name of a note, which does not change when other notes do."""
    return f"{track + 1}-{note.start}-{note.pitch}"


def parse_pitch(pitch: Union[str, int]) -> Tuple[int, Optional[Spelling]]:
    """The MIDI number and the written name of ``C#4``, ``Bb3`` or ``60``."""
    text = str(pitch).strip()
    if re.fullmatch(r"\d+", text):
        number, spelling = int(text), None
    else:
        match = re.fullmatch(r"([A-Ga-g])(##?|bb?)?(-?\d+)", text)
        if match is None:
            raise ValueError(f"'{pitch}' is not a pitch. Use a name with its octave, such as C#4 or Bb3 (C4 is 60).")
        step, accidental, octave = match[1].upper(), match[2] or "", int(match[3])
        alter = accidental.count("#") - accidental.count("b")
        number, spelling = 12 * (octave + 1) + STEPS[step] + alter, (step, alter, octave)
    if not 0 <= number <= 127:
        raise ValueError(f"The pitch '{pitch}' is out of the range of MIDI, from 0 to 127.")
    return number, spelling


class Editor:
    """Changes a ``ScoreData``. ``close`` has to be called at the end."""

    def __init__(self, score: ScoreData):
        self.score = score
        self.bars = score.bars()
        # the names of a MIDI file are not written anywhere
        self.spelled = any(n.spelling for t in score.tracks for n in t.notes)

    def _bar(self, bar: int) -> Tuple[int, int, int, int]:
        """Start, end and time signature of a bar, which can be after the last one."""
        if not 1 <= bar <= len(self.bars) + MAX_NEW_BARS:
            raise ValueError(f"There is no bar {bar}: the piece has {len(self.bars)}, counted from 1.")
        if bar <= len(self.bars):
            return self.bars[bar - 1]
        _, end, num, den = self.bars[-1]
        length = round(num * 4 * self.score.resolution / den)
        start = end + (bar - len(self.bars) - 1) * length
        return start, start + length, num, den

    def tick(self, bar: int, beat: float) -> int:
        start, end, _, den = self._bar(bar)
        tick = start + round((beat - 1) * 4 * self.score.resolution / den)
        if not start <= tick < end:
            beats = (end - start) * den / (4 * self.score.resolution)
            raise ValueError(f"There is no beat {beat:g} in bar {bar}: it has {beats:g}, and the first one is 1.")
        return tick

    def _range(self, first_bar: int, last_bar: Optional[int]) -> Tuple[int, Optional[int]]:
        """Ticks of some bars. The end is None if they arrive to the end of the piece."""
        last = len(self.bars) if last_bar is None else last_bar
        if not 1 <= first_bar <= last <= len(self.bars):
            raise ValueError(f"The bars {first_bar} to {last} are not valid: the piece has {len(self.bars)}.")
        return self.bars[first_bar - 1][0], None if last == len(self.bars) else self.bars[last - 1][1]

    def _track(self, track: int):
        if not 1 <= track <= len(self.score.tracks):
            raise ValueError(f"There is no track {track}: the piece has {len(self.score.tracks)}, counted from 1.")
        return self.score.tracks[track - 1]

    def _length(self, quarters: float) -> int:
        ticks = round(quarters * self.score.resolution)
        if ticks < 1:
            raise ValueError(f"A note cannot last {quarters:g} quarter notes.")
        return ticks

    def _find(self, name: str) -> Tuple[int, NoteEvent]:
        match = re.fullmatch(r"(\d+)-(\d+)-(\d+)", name)
        if match and 1 <= int(match[1]) <= len(self.score.tracks):
            track, start, pitch = (int(n) for n in match.groups())
            for note in self.score.tracks[track - 1].notes:
                if (note.start, note.pitch) == (start, pitch):
                    return track - 1, note
        raise ValueError(f"There is no note '{name}'. The id of a note changes when it does: read the notes of the bar again.")

    def _spell(self, pitch: int, spelling: Optional[Spelling], tick: int) -> Optional[Spelling]:
        """Only the scores have names. A number gets the one that fits the key."""
        if not self.spelled:
            return None
        if spelling is not None:
            return spelling
        keys = sorted(self.score.key_signatures, key=lambda k: k[0]) or [(0, 0, "major")]
        return spell(pitch, *keys[max(bisect_right([k[0] for k in keys], tick) - 1, 0)][1:])

    def remove(self, names: Sequence[str]) -> None:
        for name in names:
            track, note = self._find(name)
            notes = self.score.tracks[track].notes
            del notes[next(i for i, n in enumerate(notes) if n is note)]

    def change(self, changes: Sequence[Dict[str, Any]]) -> List[str]:
        """Each change has the ``id`` of the note and what is new: ``pitch``, ``bar``, ``beat``, ``quarters``, ``velocity``."""
        # all of them are found first, because a change can give a note the id of another one
        found = [self._find(change["id"]) for change in changes]
        if len({id(note) for _, note in found}) < len(found):
            raise ValueError("The same note is in several changes. Put them together.")
        for change, (_, note) in zip(changes, found):
            length = note.end - note.start
            if change.get("quarters") is not None:
                length = self._length(change["quarters"])
            if change.get("bar") is not None or change.get("beat") is not None:
                bar = change.get("bar")
                if bar is None:
                    bar = bisect_right([b[0] for b in self.bars], note.start)
                beat = change.get("beat")
                if beat is None:
                    start, _, _, den = self._bar(bisect_right([b[0] for b in self.bars], note.start))
                    beat = 1 + (note.start - start) * den / (4 * self.score.resolution)
                note.start = self.tick(bar, beat)
            note.end = note.start + length
            if change.get("pitch") is not None:
                note.pitch, spelling = parse_pitch(change["pitch"])
                note.spelling = self._spell(note.pitch, spelling, note.start)
            if change.get("velocity") is not None:
                note.velocity = change["velocity"]
        return [note_id(track, note) for track, note in found]

    def add(self, notes: Sequence[Dict[str, Any]]) -> List[str]:
        """Each note has ``pitch``, ``bar``, ``beat`` and ``quarters``, and it can have ``track`` and ``velocity``."""
        names = []
        for new in notes:
            number = new.get("track") or 1
            track = self._track(number)
            pitch, spelling = parse_pitch(new["pitch"])
            start = self.tick(new["bar"], new["beat"])
            note = NoteEvent(
                start, start + self._length(new["quarters"]), pitch, new.get("velocity") or 80,
                self._spell(pitch, spelling, start),
            )
            track.notes.append(note)
            names.append(note_id(number - 1, note))
        return names

    def transpose(
        self, semitones: int, first_bar: int = 1, last_bar: Optional[int] = None, track: Optional[int] = None,
    ) -> int:
        """Moves the notes that start in some bars, but not the drums. The key signatures only change with the whole piece."""
        start, end = self._range(first_bar, last_bar)
        tracks = self.score.tracks if track is None else [self._track(track)]
        notes = [
            n for t in tracks if not t.is_drum for n in t.notes if n.start >= start and (end is None or n.start < end)
        ]
        graces = [
            (t, [
                (i, g) for i, g in enumerate(t.grace_notes) if g.tick >= start and (end is None or g.tick < end)
            ]) for t in tracks if not t.is_drum
        ]
        moved = [*notes, *(g for _, found in graces for _, g in found)]
        outside = [n.pitch for n in moved if not 0 <= n.pitch + semitones <= 127]
        if outside:
            raise ValueError(f"{len(outside)} notes would be out of the range of MIDI, from 0 to 127.")
        if track is None and first_bar == 1 and end is None:
            self.score.key_signatures = [
                (tick, (fifths + 7 * semitones + 5) % 12 - 5 if semitones % 12 else fifths, mode)
                for tick, fifths, mode in self.score.key_signatures
            ]

        def name(pitch: int, spelling: Optional[Spelling], tick: int) -> Optional[Spelling]:
            if spelling is None:
                return None
            step, alter, octave = spelling
            same = (step, alter, octave + semitones // 12) if semitones % 12 == 0 else None
            return self._spell(pitch, same, tick)

        for note in notes:
            note.pitch += semitones
            note.spelling = name(note.pitch, note.spelling, note.start)
        for t, found in graces:
            for i, g in found:
                pitch = g.pitch + semitones
                t.grace_notes[i] = replace(g, pitch=pitch, spelling=name(pitch, g.spelling, g.tick))
        return len(notes)

    def set_tempo(self, bpm: float, first_bar: int = 1, last_bar: Optional[int] = None) -> None:
        if not 1 <= bpm <= 1000:
            raise ValueError(f"The tempo {bpm:g} is not valid. It has to be from 1 to 1000 quarter notes per minute.")
        self.score.tempos = _replace(
            self.score.tempos or [(0, DEFAULT_BPM)], *self._range(first_bar, last_bar), (float(bpm),))

    def set_key_signature(self, fifths: int, mode: str, first_bar: int = 1, last_bar: Optional[int] = None) -> None:
        self.score.key_signatures = _replace(
            self.score.key_signatures, *self._range(first_bar, last_bar), (fifths, mode))

    def set_time_signature(self, text: str, first_bar: int = 1, last_bar: Optional[int] = None) -> None:
        """Divides the bars again. The notes stay where they are, and the last of these bars can be shorter."""
        match = re.fullmatch(r"(\d{1,2})/(1|2|4|8|16|32|64)", text.strip())
        if match is None or not int(match[1]):
            raise ValueError(f"'{text}' is not a time signature, such as 3/4.")
        num, den = int(match[1]), int(match[2])
        length = num * 4 * self.score.resolution / den
        if length < 1 or length != int(length):
            raise ValueError(f"A bar of {text} does not fit in the {self.score.resolution} ticks per quarter of the file.")
        start, end = self._range(first_bar, last_bar)
        lines = self.score.bar_lines
        if lines:
            limit = lines[-1] if end is None else end
            self.score.bar_lines = sorted({
                *(line for line in lines if line <= start or line >= limit), *range(start, limit, int(length))})
            if end is None:  # the last bar is complete
                self.score.bar_lines = [line for line in self.score.bar_lines if line < limit]
                self.score.bar_lines.append(self.score.bar_lines[-1] + int(length))
        self.score.time_signatures = _replace(self.score.meters(), start, end, (num, den))
        # the signs of repetition stay where they were, in the new bars
        old, self.bars = self.bars, self.score.bars()
        starts = [b[0] for b in self.bars]

        def last(bar: int) -> int:
            return bisect_right(starts, old[bar][1] - 1) - 1

        self.score.repeats = [
            replace(
                mark, last_bar=last(mark.last_bar) if mark.kind == "ending" else mark.last_bar,
                bar=last(mark.bar) if mark.kind in AT_END else bisect_right(starts, old[mark.bar][0]) - 1,
            ) for mark in self.score.repeats
        ]

    def close(self) -> ScoreData:
        if not any(t.notes for t in self.score.tracks):
            raise ValueError("The piece cannot be left without notes.")
        for track in self.score.tracks:
            track.notes.sort(key=lambda n: (n.start, n.pitch))
        if self.score.bar_lines:
            _, _, num, den = self.score.bars()[-1]
            while self.score.bar_lines[-1] < self.score.end:
                self.score.bar_lines.append(self.score.bar_lines[-1] + round(num * 4 * self.score.resolution / den))
        return self.score


def _replace(changes: Sequence[tuple], start: int, end: Optional[int], value: tuple) -> List[tuple]:
    """Puts a value between two ticks. What there was after them does not change."""
    changes = sorted(changes, key=lambda c: c[0])
    before = [c for c in changes if c[0] < start]
    if end is None:
        return [*before, (start, *value)]
    after = [c for c in changes if c[0] >= end]
    previous = [c for c in changes if c[0] < end]
    if previous and not (after and after[0][0] == end):
        after.insert(0, (end, *previous[-1][1:]))
    return [*before, (start, *value), *after]


def edit(musa: Musa, change) -> Tuple[Musa, Any]:
    """A new piece with the changes that ``change`` makes with an :class:`Editor`, and what it returns."""
    from musicaiz.loaders import Musa

    editor = Editor(musa.to_score())
    result = change(editor)
    # without its file, because MusicXML would be written with the engraving of the original one
    return Musa.from_score(editor.close()), result


def find_errors(score: ScoreData) -> Dict[str, List[Tuple[int, int, NoteEvent]]]:
    """What is wrong for sure or almost, as (bar, track, note), both counted from 0. It does not judge the music."""
    found = defaultdict(list)
    starts = [bar[0] for bar in score.bars()]
    for t, track in enumerate(score.tracks):
        sounding: Dict[int, NoteEvent] = {}
        for note in sorted(track.notes, key=lambda n: (n.start, n.pitch, -n.end)):
            place = bisect_right(starts, note.start) - 1, t, note
            previous = sounding.get(note.pitch)
            if previous is not None and previous.start == note.start:
                found["repeated"].append(place)
            elif previous is not None and previous.end > note.start:
                found["overlapped"].append(place)
            if (note.end - note.start) * 16 < score.resolution and not track.is_drum:
                found["very_short"].append(place)
            if previous is None or note.end > previous.end:
                sounding[note.pitch] = note
    return dict(found)


def irregular_bars(score: ScoreData) -> List[int]:
    """Bars, counted from 0, whose length is not the one of their time signature. The last one can be shorter."""
    bars = score.bars()
    return [
        i for i, (start, end, num, den) in enumerate(bars)
        if end - start != round(num * 4 * score.resolution / den) and (i < len(bars) - 1 or not score.bar_lines)
    ]


_SCALES = {"major": {0, 2, 4, 5, 7, 9, 11}, "minor": {0, 2, 3, 5, 7, 8, 9, 10, 11}}


def strange_notes(musa: Musa) -> List[Tuple[Any, Any]]:
    """The notes that are neither in the chord nor in the scale of the key, with their chord.

    Many are right, such as the chromatic passing notes. It says where to look first.
    """
    from musicaiz.harmony.analysis import QUALITIES

    chords = musa.harmony()
    starts = [chord.start_tick for chord in chords]
    result = []
    for note in musa.notes:
        k = bisect_right(starts, note.start_ticks) - 1
        if note.is_drum or k < 0:
            continue
        chord = chords[k]
        tonic, mode = chord.key.split()
        if (note.pitch - chord.root) % 12 not in QUALITIES[chord.quality] and \
                (note.pitch - parse_pitch(f"{tonic}4")[0]) % 12 not in _SCALES[mode]:
            result.append((note, chord))
    return result
