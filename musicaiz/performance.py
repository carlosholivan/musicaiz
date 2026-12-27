"""
Expressive performance
======================

A performance that is aligned with its score, note by note, and what the performer does with it: the tempo of each
moment, how loud each note is, how far it is from the beat and how long it is held.

.. autosummary::
    :toctree: generated/

    load_match
    MatchedPerformance
    EXPRESSION_DTYPE
"""

from __future__ import annotations

import re
from bisect import bisect_right
from dataclasses import dataclass, field
from fractions import Fraction
from math import ceil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from musicaiz.io.score_data import STEPS, SUSTAIN, BeatMap, GraceNote, NoteEvent, ScoreData, TrackData, key_signature
from musicaiz.loaders import Musa
from musicaiz.structure import Note

#: One row for each note that is in the score and in the performance
EXPRESSION_DTYPE = np.dtype([
    ("onset_beat", "f8"), ("duration_beat", "f8"), ("pitch", "i2"),
    ("beat_period", "f8"), ("velocity", "f8"), ("timing", "f8"), ("articulation", "f8"),
])
_RESOLUTION = 3360  # of the scores: it divides by 7 too
_SOFT = 67  # the control of the soft pedal
_SIGNS = {"stac": "staccato", "stacc": "staccato", "acc": "accent", "arp": "arpeggiate", "trill": "trill-mark"}
_ARTICULATIONS = {
    "staccato", "accent", "tenuto", "strong-accent", "staccatissimo", "detached-legato", "spiccato", "fermata", "arpeggiate",
    "breath-mark", "caesura",
}
_ORNAMENTS = {"trill-mark", "turn", "inverted-turn", "mordent", "inverted-mordent"}


@dataclass
class MatchedPerformance:
    """
    A score and one of its performances.

    Attributes
    ----------

    score: Musa
        With its repeats already unfolded, as they were played.

    performance: Musa

    pairs: List[Tuple[Optional[Note], Optional[Note]]]
        The note of the score and the one of the performance. The first one is None if the performer added a note,
        and the second one is None if they left it out. A grace note of the score is a ``musicaiz.io.GraceNote``.

    info: Dict[str, str]
        What the file says about the piece, such as the composer and the performer.

    Examples
    --------

    >>> import musicaiz
    >>> matched = musicaiz.load_match("mozart.match")
    >>> times, tempo = matched.tempo_curve()
    >>> table = matched.expression()
    >>> table["velocity"].mean()
    >>> table["timing"] = 0                              # both hands exactly together
    >>> matched.render(table).save("together.mid")
    """
    score: Musa
    performance: Musa
    pairs: List[Tuple[Any, Optional[Note]]] = field(default_factory=list)
    info: Dict[str, str] = field(default_factory=dict)

    @property
    def matches(self) -> List[Tuple[Any, Note]]:
        """The notes that are in both."""
        return [(a, b) for a, b in self.pairs if a is not None and b is not None]

    @property
    def missed(self) -> List[Any]:
        """The notes of the score that are not in the performance."""
        return [a for a, b in self.pairs if b is None]

    @property
    def added(self) -> List[Note]:
        """The notes of the performance that are not in the score."""
        return [b for a, b in self.pairs if a is None]

    def _table(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Note]]:
        """The onsets and the durations of the matches, in beats and in seconds, and the notes of the performance."""
        found = [(a, b) for a, b in self.matches if isinstance(a, Note)]
        found.sort(key=lambda m: (m[0].start_ticks, m[0].pitch))
        beats = BeatMap(self.score.to_score())
        written = np.array([(beats.at(a.start_ticks), beats.at(a.end_ticks)) for a, _ in found], dtype=float).reshape(-1, 2)
        played = np.array([(b.start_sec, b.end_sec) for _, b in found], dtype=float).reshape(-1, 2)
        written[:, 1] -= written[:, 0]
        played[:, 1] -= played[:, 0]
        return written, played, np.array([a.pitch for a, _ in found], dtype=int), [b for _, b in found]

    def expression(self) -> np.ndarray:
        """
        What the performer does with each note, except for the grace notes.

        Returns
        -------

        table: np.ndarray
            A structured array with :data:`EXPRESSION_DTYPE`, sorted by time and pitch:

            - ``beat_period``: seconds that a beat lasts from this moment to the next one with notes. The last moment has the
              one of the previous moment.
            - ``velocity``: from 0 to 127.
            - ``timing``: seconds that the note is before the mean of the ones that are written at the same time.
            - ``articulation``: how long it is held, in powers of two: 0 is what is written, and -1 is half of it.
        """
        written, played, pitches, notes = self._table()
        table = np.zeros(len(written), dtype=EXPRESSION_DTYPE)
        if not len(table):
            return table
        table["onset_beat"], table["duration_beat"] = written.T
        table["pitch"], table["velocity"] = pitches, [n.velocity for n in notes]
        onsets, moments = np.unique(written[:, 0].round(4), return_inverse=True)
        mean = np.bincount(moments, played[:, 0]) / np.bincount(moments)
        clock = _increasing(onsets, mean)
        if len(onsets) > 1:
            periods = np.diff(clock) / np.diff(onsets)
            periods = np.append(periods, periods[-1])
        else:  # only the end of the notes says the tempo
            periods = np.array([played[:, 1].mean() / max(written[:, 1].mean(), 1e-6)])
        table["beat_period"] = periods[moments]
        table["timing"] = clock[moments] - played[:, 0]
        table["articulation"] = np.log2(
            np.maximum(played[:, 1], 1e-3) / np.maximum(periods[moments] * written[:, 1], 1e-6))
        return table

    def tempo_curve(self) -> Tuple[np.ndarray, np.ndarray]:
        """The moments with notes, in beats of the score, and the beats per minute from each one to the next one."""
        table = self.expression()
        onsets, first = np.unique(table["onset_beat"], return_index=True)
        return onsets, 60 / table["beat_period"][first]

    def render(self, expression: Optional[np.ndarray] = None) -> Musa:
        """
        Plays the notes of the score with some parameters.

        Parameters
        ----------

        expression: Optional[np.ndarray]
            A table as the one of :meth:`expression`, with the same rows, which can be changed or come from a model.
            By default, the performance as it was, without the notes that are not in the score.

        Returns
        -------

        performance: Musa
        """
        own = self.expression()
        table = own if expression is None else np.asarray(expression)
        if len(table) != len(own):
            raise ValueError(f"The table has {len(table)} rows, but there are {len(own)} notes. Use the ones of expression().")
        tempos = [(0, 120.0)]
        track = TrackData()
        if len(table):
            onsets, first, moments = np.unique(own["onset_beat"].round(4), return_index=True, return_inverse=True)
            periods = np.bincount(moments, table["beat_period"]) / np.bincount(moments)
            clock = np.concatenate([[0.0], np.cumsum(np.diff(onsets) * periods[:-1])])
            starts = clock[moments] - table["timing"]
            starts += min(n.start_sec for a, n in self.matches if isinstance(a, Note)) - starts.min()
            lengths = 2.0 ** table["articulation"] * own["duration_beat"] * periods[moments]
            for pitch, velocity, start, length in zip(own["pitch"], table["velocity"], starts, lengths):
                a, b = round(start * 960), round((start + length) * 960)
                track.notes.append(NoteEvent(a, max(b, a + 1), int(pitch), int(np.clip(round(velocity), 1, 127))))
        track.notes.sort(key=lambda n: (n.start, n.pitch))
        return Musa.from_score(ScoreData(480, [track], tempos))

    def save(self, file: Union[str, Path]) -> None:
        """Writes a match file, version 1.0.0."""
        if Path(file).suffix.lower() != ".match":
            raise ValueError("A performance with its score is saved in a .match file.")
        Path(file).write_text("\n".join(_write(self)) + "\n", encoding="utf-8")


def _increasing(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The times without going back: the ones that do are interpolated."""
    top = np.maximum.accumulate(y)
    good = np.append(True, np.diff(top) > 0)
    y = np.interp(x, x[good], y[good])
    if not good[-1]:  # there is nothing after them
        last = np.flatnonzero(good)[-1]
        y[last:] = y[last] + np.arange(len(y) - last) * 1e-3
    return y


# ---------------------------------------------------------------- reading
_NUMBER = r"-?\d+(?:\.\d+)?(?:e-?\d+)?"
_SCORE_NOTE = re.compile(
    r"snote\(([^,]+),\[([^,\]]+),([^,\]]*)\],([^,]+),(\d+|-\d+):(\d+),([^,]+),([^,]+),(" + _NUMBER + r"),(" + _NUMBER + r"),\[(.*?)\]\)")
_NOTE = re.compile(r"(?<!s)note\(([^,]+),(\d+),(" + _NUMBER + r"),(" + _NUMBER + r"),(\d+)(?:,(\d+),(\d+))?\)")
# before the version 1.0, with the name of the pitch
_OLD_NOTE = re.compile(
    r"(?<!s)note\(([^,]+),\[([^,\]]+),([^,\]]*)\],([^,]+),(" + _NUMBER + r"),(" + _NUMBER + r")(?:,(" + _NUMBER + r"))?,(\d+)\)")
_LINE = re.compile(r"(\w+)\((.*)\)\.?\s*$")
_ALTERS = {"n": 0, "#": 1, "b": -1, "x": 2, "##": 2, "bb": -2, "-": 0, "": 0}


def load_match(file: Union[str, Path]) -> MatchedPerformance:
    """
    Loads a performance that is aligned with its score, from a match file (.match).

    These files have the notes of a score, the ones of a performance and which ones are the same. They are the format of
    corpora such as Vienna 4x22, Batik-plays-Mozart and (n)ASAP.

    Parameters
    ----------

    file: Union[str, Path]
        A match file of the versions 0.1 to 1.x.

    Returns
    -------

    matched: MatchedPerformance
    """
    text = Path(file).read_text(encoding="utf-8", errors="replace")
    info: Dict[str, str] = {}
    properties: List[Tuple[str, str, float]] = []  # name, value and beat
    rows: List[Tuple[Optional[re.Match], Optional[tuple]]] = []
    controls: List[Tuple[int, int, int]] = []
    for line in text.splitlines():
        line = line.strip()
        snote = _SCORE_NOTE.search(line)
        if snote or "note(" in line:
            note = _read_note(line)
            if snote and (snote[2].upper() == "R" or "leftOutTied" in snote[11]):
                snote = None  # it is not a note to play
                if note is None:
                    continue
            if snote or note:
                rows.append((snote, note))
            continue
        found = _LINE.match(line)
        if not found:
            continue
        kind, values = found[1], found[2]
        if kind == "info":
            name, _, value = values.partition(",")
            info[name] = value.strip().strip("'")
            if name in ("timeSignature", "keySignature"):
                properties.append((name, value, 0.0))
        elif kind in ("scoreprop", "meta"):
            name, _, rest = values.partition(",")
            # a key can have commas, and the beat is the last one
            value, last = rest.split(",")[0] if "[" not in rest else rest.partition("]")[0] + "]", rest.rpartition(",")[2]
            properties.append((name, value, float(last) if re.fullmatch(_NUMBER, last.strip()) else 0.0))
        elif kind in ("sustain", "soft"):
            tick, value = (round(float(v)) for v in values.split(",")[:2])
            controls.append((tick, SUSTAIN if kind == "sustain" else _SOFT, min(max(value, 0), 127)))
    if not rows:
        raise ValueError(f"{file} does not have the notes of a match file.")

    score, first = _build_score([s for s, _ in rows if s], properties)
    units, rate = float(info.get("midiClockUnits", 480)), float(info.get("midiClockRate", 500000))
    played = ScoreData(round(units), tempos=[(0, 6e7 / rate)])
    tracks: Dict[int, TrackData] = {}
    second: List[Optional[Tuple[int, int]]] = []
    for _, note in rows:
        if note is None:
            second.append(None)
            continue
        pitch, start, end, velocity, number = note
        track = tracks.setdefault(number, TrackData())
        track.notes.append(NoteEvent(start, max(end, start + 1), pitch, velocity))
        second.append((number, len(track.notes) - 1))
    if not tracks:
        tracks[0] = TrackData()
    order = sorted(tracks)
    played.tracks = [tracks[n] for n in order]
    played.tracks[0].controls = sorted(controls, key=lambda c: c[0])

    score_musa, performance = Musa.from_score(score), Musa.from_score(played)
    pairs = []
    for index, place in zip(_positions(rows), second):
        a = None
        if index is not None:
            kind, k = first[index]
            instrument = score_musa.instruments[0]
            a = (instrument.notes if kind == "note" else instrument.grace_notes)[k]
        b = performance.instruments[order.index(place[0])].notes[place[1]] if place else None
        pairs.append((a, b))
    return MatchedPerformance(score_musa, performance, pairs, info)


def _positions(rows) -> List[Optional[int]]:
    """The number of each score note, None for the rows that do not have it."""
    count, result = 0, []
    for snote, _ in rows:
        result.append(count if snote else None)
        count += bool(snote)
    return result


def _read_note(line: str) -> Optional[Tuple[int, int, int, int, int]]:
    """Pitch, start, end, velocity and track."""
    found = _NOTE.search(line)
    if found:
        start, end = round(float(found[3])), round(float(found[4]))
        return int(found[2]), start, end, int(found[5]), int(found[7] or 0)
    found = _OLD_NOTE.search(line)
    if found:
        spelling = _spelling(found[2], found[3], found[4])
        return _midi(spelling), round(float(found[5])), round(float(found[6])), int(found[8]), 0
    return None


def _spelling(step: str, modifier: str, octave: str) -> Tuple[str, int, int]:
    return step.strip().upper(), _ALTERS.get(modifier.strip(), 0), int(octave)


def _midi(spelling: Tuple[str, int, int]) -> int:
    return 12 * (spelling[2] + 1) + STEPS[spelling[0]] + spelling[1]


def _build_score(notes: List[re.Match], properties) -> Tuple[ScoreData, List[Tuple[str, int]]]:
    """The score, and where each of its notes is."""
    meters = []
    for name, value, beat in properties:
        found = re.search(r"(\d+)\s*/\s*(\d+)", value)
        if name == "timeSignature" and found:
            meters.append((beat, int(found[1]), int(found[2])))
    meters.sort()
    meters = meters or [(0.0, 4, 4)]
    onsets = [float(n[9]) for n in notes]
    beats, unit = meters[0][1:]
    # a pickup is before the beat 0
    lead = beats * ceil(max(0.0, -min(onsets, default=0.0)) / beats - 1e-6)
    changes = [(0.0, 0, unit)]  # beat, tick and unit
    for beat, _, unit in meters:
        if beat > 0:
            changes.append((beat, _to_tick(beat, changes, lead), unit))

    score = ScoreData(_RESOLUTION, [TrackData()], [(0, 120.0)])
    score.time_signatures = [(_to_tick(b, changes, lead) if b > 0 else 0, n, u) for b, n, u in meters]
    for name, value, beat in properties:
        key = _read_key(value) if name == "keySignature" else None
        if key:
            score.key_signatures.append((_to_tick(beat, changes, lead) if beat > 0 else 0, *key))
    track, places = score.tracks[0], []
    for n, onset in zip(notes, onsets):
        spelling = _spelling(n[2], n[3], n[4])
        signs = [s.strip() for s in n[11].split(",") if s.strip()]
        start, end = _to_tick(onset, changes, lead), _to_tick(float(n[10]), changes, lead)
        voice = next((s[1:] for s in signs if re.fullmatch(r"v\d+", s)), "1" if "s" in signs else None)
        if "grace" in signs or end <= start:
            track.grace_notes.append(GraceNote(start, _midi(spelling), spelling=spelling, voice=voice or "1"))
            places.append(("grace", len(track.grace_notes) - 1))
            continue
        names = [_SIGNS.get(s, s) for s in signs]
        staff = next((int(s[5:]) for s in signs if re.fullmatch(r"staff\d+", s)), None)
        track.notes.append(NoteEvent(
            start, end, _midi(spelling), 80, spelling, tuple(s for s in names if s in _ARTICULATIONS),
            tuple(s for s in names if s in _ORNAMENTS), "", voice, staff,
        ))
        places.append(("note", len(track.notes) - 1))
    if lead:
        start = min(e.start for e in track.notes) if track.notes else 0
        score.pickup = start
    return score, places


def _to_tick(beat: float, changes, lead: int) -> int:
    start, tick, unit = [c for c in changes if c[0] <= beat + 1e-6][-1] if beat >= 0 else changes[0]
    length = 4 * _RESOLUTION / unit
    if start == 0:
        beat += lead
    exact = (beat - start) * length
    # the beats have four decimals, so the nearest usual division is what was written
    near = round(exact / 20) * 20
    return tick + (near if abs(near - exact) < 2 else round(exact))


def _read_key(value: str) -> Optional[Tuple[int, str]]:
    """Such as ``Ebm``, ``C/a`` or ``[en,major]``."""
    found = re.match(r"\[?\s*([A-Ga-g])\s*(n|b|#)?\s*,?\s*(m(?:in(?:or)?)?(?![a-z])|maj(?:or)?)?", value.strip())
    if not found:
        return None
    minor = (found[3] or "").startswith("m") and not (found[3] or "").startswith("maj")
    accidental = {"b": "_FLAT", "#": "_SHARP"}.get(found[2] or "", "")
    return key_signature(f"{found[1].upper()}{accidental}_{'MINOR' if minor else 'MAJOR'}")


# ---------------------------------------------------------------- writing
def _write(matched: MatchedPerformance) -> List[str]:
    score, performance = matched.score.to_score(), matched.performance.to_score()
    beats = BeatMap(score)
    units = 480
    lines = ["info(matchFileVersion,1.0.0)."]
    for name in ("piece", "scoreFileName", "midiFileName", "composer", "performer"):
        lines.append(f"info({name},{matched.info.get(name) or '-'}).")
    lines += [f"info(midiClockUnits,{units}).", "info(midiClockRate,500000)."]
    bars = score.bars()
    starts = [b[0] for b in bars]
    offset = 0 if score.pickup and len(bars) > 1 else 1  # the bar of a pickup is number 0

    def place(tick: int) -> Tuple[int, int, str]:
        """The bar, the beat and the rest, as a fraction of a whole note."""
        i = max(bisect_right(starts, tick) - 1, 0)
        unit = Fraction(4 * score.resolution, bars[i][3])
        beat, rest = divmod(Fraction(tick - bars[i][0]), unit)
        return i + offset, int(beat) + 1, str(rest / (4 * score.resolution))

    names = {0: "C", 1: "G", 2: "D", 3: "A", 4: "E", 5: "B", 6: "F#", 7: "C#", -1: "F", -2: "Bb", -3: "Eb", -4: "Ab", -5: "Db",
             -6: "Gb", -7: "Cb"}
    minors = {0: "A", 1: "E", 2: "B", 3: "F#", 4: "C#", 5: "G#", 6: "D#", 7: "A#", -1: "D", -2: "G", -3: "C", -4: "F", -5: "Bb",
              -6: "Eb", -7: "Ab"}
    first = min([beats.at(score.pickup), 0.0])
    for name, events in (
        ("keySignature", [(t, f"{minors[k]}m" if m == "minor" else names[k]) for t, k, m in score.key_signatures]),
        ("timeSignature", [(t, f"{n}/{d}") for t, n, d in score.meters()]),
    ):
        for tick, value in events:
            tick = max(tick, score.pickup)
            bar, beat, rest = place(tick)
            lines.append(f"scoreprop({name},{value},{bar}:{beat},{rest},{max(beats.at(tick), first):.4f}).")

    played = {id(n): i for i, n in enumerate(matched.performance.notes)}

    def snote(note: Any, number: int) -> str:
        grace = isinstance(note, GraceNote)
        start = note.tick if grace else note.start_ticks
        end = start if grace else note.end_ticks
        spelling = note.spelling if grace else _name(note)
        bar, beat, rest = place(start)
        signs = [f"v{note.voice}"] if note.voice else []
        if not grace:
            signs += [f"staff{note.staff}"] if note.staff else []
            signs += [*note.articulations, *note.ornaments]
        signs += ["grace"] * grace
        alter = {0: "n", 1: "#", 2: "x", -1: "b", -2: "bb"}[spelling[1]]
        length = Fraction(end - start, 4 * score.resolution)
        return (
            f"snote(n{number},[{spelling[0]},{alter}],{spelling[2]},{bar}:{beat},{rest},{length},"
            f"{beats.at(start):.4f},{beats.at(end):.4f},[{','.join(signs)}])"
        )

    def note(n: Note) -> str:
        start, end = (round(t * 2 * units) for t in (n.start_sec, n.end_sec))
        return f"note({played[id(n)]},{n.pitch},{start},{max(end, start + 1)},{n.velocity},0,{n.instrument_idx or 0})."

    for number, (a, b) in enumerate(matched.pairs, start=1):
        if a is None:
            lines.append(f"insertion-{note(b)}")
        else:
            lines.append(f"{snote(a, number)}-{note(b) if b is not None else 'deletion.'}")
    tempo_map = performance.tempo_map
    for number, name in ((SUSTAIN, "sustain"), (_SOFT, "soft")):
        for track in performance.tracks:
            for tick, control, value in track.controls:
                if control == number:
                    lines.append(f"{name}({round(float(tempo_map.to_sec(tick)) * 2 * units)},{value}).")
    return lines


def _name(note: Note) -> Tuple[str, int, int]:
    if note._spelling:
        return note._spelling
    _, accidental = note.split_note_name(note.note_name)
    return note.note_name[0], {None: 0, "#": 1, "b": -1}[accidental], int(note.octave)


__all__ = ["EXPRESSION_DTYPE", "MatchedPerformance", "load_match"]
