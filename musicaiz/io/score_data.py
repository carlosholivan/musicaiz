"""Neutral, tick-based container shared by every reader and writer.

Ticks are the only source of truth: seconds are always derived from the tempo
map, so tempo changes can never desynchronize notes, beats and bars.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import List, Optional, Tuple

import numpy as np

from .repeats import RepeatMark

DEFAULT_BPM = 120.0
STEPS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

NOTE_DTYPE = np.dtype([
    ("start_tick", "i8"), ("end_tick", "i8"),
    ("start_sec", "f8"), ("end_sec", "f8"),
    ("pitch", "i2"), ("velocity", "i2"),
    ("track", "i4"), ("program", "i2"), ("is_drum", "?"),
])
CONTROL_DTYPE = np.dtype([("tick", "i8"), ("number", "i2"), ("value", "i2")])
PITCH_BEND_DTYPE = np.dtype([("tick", "i8"), ("value", "i2")])

SUSTAIN = 64  # the control of the pedal


@dataclass
class NoteEvent:
    start: int
    end: int
    pitch: int
    velocity: int = 80
    # written name, e.g. ("C", 1, 4) for C#4. Only scores (MusicXML) have it.
    spelling: Optional[Tuple[str, int, int]] = None
    # What a score writes around the note. The names are the ones of MusicXML, such as "staccato" or "trill-mark"
    articulations: Tuple[str, ...] = ()
    ornaments: Tuple[str, ...] = ()
    fingering: str = ""
    voice: Optional[str] = None
    staff: Optional[int] = None  # from 1, the highest one


@dataclass
class GraceNote:
    """A small note that is played just before another one and does not count in the bar."""
    tick: int  # the start of the note that it goes with
    pitch: int
    velocity: int = 80
    spelling: Optional[Tuple[str, int, int]] = None
    type: str = "eighth"  # how it is written: "quarter", "eighth", "16th"...
    slash: bool = False
    chord: bool = False  # if it sounds with the grace note before it
    voice: str = "1"


@dataclass(frozen=True)
class Slur:
    """A curve from the start of a note to the start of another one. The pitches say which notes of a chord they are."""
    start_tick: int
    end_tick: int
    pitch: int
    end_pitch: int


#: What a :class:`Direction` can be. The first two have a text, and the others go from ``tick`` to ``end_tick``
DIRECTIONS = ("dynamics", "words", "crescendo", "diminuendo")


@dataclass(frozen=True)
class Direction:
    """An indication that is written over or under a staff.

    ``dynamics`` such as "p" or "sfz", ``words`` such as "dolce" or "rit.", and the hairpins ``crescendo`` and
    ``diminuendo``.
    """
    tick: int
    kind: str
    text: str = ""
    end_tick: Optional[int] = None
    staff: Optional[int] = None  # from 1, the highest one


@dataclass
class TrackData:
    name: str = ""
    program: int = 0
    is_drum: bool = False
    notes: List[NoteEvent] = field(default_factory=list)
    # Control changes, such as the pedals or the volume: (tick, number, value from 0 to 127)
    controls: List[Tuple[int, int, int]] = field(default_factory=list)
    # (tick, value from -8192 to 8191)
    pitch_bends: List[Tuple[int, int]] = field(default_factory=list)
    lyrics: List[Tuple[int, str]] = field(default_factory=list)
    # Only scores (MusicXML) have them. They are not in ``notes``
    grace_notes: List[GraceNote] = field(default_factory=list)
    slurs: List[Slur] = field(default_factory=list)
    directions: List[Direction] = field(default_factory=list)

    @classmethod
    def from_rows(cls, name: str, program: int, is_drum: bool, **rows: np.ndarray) -> "TrackData":
        """A track with its notes, controls and pitch bends in arrays. Each list is made when somebody asks for it."""
        track = cls.__new__(cls)
        track.name, track.program, track.is_drum, track.lyrics, track._rows = name, program, is_drum, [], rows
        track.grace_notes, track.slurs, track.directions = [], [], []
        return track

    def __getattr__(self, name):
        rows = self.__dict__.get("_rows", {}).pop(name, None)
        if rows is None:
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")
        if name == "notes":
            columns = (rows[c].tolist() for c in ("start_tick", "end_tick", "pitch", "velocity"))
            values = [NoteEvent(*note) for note in zip(*columns)]
        else:
            values = rows.tolist()
        setattr(self, name, values)
        return values

    @property
    def rows(self) -> Optional[np.ndarray]:
        """The array of the notes, or None if they are already a list, which can have been changed."""
        return None if "notes" in self.__dict__ else self._rows["notes"]

    @property
    def pedals(self) -> List[Tuple[int, int]]:
        """When the sustain pedal goes down and up, in ticks. They come from the control 64 of ``controls``."""
        return find_pedals(self.controls)

    def move(self, function) -> None:
        """Changes the ticks of everything but the notes."""
        self.controls = [(function(tick), number, value) for tick, number, value in self.controls]
        self.pitch_bends = [(function(tick), value) for tick, value in self.pitch_bends]
        self.lyrics = [(function(tick), text) for tick, text in self.lyrics]
        self.grace_notes = [replace(g, tick=function(g.tick)) for g in self.grace_notes]
        self.slurs = [replace(s, start_tick=function(s.start_tick), end_tick=function(s.end_tick)) for s in self.slurs]
        self.directions = [
            replace(d, tick=function(d.tick), end_tick=None if d.end_tick is None else function(d.end_tick))
            for d in self.directions
        ]


def find_pedals(controls: List[Tuple[int, int, int]]) -> List[Tuple[int, int]]:
    """The (start, end) of each pedal. It is down from 64, and one that never goes up is not counted."""
    pedals, down = [], None
    for tick, number, value in controls:
        if number == SUSTAIN:
            if value >= 64 and down is None:
                down = tick
            elif value < 64 and down is not None:
                pedals.append((down, tick))
                down = None
    return pedals


class TempoMap:
    """Converts between ticks and seconds for any number of tempo changes."""

    def __init__(self, tempos: List[Tuple[int, float]], resolution: int):
        changes = {0: DEFAULT_BPM}
        for tick, bpm in sorted(tempos, key=lambda t: t[0]):
            changes[int(tick)] = float(bpm)  # the last one at a tick wins
        self.ticks = np.array(list(changes), dtype=float)
        self.bpms = np.array(list(changes.values()), dtype=float)
        self._sec_per_tick = 60.0 / (self.bpms * resolution)
        self.secs = np.concatenate(
            [[0.0], np.cumsum(np.diff(self.ticks) * self._sec_per_tick[:-1])]
        )

    def to_sec(self, ticks) -> np.ndarray:
        ticks = np.asarray(ticks, dtype=float)
        i = np.searchsorted(self.ticks, ticks, side="right") - 1
        return self.secs[i] + (ticks - self.ticks[i]) * self._sec_per_tick[i]

    def to_tick(self, secs) -> np.ndarray:
        secs = np.asarray(secs, dtype=float)
        i = np.searchsorted(self.secs, secs, side="right") - 1
        ticks = self.ticks[i] + (secs - self.secs[i]) / self._sec_per_tick[i]
        return np.rint(ticks).astype(int)

    def bpm_at(self, ticks) -> np.ndarray:
        return self.bpms[np.searchsorted(self.ticks, ticks, side="right") - 1]


@dataclass
class ScoreData:
    resolution: int = 480
    tracks: List[TrackData] = field(default_factory=list)
    tempos: List[Tuple[int, float]] = field(default_factory=list)
    # (tick, numerator, denominator)
    time_signatures: List[Tuple[int, int, int]] = field(default_factory=list)
    # (tick, fifths, "major" | "minor")
    key_signatures: List[Tuple[int, int, str]] = field(default_factory=list)
    # Explicit bar lines (ticks, including the final one). Only for scores.
    bar_lines: Optional[List[int]] = None
    # Silence added before the first note to complete a pickup bar
    pickup: int = 0
    # The lyrics of the tracks without notes, as in many karaoke files: (tick, text)
    lyrics: List[Tuple[int, str]] = field(default_factory=list)
    # Names of places of the piece, such as "Chorus": (tick, text)
    markers: List[Tuple[int, str]] = field(default_factory=list)
    # The signs of repetition of a score. ``musicaiz.io.repeats.unfold`` plays them
    repeats: List[RepeatMark] = field(default_factory=list)

    def __post_init__(self):
        if self.resolution <= 0:
            raise ValueError("The resolution must be a positive number of ticks per quarter.")

    @property
    def end(self) -> int:
        ends = [
            int(t.rows["end_tick"].max()) if t.rows is not None else max(n.end for n in t.notes)
            for t in self.tracks if t.rows is not None or t.notes
        ]
        return max(ends, default=0)

    @property
    def tempo_map(self) -> TempoMap:
        return TempoMap(self.tempos, self.resolution)

    def meters(self) -> List[Tuple[int, int, int]]:
        """Time signatures without repetitions. 4/4 until the first one."""
        by_tick = {0: (4, 4)}
        for tick, num, den in sorted(self.time_signatures, key=lambda t: t[0]):
            by_tick[tick] = (num, den)
        meters: List[Tuple[int, int, int]] = []
        for tick, sig in by_tick.items():
            if not meters or meters[-1][1:] != sig:
                meters.append((tick, *sig))
        return meters

    def bars(self) -> List[Tuple[int, int, int, int]]:
        """Bars as (start, end, numerator, denominator), covering every note."""
        end = self.end
        if end == 0:
            return []
        meters = self.meters()
        bars = []
        if self.bar_lines and len(self.bar_lines) > 1:
            m = 0
            for start, stop in zip(self.bar_lines, self.bar_lines[1:]):
                while m + 1 < len(meters) and meters[m + 1][0] <= start:
                    m += 1
                bars.append((start, stop, *meters[m][1:]))
            return bars
        for i, (tick, num, den) in enumerate(meters):
            length = num * 4 * self.resolution / den
            last = i + 1 == len(meters)
            limit = end if last else min(meters[i + 1][0], end)
            k = 0
            while tick + round(k * length) < limit:
                stop = tick + round((k + 1) * length)
                # a new time signature may cut a bar short
                bars.append((tick + round(k * length), stop if last else min(stop, meters[i + 1][0]), num, den))
                k += 1
        return bars

    def rescale(self, resolution: int) -> "ScoreData":
        """The same music with a different number of ticks per quarter."""
        if resolution == self.resolution:
            return self
        if resolution <= 0:
            raise ValueError("The resolution must be a positive number of ticks per quarter.")
        f = resolution / self.resolution
        tracks = []
        for t in self.tracks:
            notes = []
            for n in t.notes:
                start = round(n.start * f)
                notes.append(replace(n, start=start, end=max(round(n.end * f), start + 1)))
            track = TrackData(
                t.name, t.program, t.is_drum, notes, t.controls, t.pitch_bends, t.lyrics, t.grace_notes, t.slurs, t.directions,
            )
            track.move(lambda tick: round(tick * f))
            tracks.append(track)
        return ScoreData(
            resolution=resolution,
            tracks=tracks,
            tempos=[(round(t * f), b) for t, b in self.tempos],
            time_signatures=[(round(t * f), n, d) for t, n, d in self.time_signatures],
            key_signatures=[(round(t * f), k, m) for t, k, m in self.key_signatures],
            bar_lines=None if self.bar_lines is None else [round(t * f) for t in self.bar_lines],
            pickup=round(self.pickup * f),
            lyrics=[(round(t * f), text) for t, text in self.lyrics],
            markers=[(round(t * f), text) for t, text in self.markers],
            repeats=self.repeats,
        )

    def note_array(self) -> np.ndarray:
        """Every note as a numpy structured array, sorted by start and pitch."""
        rows = [
            (n.start, n.end, 0.0, 0.0, n.pitch, n.velocity, i, t.program, t.is_drum)
            for i, t in enumerate(self.tracks) for n in t.notes
        ]
        notes = np.array(rows, dtype=NOTE_DTYPE)
        tempo_map = self.tempo_map
        notes["start_sec"] = tempo_map.to_sec(notes["start_tick"])
        notes["end_sec"] = tempo_map.to_sec(notes["end_tick"])
        return notes[np.lexsort((notes["pitch"], notes["start_tick"]))]


class BeatMap:
    """Converts ticks into beats, which are the unit of each time signature. The first complete bar starts at 0."""

    def __init__(self, score: "ScoreData"):
        self.ticks, self.beats, self.units = [], [], []
        now = Fraction(0)
        meters = score.meters()
        for i, (tick, _, unit) in enumerate(meters):
            if i:
                now += Fraction(tick - self.ticks[-1], 1) / self.units[-1]
            self.ticks.append(tick)
            self.beats.append(now)
            self.units.append(Fraction(4 * score.resolution, unit))  # ticks of a beat
        first = score.bars()
        # the first complete bar starts at the beat 0
        self.zero = Fraction(0)
        if score.pickup and len(first) > 1:
            self.zero = self._at(first[1][0])

    def _at(self, tick: int) -> Fraction:
        i = max(bisect_right(self.ticks, tick) - 1, 0)
        return self.beats[i] + Fraction(int(tick) - self.ticks[i]) / self.units[i]

    def at(self, tick: int) -> float:
        return float(self._at(tick) - self.zero)


def spell(pitch: int, fifths: int = 0, mode: str = "major") -> Tuple[str, int, int]:
    """Chooses the name of a pitch that fits a key best, as (step, alter, octave)."""
    low = fifths - (2 if mode == "minor" else 3)
    line = low + (pitch * 7 - low) % 12  # position in the line of fifths, C = 0
    step = "FCGDAEB"[(line + 1) % 7]
    alter = (line + 1) // 7
    return step, alter, (pitch - STEPS[step] - alter) // 12 - 1


def key_signature(key: str) -> Tuple[int, str]:
    """Fifths and mode of a key such as C_SHARP_MINOR, at most 7 sharps or flats."""
    if not re.fullmatch(r"[A-G](_SHARP|_FLAT)?_(MAJOR|MINOR)", key):
        raise ValueError(f"Key {key} is not valid. Use a name such as C_MAJOR or F_SHARP_MINOR.")
    tonic, _, mode = key.rpartition("_")
    fifths = {"C": 0, "D": 2, "E": 4, "F": -1, "G": 1, "A": 3, "B": 5}[tonic[0]]
    fifths += 7 * ("SHARP" in tonic) - 7 * ("FLAT" in tonic) - 3 * (mode == "MINOR")
    if abs(fifths) > 7:
        fifths -= 12 if fifths > 0 else -12
    return fifths, mode.lower()
