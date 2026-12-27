"""What a score says about each note, as the columns of a table that a model or pandas can read."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from typing import TYPE_CHECKING, Dict, Tuple

import numpy as np

from musicaiz.io.score_data import BeatMap

if TYPE_CHECKING:
    from musicaiz.loaders import Musa

NOTE_FEATURES_DTYPE = np.dtype([
    ("start_tick", "i8"), ("end_tick", "i8"), ("start_sec", "f8"), ("end_sec", "f8"),
    ("start_beat", "f8"), ("beats", "f8"), ("bar", "i4"), ("beat_in_bar", "f8"), ("downbeat", "?"),
    ("pitch", "i2"), ("step", "U1"), ("alter", "i1"), ("octave", "i1"),
    ("velocity", "i2"), ("instrument", "i4"), ("staff", "i2"), ("voice", "U8"),
    ("staccato", "?"), ("accent", "?"), ("tenuto", "?"), ("fermata", "?"), ("arpeggio", "?"), ("ornament", "?"),
    ("slur", "?"), ("loudness", "i2"), ("hairpin", "i1"), ("grace_notes", "i2"),
])
# the velocities that MuseScore plays
_LOUDNESS = {"ppp": 16, "pp": 33, "p": 49, "mp": 64, "mf": 80, "f": 96, "ff": 112, "fff": 126}
_SAME = {"accent": ("accent", "strong-accent"), "staccato": ("staccato", "staccatissimo", "spiccato")}


def note_features(musa: Musa) -> np.ndarray:
    """
    What the score says about each note.

    Parameters
    ----------

    musa: Musa

    Returns
    -------

    table: np.ndarray
        A structured array with a row for each note, in the order of ``musa.notes``. ``pandas.DataFrame(table)`` turns
        it into a data frame. Besides the obvious columns:

        - ``start_beat``: 0 is the first complete bar, and the unit is the one of the time signature.
        - ``beat_in_bar``: from 0.
        - ``slur``: the note is under a slur of its voice.
        - ``loudness``: the last dynamics (``p`` is 49 and ``f`` is 96), and 0 before the first ones.
        - ``hairpin``: 1 in a crescendo and -1 in a diminuendo.
        - ``grace_notes``: how many are before the note.
        - ``staff`` is 0, and ``voice`` is empty, if the file does not have them.

    Examples
    --------

    >>> import musicaiz
    >>> table = musicaiz.load("sonata.musicxml").note_features()
    >>> table["beats"][table["staccato"]].mean()  # how long the staccato notes are written
    """
    score = musa.to_score()
    beats, bars = BeatMap(score), score.bars()
    starts = [b[0] for b in bars]
    table = np.zeros(len(musa.notes), dtype=NOTE_FEATURES_DTYPE)
    signs = {key: value for i in musa.instruments for key, value in _written_over(i).items()}
    for row, note in zip(table, musa.notes):
        start, end = int(note.start_ticks), int(note.end_ticks)
        bar = max(bisect_right(starts, start) - 1, 0)
        at = beats.at(start)
        inside = at - beats.at(starts[bar])
        if bar == 0 and score.pickup and len(bars) > 1:  # it is the end of a bar
            inside = bars[0][2] + at
        row["start_tick"], row["end_tick"], row["start_sec"], row["end_sec"] = start, end, note.start_sec, note.end_sec
        row["start_beat"], row["beats"] = at, beats.at(end) - at
        row["bar"], row["beat_in_bar"], row["downbeat"] = bar, inside, abs(inside) < 1e-9
        letter, alter = note.note_name[0], {"#": 1, "b": -1}.get(note.note_name[1:], 0)
        row["step"], row["alter"], row["octave"] = note._spelling or (letter, alter, int(note.octave))
        row["pitch"], row["velocity"], row["instrument"] = note.pitch, note.velocity, note.instrument_idx or 0
        row["staff"], row["voice"] = note.staff or 0, note.voice or ""
        for name in ("staccato", "accent", "tenuto", "fermata"):
            row[name] = any(sign in note.articulations for sign in _SAME.get(name, (name,)))
        row["arpeggio"], row["ornament"] = "arpeggiate" in note.articulations, bool(note.ornaments)
        row["slur"], row["loudness"], row["hairpin"], row["grace_notes"] = signs.get(id(note), (False, 0, 0, 0))
    return table


def _written_over(instrument) -> Dict[int, Tuple[bool, int, int, int]]:
    """Slur, loudness, hairpin and grace notes of each note of an instrument, by its id."""
    notes = sorted(instrument.notes, key=lambda n: n.start_ticks)
    starts = [n.start_ticks for n in notes]
    voices = {(n.start_ticks, n.pitch): (n.voice, n.staff) for n in notes}
    slurred, hairpins, graces = set(), {}, {}
    for slur in instrument.slurs:
        voice = voices.get((slur.start_tick, slur.pitch)) or voices.get((slur.end_tick, slur.end_pitch))
        for note in notes[bisect_left(starts, slur.start_tick):bisect_right(starts, slur.end_tick)]:
            if voice is None or voice[0] == note.voice:
                slurred.add(id(note))
    for mark in instrument.directions:
        if mark.kind in ("crescendo", "diminuendo") and mark.end_tick is not None:
            for note in notes[bisect_left(starts, mark.tick):bisect_left(starts, mark.end_tick)]:
                hairpins[id(note)] = 1 if mark.kind == "crescendo" else -1
    for grace in instrument.grace_notes:
        key = grace.tick, grace.voice
        graces[key] = graces.get(key, 0) + 1
    marks = sorted(
        (d.tick, _LOUDNESS[d.text]) for d in instrument.directions if d.kind == "dynamics" and d.text in _LOUDNESS)
    result = {}
    for note in notes:
        last = bisect_right(marks, (note.start_ticks, 128)) - 1
        result[id(note)] = (
            id(note) in slurred, marks[last][1] if last >= 0 else 0, hairpins.get(id(note), 0),
            graces.get((note.start_ticks, note.voice or "1"), 0),
        )
    return result
