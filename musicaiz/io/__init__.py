"""
Input and output
================

Readers and writers of symbolic music formats. MIDI, MusicXML, MEI and Humdrum
(``**kern``) need no third-party packages. All of them share the tick-based ``ScoreData`` container.

.. autosummary::
    :toctree: generated/

    read_score
    read_notes
    ScoreData
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np

from .midi import dump_midi, parse_midi, read_midi, read_midi_notes, write_midi
from .abc import read_abc, write_abc
from .kern import read_kern, write_kern
from .mei import read_mei, write_mei
from .musicxml import read_musicxml, write_musicxml
from .repeats import RepeatMark
from .score_data import NOTE_DTYPE, Direction, GraceNote, NoteEvent, ScoreData, Slur, TempoMap, TrackData

MIDI_EXTENSIONS = (".mid", ".midi")
MUSICXML_EXTENSIONS = (".musicxml", ".mxl", ".xml")
ABC_EXTENSIONS = (".abc",)
MEI_EXTENSIONS = (".mei",)
KERN_EXTENSIONS = (".krn", ".kern")
EXTENSIONS = MIDI_EXTENSIONS + MUSICXML_EXTENSIONS + ABC_EXTENSIONS + MEI_EXTENSIONS + KERN_EXTENSIONS


def read_score(file: Union[str, Path]) -> ScoreData:
    """Reads a file, choosing the format by its extension."""
    path = Path(file)
    extension = path.suffix.lower()
    if extension in MIDI_EXTENSIONS:
        return read_midi(path)
    if extension in MUSICXML_EXTENSIONS:
        return read_musicxml(path)
    if extension in ABC_EXTENSIONS:
        return read_abc(path)
    if extension in MEI_EXTENSIONS:
        return read_mei(path)
    if extension in KERN_EXTENSIONS:
        return read_kern(path)
    raise ValueError(
        f"Input file extension is not valid: '{extension}'. Supported: {', '.join(EXTENSIONS)}"
    )


def read_notes(file: Union[str, Path]) -> np.ndarray:
    """Reads only the notes of a file, as a numpy structured array.

    This is the fastest way of getting music in: it does not build bars,
    beats nor ``Note`` objects.
    """
    if str(file)[-5:].lower().endswith(MIDI_EXTENSIONS):
        return read_midi_notes(file)
    return read_score(file).note_array()


__all__ = [
    "ABC_EXTENSIONS", "EXTENSIONS", "KERN_EXTENSIONS", "MEI_EXTENSIONS", "MIDI_EXTENSIONS", "MUSICXML_EXTENSIONS", "NOTE_DTYPE",
    "Direction", "GraceNote", "NoteEvent", "RepeatMark", "ScoreData", "Slur", "TempoMap", "TrackData",
    "dump_midi", "parse_midi", "read_abc", "read_kern", "read_mei", "read_midi", "read_musicxml", "read_notes", "read_score",
    "write_abc", "write_kern", "write_mei", "write_midi", "write_musicxml",
]
