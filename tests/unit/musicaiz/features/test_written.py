"""The names of the notes, the tonal tension and the table of features."""

from pathlib import Path

import numpy as np
import pytest

import musicaiz
from musicaiz.features import estimate_spelling
from musicaiz.features.note_features import NOTE_FEATURES_DTYPE
from musicaiz.io import Direction, NoteEvent, ScoreData, Slur, TrackData

MINUET = Path(__file__).parents[3] / "fixtures" / "scores" / "minuet.musicxml"


def _scale(tonic, minor=False):
    steps = [0, 2, 3, 5, 7, 8, 11, 12] if minor else [0, 2, 4, 5, 7, 9, 11, 12]
    return [tonic + s for s in steps]


@pytest.mark.parametrize("pitches, expected", [
    (_scale(61), "D-1 E-1 F0 G-1 A-1 B-1 C0 D-1"),
    (_scale(64), "E0 F1 G1 A0 B0 C1 D1 E0"),
    (_scale(60, True), "C0 D0 E-1 F0 G0 A-1 B0 C0"),
    ([], ""),
])
def test_spelling(pitches, expected):
    names = estimate_spelling(pitches * 3)
    assert " ".join(f"{step}{alter}" for step, alter, _ in names[:8]) == expected
    for pitch, (step, alter, octave) in zip(pitches, names):
        assert 12 * (octave + 1) + "C D EF G A B".index(step) + alter == pitch


def test_spell(tmp_path):
    score = musicaiz.load(MINUET)
    score.save(tmp_path / "x.mid")
    spelled = musicaiz.load(tmp_path / "x.mid").spell()
    names = [sorted((round(n.start_sec, 3), n.pitch, n.pitch_name) for n in s.notes) for s in (score, spelled)]
    assert [(a, b) for a, b in zip(*names) if a != b] == [((3.333, 53, "E#3"), (3.333, 53, "F3"))]


def test_tension():
    tension = musicaiz.load(MINUET).tension()
    assert (np.diff(tension["start_tick"]) > 0).all()
    assert tension["momentum"][0] == 0
    assert min(tension[name].min() for name in ("diameter", "momentum", "strain")) >= 0


def test_tension_of_chords():
    def score(*chords):
        track = TrackData(notes=[NoteEvent(480 * i, 480 * i + 480, p, spelling=s) for i, c in enumerate(chords) for p, s in c])
        return musicaiz.Musa.from_score(ScoreData(480, [track], key_signatures=[(0, 0, "major")]))

    c, e, g = (60, ("C", 0, 4)), (64, ("E", 0, 4)), (67, ("G", 0, 4))
    flats = [(61, ("D", -1, 4)), (65, ("F", 0, 4)), (68, ("A", -1, 4))]
    result = score([c, e, g], [c, e, g], flats).tension(window=0.5)
    assert result["momentum"][1] == pytest.approx(0)
    assert result["momentum"][2] > 0.1
    assert result["strain"][2] > result["strain"][0]
    assert score([c, (72, ("B", 1, 4))]).tension()["diameter"][0] == pytest.approx(1)


def test_tension_without_notes():
    assert len(musicaiz.Musa.from_score(ScoreData(480, [TrackData()])).tension()) == 0


def test_note_features():
    notes = [
        NoteEvent(0, 480, 60, 80, ("C", 0, 4), ("staccato",), (), "", "1", 1),
        NoteEvent(480, 960, 61, 80, ("B", 2, 3), (), ("turn",), "", "1", 1),
        NoteEvent(960, 1920, 64, 80, ("E", 0, 4), ("strong-accent",), (), "", "1", 1),
        NoteEvent(480, 960, 40, 80, ("E", 0, 2), (), (), "", "2", 2),
    ]
    track = TrackData(notes=notes, slurs=[Slur(0, 480, 60, 61)])
    track.directions = [Direction(480, "dynamics", "f"), Direction(480, "crescendo", end_tick=960)]
    score = musicaiz.Musa.from_score(ScoreData(480, [track], time_signatures=[(0, 3, 4)]))
    table = score.note_features()
    assert table.dtype == NOTE_FEATURES_DTYPE and len(table) == 4
    table = table[np.lexsort((table["pitch"], table["start_tick"]))]
    assert table["slur"].tolist() == [True, False, True, False]
    assert table["loudness"].tolist() == [0, 96, 96, 96]
    assert table["hairpin"].tolist() == [0, 1, 1, 0]
    assert table["staccato"].tolist() == [True, False, False, False]
    assert table["accent"].tolist() == [False, False, False, True]
    assert (table["step"][2], table["alter"][2], table["octave"][2]) == ("B", 2, 3)
    assert table["bar"].tolist() == [0, 0, 0, 0] and table["beat_in_bar"].tolist() == [0, 1, 1, 2]
    assert table["downbeat"].tolist() == [True, False, False, False]


def test_note_features_of_a_midi_file(tmp_path):
    musicaiz.load(MINUET).save(tmp_path / "x.mid")
    table = musicaiz.load(tmp_path / "x.mid").note_features()
    assert not table["slur"].any() and table["staff"].max() == 0
