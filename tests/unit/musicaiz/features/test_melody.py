from pathlib import Path

import musicaiz
from musicaiz.features import find_melody
from musicaiz.io import NoteEvent, ScoreData, TrackData

EXAMPLES = Path(__file__).parents[4] / "docs" / "source" / "_static" / "examples"

SONG = [72, 74, 76, 77, 79, 77, 76, 74, 72, 76, 79, 84, 83, 81, 79, 77]


def _song(shift=0):
    """A melody with an accompaniment of chords under it, in the same track."""
    notes = [NoteEvent(480 * i, 480 * i + 460, p + shift, 95) for i, p in enumerate(SONG * 2)]
    for i in range(len(SONG) * 4):
        for pitch in ((48, 55, 60), (43, 55, 59))[i // 8 % 2]:
            notes.append(NoteEvent(240 * i, 240 * i + 200, pitch + shift, 60))
    track = TrackData(notes=sorted(notes, key=lambda n: (n.start, n.pitch)))
    return musicaiz.Musa.from_score(ScoreData(480, [track], [(0, 100.0)], [(0, 4, 4)]))


def test_melody_over_chords():
    assert [n.pitch for n in _song().melody()] == SONG * 2
    assert [n.pitch for n in _song(3).melody()] == [p + 3 for p in SONG * 2]


def test_one_note_at_a_time():
    musa = musicaiz.load(EXAMPLES / "minuet_in_g.musicxml")
    melody = find_melody(musa)
    assert len(melody) > 50
    assert all(a.start_ticks < b.start_ticks for a, b in zip(melody, melody[1:]))
    assert all(n in musa.notes for n in melody)


def test_empty():
    assert musicaiz.Musa.from_score(ScoreData(480, [], [], [])).melody() == []
