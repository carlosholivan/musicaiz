import pytest

import musicaiz
from musicaiz.io import NoteEvent, ScoreData, TrackData


def _analyze(chords):
    track = TrackData(notes=[
        NoteEvent(i * 960, (i + 1) * 960, p, 80) for i, chord in enumerate(chords) for p in chord
    ])
    score = ScoreData(480, [track], [(0, 120.0)], [(0, 4, 4)])
    return musicaiz.Musa.from_score(score).harmony()


C, F, G7, G7_B, AM = (48, 64, 67, 72), (53, 65, 69, 72), (43, 65, 71, 74), (47, 62, 65, 67), (45, 64, 69, 72)


def test_major_key():
    got = _analyze([C, F, G7, C, AM, F, G7_B, C])
    assert {c.key for c in got} == {"C major"}
    assert [c.numeral for c in got] == ["I", "IV", "V7", "I", "vi", "IV", "V65", "I"]


@pytest.mark.parametrize("shift, key", [(2, "D major"), (3, "Eb major"), (6, "F# major")])
def test_transposed(shift, key):
    got = _analyze([[p + shift for p in chord] for chord in (C, F, G7, C)])
    assert [(c.key, c.numeral) for c in got] == [(key, n) for n in ("I", "IV", "V7", "I")]


def test_minor_key():
    got = _analyze([(45, 60, 64, 69), (50, 62, 65, 69), (40, 64, 68, 74), (45, 60, 64, 69)])
    assert [c.numeral for c in got] == ["i", "iv", "V7", "i"]
    assert got[0].key == "A minor"


def test_chords_cover_the_piece(fixture_dir):
    musa = musicaiz.load(fixture_dir / "midis" / "midi_changes.mid")
    got = musa.harmony()
    for a, b in zip(got, got[1:]):
        assert a.end_tick == b.start_tick
        assert (a.key, a.numeral) != (b.key, b.numeral)
