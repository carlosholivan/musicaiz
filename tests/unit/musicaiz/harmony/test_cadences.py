import pytest

from musicaiz import Musa
from musicaiz.features.structure import Segment, Segmentation
from musicaiz.harmony import CadenceType, ChordLabel, analyze_harmony, find_cadences
from musicaiz.io import NoteEvent, ScoreData, TrackData


def _piece(*chords):
    """One bar of 4/4 per chord, given as (pitches, key, degree, inversion)."""
    notes = [NoteEvent(1920 * i, 1920 * i + 1920, p) for i, (pitches, *_) in enumerate(chords) for p in pitches]
    musa = Musa.from_score(ScoreData(resolution=480, tracks=[TrackData(notes=notes)]))
    roots = {"I": 0, "ii": 2, "IV": 5, "V": 7, "V7": 7, "vi": 9, "viio": 11}
    labels = [
        ChordLabel(
            start_tick=1920 * i, end_tick=1920 * i + 1920, start_sec=2 * i, end_sec=2 * i + 2, bar=i,
            key=key, numeral=degree, degree=degree, quality="", root=roots[degree], inversion=inversion
        )
        for i, (_, key, degree, inversion) in enumerate(chords)
    ]
    last = len(chords) - 1
    phrase = Segment("phrase", 0, 0, 1920 * (last + 1), 0, 2 * last + 2, 0, last, 0, len(notes) - 1)
    return musa, labels, Segmentation(phrases=[phrase])


C, F, G = (48, 64, 67, 72), (53, 65, 69, 72), (43, 62, 67, 71)
I, IV, V = (C, "C major", "I", 0), (F, "C major", "IV", 0), (G, "C major", "V", 0)


@pytest.mark.parametrize("chords, expected, bar", [
    ([I, IV, V, I], CadenceType.PERFECT, 3),
    # the highest note is not the tonic
    ([I, IV, V, ((48, 60, 64), "C major", "I", 0)], CadenceType.IMPERFECT, 3),
    ([I, IV, V, (C, "C major", "I", 1)], CadenceType.IMPERFECT, 3),
    ([I, IV, ((47, 62, 65), "C major", "viio", 0), I], CadenceType.IMPERFECT, 3),
    ([I, V, I, V], CadenceType.HALF, 3),
    ([I, IV, V, ((45, 64, 72), "C major", "vi", 0)], CadenceType.DECEPTIVE, 3),
    ([I, V, IV, I], CadenceType.PLAGAL, 3),
])
def test_cadence_types(chords, expected, bar):
    cadence, = find_cadences(*_piece(*chords))
    assert (cadence.type, cadence.bar, cadence.key) == (expected, bar, "C major")


def test_without_cadence():
    # V-I at the start of the phrase, and a last chord that is not V
    assert find_cadences(*_piece(V, I, IV, (F, "C major", "ii", 0))) == []
    # V-I between different keys
    assert find_cadences(*_piece(I, IV, (G, "G major", "V", 0), I)) == []


def test_minuet(fixture_dir):
    musa = Musa(fixture_dir.parent.parent / "docs/source/_static/examples/minuet_in_g.musicxml")
    cadences = musa.cadences()
    assert [(c.type, c.bar, c.numerals) for c in cadences] == [
        (CadenceType.HALF, 7, ("I", "V")), (CadenceType.PERFECT, 15, ("V", "I")), (CadenceType.PERFECT, 31, ("V", "I"))
    ]
    assert find_cadences(musa, analyze_harmony(musa), musa.segment()) == cadences
