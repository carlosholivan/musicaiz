from pathlib import Path

import pytest

import musicaiz
from musicaiz.features import find_motifs
from musicaiz.features.motifs import _name
from musicaiz.io import NoteEvent, ScoreData, TrackData

EXAMPLES = Path(__file__).parents[4] / "docs" / "source" / "_static" / "examples"
MOTIF = [(67, .5), (67, .25), (71, .25), (74, 1), (72, .5), (69, 1.5)]


def _place(theme, start, interval=0, inverted=False):
    notes, first = [], theme[0][0]
    for pitch, length in theme:
        pitch = 2 * first - pitch if inverted else pitch
        notes.append(NoteEvent(int(start * 480), int((start + length) * 480), pitch + interval, 80))
        start += length
    return notes


def _piece(*tracks):
    return musicaiz.Musa.from_score(ScoreData(
        480, [TrackData(notes=sorted(t, key=lambda n: (n.start, n.pitch))) for t in tracks], [(0, 100.0)], [(0, 4, 4)]))


def _free(start, pitches=(60, 64, 62, 65)):
    return [NoteEvent(int((start + i) * 480), int((start + i + 1) * 480), p, 80) for i, p in enumerate(pitches)]


VARIED = [*MOTIF[:3], (79, 1), *MOTIF[4:]]


def _example():
    upper = (_place(MOTIF, 0) + _free(4) + _place(MOTIF, 8, 5) + _free(12, (72, 65, 70, 64)) + _place(VARIED, 16)
             + _place(MOTIF, 24, 12, inverted=True) + _place(MOTIF, 28))
    lower = _free(0, (43, 50, 48, 41)) + _place(MOTIF, 20, -24)
    return upper, lower


@pytest.mark.parametrize("together", [False, True])
def test_a_motif_and_its_occurrences(together):
    upper, lower = _example()
    motif = _piece(upper + lower).motifs()[0] if together else _piece(upper, lower).motifs()[0]
    assert motif.name == "a" and len(motif) == 5
    assert [n.pitch for n in motif.notes] == [p for p, _ in MOTIF]
    assert [(o.form, o.start_bar, o.interval) for o in motif.occurrences] == [
        ("same", 0, 0), ("transposed", 2, 5), ("varied", 4, 0), ("transposed", 5, -24), ("same", 7, 0),
    ]
    assert [(o.form, o.start_bar) for o in motif.inverted] == [("inverted", 6)]
    assert motif.occurrences[1].likeness == 1 > motif.occurrences[2].likeness


def test_number_of_motifs():
    musa = musicaiz.load(EXAMPLES / "minuet_in_g.musicxml")
    motifs = musa.motifs()
    assert [m.name for m in motifs] == list("abcdefghij")[:len(motifs)] and len(motifs) > 2
    first = musa.motifs(number=1)
    assert len(first) == 1 and [o.start_tick for o in first[0].occurrences] == [o.start_tick for o in motifs[0].occurrences]
    # the five notes that go up in the first bar
    assert [n.pitch for n in first[0].notes] == [67, 69, 71, 72, 74]
    assert {0, 2, 8, 10} <= {o.start_bar for o in first[0].occurrences}
    with pytest.raises(ValueError, match="number"):
        find_motifs(musa, 0)


def test_pieces_without_motifs():
    assert _piece().motifs() == []
    assert _piece(_free(0)).motifs() == []
    drums = musicaiz.Musa.from_score(ScoreData(
        480, [TrackData(notes=_free(0) * 1 + _free(4) + _free(8), is_drum=True)], [(0, 100.0)], [(0, 4, 4)]))
    assert drums.motifs() == []


def test_names():
    assert [_name(k) for k in (0, 25, 26, 27, 52, 702)] == ["a", "z", "aa", "ab", "ba", "aaa"]


def test_plot(tmp_path):
    pytest.importorskip("matplotlib")
    musa = _piece(*_example())
    text = musa.plot(tmp_path / "motifs.svg", motifs=1, segments=False, harmony=False).read_text()
    assert "#257de0" in text and "#f47230" not in text
    with pytest.raises(ValueError, match="Choose"):
        musa.plot(tmp_path / "motifs.png", motifs=True, fugue=True)
    with pytest.raises(ValueError, match="motifs"):
        musa.plot(tmp_path / "motifs.html", motifs=True)
