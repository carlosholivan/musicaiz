from pathlib import Path

import pytest

import musicaiz
from musicaiz import _nn
from musicaiz.benchmarks import _comparable, _from_label
from musicaiz.harmony.analysis import QUALITIES, ChordLabel, Parameters, _figure, analyze_harmony
from musicaiz.harmony.learned import _degree_name
from musicaiz.io import NoteEvent, ScoreData, TrackData


def _piece(chords):
    track = TrackData(notes=[
        NoteEvent(i * 960, (i + 1) * 960, p, 80) for i, chord in enumerate(chords) for p in chord
    ])
    score = ScoreData(480, [track], [(0, 120.0)], [(0, 4, 4)])
    return musicaiz.Musa.from_score(score)


def _analyze(chords, method="rules"):
    return _piece(chords).harmony(method)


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


@pytest.fixture
def noncommercial(monkeypatch, tmp_path):
    """Its weights come from the file of the repository."""
    file = Path(__file__).parents[4] / "noncommercial_weights" / "harmony-1.npz"
    monkeypatch.setenv("MUSICAIZ_CACHE", str(tmp_path))
    address, sha256, note = _nn.DOWNLOADS["harmony-noncommercial"]
    assert address.endswith("/main/noncommercial_weights/" + file.name)

    def publish(sha256=sha256):
        monkeypatch.setitem(_nn.DOWNLOADS, "harmony-noncommercial", (file.as_uri(), sha256, note))

    _nn.load_weights.cache_clear()
    publish()
    yield publish
    _nn.load_weights.cache_clear()


def test_noncommercial_weights_are_downloaded_once(noncommercial, tmp_path, caplog):
    chords = [C, F, G7, C, AM, F, G7_B, C] * 2
    assert {c.key for c in _analyze(chords, "noncommercial")} == {"C major"}
    assert "cannot be used commercially" in caplog.text
    assert len(list((tmp_path / "weights").iterdir())) == 1
    caplog.clear()
    _nn.load_weights.cache_clear()
    _analyze(chords, "noncommercial")
    assert not caplog.text


def test_wrong_noncommercial_weights_are_rejected(noncommercial, tmp_path):
    noncommercial("0" * 64)
    with pytest.raises(ValueError, match="not the expected one"):
        _analyze([C, F], "noncommercial")
    assert not (tmp_path / "weights").exists()


SHIFTS = [0, 2, 6, -5]


@pytest.mark.parametrize("shift", SHIFTS)
def test_learned_method(shift):
    """Half a minute of simple harmony, in some keys."""
    names = {0: "C major", 2: "D major", 6: "F# major", -5: "G major"}
    chords = [C, F, G7, C, AM, F, G7_B, C]
    got = _analyze([[p + shift for p in chord] for chord in chords * 2], "learned")
    assert {c.key for c in got} == {names[shift]}
    assert got[-1].numeral == "I" and got[-2].numeral == "V65"


def test_learned_method_covers_the_piece():
    got = _analyze([C, F, G7, C], "learned")
    assert got[0].start_tick == 0 and got[-1].end_tick == 4 * 960
    for a, b in zip(got, got[1:]):
        assert a.end_tick == b.start_tick


def test_methods():
    piece = _piece([C, F, G7, C])
    assert piece.harmony("rules") == analyze_harmony(piece, Parameters())
    with pytest.raises(ValueError, match="rules"):
        piece.harmony("other")


@pytest.mark.parametrize("mode", ["major", "minor"])
def test_every_chord_of_the_network_has_a_name(mode):
    names = {}
    for interval in range(12):
        for quality in QUALITIES:
            name = _degree_name(mode, interval, quality)
            assert names.setdefault((name, quality), interval) == interval
            assert _figure(name, quality, 1)
            # and it can be written with the notation of BPS-FH
            label = ChordLabel(0, 480, 0.0, 0.5, 0, f"C {mode}", "", name, quality, interval, 0)
            _comparable(_from_label(label, 0.0, 1.0))
    assert _degree_name(mode, 7, "D7") == "V7"
    assert _degree_name("major", 11, "D7") == "V7/iii"
    assert _degree_name("minor", 3, "a6") == "Ger6/V"
