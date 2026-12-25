import pytest

import musicaiz as mz
from musicaiz.io import NoteEvent, ScoreData, TrackData
from musicaiz.tokenizers import OctupleTokenizer


def _notes(musa, *keys):
    return sorted([getattr(n, k) for k in keys] for n in musa.notes)


@pytest.fixture
def musa():
    # an empty bar, drums, and changes of time signature and tempo
    return mz.Musa.from_score(ScoreData(
        resolution=96,
        tracks=[
            TrackData(program=5, notes=[NoteEvent(0, 90, 60, 80), NoteEvent(900, 960, 64, 70)]),
            TrackData(is_drum=True, notes=[NoteEvent(48, 72, 36, 100)]),
        ],
        tempos=[(0, 100), (900, 60)],
        time_signatures=[(0, 4, 4), (768, 3, 4)],
    ))


def test_OctupleTokenizer(musa):
    tokens = musa.tokenize("octuple")
    assert tokens.split()[:16] == [
        "BAR=0", "POSITION=0", "INST=5", "PITCH=60", "DURATION=15", "VELOCITY=80", "TIME_SIG=4/4", "TEMPO=100",
        "BAR=0", "POSITION=8", "INST=128", "PITCH=36", "DURATION=4", "VELOCITY=100", "TIME_SIG=4/4", "TEMPO=100",
    ]
    got = OctupleTokenizer.tokens_to_musa(tokens)
    keys = ("start_ticks", "end_ticks", "pitch", "velocity", "is_drum", "bar_idx", "bpm")
    assert _notes(got, *keys) == _notes(musa, *keys)
    assert got.bars[-1].time_sig.time_sig == "3/4"
    # a group that is not complete is ignored
    assert len(OctupleTokenizer.tokens_to_musa(tokens.split()[:-1]).notes) == 2
    analytics = OctupleTokenizer.get_tokens_analytics(tokens)
    assert (analytics["total_notes"], analytics["total_bars"], analytics["total_instruments"]) == (3, 2, 2)


def test_OctupleTokenizer_files(fixture_dir):
    for name in ("midi_data.mid", "midi_changes.mid"):
        musa = mz.load(fixture_dir / "midis" / name)
        got = OctupleTokenizer.tokens_to_musa(musa.tokenize("octuple"), resolution=musa.resolution)
        # the times are rounded to the closest sixty-fourth
        keys = ("pitch", "velocity", "instrument_prog", "bar_idx")
        assert _notes(got, *keys) == _notes(musa, *keys)
        starts = zip(_notes(got, "start_ticks"), _notes(musa, "start_ticks"))
        assert all(abs(a - b) <= musa.resolution / 32 for (a,), (b,) in starts)


def test_OctupleTokenizer_options(musa):
    assert musa.tokenize("octuple", num_programs=[5]).count("PITCH") == 2
    with pytest.raises(ValueError):
        musa.tokenize("octuple", sub_beat="QUARTER")
