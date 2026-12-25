import pytest

import musicaiz as mz
from musicaiz.io import NoteEvent, ScoreData, TrackData
from musicaiz.tokenizers import MusicTransformerTokenizer


def _musa(notes, **track):
    # at 120 bpm, 960 ticks are a second
    return mz.Musa.from_score(ScoreData(resolution=480, tracks=[TrackData(notes=notes, **track)]))


def test_MusicTransformerTokenizer():
    # the example of the figure 7 of the paper, with a time over a second at the end
    musa = _musa([
        NoteEvent(0, 1920, 60, 80), NoteEvent(480, 1920, 64, 80), NoteEvent(960, 1920, 67, 80),
        NoteEvent(2400, 3840, 65, 100),
    ])
    tokens = musa.tokenize("music_transformer")
    assert tokens.split() == [
        "VELOCITY=20", "NOTE_ON=60", "TIME_SHIFT=50", "NOTE_ON=64", "TIME_SHIFT=50", "NOTE_ON=67",
        "TIME_SHIFT=100", "NOTE_OFF=60", "NOTE_OFF=64", "NOTE_OFF=67",
        "TIME_SHIFT=50", "VELOCITY=25", "NOTE_ON=65", "TIME_SHIFT=100", "TIME_SHIFT=50", "NOTE_OFF=65",
    ]
    assert "VELOCITY" not in musa.tokenize("music_transformer", velocity=False)

    got = MusicTransformerTokenizer.tokens_to_musa(tokens)
    assert [(n.pitch, n.start_sec, n.end_sec) for n in got.notes] == [
        (60, 0, 2), (64, 0.5, 2), (67, 1, 2), (65, 2.5, 4),
    ]
    # the center of each group of 4 velocities
    assert [n.velocity for n in got.notes] == [82, 82, 82, 102]
    assert MusicTransformerTokenizer.get_tokens_analytics(tokens)["total_notes"] == 4


def test_MusicTransformerTokenizer_file(fixture_dir):
    path = "maestro/maestro-v2.0.0/2018/MIDI-Unprocessed_Chamber3_MID--AUDIO_10_R3_2018_wav--1.midi"
    musa = mz.load(fixture_dir / "datasets" / path)
    got = MusicTransformerTokenizer.tokens_to_musa(musa.tokenize("music_transformer"))
    assert len(got.notes) == len(musa.notes)
    starts = zip(sorted(n.start_sec for n in got.notes), sorted(n.start_sec for n in musa.notes))
    assert max(abs(a - b) for a, b in starts) < 0.0051


def test_MusicTransformerTokenizer_edge_cases():
    # a note without its end, and an end without its note
    got = MusicTransformerTokenizer.tokens_to_musa("NOTE_OFF=50 NOTE_ON=60 TIME_SHIFT=100", program=3)
    assert [(n.pitch, n.end_sec, n.instrument_prog) for n in got.notes] == [(60, 1, 3)]
    drums = _musa([NoteEvent(0, 480, 36)], is_drum=True)
    assert drums.tokenize("music_transformer") == ""
    assert len(MusicTransformerTokenizer.tokens_to_musa("").notes) == 0


@pytest.mark.parametrize("pitches", [[60, 60]])
def test_MusicTransformerTokenizer_repeated_note(pitches):
    # the first one ends when the second one starts
    musa = _musa([NoteEvent(i * 480, (i + 1) * 480, p) for i, p in enumerate(pitches)])
    got = MusicTransformerTokenizer.tokens_to_musa(musa.tokenize("music_transformer"))
    assert [(n.start_sec, n.end_sec) for n in got.notes] == [(0, 0.5), (0.5, 1)]
