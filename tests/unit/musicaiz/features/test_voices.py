from pathlib import Path

import numpy as np
import pytest

import musicaiz
from musicaiz._nn import assignment
from musicaiz.features import separate_voices
from musicaiz.features.voices import voice_labels
from musicaiz.io import NoteEvent, ScoreData, TrackData

EXAMPLES = Path(__file__).parents[4] / "docs" / "source" / "_static" / "examples"


def _piece(*voices, together=True):
    """Each voice is a list of (pitch, quarter notes)."""
    tracks = []
    for voice in voices:
        track, tick = TrackData(), 0
        for pitch, length in voice:
            track.notes.append(NoteEvent(tick, tick + int(480 * length), pitch, 80))
            tick += int(480 * length)
        tracks.append(track)
    if together:
        tracks = [TrackData(notes=sorted((n for t in tracks for n in t.notes), key=lambda n: (n.start, n.pitch)))]
    return musicaiz.Musa.from_score(ScoreData(480, tracks, [(0, 120.0)], [(0, 4, 4)]))


UPPER = [(72, 1), (74, 1), (76, .5), (74, .5), (72, 1), (71, 1), (72, 1), (74, 1), (72, 1)]
LOWER = [(48, 2), (50, .5), (52, .5), (53, 1), (55, 2), (52, 1), (48, 1)]


@pytest.mark.parametrize("together", [True, False])
def test_two_voices(together):
    voices = _piece(UPPER, LOWER, together=together).voices()
    assert [[n.pitch for n in voice] for voice in voices] == [[p for p, _ in UPPER], [p for p, _ in LOWER]]


def test_a_voice_has_one_note_at_a_time():
    musa = musicaiz.load(EXAMPLES / "minuet_in_g.musicxml")
    voices = separate_voices(musa)
    assert sum(len(v) for v in voices) == len(musa.notes)
    for voice in voices:
        assert all(a.start_ticks < b.start_ticks for a, b in zip(voice, voice[1:]))


def test_transposed_and_empty():
    notes = np.array([(i / 2, i / 2 + 0.5, 60 + p) for i in range(12) for p in (0, 7, 12 + i % 3)], dtype=float)
    higher = notes + [0, 0, 5]
    assert voice_labels(notes).tolist() == voice_labels(higher).tolist()
    assert musicaiz.Musa.from_score(ScoreData(480, [], [], [])).voices() == []


def test_drums_are_ignored():
    drums = TrackData("Drums", 0, True, [NoteEvent(0, 100, 36, 80)])
    piano = TrackData(notes=[NoteEvent(0, 480, 60, 80)])
    voices = musicaiz.Musa.from_score(ScoreData(480, [drums, piano], [], [])).voices()
    assert [[n.pitch for n in v] for v in voices] == [[60]]


def test_assignment():
    cost = np.array([[4, 1, 3, 9], [2, 0, 5, 9], [3, 2, 2, 9]], dtype=float)
    assert list(assignment(cost)) == [1, 0, 2]
