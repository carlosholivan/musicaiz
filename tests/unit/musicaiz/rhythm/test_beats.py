from pathlib import Path

import numpy as np
import pytest

import musicaiz
from musicaiz import Musa
from musicaiz.io import NoteEvent, ScoreData, TrackData
from musicaiz.rhythm import BeatTrack, align, detect_beats, is_aligned
from musicaiz.rhythm.beats import quantize_onsets

EXAMPLES = Path(__file__).parents[4] / "docs" / "source" / "_static" / "examples"


def _performance(score, period=0.55, change=0.06, precision=0.008, seed=0):
    """The score with a tempo that changes, written at 120 bpm as when somebody records it. And its real beats."""
    random = np.random.default_rng(seed)
    n_beats = int(max(n.end_ticks for n in score.notes) / score.resolution) + 2
    periods = period * np.exp(change * np.sin(np.arange(n_beats) / 3))
    beats = np.r_[0, np.cumsum(periods)] + 0.5
    track = TrackData()
    for n in score.notes:
        start, end = np.interp([n.start_ticks / score.resolution, n.end_ticks / score.resolution],
                               np.arange(len(beats)), beats)
        start += random.normal(0, precision)
        track.notes.append(NoteEvent(round(960 * start), round(960 * max(end, start + 0.05)), n.pitch, n.velocity))
    track.notes.sort(key=lambda n: (n.start, n.pitch))
    return musicaiz.Musa.from_score(ScoreData(480, [track], [(0, 120.0)], [(0, 4, 4)])), beats


@pytest.fixture
def minuet():
    return musicaiz.load(EXAMPLES / "minuet_in_g.musicxml")


def _places(musa):
    return [(n.start_ticks / musa.resolution, n.pitch) for n in musa.notes]


def test_detect_beats(minuet):
    performance, beats = _performance(minuet)
    found = performance.detect_beats()
    beats = beats[:-2]
    assert np.mean(abs(found.times[:, None] - beats).min(0) < 0.07) > 0.95
    assert set(found.beats_per_bar) == {3}
    assert len(found) == len(found.positions) == pytest.approx(len(beats), abs=2)
    assert found.tempo == pytest.approx(60 / 0.55, rel=0.08)
    assert np.array_equal(found.downbeats, found.times[found.positions == 0])


def test_align_recovers_the_score(minuet):
    performance, beats = _performance(minuet)
    positions = np.arange(len(beats)) % 3
    aligned = align(performance, BeatTrack(beats, positions, np.full(len(beats), 3)))
    assert aligned.bars[0].time_sig.time_sig == "3/4"
    # there is half a second of silence before the first note, so there is a bar more
    expected = sorted((place + 3, pitch) for place, pitch in _places(minuet))
    same = set(expected) & set(_places(aligned))
    assert len(same) > 0.97 * len(expected)
    # and the seconds are the ones of the performance
    a, b = (sorted((n.pitch, n.start_sec) for n in m.notes) for m in (aligned, performance))
    assert np.allclose([x[1] for x in a], [x[1] for x in b], atol=0.05)


def test_align_then_analyze(minuet):
    performance, _ = _performance(minuet)
    before = [n.start_ticks for n in performance.notes]
    with pytest.warns(UserWarning, match="align"):
        performance.harmony()
    aligned = performance.align()
    assert [n.start_ticks for n in performance.notes] == before
    assert is_aligned(aligned) and is_aligned(minuet) and not is_aligned(performance)
    assert aligned.harmony()[0].key == "G major"
    assert len(aligned.segment().phrases) > 1


def test_triplets_become_compound_metre():
    beats = np.arange(17) * 0.6
    notes = [NoteEvent(round(960 * t), round(960 * (t + 0.15)), 60 + i % 5, 80)
             for i, t in enumerate(np.arange(48) * 0.2)]
    musa = musicaiz.Musa.from_score(ScoreData(480, [TrackData(notes=notes)], [(0, 120.0)], [(0, 4, 4)]))
    aligned = align(musa, BeatTrack(beats, np.arange(17) % 2, np.full(17, 2)))
    assert aligned.bars[0].time_sig.time_sig == "6/8"
    assert np.diff([n.start_ticks for n in aligned.notes]).tolist() == [aligned.resolution // 2] * 47


def test_quantize_onsets():
    places, divisions = quantize_onsets(np.array([0.02, 0.49, 1.0, 1.35, 1.66, 2.01]), np.array([0.5, 0.5, 0.5]))
    assert np.allclose(places, [0, 0.5, 1, 4 / 3, 5 / 3, 2])
    assert divisions.tolist() == [2, 3, 1]


def test_short_and_empty():
    empty = musicaiz.Musa.from_score(ScoreData(480, [], [], []))
    assert len(detect_beats(empty)) == 0
    one = musicaiz.Musa.from_score(ScoreData(480, [TrackData(notes=[NoteEvent(100, 500, 60, 80)])], [], []))
    assert [n.pitch for n in one.align().notes] == [60]


def test_align_keeps_the_pedals():
    rng = np.random.default_rng(1)
    track, now = TrackData(), 1.0
    for i in range(64):
        start = round(now * 960)
        track.notes.append(NoteEvent(start, start + 300, 60 + i % 12, 80 if i % 4 else 100))
        track.controls += [(start + 40, 64, 0), (start + 80, 64, 127)]
        now += 0.5 + rng.normal(0, 0.01)
    played = Musa.from_score(ScoreData(480, [track], [(0, 120.0)]))
    seconds = [
        m.to_score().tempo_map.to_sec([start for start, _ in m.instruments[0].pedals]) for m in (played, played.align())]
    assert len(seconds[0]) == 63
    assert np.abs(seconds[0] - seconds[1]).max() < 0.005
