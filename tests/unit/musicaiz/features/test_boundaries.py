import numpy as np
import pytest

import musicaiz
from musicaiz.features.boundaries import (
    BeatGrid, BoundaryModel, beat_limits, best_boundaries, boundary_features, feature_matrix, learned_boundaries,
    regular_boundaries
)
from musicaiz.features._boundary_weights import MODELS
from musicaiz.io import NoteEvent, ScoreData, TrackData

FLAT = BoundaryModel(
    weights=[], length_weights=[], length_bias=0, bias=0, slope=0, intercept=0, deviation=1, strength=0
)


def piece(notes, signature=(4, 4), is_drum=False):
    track = TrackData(notes=[NoteEvent(*n) for n in notes], is_drum=is_drum)
    return musicaiz.Musa.from_score(ScoreData(480, [track], [(0, 120)], [(0, *signature)]))


def melody(pitches, first_beat=0):
    return [((first_beat + i) * 480, (first_beat + i + 1) * 480, int(p)) for i, p in enumerate(pitches)]


@pytest.fixture
def musa(fixture_dir):
    return musicaiz.load(fixture_dir / "midis" / "midi_changes.mid")


def test_best_boundaries_are_the_positive_scores():
    scores = np.full(20, -1.0)
    scores[[5, 12]] = 1
    assert best_boundaries(scores, 4, FLAT) == [5, 12]
    assert best_boundaries(scores, 4, FLAT, fixed=[8]) == [5, 8, 12]


def test_the_usual_length_decides_without_scores():
    model = BoundaryModel(**{**vars(FLAT), "strength": 10, "intercept": np.log(2), "deviation": 0.3})
    assert best_boundaries(np.zeros(32), 4, model) == [8, 16, 24]


def test_repeated_passage():
    rng = np.random.default_rng(0)
    theme, middle = rng.integers(60, 84, 16), rng.integers(60, 84, 20)
    grid = BeatGrid.from_musa(piece(melody([*theme, *middle, *theme, *rng.integers(60, 84, 8)])))
    features = boundary_features(grid)
    assert np.argmax(features["repeat_start_4"]) in (0, 36)
    assert features["repeat_start_4"][36] > 0.5
    assert features["repeat_end_4"][16] > 0.5


def test_silence():
    grid = BeatGrid.from_musa(piece(melody([60] * 8) + melody([60] * 8, first_beat=10)))
    features = boundary_features(grid)
    # the silence is seen from the beat where the notes stop to the one where they come back
    assert np.flatnonzero(features["has_rest"]).tolist() == [8, 9, 10]


def test_weights_match_the_features(musa):
    matrix = feature_matrix(BeatGrid.from_musa(musa))
    assert np.isfinite(matrix).all()
    for model in MODELS.values():
        assert len(model.weights) == len(model.length_weights) == matrix.shape[1]


def test_levels_are_nested(musa):
    found = learned_boundaries(musa)
    assert set(found["section"]) <= set(found["phrase"]) <= set(found["motif"])
    segments = musa.segment()
    assert {s.start_tick for s in segments.sections} <= {s.start_tick for s in segments.phrases}
    assert {s.start_tick for s in segments.phrases} <= {s.start_tick for s in segments.motifs}


def test_short_pieces_have_few_motifs(fixture_dir):
    for number in (2, 3, 4):
        chorale = musicaiz.load(fixture_dir / "datasets" / "jsbchorales" / "train" / f"{number}.mid")
        assert 3 <= len(chorale.segment().motifs) <= len(chorale.bars) / 1.5


@pytest.mark.parametrize("notes, signature", [
    ([(0, 480, 60), (0, 480, 64)], (4, 4)),
    ([(9600, 9700, 60), (9700, 9800, 64)], (4, 4)),
    (melody([60, 62, 64, 65, 67] * 6), (1, 4)),
])
def test_unusual_pieces(notes, signature):
    segments = piece(notes, signature).segment()
    assert segments.sections[0].first_note == 0
    assert segments.motifs[-1].last_note == len(notes) - 1


def test_only_drums():
    assert piece(melody([36, 38] * 16), is_drum=True).segment().sections


def test_methods(musa):
    assert len(musa.segment("gpelt").motifs) > 1
    with pytest.raises(ValueError):
        musa.segment("other")


def test_regular_boundaries_find_the_usual_length():
    weights = {"lengths": np.array([0.4, 0.05, 1.0, 0.5, -0.4, 0.6, 0.5])}
    for bars in (2, 3, 4, 8):
        scores = np.full(4 * bars * 6, -3.0)
        scores[::4 * bars] = 3
        expected = [4 * bars * i for i in range(1, 6)]
        assert regular_boundaries(scores, 0, 4, weights) == expected
        scores[expected[2]] = -1  # one of them is not clear, and it is where the others say
        assert regular_boundaries(scores, 0, 4, weights) == expected
    assert 5 in regular_boundaries(scores, 0, 4, weights, fixed=[5])


def test_beats_after_the_last_bar():
    score = piece(melody([60] * 16))
    ticks, bars = beat_limits(score)
    del score.bars[-2:], score.beats[-8:]
    assert [x.tolist() for x in beat_limits(score)] == [ticks.tolist(), bars.tolist()]
