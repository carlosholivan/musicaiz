import numpy as np
import pytest


from musicaiz import Musa
from musicaiz.io import NoteEvent, ScoreData, TrackData
from musicaiz.rhythm import TimeSignature
from musicaiz.structure import (
    Note,
)
from musicaiz.features import (
    get_ioi,
    get_start_sec,
    get_labeled_beat_vector,
    _delete_duplicates,
    _split_labeled_beat_vector,
    compute_all_rmss,
    compute_rhythm_self_similarity_matrix,
    get_syncopations,
    metrical_weights,
    predict_time_sig_numerator,
    syncopation_per_bar,
)


def test_get_start_sec():
    notes = [
        Note(pitch=55, start=15.25, end=15.32, velocity=127),
        Note(pitch=79, start=16.75, end=16.78, velocity=127),
        Note(pitch=74, start=18.75, end=18.78, velocity=127),
        Note(pitch=55, start=18.77, end=18.79, velocity=127),
    ]

    expected = [15.25, 16.75, 18.75, 18.77]

    got = get_start_sec(notes)
    assert set(got) == set(expected)


def test_delete_duplicates():
    all_note_on = [0, 3, 4, 3, 3, 2, 2]
    expected = [0, 3, 4, 2]

    got = _delete_duplicates(all_note_on)
    assert set(got) == set(expected)


def test_get_ioi_a():

    all_note_on = [0.0, 1.0, 1.375]
    delete_overlap = True
    expected = [1.0, 0.375]

    got = get_ioi(all_note_on, delete_overlap)

    assert len(got) == len(expected)
    assert set(got) == set(expected)


def test_get_ioi_b():

    all_note_on = [0.0, 1.0, 1.0, 1.375]
    delete_overlap = False
    expected = [1.0, 0.0, 0.375]

    got = get_ioi(all_note_on, delete_overlap)

    assert len(got) == len(expected)
    assert set(got) == set(expected)


def test_get_labeled_beat_vector_a():
    # Test case: Paper example
    iois = [0.5, 0.375, 0.125]
    expected = [4, 4, 4, 4, 3, 3, 3, 1]

    got = get_labeled_beat_vector(iois)
    assert set(got) == set(expected)


def test_get_labeled_beat_vector_b():
    # Test case: Different IOI length
    iois = [1, 0.25]
    expected = [8, 8, 8, 8, 8, 8, 8, 8, 2, 2]

    got = get_labeled_beat_vector(iois)
    assert set(got) == set(expected)


def test_split_labeled_beat_vector_a():
    labeled_beat_vector = [8, 8, 8, 8, 8, 8, 8, 8, 2, 2]
    beat_value = 2

    expected = [
        [8, 8],
        [8, 8],
        [8, 8],
        [8, 8],
        [2, 2]
    ]

    got = _split_labeled_beat_vector(labeled_beat_vector, beat_value)
    for i in range(len(expected)):
        assert set(got[i]) == set(expected[i])


def test_split_labeled_beat_vector_b():
    labeled_beat_vector = [4, 4, 4, 4]
    beat_value = 4

    expected = [[4, 4, 4, 4]]

    got = _split_labeled_beat_vector(labeled_beat_vector, beat_value)
    for i in range(len(expected)):
        assert set(got[i]) == set(expected[i])


def test_split_labeled_beat_vector_c():
    # Test case: labeled beat vector length < beat value
    labeled_beat_vector = [1]
    beat_value = 12

    expected = [[1]]

    got = _split_labeled_beat_vector(labeled_beat_vector, beat_value)
    for i in range(len(expected)):
        assert got[i] == expected[i][0]


def test_compute_rhythm_self_similarity_matrix():
    splitted_beat_vector = [
        [8, 8],
        [8, 8],
        [8, 8],
        [8, 8],
        [2, 2]
    ]

    expected = np.array([
        [0, 0, 0, 0, 1],
        [0, 0, 0, 0, 1],
        [0, 0, 0, 0, 1],
        [0, 0, 0, 0, 1],
        [1, 1, 1, 1, 0],
    ])

    got = compute_rhythm_self_similarity_matrix(splitted_beat_vector)
    comparison = got == expected
    assert comparison.all()


def _musa(onsets, time_sig=(4, 4), length=60, bars=2):
    """Notes given their start in sixteenth notes, with a resolution of 240 ticks."""
    end = bars * 960 * time_sig[0] // time_sig[1]
    notes = [NoteEvent(60 * o, 60 * o + length, 60) for o in onsets]
    # the last note completes the bars
    notes.append(NoteEvent(end - 60, end, 60))
    return Musa.from_score(
        ScoreData(resolution=240, tracks=[TrackData(notes=notes)], time_signatures=[(0, *time_sig)])
    )


@pytest.mark.parametrize("time_sig, subdivision, expected", [
    ("4/4", 8, [0, -3, -2, -3, -1, -3, -2, -3]),
    ("3/4", 8, [0, -2, -1, -2, -1, -2]),
    ("6/8", 8, [0, -2, -2, -1, -2, -2]),
    ("2/2", 4, [0, -2, -1, -2]),
    ("5/8", 8, [0, -1, -1, -1, -1]),
])
def test_metrical_weights(time_sig, subdivision, expected):
    assert metrical_weights(TimeSignature(time_sig), subdivision) == expected


def test_metrical_weights_invalid():
    with pytest.raises(ValueError):
        metrical_weights(TimeSignature("3/8"), 4)


@pytest.mark.parametrize("onsets, expected", [
    ([0, 4, 8, 12, 16, 20, 24, 28], [0, 0]),
    # the rests after a strong position are not syncopations
    ([0, 16], [0, 0]),
    # quarter - half - quarter: the second beat (-2) is held over the third (-1)
    ([0, 4, 12, 16], [1, 0]),
    # the last eighth note (-3) is held over the next downbeat (0)
    ([0, 14, 24], [3, 0]),
    # offbeat eighth notes over the beats 2 (-2), 3 (-1), 4 (-2) and 1 (0)
    ([0, 2, 6, 10, 14, 24], [1 + 2 + 1 + 3, 0]),
])
def test_syncopation_per_bar(onsets, expected):
    assert syncopation_per_bar(_musa(onsets)) == expected


def test_get_syncopations():
    musa = _musa([0, 4, 12, 16])
    syncopation, = get_syncopations(musa)
    assert (syncopation.tick, syncopation.bar, syncopation.strength) == (240, 0, 1)
    assert get_syncopations(musa, instrument_idx=0) == [syncopation]
    assert get_syncopations(musa, instrument_idx=1) == []


@pytest.mark.parametrize("time_sig, rhythms, expected", [
    ((3, 4), [[0, 4, 8], [0, 8], [0, 4, 6, 8]], 3),
    ((4, 4), [[0, 4, 8, 12], [0, 8, 12], [0, 4, 6, 8]], 4),
])
def test_predict_time_sig_numerator(time_sig, rhythms, expected):
    # the rhythms of the bars repeat in no regular order
    order = np.random.default_rng(0).integers(0, 3, 100)
    bar = 4 * time_sig[0]
    onsets = [bar * i + o for i, r in enumerate(order) for o in rhythms[r]]
    musa = _musa(onsets, time_sig, bars=len(order) + 1)
    assert predict_time_sig_numerator([musa]) == expected
    assert predict_time_sig_numerator(musa) == predict_time_sig_numerator([musa, musa])


def test_compute_all_rmss():
    all_rmss = compute_all_rmss([1] * 24)
    assert [len(rmss) for rmss in all_rmss] == [12, 8, 6, 5, 4, 4, 3, 3, 3, 3, 2]
