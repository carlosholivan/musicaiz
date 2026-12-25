import numpy as np
import pytest

from musicaiz.structure import Note
from musicaiz.tokenizers import OneHot


@pytest.fixture
def notes():
    return [
        Note(60, 0, 40, velocity=100, instrument_idx=0),
        Note(127, 20, 30, velocity=50, instrument_idx=2),
        Note(62, 40, 43, velocity=70, instrument_idx=0),
    ]


def test_one_hot(notes):
    got = OneHot.one_hot(notes, step=10)
    assert got.shape == (128, 5)
    assert got[60].tolist() == [100, 100, 100, 100, 0]
    assert got[127].tolist() == [0, 0, 50, 0, 0]
    assert got[62].tolist() == [0, 0, 0, 0, 70]  # shorter than a step
    assert np.count_nonzero(got) == 6
    assert OneHot.one_hot(notes, vel_one_hot=False).max() == 1


def test_one_hot_seconds_and_range(notes):
    # 40 ticks are 0.2083 seconds
    got = OneHot.one_hot(notes, min_pitch=60, max_pitch=62, time_axis="seconds", step=0.1)
    assert got.tolist() == [[100, 100, 100, 0], [0] * 4, [0, 0, 0, 70]]


def test_notes_to_one_hot(notes):
    got = OneHot.notes_to_one_hot(notes)
    assert got.shape == (128, 5, 2)
    assert (got.max(axis=2) == OneHot.one_hot(notes)).all()
    assert np.count_nonzero(got[:, :, 1]) == 1


def test_one_hot_invalid(notes):
    with pytest.raises(ValueError):
        OneHot.one_hot(notes, time_axis="beats")
    with pytest.raises(ValueError):
        OneHot.one_hot(notes, step=0)
