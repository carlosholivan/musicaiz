import numpy as np
import pytest

from musicaiz import Musa
from musicaiz.features import get_segment_boundaries

pytest.importorskip("scipy")


@pytest.fixture
def ssm():
    # two blocks of bars, with the change in the bar 10
    ssm = np.zeros((20, 20))
    ssm[:10, :10] = ssm[10:, 10:] = 1
    return ssm


def test_boundaries_in_bars_ticks_and_secs(ssm, fixture_dir):
    bars = Musa(fixture_dir / "midis" / "midi_changes.mid").bars
    got = get_segment_boundaries(ssm)
    assert got[0] == 0 and got[-1] == 19 and abs(got[1] - 10) <= 1
    assert get_segment_boundaries(ssm, unit="ticks", bars=bars).tolist() == [bars[i].start_ticks for i in got]
    assert get_segment_boundaries(ssm, unit="secs", bars=bars).tolist() == [bars[i].start_sec for i in got]


def test_no_peaks():
    # the novelty only grows, so there is no change inside
    ssm = np.cumsum(np.arange(8.0))[None] * np.ones((8, 1))
    assert get_segment_boundaries(ssm).tolist() == [0, 7]


def test_invalid_unit(ssm):
    with pytest.raises(ValueError):
        get_segment_boundaries(ssm, unit="beats")
    with pytest.raises(ValueError):
        get_segment_boundaries(ssm, unit="secs")
