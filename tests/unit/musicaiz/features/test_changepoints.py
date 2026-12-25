import numpy as np
import pytest

import musicaiz
from musicaiz.features import get_novelty_func, musa_to_graph
from musicaiz.features.changepoints import graph_novelty, pelt_rbf


@pytest.fixture
def musa(fixture_dir):
    return musicaiz.load(fixture_dir / "midis" / "midi_changes.mid")


def test_pelt_finds_a_change():
    signal = np.concatenate([np.zeros(40), np.ones(30), np.full(50, 0.3)])
    assert pelt_rbf(signal, penalty=1, min_size=5) == [40, 70, 120]


def test_pelt_equals_ruptures():
    rpt = pytest.importorskip("ruptures")
    rng = np.random.default_rng(0)
    for _ in range(5):
        signal = np.repeat(rng.random(6), rng.integers(15, 50, 6)) + rng.random() * 0.1
        signal = np.round(signal + rng.normal(0, 0.05, len(signal)), 2)
        for penalty in (0.5, 2):
            expected = rpt.Pelt(model="rbf", min_size=5, jump=3).fit(signal).predict(pen=penalty)
            assert pelt_rbf(signal, penalty, 5, 3) == expected


def test_novelty_equals_the_graph(musa):
    nx = pytest.importorskip("networkx")
    matrix = nx.to_numpy_array(musa_to_graph(musa))
    got = graph_novelty([n.start_ticks for n in musa.notes], [n.end_ticks for n in musa.notes])
    assert np.allclose(got, get_novelty_func(matrix))


def test_segment(musa):
    found = musa.segment()
    assert len(found.sections) <= len(found.phrases) <= len(found.motifs)
    for level in found.levels().values():
        assert level[0].first_note == 0
        assert level[-1].last_note == len(musa.notes) - 1
        for a, b in zip(level, level[1:]):
            assert a.end_tick == b.start_tick and a.last_note + 1 == b.first_note


def test_segment_without_notes():
    from musicaiz.io import ScoreData

    empty = musicaiz.Musa.from_score(ScoreData(480, []))
    assert empty.segment().sections == []
    assert empty.harmony() == []
