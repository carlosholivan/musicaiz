from pathlib import Path

import pytest

import musicaiz
from musicaiz.features import find_difficulty
from musicaiz.features.difficulty import LEVELS, MEASURES, split_hands
from musicaiz.io import NoteEvent, ScoreData, TrackData

EXAMPLES = Path(__file__).parents[4] / "docs" / "source" / "_static" / "examples"
SCALE = [60, 62, 64, 65, 67, 69, 71, 72]


def _track(chords, length=1.0, program=0, name="", **kwargs):
    step = int(480 * length)
    return TrackData(name=name, program=program, notes=[
        NoteEvent(i * step, (i + 1) * step, p, 80) for i, chord in enumerate(chords)
        for p in (chord if isinstance(chord, tuple) else (chord,))
    ], **kwargs)


def _piece(*tracks, tempo=100.0):
    return musicaiz.Musa.from_score(ScoreData(480, list(tracks), [(0, tempo)], [(0, 4, 4)]))


def _score(*tracks, **kwargs):
    return _piece(*tracks, **kwargs).difficulty().score


def test_the_causes_are_the_score():
    result = musicaiz.load(EXAMPLES / "minuet_in_g.musicxml").difficulty()
    assert len(result.parts) == 1 and result.hardest is result.parts[0]
    assert result.level == "beginner"
    assert sum(result.hardest.causes.values()) == pytest.approx(result.score)
    assert 10 < result.score < 35


def test_what_makes_it_harder():
    easy = _score(_track(SCALE * 4))
    assert _score(_track(SCALE * 4), tempo=200.0) > easy
    assert _score(_track(SCALE * 4, 0.25)) > easy
    assert _score(_track([(p, p + 4, p + 7) for p in SCALE] * 4)) > easy
    assert _score(_track([p + 24 * (i % 2) for i, p in enumerate(SCALE * 4)])) > easy
    chromatic = _piece(_track([60 + i % 12 for i in range(32)])).difficulty().hardest
    assert chromatic.causes["keys"] > 5 > _piece(_track(SCALE * 4)).difficulty().hardest.causes["keys"]
    assert chromatic.causes["hands"] == 0


def test_the_score_is_100_at_most():
    wild = [(24 + i * 37 % 40, 40 + i * 37 % 40, 62 + i * 17 % 40, 75 + i * 17 % 30) for i in range(200)]
    result = _piece(_track(wild, 0.23), tempo=400.0).difficulty()
    assert 65 < result.score <= 100 and result.level == LEVELS[2]
    assert sum(weight for _, _, weight in MEASURES.values()) == pytest.approx(100, abs=0.5)


def test_hands():
    assert split_hands([[36, 43, 72], [38, 45, 74], [76], [40]]) == [2, 2, 0, 1]
    left, right = [(36, 43), (38, 45)] * 8, [72, 74, 76, 77] * 4
    together = _piece(_track([a + (b,) for a, b in zip(left, right)])).difficulty()
    apart = _piece(_track(right), _track(left)).difficulty()
    assert len(apart.parts) == 1 and apart.parts[0].instruments == [0, 1]
    assert apart.score == pytest.approx(together.score)
    assert apart.hardest.causes["hands"] > 0


def test_each_instrument_has_its_difficulty():
    violin = _track([p + 12 + 7 * (i % 3) for i, p in enumerate(SCALE * 8)], 0.25, 40, "Violin")
    cello = _track([48, 43] * 8, 1, 42, "Cello")
    drums = _track([36, 38] * 8, is_drum=True)
    result = _piece(violin, cello, drums).difficulty()
    assert [p.name for p in result.parts] == ["Violin", "Cello"]
    assert result.hardest.name == "Violin" and result.score == result.parts[0].score > result.parts[1].score
    # two pianos are not two hands
    two_hands = _track([(36, 72), (38, 74)] * 8)
    assert len(_piece(two_hands, two_hands).difficulty().parts) == 2


def test_too_short():
    for piece in (_piece(), _piece(_track(SCALE[:7])), _piece(_track(SCALE * 2, is_drum=True))):
        with pytest.raises(ValueError, match="No instrument"):
            find_difficulty(piece)
