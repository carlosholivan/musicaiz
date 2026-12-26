import pytest

import musicaiz
from musicaiz.features import find_fugue
from musicaiz.io import NoteEvent, ScoreData, TrackData

SUBJECT = [(60, 1), (67, 1), (63, .5), (62, .5), (60, .5), (65, .5), (62, 1), (63, .5), (59, .5), (60, 2)]
COUNTER = [(72, .5), (74, .5), (75, 1), (74, .25), (72, .25), (71, .5), (72, 1), (77, .5), (75, .5), (74, 1.5), (72, .5), (67, 1)]
LENGTH = 8  # quarter notes of both
# the second note goes a tone lower to stay in the key
ANSWER = [(p + 7 - 2 * (i == 1), q) for i, (p, q) in enumerate(SUBJECT)]


def _place(theme, start, interval=0, stretch=1, inverted=False):
    notes, first = [], theme[0][0]
    for pitch, length in theme:
        pitch = 2 * first - pitch if inverted else pitch
        end = start + length * stretch
        notes.append(NoteEvent(round(start * 480), round(end * 480), pitch + interval, 80))
        start = end
    return notes


def _fugue(answer=ANSWER, together=False):
    """The entries are in the bars 1, 3 and 5, and after an episode in the bars 10, 12 and 13."""
    free = [(48, 1), (50, 1), (52, 1), (53, 1)]
    tracks = [
        _place(COUNTER, 16, 12) + _place(SUBJECT, 36, 12) + _place(SUBJECT, 44, 12, inverted=True),
        _place(SUBJECT, 0) + _place(COUNTER, 8, -5) + _place(COUNTER, 36, -12),
        _place(answer, 8, -12) + _place(free, 28, -5) + _place(SUBJECT, 48, -12),
        _place(SUBJECT, 16, -24) + _place(free, 24, -12),
    ]
    if together:
        tracks = [sorted((n for t in tracks for n in t), key=lambda n: (n.start, n.pitch))]
    return musicaiz.Musa.from_score(ScoreData(480, [TrackData(notes=t) for t in tracks], [(0, 90.0)], [(0, 4, 4)]))


def test_the_parts_of_a_fugue():
    fugue = _fugue().fugue()
    assert [n.pitch for n in fugue.subject] == [p for p, _ in SUBJECT]
    assert [(e.form, e.start_bar, e.interval) for e in fugue.entries] == [
        ("subject", 0, 0), ("answer", 2, -5), ("subject", 4, -24), ("subject", 9, 12), ("subject", 12, -12),
    ]
    assert fugue.tonal_answer
    assert [(o.form, o.start_bar) for o in fugue.transformed] == [("inverted", 11)]
    assert [[o.start_bar for o in c] for c in fugue.countersubjects] == [[2, 4, 9]]
    episode, = fugue.episodes
    assert tuple(episode) == (24 * 480, 36 * 480)
    assert (episode.start_bar, episode.end_bar) == (6, 8)
    assert [(a.form, b.form) for a, b in fugue.strettos] == [("inverted", "subject")]
    starts = [o.start_tick for o in fugue.occurrences()]
    assert len(starts) == 9 and starts == sorted(starts)


def test_a_real_answer():
    fugue = _fugue(answer=[(p + 7, q) for p, q in SUBJECT]).fugue()
    assert not fugue.tonal_answer
    assert fugue.entries[1].form == "answer" and fugue.entries[1].likeness == 1


def test_the_voices_can_be_in_one_track():
    fugue = _fugue(together=True).fugue()
    assert [e.start_bar for e in fugue.entries] == [0, 2, 4, 9, 12]


def test_the_subject_can_be_given():
    musa = _fugue()
    assert len(musa.fugue(subject_notes=6).subject) == 6
    for wrong in (0, 3, 1000):
        with pytest.raises(ValueError, match="notes"):
            musa.fugue(subject_notes=wrong)


def test_pieces_that_are_not_a_fugue():
    alone = ScoreData(480, [TrackData(notes=_place(SUBJECT, 0))], [(0, 90.0)], [(0, 4, 4)])
    chords = ScoreData(480, [TrackData(notes=_place(t, 0)) for t in (SUBJECT, COUNTER)], [(0, 90.0)], [(0, 4, 4)])
    different = ScoreData(
        480, [TrackData(notes=_place(SUBJECT, 0)), TrackData(notes=_place(COUNTER, 8))], [(0, 90.0)], [(0, 4, 4)])
    for score in (alone, chords, different, ScoreData(480, [], [], [])):
        with pytest.raises(ValueError, match="fugue"):
            find_fugue(musicaiz.Musa.from_score(score))


def test_plot(tmp_path):
    pytest.importorskip("matplotlib")
    path = _fugue().plot(tmp_path / "fugue.svg", fugue=True, segments=False, harmony=False)
    text = path.read_text()
    assert "#257de0" in text and "#f47230" in text
    for name, view in (("fugue.html", "pianoroll"), ("fugue.png", "score")):
        with pytest.raises(ValueError, match="fugue"):
            _fugue().plot(tmp_path / name, view=view, fugue=True)
