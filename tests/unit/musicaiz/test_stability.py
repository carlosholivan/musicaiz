"""What ``docs/source/stability.md`` says about the results and about what is deprecated."""

import json
import warnings

import pytest

import musicaiz
from musicaiz.io import NoteEvent, ScoreData, TrackData

SPAN = {"start_tick", "end_tick", "start_sec", "end_sec", "start_bar", "end_bar"}


def piece(notes, **options):
    track = TrackData(notes=[NoteEvent(*n) for n in notes], **options)
    return musicaiz.Musa.from_score(ScoreData(480, [track], [(0, 120)], [(0, 4, 4)]))


def scale(pitches):
    return piece([(i * 480, (i + 1) * 480, p) for i, p in enumerate(pitches)])


@pytest.fixture
def chorale(fixture_dir):
    return musicaiz.load(fixture_dir / "datasets" / "jsbchorales" / "train" / "2.mid")


def results(score):
    segments = score.segment()
    motifs = [place for motif in score.motifs() for place in motif.occurrences]
    return [*segments.sections, *segments.phrases, *segments.motifs, *motifs, *score.harmony()]


def test_results_say_where_they_are(chorale):
    found = results(chorale)
    assert len({type(result) for result in found}) == 3
    for result in found:
        assert all(hasattr(result, name) for name in SPAN)
        assert result.start_tick < result.end_tick and result.start_sec < result.end_sec
        assert 0 <= result.start_bar <= result.end_bar < len(chorale.bars)
        assert chorale.bars[result.start_bar].start_ticks <= result.start_tick
        assert result.end_tick <= chorale.bars[result.end_bar].end_ticks


def test_results_can_be_json(chorale):
    others = [chorale.segment(), chorale.difficulty(), chorale.detect_beats(), *chorale.motifs(), *chorale.cadences()]
    for result in [*results(chorale), *others]:
        assert json.loads(json.dumps(result.to_dict())) == result.to_dict()


def test_keys_have_the_names_of_tonality(chorale):
    from musicaiz.harmony import Tonality

    for result in [*chorale.harmony(), *chorale.cadences()]:
        assert result.tonality in Tonality.__members__


def test_key_without_answer():
    with pytest.raises(ValueError):
        scale(range(60, 72)).key()
    with pytest.raises(ValueError):
        piece([(0, 480, 36)], is_drum=True).key()
    assert scale([60, 62, 64, 65, 67, 69, 71, 72, 67, 64, 60]).key() == "C_MAJOR"


def test_notes_after_the_last_bar():
    score = scale([60, 62, 64, 65, 67, 65, 64, 62] * 6)
    whole = score.segment()
    del score.bars[-3:], score.beats[-12:]
    segments = score.segment()
    assert segments.motifs[-1].last_note == len(score.notes) - 1
    assert len(segments.phrases) == len(whole.phrases)


def test_instruments_have_their_notes(fixture_dir):
    score = musicaiz.load(fixture_dir / "midis" / "midi_changes.mid")
    assert sum(len(i.notes) for i in score.instruments) == len(score.notes)
    assert all(note in score.notes for note in score.instruments[0].notes)


def test_deprecated_functions_still_work(chorale, tmp_path):
    with pytest.warns(DeprecationWarning, match="score.key"):
        assert chorale.predict_key("temperley") == chorale.key("temperley")
    with pytest.warns(DeprecationWarning, match="score.save") as found:
        chorale.writemidi(tmp_path / "a.mid")
    assert found[0].filename == __file__
    assert len(musicaiz.load(tmp_path / "a.mid").notes) == len(chorale.notes)


def test_nothing_deprecated_is_used_inside(chorale, tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        results(chorale)
        chorale.key()
        chorale.save(tmp_path / "a.mid")
