import numpy as np
import pytest

import musicaiz
from musicaiz.io import GraceNote

NEW = """info(matchFileVersion,1.0.0).
info(piece,Nothing).
info(midiClockUnits,480).
info(midiClockRate,500000).
scoreprop(keySignature,Eb,0:3,0,-1.0000).
scoreprop(timeSignature,3/4,0:3,0,-1.0000).
snote(n1,[B,b],3,0:3,0,1/4,-1.0000,0.0000,[v1,staff1,staccato])-note(0,58,960,1200,60,0,0).
snote(n2,[E,b],4,1:1,0,1/4,0.0000,1.0000,[v1,staff1])-note(1,63,1440,1920,80,0,0).
snote(n3,[G,n],4,1:1,0,1/4,0.0000,1.0000,[v1,staff1])-note(2,67,1460,1920,90,0,0).
snote(n4,[B,b],4,1:2,0,0,1.0000,1.0000,[v1,grace])-note(3,70,1900,1950,50,0,0).
snote(n5,[A,b],4,1:2,0,1/2,1.0000,3.0000,[v1,staff1])-deletion.
snote(n6,[E,b],4,1:2,0,1/2,1.0000,3.0000,[v1,staff1])-note(4,63,1950,2910,70,0,0).
insertion-note(5,64,1955,2000,30,0,0).
sustain(960,100).
sustain(1440,0).
"""
OLD = """info(matchFileVersion,4.0).
info(midiClockUnits,480).
info(midiClockRate,500000).
info(keySignature,[en,major]).
info(timeSignature,[6/8]).
snote(n1,[e,n],5,0:6,0,1/8,-1.0,0.0,[s])-note(1,[E,n],5,1000,1200,1230,55).
snote(n2,[g,#],4,1:1,0,1/8,0.0,1.0,[s,stacc])-note(2,[G,#],4,1300,1500,1500,60).
snote(n3,[c,#],5,1:2,0,0,1.0,1.0,[grace])-no_played_note.
hammer_bounce-note(7,[B,n],4,1510,1520,1520,10).
"""


@pytest.fixture
def matched(tmp_path):
    (tmp_path / "x.match").write_text(NEW)
    return musicaiz.load_match(tmp_path / "x.match")


def test_load(matched):
    assert (len(matched.pairs), len(matched.matches), len(matched.missed), len(matched.added)) == (7, 5, 1, 1)
    assert sorted(n.pitch for n in matched.score.notes) == [58, 63, 63, 67, 68]
    assert matched.pairs[0][0].pitch_name == "Bb3"
    assert matched.pairs[0][0].articulations == ("staccato",)
    assert matched.pairs[0][1].start_sec == 1
    assert isinstance(matched.pairs[3][0], GraceNote)
    assert matched.missed[0].pitch == 68 and matched.added[0].pitch == 64
    assert matched.performance.instruments[0].pedals == [(960, 1440)]
    assert [b.time_sig.time_sig for b in matched.score.bars] == ["3/4", "3/4"]
    assert matched.info["piece"] == "Nothing"


def test_expression(matched):
    table = matched.expression()
    assert table["pitch"].tolist() == [58, 63, 67, 63]
    assert table["onset_beat"].tolist() == [-1, 0, 0, 1]
    # the chord is at 1450, in the middle of its two notes
    assert table["beat_period"][:3] * 960 == pytest.approx([490, 500, 500])
    assert table["timing"] * 960 == pytest.approx([0, 10, -10, 0], abs=1e-9)
    assert table["articulation"][:2] == pytest.approx([np.log2(240 / 490), np.log2(480 / 500)])
    assert table["velocity"].tolist() == [60, 80, 90, 70]
    times, tempo = matched.tempo_curve()
    assert times.tolist() == [-1, 0, 1]
    assert tempo[0] == pytest.approx(60 / (490 / 960))


def test_render(matched):
    def notes(musa):
        return sorted((round(n.start_sec, 3), n.pitch, round(n.end_sec, 3), n.velocity) for n in musa.notes)

    played = [(round(b.start_sec, 3), b.pitch, round(b.end_sec, 3), b.velocity) for a, b in matched.matches if not isinstance(a, GraceNote)]
    assert notes(matched.render()) == sorted(played)
    table = matched.expression()
    table["timing"] = 0
    together = matched.render(table)
    assert len({n.start_sec for n in together.notes}) == 3
    with pytest.raises(ValueError):
        matched.render(table[:2])


def test_save(matched, tmp_path):
    matched.save(tmp_path / "y.match")
    again = musicaiz.load_match(tmp_path / "y.match")
    assert np.array_equal(again.expression(), matched.expression())
    assert [n.pitch_name for n in again.score.notes] == [n.pitch_name for n in matched.score.notes]
    assert len(again.missed) == len(again.added) == 1
    assert again.performance.instruments[0].pedals == [(960, 1440)]
    with pytest.raises(ValueError):
        matched.save(tmp_path / "y.mid")


def test_old_files(tmp_path):
    (tmp_path / "x.match").write_text(OLD)
    matched = musicaiz.load_match(tmp_path / "x.match")
    assert [n.pitch_name for n in matched.score.notes] == ["E5", "G#4"]
    assert matched.score.notes[1].articulations == ("staccato",)
    assert len(matched.matches) == 2 and len(matched.missed) == 1 and len(matched.added) == 1
    assert matched.expression()["onset_beat"].tolist() == [-1, 0]


def test_other_files(tmp_path):
    (tmp_path / "x.match").write_text("hello")
    with pytest.raises(ValueError):
        musicaiz.load_match(tmp_path / "x.match")
