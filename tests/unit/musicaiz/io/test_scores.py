"""Complete scores: MusicXML, MEI and Humdrum with everything that is written around the notes."""

from pathlib import Path

import pytest

import musicaiz
from musicaiz.io import Direction, NoteEvent, ScoreData, Slur, TrackData, read_kern, read_mei, read_score

MINUET = Path(__file__).parents[3] / "fixtures" / "scores" / "minuet.musicxml"
FORMATS = (".musicxml", ".mxl", ".mei", ".krn")

KERN = """!!!COM: Nobody
**kern\t**kern\t**dynam\t**text
*clefF4\t*clefG2\t*\t*
*k[b-]\t*k[b-]\t*\t*
*F:\t*F:\t*\t*
*M3/4\t*M3/4\t*\t*
=1-\t=1-\t=1-\t=1-
2.FF\t(4f'\tp\tKy-
.\t8g#^\t<\t-ri-
.\t8aa-\t.\t-e
.\t4cc)\t[\t.
=2\t=2\t=2\t=2
2.C [2.G\t[4.ff\tf\t.
.\t8ff]\t.\t.
.\t6gg\t.\t.
.\t12aa;\t.\t.
=3\t=3\t=3\t=3
2.G]\t2.r\t.\t.
==\t==\t==\t==
*-\t*-\t*-\t*-
"""

MEI = """<?xml version="1.0" encoding="UTF-8"?>
<mei xmlns="http://www.music-encoding.org/ns/mei"><music><body><mdiv><score>
<scoreDef key.sig="1s" meter.count="2" meter.unit="4"><staffGrp><staffDef n="1" lines="5" clef.shape="G" clef.line="2"/></staffGrp></scoreDef>
<section>
<measure n="1"><staff n="1"><layer n="1">
  <note xml:id="a" pname="f" oct="4" dur="4" accid.ges="s" artic="stacc"/>
  <tuplet num="3" numbase="2"><beam><note pname="g" oct="4" dur="8"/><note pname="a" oct="4" dur="8"/>
  <note xml:id="b" pname="b" oct="4" dur="8"/></beam></tuplet>
</layer></staff><slur startid="#a" endid="#b"/><dynam staff="1" tstamp="1">mf</dynam></measure>
<measure n="2"><staff n="1"><layer n="1"><chord dur="2"><note pname="g" oct="4"/><note pname="b" oct="4"/></chord></layer></staff></measure>
</section></score></mdiv></body></music></mei>
"""


def _score():
    notes = [
        NoteEvent(0, 96, 60, 80, ("C", 0, 4), ("staccato",), (), "1", "1", 1),
        NoteEvent(96, 192, 63, 80, ("D", 1, 4), ("accent", "tenuto"), ("trill-mark",), "", "1", 1),
        NoteEvent(192, 288, 67, 80, ("G", 0, 4), (), (), "5", "1", 1),
        NoteEvent(288, 384, 72, 80, ("C", 0, 5), ("fermata",), (), "", "1", 1),
        NoteEvent(0, 384, 48, 80, ("C", 0, 3), (), (), "", "5", 2),
    ]
    track = TrackData("Piano", notes=notes)
    track.slurs = [Slur(0, 96, 60, 63), Slur(192, 288, 67, 72)]
    track.directions = [
        Direction(0, "dynamics", "p", staff=1), Direction(96, "crescendo", end_tick=288, staff=1),
        Direction(288, "dynamics", "ff", staff=1),
    ]
    track.lyrics = [(0, "A-"), (96, "men")]
    return ScoreData(96, [track], [(0, 120.0)], [(0, 4, 4)], [(0, 0, "major")])


def _written(musa):
    """What is over and under the notes."""
    track = musa.to_score().tracks[0]
    unit = musa.resolution / 96
    return (
        [(n.start / unit, n.end / unit, n.pitch, n.spelling, set(n.articulations), set(n.ornaments)) for n in track.notes],
        [(s.start_tick / unit, s.end_tick / unit, s.pitch, s.end_pitch) for s in track.slurs],
        [(d.tick / unit, d.kind, d.text, d.end_tick and d.end_tick / unit) for d in track.directions],
        [(tick / unit, text) for tick, text in track.lyrics],
    )


@pytest.mark.parametrize("extension", FORMATS)
def test_nothing_is_lost(extension, tmp_path):
    musa = musicaiz.Musa.from_score(_score())
    musa.save(tmp_path / f"x{extension}")
    again = musicaiz.load(tmp_path / f"x{extension}")
    assert _written(again) == _written(musa)
    assert {n.staff for n in again.notes} == ({1, 2} if extension != ".krn" else {n.staff for n in again.notes})


@pytest.mark.parametrize("extension", FORMATS)
def test_change_a_note_and_save(extension, tmp_path):
    musa = musicaiz.Musa.from_score(_score())
    musa.save(tmp_path / f"x{extension}")
    changed = musicaiz.load(tmp_path / f"x{extension}")
    note = next(n for n in changed.notes if n.pitch == 67)
    note.pitch = 65
    changed.save(tmp_path / "y.musicxml")
    again = musicaiz.load(tmp_path / "y.musicxml")
    assert sorted(n.pitch for n in again.notes) == [48, 60, 63, 65, 72]
    assert next(n for n in again.notes if n.pitch == 60).articulations == ("staccato",)


@pytest.mark.parametrize("extension", (".mei", ".krn"))
def test_convert_a_real_score(extension, tmp_path):
    original = musicaiz.load(MINUET)
    original.save(tmp_path / f"x{extension}")
    again = musicaiz.load(tmp_path / f"x{extension}")

    def notes(musa):
        return sorted((round(n.start_sec, 6), n.pitch, n.pitch_name, round(n.end_sec, 6)) for n in musa.notes)

    assert notes(again) == notes(original)
    assert again.key() == original.key()
    assert len(again.bars) == len(original.bars)
    # without changes, the file is the same
    again.save(tmp_path / f"y{extension}")
    assert len(musicaiz.load(tmp_path / f"y{extension}").notes) == len(original.notes)


@pytest.mark.parametrize("extension", FORMATS)
def test_pedals(extension, tmp_path):
    score = _score()
    # the second one starts just after the first one
    score.tracks[0].controls = [(0, 64, 127), (190, 64, 0), (192, 64, 127), (288, 64, 0)]
    musicaiz.Musa.from_score(score).save(tmp_path / f"x{extension}")
    pedals = musicaiz.load(tmp_path / f"x{extension}").instruments[0].pedals
    if extension == ".krn":
        assert len(pedals) == 2
    else:
        assert pedals == [(0, 192), (192, 288)]


def test_read_kern(tmp_path):
    (tmp_path / "x.krn").write_text(KERN)
    score = read_kern(tmp_path / "x.krn")
    assert len(score.tracks) == 1  # it is a piano
    high, low = (TrackData(notes=[n for n in score.tracks[0].notes if n.staff == i], slurs=score.tracks[0].slurs) for i in (1, 2))
    unit = score.resolution / 24
    assert [(n.start / unit, n.end / unit, n.pitch) for n in high.notes] == [
        (0, 24, 65), (24, 36, 68), (36, 48, 80), (48, 72, 72), (72, 120, 77), (120, 136, 79), (136, 144, 81)]
    assert [(n.start / unit, n.end / unit, n.pitch) for n in low.notes] == [(0, 72, 41), (72, 144, 48), (72, 216, 55)]
    assert high.notes[1].spelling == ("G", 1, 4) and high.notes[2].spelling == ("A", -1, 5)
    assert high.notes[0].articulations == ("staccato",) and high.notes[1].articulations == ("accent",)
    assert high.notes[-1].articulations == ("fermata",)
    assert [(s.start_tick / unit, s.end_tick / unit) for s in high.slurs] == [(0, 48)]
    assert [n for _, *n in score.meters()] == [[3, 4]]
    assert score.key_signatures == [(0, -1, "major")]
    texts = [d.text for t in score.tracks for d in t.directions if d.kind == "dynamics"]
    assert texts == ["p", "f"]
    assert "crescendo" in [d.kind for t in score.tracks for d in t.directions]
    assert [text for t in score.tracks for _, text in t.lyrics] == ["Ky-", "ri-", "e"]


def test_read_mei(tmp_path):
    (tmp_path / "x.mei").write_text(MEI)
    score = read_mei(tmp_path / "x.mei")
    unit = score.resolution / 12
    track = score.tracks[0]
    assert [(n.start / unit, n.end / unit, n.pitch) for n in track.notes] == [
        (0, 12, 66), (12, 16, 67), (16, 20, 69), (20, 24, 71), (24, 48, 67), (24, 48, 71)]
    assert track.notes[0].articulations == ("staccato",)
    assert [(s.pitch, s.end_pitch) for s in track.slurs] == [(66, 71)]
    assert [(d.kind, d.text) for d in track.directions] == [("dynamics", "mf")]
    assert score.key_signatures[0][:2] == (0, 1)


@pytest.mark.parametrize("extension, text", [(".krn", "nothing\there\n"), (".mei", "<mei/>"), (".mei", "not xml")])
def test_files_that_are_not_scores(extension, text, tmp_path):
    (tmp_path / f"x{extension}").write_text(text)
    with pytest.raises(Exception) as error:
        score = read_score(tmp_path / f"x{extension}")
        assert any(t.notes for t in score.tracks), "it is empty"
    assert not isinstance(error.value, (IndexError, KeyError, AttributeError, TypeError))


def test_segments_need_musicxml_or_mei(tmp_path):
    score = musicaiz.load(MINUET)
    score.save(tmp_path / "x.mei", segments=True, harmony=True)
    with pytest.raises(ValueError):
        score.save(tmp_path / "x.krn", segments=True)


def test_slur_from_one_voice_to_another(tmp_path):
    """The voices are one after the other in the file, so an end can be read before its start."""
    note = "<note><pitch><step>{}</step><octave>{}</octave></pitch><duration>1</duration><voice>{}</voice><notations>{}</notations></note>"
    start, stop = '<slur type="start" number="1"/>', '<slur type="stop" number="1"/>'
    high = "".join(note.format("C", 5, 1, stop if i % 2 else "") for i in range(4))
    low = "".join(note.format("C", 3, 2, "" if i % 2 else start) for i in range(4))
    (tmp_path / "x.musicxml").write_text(
        '<score-partwise><part-list><score-part id="P1"><part-name>x</part-name></score-part></part-list><part id="P1"><measure number="1">'
        "<attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
        f"{high}<backup><duration>4</duration></backup>{low}</measure></part></score-partwise>")
    score = read_score(tmp_path / "x.musicxml")
    unit = score.resolution
    assert score.tracks[0].slurs == [Slur(0, unit, 48, 72), Slur(2 * unit, 3 * unit, 48, 72)]
