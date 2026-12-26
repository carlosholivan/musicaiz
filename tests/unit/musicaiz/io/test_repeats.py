import pytest

import musicaiz
from musicaiz.io import GraceNote, NoteEvent, RepeatMark, ScoreData, TrackData, read_score, write_musicxml
from musicaiz.io.repeats import play_order


def _ending(first, last, *numbers):
    return RepeatMark(first, "ending", numbers=numbers, last_bar=last)


@pytest.mark.parametrize("marks, bars, expected", [
    ([], 3, "012"),
    ([RepeatMark(1, "backward")], 3, "01012"),
    ([RepeatMark(1, "forward"), RepeatMark(2, "backward", times=3)], 4, "01212123"),
    # two repeats one after the other
    ([RepeatMark(1, "backward"), RepeatMark(3, "backward")], 5, "010123234"),
    # first and second endings, and a repeat that starts just after them
    ([_ending(1, 1, 1), RepeatMark(1, "backward"), _ending(2, 2, 2), RepeatMark(3, "forward"),
      RepeatMark(4, "backward")], 5, "01023434"),
    ([_ending(1, 1, 1, 2), RepeatMark(1, "backward"), _ending(2, 2, 3)], 4, "0101023"),
    # an ending that has no second one
    ([_ending(1, 1, 1), RepeatMark(1, "backward")], 3, "0102"),
    # the second ending starts another repeat
    ([_ending(1, 1, 1), RepeatMark(1, "backward"), _ending(2, 2, 2), RepeatMark(2, "forward"),
      RepeatMark(3, "backward")], 5, "01023234"),
    # the endings have numbers that nobody plays
    ([_ending(1, 1, 1), RepeatMark(1, "backward"), _ending(2, 2, 3)], 4, "01023"),
    # a minuet: after the D.C. there are no repeats, and it ends in the Fine
    ([RepeatMark(1, "backward"), RepeatMark(1, "fine"), RepeatMark(3, "backward"), RepeatMark(3, "dacapo")], 4,
     "0101232301"),
    ([RepeatMark(1, "fine"), RepeatMark(2, "dacapo"), RepeatMark(3, "coda")], 4, "012013"),
    ([RepeatMark(1, "segno"), RepeatMark(2, "tocoda"), RepeatMark(3, "dalsegno"), RepeatMark(4, "coda")], 5, "0123124"),
    # after the jump, the last ending
    ([_ending(1, 1, 1), RepeatMark(1, "backward"), _ending(2, 2, 2), RepeatMark(3, "dacapo")], 4, "0102302 3".replace(" ", "")),
    # each movement has its own D.C. and its own Fine
    ([RepeatMark(0, "fine"), RepeatMark(1, "dacapo"), RepeatMark(2, "movement"), RepeatMark(2, "fine"),
      RepeatMark(3, "dacapo")], 4, "010232"),
    # signs that point to nothing do not stop the piece
    ([RepeatMark(1, "dalsegno"), RepeatMark(1, "tocoda")], 3, "012"),
])
def test_play_order(marks, bars, expected):
    assert "".join(map(str, play_order(marks, bars))) == expected


def _piece(**kwargs):
    # a pickup of one beat, and a bar for each pitch
    notes = [NoteEvent(288, 384, 60)] + [NoteEvent(384 * i, 384 * (i + 1), 60 + i) for i in (1, 2, 3)]
    return ScoreData(resolution=96, tracks=[TrackData("Violin", 40, notes=notes, **kwargs)], tempos=[(0, 100.0), (768, 60.0)],
                     time_signatures=[(0, 4, 4)], key_signatures=[(0, 0, "major")], bar_lines=[0, 384, 768, 1152, 1536],
                     pickup=288, repeats=[RepeatMark(2, "backward")])


def test_unfold():
    musa = musicaiz.Musa.from_score(_piece())
    played = musa.unfold()
    assert [n.pitch for n in played.notes] == [60, 61, 62, 60, 61, 62, 63]
    # the silence before the pickup is not repeated
    assert [n.start_ticks for n in played.notes] == [288, 384, 768, 1152, 1248, 1632, 2016]
    assert [b.start_ticks for b in played.bars] == [0, 384, 768, 1152, 1248, 1632, 2016]
    assert [t["tempo"] for t in played.tempo_changes] == [100, 60, 100, 60]
    assert len(musa.notes) == 4  # the piece does not change
    assert len(played.unfold().notes) == 7


def test_unfold_a_piece_without_repeats(fixture_dir):
    musa = musicaiz.load(fixture_dir / "scores/minuet.musicxml")
    assert [(n.pitch, n.start_ticks, n.end_ticks) for n in musa.unfold().notes] == [
        (n.pitch, n.start_ticks, n.end_ticks) for n in musa.notes
    ]


def test_play_grace_notes():
    graces = [GraceNote(384, 62), GraceNote(768, 64, slash=True), GraceNote(768, 65, slash=True)]
    musa = musicaiz.Musa.from_score(_piece(grace_notes=graces))
    assert len(musa.notes) == 4
    played = {n.pitch: (n.start_ticks, n.end_ticks) for n in musa.unfold(grace_notes=True).notes[:7]}
    assert played[62] == (768, 1152)
    notes = [(n.pitch, n.start_ticks, n.end_ticks) for n in musa.unfold(grace_notes=True).notes]
    assert (62, 384, 576) in notes and (61, 576, 768) in notes  # half of the note
    assert (64, 744, 756) in notes and (65, 756, 768) in notes  # before the beat


def test_musicxml_keeps_the_signs(tmp_path):
    graces = [GraceNote(384, 62, spelling=("D", 0, 4), type="16th"), GraceNote(768, 66, spelling=("F", 1, 4), slash=True)]
    score = _piece(grace_notes=graces)
    score.repeats = [
        RepeatMark(0, "segno"), RepeatMark(1, "forward"), _ending(1, 1, 1, 2), RepeatMark(1, "backward", times=3),
        _ending(2, 2, 3), RepeatMark(2, "dalsegno"), RepeatMark(2, "tocoda"), RepeatMark(3, "coda"), RepeatMark(3, "fine"),
    ]
    score.repeats.sort(key=lambda m: (m.bar, m.kind))
    write_musicxml(score, tmp_path / "score.musicxml")
    got = read_score(tmp_path / "score.musicxml")
    assert got.repeats == score.repeats
    assert [(g.tick, g.pitch, g.spelling, g.type, g.slash) for g in got.tracks[0].grace_notes] == [
        (384, 62, ("D", 0, 4), "16th", False), (768, 66, ("F", 1, 4), "eighth", True)
    ]
    assert len(got.tracks[0].notes) == 4


def test_musicxml_words_and_movements(tmp_path):
    def measure(number, text):
        words = f"<direction><direction-type><words>{text}</words></direction-type></direction>" if text else ""
        return f'<measure number="{number}">{words}<note><rest/><duration>4</duration></note></measure>'

    file = tmp_path / "score.musicxml"
    texts = [(1, "sempre dim. al Fine"), (2, "Fine"), (3, "Menuetto D.C. al Fine"), (1, ""), (2, "Da Capo")]
    file.write_text('<score-partwise><part-list><score-part id="P1"><part-name/></score-part></part-list><part id="P1">'
                    + "".join(measure(*t) for t in texts) + "</part></score-partwise>")
    assert read_score(file).repeats == [
        RepeatMark(1, "fine"), RepeatMark(2, "dacapo"), RepeatMark(3, "movement"), RepeatMark(4, "dacapo")
    ]
