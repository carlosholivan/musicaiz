import pytest

import musicaiz
from musicaiz.io import GraceNote, NoteEvent, RepeatMark, ScoreData, TrackData
from musicaiz.mcp.editing import Editor, edit, find_errors, irregular_bars, parse_pitch, strange_notes


def _scale(spelled=True, bar_lines=True):
    """Two bars of 4/4 in G major, a quarter for each note."""
    names = [("G", 0, 4), ("A", 0, 4), ("B", 0, 4), ("C", 0, 5), ("D", 0, 5), ("E", 0, 5), ("F", 1, 5), ("G", 0, 5)]
    pitches = [67, 69, 71, 72, 74, 76, 78, 79]
    notes = [
        NoteEvent(480 * i, 480 * (i + 1), pitch, 80, name if spelled else None)
        for i, (pitch, name) in enumerate(zip(pitches, names))
    ]
    return ScoreData(
        480, [TrackData("Flute", 73, notes=notes)], [(0, 90.0)], [(0, 4, 4)], [(0, 1, "major")],
        bar_lines=[0, 1920, 3840] if bar_lines else None,
    )


def _musa(**options):
    return musicaiz.Musa.from_score(_scale(**options))


def _names(musa):
    return [f"{n.note_name}{n.octave}" for n in musa.notes]


@pytest.mark.parametrize("text, expected", [
    ("C4", (60, ("C", 0, 4))), ("c#4", (61, ("C", 1, 4))), ("Bb3", (58, ("B", -1, 3))), ("Cb4", (59, ("C", -1, 4))),
    ("F##2", (43, ("F", 2, 2))), ("C-1", (0, ("C", 0, -1))), (60, (60, None)), ("60", (60, None)),
])
def test_parse_pitch(text, expected):
    assert parse_pitch(text) == expected


@pytest.mark.parametrize("text", ["H4", "C", "", "C#b4", "128", "-1", "A9"])
def test_wrong_pitches(text):
    with pytest.raises(ValueError):
        parse_pitch(text)


def test_change_add_and_remove():
    musa = _musa()

    def change(editor):
        editor.remove(["1-0-67"])
        changed = editor.change([
            {"id": "1-480-69", "pitch": "Bb4"}, {"id": "1-960-71", "bar": 3, "beat": 2.5, "quarters": 0.5, "velocity": 30},
        ])
        return changed, editor.add([{"pitch": 66, "bar": 1, "beat": 1, "quarters": 1}])

    new, (changed, added) = edit(musa, change)
    assert (changed, added) == (["1-480-70", "1-4560-71"], ["1-0-66"])
    assert _names(new) == ["F#4", "Bb4", "C5", "D5", "E5", "F#5", "G5", "B4"]
    assert (new.notes[-1].bar_idx, new.notes[-1].start_ticks, new.notes[-1].end_ticks) == (2, 4560, 4800)
    assert new.notes[-1].velocity == 30
    assert len(new.bars) == 3  # it needs one more
    assert _names(musa)[:2] == ["G4", "A4"]  # the piece does not change
    new.segment(), new.harmony()


def test_two_notes_can_be_swapped():
    new, _ = edit(_musa(), lambda e: e.change([{"id": "1-0-67", "beat": 2}, {"id": "1-480-69", "beat": 1}]))
    assert _names(new)[:2] == ["A4", "G4"]


@pytest.mark.parametrize("change", [
    lambda e: e.remove(["1-0-60"]),
    lambda e: e.remove(["1-0-67", "1-0-67"]),
    lambda e: e.remove(["hello"]),
    lambda e: e.change([{"id": "1-0-67", "pitch": 60}, {"id": "1-0-67", "velocity": 5}]),
    lambda e: e.change([{"id": "1-0-67", "beat": 5}]),
    lambda e: e.add([{"pitch": 60, "bar": 1, "beat": 1, "quarters": 1, "track": 2}]),
    lambda e: e.add([{"pitch": 60, "bar": 9999, "beat": 1, "quarters": 1}]),
    lambda e: e.transpose(60),
    lambda e: e.transpose(1, 2, 1),
    lambda e: e.set_time_signature("4/5"),
    lambda e: e.set_tempo(0),
    lambda e: e.remove([f"1-{480 * i}-{n.pitch}" for i, n in enumerate(e.score.tracks[0].notes[:])]),
])
def test_wrong_changes(change):
    with pytest.raises(ValueError):
        edit(_musa(), change)


def test_transpose_the_piece():
    new, moved = edit(_musa(), lambda e: e.transpose(1))
    assert moved == 8
    assert _names(new) == ["Ab4", "Bb4", "C5", "Db5", "Eb5", "F5", "G5", "Ab5"]
    assert new.to_score().key_signatures == [(0, -4, "major")]
    back, _ = edit(new, lambda e: e.transpose(-1))
    assert _names(back) == _names(_musa())
    assert back.to_score().key_signatures == [(0, 1, "major")]


def test_transpose_an_octave_keeps_the_names():
    musa, _ = edit(_musa(), lambda e: e.change([{"id": "1-0-67", "pitch": "Cb5"}]))
    new, _ = edit(musa, lambda e: e.transpose(-12))
    assert _names(new)[0] == "Cb4"
    assert new.notes[0].pitch == 59


def test_transpose_some_bars():
    new, moved = edit(_musa(), lambda e: e.transpose(2, 2, 2))
    assert moved == 4
    assert _names(new) == ["G4", "A4", "B4", "C5", "E5", "F#5", "G#5", "A5"]
    assert new.to_score().key_signatures == [(0, 1, "major")]


def test_drums_are_not_transposed():
    score = _scale()
    score.tracks.append(TrackData("Drums", 0, True, [NoteEvent(0, 240, 36)]))
    new, _ = edit(musicaiz.Musa.from_score(score), lambda e: e.transpose(2))
    assert [n.pitch for n in new.notes if n.is_drum] == [36]


@pytest.mark.parametrize("bar_lines", [True, False])
def test_time_signature(bar_lines):
    new, _ = edit(_musa(bar_lines=bar_lines), lambda e: e.set_time_signature("3/4"))
    assert [(b.start_ticks, b.end_ticks) for b in new.bars] == [(0, 1440), (1440, 2880), (2880, 4320)]
    new, _ = edit(_musa(bar_lines=bar_lines), lambda e: e.set_time_signature("2/4", 1, 1))
    assert [(b.start_ticks, b.end_ticks, b.time_sig.time_sig) for b in new.bars] == [
        (0, 960, "2/4"), (960, 1920, "2/4"), (1920, 3840, "4/4"),
    ]


def test_tempo_and_key_of_some_bars():
    def change(editor):
        editor.set_tempo(120, 1, 1)
        editor.set_key_signature(-3, "minor", 2)

    score = edit(_musa(), change)[0].to_score()
    assert score.tempos == [(0, 120.0), (1920, 90.0)]
    assert score.key_signatures == [(0, 1, "major"), (1920, -3, "minor")]


def test_midi_notes_are_named_with_the_key():
    new, _ = edit(_musa(spelled=False), lambda e: e.set_key_signature(-3, "major"))
    new, _ = edit(new, lambda e: e.change([{"id": "1-0-67", "pitch": "G#4"}]))
    assert _names(new)[0] == "Ab4"


def test_find_errors():
    score = _scale()
    score.tracks[0].notes += [NoteEvent(0, 480, 67), NoteEvent(240, 480, 67), NoteEvent(1000, 1010, 50)]
    found = {kind: [(bar, n.start, n.pitch) for bar, _, n in notes] for kind, notes in find_errors(score).items()}
    assert found == {
        "repeated": [(0, 0, 67)], "overlapped": [(0, 240, 67)], "very_short": [(0, 1000, 50)],
    }
    assert find_errors(_scale()) == {}


def test_irregular_bars():
    score = _scale()
    assert irregular_bars(score) == []
    score.bar_lines = [0, 960, 1920, 3840]
    assert irregular_bars(score) == [0, 1]


def test_strange_notes():
    assert strange_notes(_musa()) == []
    new, _ = edit(_musa(), lambda e: e.change([{"id": "1-1440-72", "pitch": "Bb4"}]))
    assert [n.pitch for n, _ in strange_notes(new)] == [70]


def test_a_changed_musicxml_is_not_written_with_the_original(fixture_dir, tmp_path):
    musa = musicaiz.load(fixture_dir / "scores/minuet.musicxml")
    first = musa.notes[0]
    name = f"{first.instrument_idx + 1}-{first.start_ticks}-{first.pitch}"
    new, _ = edit(musa, lambda e: e.change([{"id": name, "pitch": first.pitch + 2}]))
    new.save(tmp_path / "new.musicxml")
    pitches = [n.pitch for n in musicaiz.load(tmp_path / "new.musicxml").notes]
    assert sorted(pitches) == sorted([first.pitch + 2, *(n.pitch for n in musa.notes[1:])])


def test_the_editor_checks_the_bars():
    editor = Editor(_scale())
    assert editor.tick(3, 1) == 3840
    assert editor.tick(2, 1.5) == 2160
    with pytest.raises(ValueError, match="no bar 0"):
        editor.tick(0, 1)


def test_grace_notes_and_repeats():
    score = _scale()
    score.tracks[0].grace_notes = [GraceNote(0, 66, 80, ("F", 1, 4)), GraceNote(1920, 73, 80, ("C", 1, 5))]
    score.repeats = [RepeatMark(1, "forward"), RepeatMark(1, "backward")]
    musa = musicaiz.Musa.from_score(score)
    new, _ = edit(musa, lambda editor: editor.transpose(12, 2, 2))
    assert [(g.pitch, g.spelling) for g in new.instruments[0].grace_notes] == [(66, ("F", 1, 4)), (85, ("C", 1, 6))]
    assert [g.pitch for g in musa.instruments[0].grace_notes] == [66, 73]  # the piece does not change
    new, _ = edit(musa, lambda editor: editor.set_time_signature("2/4"))
    assert [(m.bar, m.kind) for m in new.to_score().repeats] == [(2, "forward"), (3, "backward")]
    assert len(new.unfold().notes) == len(musa.unfold().notes) == 12
