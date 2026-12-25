import subprocess
import sys
import zipfile

import numpy as np
import pytest

import musicaiz
from musicaiz.io import NoteEvent, ScoreData, TrackData, read_notes, read_score
from musicaiz.io.abc import build_abc
from musicaiz.io.midi import dump_midi, parse_midi
from musicaiz.io.musicxml import build_musicxml, parse_musicxml


@pytest.fixture
def midi_sample(fixture_dir):
    return fixture_dir / "midis" / "midi_changes.mid"


@pytest.fixture
def xml_sample(fixture_dir):
    return fixture_dir / "scores" / "minuet.musicxml"


@pytest.mark.parametrize("module", ["eval", "features", "harmony", "plotters", "converters", "tokenizers", "algorithms"])
def test_each_module_can_be_the_first_import(module):
    subprocess.run([sys.executable, "-c", f"import musicaiz.{module}"], check=True)


def _events(score):
    r = score.resolution
    return sorted((n.start / r, n.end / r, n.pitch) for t in score.tracks for n in t.notes)


def _score(notes, **kwargs):
    track = TrackData(notes=[NoteEvent(s, e, p, 80) for s, e, p in notes])
    return ScoreData(480, [track], **{"tempos": [(0, 120.0)], "time_signatures": [(0, 4, 4)], **kwargs})


def test_import_only_needs_numpy():
    code = (
        "import sys, musicaiz; musicaiz.load; musicaiz.load_many; "
        "from musicaiz.features import segment; from musicaiz.harmony import analyze_harmony; "
        "heavy = {'pretty_midi', 'music21', 'matplotlib', 'pandas', 'torch', 'scipy', 'plotly', "
        "'networkx', 'verovio', 'symusic', 'seaborn', 'ruptures'}; "
        "found = heavy & set(sys.modules); assert not found, found"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_midi_equals_pretty_midi(midi_sample):
    pm = pytest.importorskip("pretty_midi").PrettyMIDI(str(midi_sample))
    expected = sorted(
        (round(n.start, 6), round(n.end, 6), n.pitch, n.velocity) for i in pm.instruments for n in i.notes
    )
    notes = read_notes(midi_sample)
    got = sorted(
        (round(float(n["start_sec"]), 6), round(float(n["end_sec"]), 6), int(n["pitch"]), int(n["velocity"]))
        for n in notes
    )
    assert np.allclose(got, expected, atol=2e-6)


def test_midi_round_trip(midi_sample):
    score = read_score(midi_sample)
    again = parse_midi(dump_midi(score))
    assert _events(again) == _events(score)
    assert np.allclose(again.tempos, score.tempos)
    assert again.time_signatures == score.time_signatures


def test_damaged_midi(tmp_path):
    file = tmp_path / "bad.mid"
    file.write_bytes(b"this is not midi")
    with pytest.raises(ValueError):
        read_score(file)


def test_tempo_changes():
    # 1 quarter at 60 bpm, 2 at 120 and the rest at 30
    score = _score([(0, 480, 60), (1440, 1920, 62)], tempos=[(0, 60), (480, 120), (1440, 30)])
    musa = musicaiz.Musa.from_score(score)
    assert [(n.start_sec, n.end_sec) for n in musa.notes] == [(0, 1), (2, 4)]


def test_many_tempo_changes(tmp_path):
    score = _score([(0, 480, 60), (4000, 4800, 62)], tempos=[(i * 100, 60 + i) for i in range(40)])
    file = tmp_path / "tempos.mid"
    file.write_bytes(dump_midi(score))
    musa = musicaiz.load(file)
    assert [(n.start_ticks, n.end_ticks) for n in musa.notes] == [(0, 480), (4000, 4800)]


def test_repeated_time_signature():
    # writing the same signature again must not create bars nor crash
    notes = [(i * 480, i * 480 + 480, 60) for i in range(16)]
    once = musicaiz.Musa.from_score(_score(notes))
    twice = musicaiz.Musa.from_score(_score(notes, time_signatures=[(0, 4, 4), (0, 4, 4), (3840, 4, 4)]))
    assert len(once.bars) == len(twice.bars) == 4
    assert [n.bar_idx for n in once.notes] == [n.bar_idx for n in twice.notes]


def test_musicxml(xml_sample):
    score = read_score(xml_sample)
    # the pickup beat is placed at the end of a complete bar
    assert _events(score) == [
        (2, 3, 72), (3, 4, 53), (3, 5, 77), (3, 6, 69), (3, 6, 72), (5, 6, 53), (5, 7, 76), (6, 9, 53),
    ]
    assert score.tempos == [(0, 90)]
    assert [t.name for t in score.tracks] == ["Clarinet in Bb", "Piano"]
    assert score.tracks[0].program == 71
    musa = musicaiz.load(xml_sample)
    assert len(musa.bars) == 3
    assert musa.notes[0].bar_idx == 0
    assert musa.key() == "F_MAJOR"  # there is an E# written


def test_mxl(xml_sample, tmp_path):
    file = tmp_path / "minuet.mxl"
    with zipfile.ZipFile(file, "w") as z:
        z.writestr("META-INF/container.xml", (
            '<container><rootfiles><rootfile full-path="score.xml"/></rootfiles></container>'
        ))
        z.write(xml_sample, "score.xml")
    assert _events(read_score(file)) == _events(read_score(xml_sample))


def test_musicxml_round_trip():
    # a held note under a melody, a triplet, and notes tied over the bar line
    notes = [(0, 1920, 60), (0, 480, 76), (480, 640, 77), (640, 800, 79), (800, 960, 77), (960, 2400, 76),
             (2400, 2520, 40), (2520, 2640, 43)]
    score = _score(notes)
    root = build_musicxml(score)
    assert _events(parse_musicxml(root)) == _events(score)
    assert len(root.findall(".//tie[@type='start']")) == len(root.findall(".//tie[@type='stop']"))
    # the held note is a single whole note
    assert [n.findtext("type") for n in root.iter("note") if n.findtext("pitch/octave") == "4"] == ["whole"]


def test_save_every_format(midi_sample, tmp_path):
    musa = musicaiz.load(midi_sample)
    for name in ("a.mid", "a.musicxml", "a.mxl"):
        musa.save(tmp_path / name, segments=not name.endswith("mid"), harmony=not name.endswith("mid"))
        assert len(musicaiz.load(tmp_path / name).notes) > 0.9 * len(musa.notes)


def test_abc(tmp_path):
    pytest.importorskip("symusic")
    file = tmp_path / "scale.abc"
    file.write_text("X:1\nT:Scale\nM:4/4\nL:1/4\nK:C\nCDEF|GABc|\n")
    assert [int(n["pitch"]) for n in read_notes(file)] == [60, 62, 64, 65, 67, 69, 71, 72]


def test_write_abc():
    # a tied note, a triplet, an accidental, two rhythms at once and a change of key and time signature
    score = ScoreData(
        resolution=480,
        tracks=[TrackData("Solo", 73, notes=[
            NoteEvent(0, 480, 62), NoteEvent(480, 640, 66), NoteEvent(640, 800, 65), NoteEvent(800, 960, 64),
            NoteEvent(1440, 2400, 69), NoteEvent(1920, 3360, 60), NoteEvent(2400, 2880, 70), NoteEvent(2880, 3360, 81),
        ])],
        tempos=[(0, 90)],
        time_signatures=[(0, 4, 4), (1920, 3, 4)],
        key_signatures=[(0, 2, "major"), (1920, -1, "major")],
    )
    assert build_abc(score, "Test").splitlines() == [
        "X:1", "T:Test", "M:4/4", "L:1/8", "Q:1/4=90", "%%score (1 2)", "K:D",
        'V:1 clef=treble name="Solo"', "%%MIDI channel 1", "%%MIDI program 73",
        "D2 (3:2:3 F =F E z2 A2- |", "%%MIDI program 73", "[K:F] [M:3/4] A2 B2 a2 |]",
        "V:2 clef=treble", "%%MIDI channel 1", "%%MIDI program 73",
        "z8 |", "%%MIDI program 73", "[K:F] [M:3/4] C6 |]",
    ]


@pytest.mark.parametrize("name", ["midi_data.mid", "midi_changes.mid"])
def test_abc_round_trip(fixture_dir, tmp_path, name):
    pytest.importorskip("symusic")
    musa = musicaiz.load(fixture_dir / "midis" / name)
    musa.save(tmp_path / "piece.abc")
    got = musicaiz.load(tmp_path / "piece.abc")

    def notes(m):
        # the times are rounded to a 24th of a quarter
        return sorted((round(n.start_ticks / m.resolution * 24), n.pitch) for n in m.notes)

    assert len(got.notes) == len(musa.notes)
    assert all(abs(a[0] - b[0]) <= 2 for a, b in zip(notes(got), notes(musa)))
    assert {n.instrument_prog for n in got.notes} == {n.instrument_prog for n in musa.notes}
    assert len(got.bars) in (len(musa.bars), len(musa.bars) + 1)
    with pytest.raises(ValueError):
        musa.save(tmp_path / "piece.abc", segments=True)


def test_abc_chords_start_together(tmp_path):
    pytest.importorskip("symusic")
    file = tmp_path / "chord.abc"
    file.write_text("X:1\nT:Chord\nM:4/4\nL:1/4\nK:C\n[CEGBd]4|\n")
    assert {int(n["start_tick"]) for n in read_notes(file)} == {0}


def test_unknown_format(tmp_path):
    file = tmp_path / "song.wav"
    file.write_bytes(b"")
    with pytest.raises(ValueError):
        read_score(file)


@pytest.mark.parametrize("workers", [1, 2])
def test_load_many(fixture_dir, tmp_path, workers):
    for i in range(6):
        (tmp_path / f"{i}.mid").write_bytes((fixture_dir / "midis" / "midi_data.mid").read_bytes())
    (tmp_path / "3.mid").write_bytes(b"broken")
    batch = musicaiz.load_many(tmp_path, workers=workers, chunksize=2)
    results = list(batch)
    assert [p.name for p, _ in results] == ["0.mid", "1.mid", "2.mid", "4.mid", "5.mid"]
    assert all(len(notes) for _, notes in results)
    assert [p.name for p in batch.errors] == ["3.mid"]


def test_load_many_musa(fixture_dir):
    (_, musa), *_ = musicaiz.load_many(fixture_dir / "midis", func=musicaiz.load, workers=2, chunksize=1)
    assert musa.notes and repr(musa).startswith("Musa(")


def _musicxml_part(tmp_path, *measures):
    file = tmp_path / "score.musicxml"
    file.write_text(
        '<score-partwise><part-list><score-part id="P1"><part-name/></score-part></part-list><part id="P1">'
        + "".join(f"<measure>{m}</measure>" for m in measures) + "</part></score-partwise>"
    )
    return [(n.start, n.end, n.pitch) for n in read_score(file).tracks[0].notes]


_FOUR_FOUR = "<attributes><divisions>96</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>"


def _musicxml_note(duration, extra=""):
    return f"<note>{extra}<pitch><step>C</step><octave>4</octave></pitch><duration>{duration}</duration></note>"


def test_musicxml_cue_notes(tmp_path):
    # many scores write cadenzas and small notes as cues
    notes = _musicxml_part(tmp_path, _FOUR_FOUR + _musicxml_note(96) + _musicxml_note(288, "<cue/>"))
    assert notes == [(0, 96, 60), (96, 384, 60)]


def test_musicxml_ties(tmp_path):
    start, stop = '<tie type="start"/>', '<tie type="stop"/>'
    # over the bar line
    notes = _musicxml_part(tmp_path, _FOUR_FOUR + _musicxml_note(384, start), _musicxml_note(384, stop))
    assert notes == [(0, 768, 60)]
    # a tie that is left open does not reach a later note
    rest = "<note><rest/><duration>288</duration></note>"
    notes = _musicxml_part(tmp_path, _FOUR_FOUR + _musicxml_note(96, start) + rest, _musicxml_note(384, stop))
    assert notes == [(0, 96, 60), (384, 768, 60)]
    # two voices with ties in the same pitch
    voices = _musicxml_note(384, start) + "<backup><duration>192</duration></backup>" + _musicxml_note(192, start)
    voices = _FOUR_FOUR + voices
    notes = _musicxml_part(tmp_path, voices, _musicxml_note(96, stop + start) + _musicxml_note(96, stop))
    assert sum(end - start for start, end, _ in notes) == 768
    # the voice with the end of the tie is written before the one with the start
    back = "<backup><duration>192</duration></backup>"
    forward = "<forward><duration>96</duration></forward>"
    voices = forward + _musicxml_note(96, stop) + back + _musicxml_note(96, start) + rest.replace("288", "384")
    assert _musicxml_part(tmp_path, _FOUR_FOUR + voices) == [(0, 192, 60)]


def test_musicxml_rest_longer_than_the_bar(tmp_path):
    # a silent part must not move the notes of the others
    rest = "<note><rest/><duration>768</duration></note>"
    file = tmp_path / "score.musicxml"
    file.write_text(
        '<score-partwise><part-list><score-part id="P1"><part-name/></score-part><score-part id="P2"><part-name/>'
        f'</score-part></part-list><part id="P1">{f"<measure>{_FOUR_FOUR}{_musicxml_note(384)}</measure>" * 2}</part>'
        f'<part id="P2">{f"<measure>{_FOUR_FOUR}{rest}</measure>" * 2}</part></score-partwise>'
    )
    score = read_score(file)
    assert [(n.start, n.end) for n in score.tracks[0].notes] == [(0, 384), (384, 768)]
    assert score.bar_lines == [0, 384, 768]
