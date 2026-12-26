import warnings

import pytest

import musicaiz as mz
from musicaiz.converters import LossyConversionWarning
from musicaiz.io import NoteEvent, ScoreData, TrackData, dump_midi, parse_midi
from musicaiz.io import NoteEvent, ScoreData, TrackData

LIBRARIES = ["symusic", "muspy", "pretty_midi", "music21"]


def _content(musa):
    score = musa.to_score()
    return {
        "notes": [
            sorted(
                (round(n.start / score.resolution, 4), round(n.end / score.resolution, 4), n.pitch, n.velocity)
                for n in t.notes
            )
            for t in score.tracks
        ],
        "tracks": [(t.program, t.is_drum, t.name) for t in score.tracks],
        "tempos": [(round(t / score.resolution, 3), round(bpm, 1)) for t, bpm in score.tempos],
        "meters": [(t / score.resolution, num, den) for t, num, den in score.meters()],
        # a file may repeat them in each track
        "keys": sorted({(t / score.resolution, fifths, mode) for t, fifths, mode in score.key_signatures}),
    }


@pytest.fixture
def piece():
    """A tempo, a meter and a key change, a triplet, a chord, drums and an overlapped unison."""
    return mz.Musa.from_score(ScoreData(
        resolution=480,
        tracks=[
            TrackData("Piano", 0, False, [
                NoteEvent(0, 160, 60, 70), NoteEvent(160, 320, 64, 71), NoteEvent(320, 480, 67, 72),
                NoteEvent(480, 1920, 61, 80), NoteEvent(480, 1920, 65, 90),
                NoteEvent(1920, 3000, 72, 80), NoteEvent(2400, 3360, 72, 60),
            ]),
            TrackData("Drums", 0, True, [NoteEvent(0, 240, 36, 100), NoteEvent(240, 480, 42, 50)]),
        ],
        tempos=[(0, 100.0), (1920, 80.0)],
        time_signatures=[(0, 4, 4), (1920, 3, 4)],
        key_signatures=[(0, -3, "minor"), (1920, 2, "major")],
    ))


def _convert(musa, library):
    pytest.importorskip(library)
    return getattr(musa, f"to_{library}")()


@pytest.mark.parametrize("library", LIBRARIES)
def test_round_trip(piece, library):
    obj = _convert(piece, library)
    expected = _content(piece)
    assert _content(getattr(mz, f"from_{library}")(obj)) == expected
    # mz.load finds the converter by itself
    assert _content(mz.load(obj)) == expected


@pytest.mark.parametrize("library", LIBRARIES)
@pytest.mark.parametrize("file", ["midis/midi_data.mid", "midis/midi_changes.mid", "scores/minuet.musicxml"])
def test_round_trip_files(fixture_dir, library, file):
    musa = mz.load(fixture_dir / file)
    assert _content(mz.load(_convert(musa, library))) == _content(musa)


@pytest.mark.parametrize("library", LIBRARIES)
def test_arguments_of_musa(piece, library):
    assert mz.load(_convert(piece, library), resolution=96).resolution == 96


def test_round_trip_keeps_the_analysis(fixture_dir):
    musa = mz.load(fixture_dir / "midis/midi_data.mid")
    got = mz.load(_convert(musa, "symusic"))
    assert got.key() == musa.key()
    assert [c.numeral for c in got.harmony()] == [c.numeral for c in musa.harmony()]


def test_symusic_reads_the_same_as_musicaiz(fixture_dir):
    symusic = pytest.importorskip("symusic")
    file = fixture_dir / "midis/midi_changes.mid"  # it repeats its time signatures in each track
    score = symusic.Score(str(file))
    got = mz.from_symusic(score)
    assert len(score.time_signatures) > len(got.to_score().time_signatures) == 3
    for unit in ("quarter", "second"):
        assert len(mz.from_symusic(score.to(unit)).notes) == len(mz.load(file).notes)
    assert sorted((n.start_ticks, n.end_ticks, n.pitch) for n in got.notes) == sorted(
        (n.start_ticks, n.end_ticks, n.pitch) for n in mz.load(file).notes
    )


def test_music21_reads_the_same_as_musicaiz(fixture_dir):
    music21 = pytest.importorskip("music21")
    file = fixture_dir / "scores/minuet.musicxml"  # transposing part, ties, pickup, grace note
    expected = mz.load(file).to_score()
    got = mz.from_music21(music21.converter.parse(str(file.resolve()))).to_score()

    def notes(score):
        return sorted(
            (n.start / score.resolution, n.end / score.resolution, n.pitch, n.spelling)
            for t in score.tracks for n in t.notes
        )

    def graces(score):
        return [(g.tick / score.resolution, g.pitch, g.spelling, g.type) for t in score.tracks for g in t.grace_notes]

    assert notes(got) == notes(expected)
    assert graces(got) == graces(expected) != []
    assert [b[1] / got.resolution for b in got.bars()] == [b[1] / expected.resolution for b in expected.bars()]


def test_music21_keyboard_and_chord_symbols():
    music21 = pytest.importorskip("music21")
    staves = [music21.stream.PartStaff([music21.note.Note(p, quarterLength=4)]) for p in ("C5", "C3")]
    staves[0].insert(0, music21.harmony.ChordSymbol("Cm"))
    other = music21.stream.Part([music21.note.Note("E4", quarterLength=4)])
    score = music21.stream.Score([*staves, other])
    score.insert(0, music21.layout.StaffGroup(staves))

    tracks = mz.from_music21(score).to_score().tracks

    assert [sorted(n.pitch for n in t.notes) for t in tracks] == [[48, 72], [64]]


def test_muspy_pickup_and_key():
    muspy = pytest.importorskip("muspy")
    music = muspy.Music(
        resolution=24,
        time_signatures=[muspy.TimeSignature(0, 3, 4)],
        key_signatures=[muspy.KeySignature(0, root=9, mode="minor"), muspy.KeySignature(24, root=3, mode="major")],
        barlines=[muspy.Barline(0), muspy.Barline(24)],
        tracks=[muspy.Track(notes=[muspy.Note(0, 60, 24), muspy.Note(24, 62, 72)])],
    )
    score = mz.from_muspy(music).to_score()
    # the pickup bar is completed with two beats of silence
    assert [b[:2] for b in score.bars()] == [(0, 72), (72, 144)]
    assert [n.start for n in score.tracks[0].notes] == [48, 72]
    assert score.key_signatures == [(0, 0, "minor"), (72, -3, "major")]


def test_lost_data_warns_once():
    muspy = pytest.importorskip("muspy")
    track = muspy.Track(notes=[muspy.Note(0, 60, 24)], annotations=[muspy.Annotation(0, "loud")])
    with pytest.warns(LossyConversionWarning, match="muspy: annotations") as record:
        mz.from_muspy(muspy.Music(resolution=24, tracks=[track, track]))
    assert len(record) == 1


def _performance():
    """Two instruments, one of them with a pedal, a bend and lyrics."""
    return ScoreData(
        96,
        [
            TrackData("Piano", 0, False, [NoteEvent(0, 96, 60)], [(0, 7, 100), (10, 64, 127), (90, 64, 0)], [(20, -8192)],
                      [(0, "la")]),
            TrackData("Bass", 33, False, [NoteEvent(48, 96, 40)], [(48, 10, 20)], [(50, 8191)]),
        ],
        tempos=[(0, 120.0)], time_signatures=[(0, 4, 4)], lyrics=[(5, "Canción")], markers=[(0, "Intro"), (48, "A")],
    )


def test_pedals_controls_bends_and_lyrics_are_kept():
    expected = _performance()
    musa = mz.Musa.from_score(expected)
    assert musa.instruments[0].pedals == [(10, 90)] and musa.markers == [(0, "Intro"), (48, "A")]
    assert parse_midi(dump_midi(musa.to_score())) == expected
    half = expected.rescale(48)
    assert half.tracks[0].pedals == [(5, 45)] and half.markers == [(0, "Intro"), (24, "A")]

    pytest.importorskip("symusic")
    got = mz.from_symusic(mz.to_symusic(musa)).to_score()
    assert (got.tracks, got.lyrics, got.markers) == (expected.tracks, expected.lyrics, expected.markers)
    symusic_score = mz.to_symusic(musa)
    symusic_score.tracks[0].controls = []  # only its pedals
    assert mz.from_symusic(symusic_score).instruments[0].controls == [(10, 64, 127), (90, 64, 0)]

    pytest.importorskip("pretty_midi")
    got = mz.from_pretty_midi(mz.to_pretty_midi(musa)).to_score()
    for a, b in zip(got.tracks, expected.tracks):
        assert (a.controls, a.pitch_bends) == (b.controls, b.pitch_bends)
    assert got.lyrics == [(0, "la"), (5, "Canción")]  # pretty_midi has the lyrics of all the tracks together

    pytest.importorskip("muspy")
    got = mz.from_muspy(mz.to_muspy(musa)).to_score()
    assert got.tracks[0].lyrics == [(0, "la")] and got.lyrics == [(5, "Canción")]


def test_nothing_lost_does_not_warn(piece):
    obj = _convert(piece, "symusic")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mz.from_symusic(obj)


@pytest.mark.parametrize("name", ["REMI", "Octuple"])
def test_miditok(fixture_dir, name):
    miditok = pytest.importorskip("miditok")
    symusic = pytest.importorskip("symusic")
    file = fixture_dir / "midis/midi_data.mid"
    tokenizer = getattr(miditok, name)(miditok.TokenizerConfig(use_programs=True))

    tokens = mz.load(file).tokenize(tokenizer)

    assert tokens.ids == tokenizer(symusic.Score(str(file))).ids
    assert len(mz.from_miditok(tokens, tokenizer).notes) == len(mz.load(file).notes)
    assert len(mz.from_miditok(tokens.ids, tokenizer).notes) == len(mz.load(file).notes)


def test_load_of_other_objects():
    with pytest.raises(TypeError, match="Cannot load a dict"):
        mz.load({})
