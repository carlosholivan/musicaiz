"""The tokenizers of the Anticipatory Music Transformer, BEAT and Agogic."""

import pytest

import musicaiz as mz
from musicaiz import tokenizers as mt
from musicaiz.io import NoteEvent, ScoreData, TrackData
from musicaiz.io.midi import dump_midi

RECENT = [
    (mt.AnticipationTokenizer, mt.AnticipationTokenizerArguments),
    (mt.BeatTokenizer, mt.BeatTokenizerArguments),
    (mt.AgogicTokenizer, mt.AgogicTokenizerArguments),
]


def _tokens(tmp_path, tokenizer, args, tracks, meter=(4, 4), resolution=100, **kwargs):
    """The tokens of some notes, which are the same in C and in Python. At 120 bpm, a tick is 5 ms."""
    score = ScoreData(resolution=resolution, tempos=[(0, 120.0)], time_signatures=[(0, *meter)], tracks=[
        TrackData(program=program, is_drum=drums, notes=[NoteEvent(*note) for note in notes])
        for program, drums, notes in tracks
    ])
    file = tmp_path / "piece.mid"
    file.write_bytes(dump_midi(score))
    tokens = tokenizer(file, args(**kwargs)).tokenize_file()
    slow = tokenizer(file, args(**kwargs))
    slow.midi_object.notes
    assert slow.tokenize_file() == tokens
    return tokens


def test_anticipation_example_of_the_paper(tmp_path):
    """A C4 of piano of 480 ms."""
    tokens = _tokens(tmp_path, *RECENT[0], [(0, False, [(0, 96, 60, 80)])])
    assert tokens == "TIME=0 DUR=48 NOTE=0-60"
    assert mt.AnticipationTokenizer.to_ids(tokens) == [[55026, 55025, 55025, 55025, 0, 10048, 11060]]
    assert mt.AnticipationTokenizer.from_ids([55026, 55025, 55025, 55025, 0, 10048, 11060]) == tokens


def test_anticipation_limits(tmp_path):
    tokens = _tokens(tmp_path, *RECENT[0], [(0, False, [(0, 4000, 60, 80)]), (3, True, [(30000, 30020, 36, 80)])])
    assert tokens == "TIME=0 DUR=999 NOTE=0-60 TIME=15000 DUR=10 NOTE=128-36"
    ids = mt.AnticipationTokenizer.to_ids(tokens)
    assert ids[1] == [55026, 0, 10010, 11000 + 128 * 128 + 36]  # after 100 seconds the time starts again
    assert mt.AnticipationTokenizer.from_ids(ids[1], start=15000) == "TIME=15000 DUR=10 NOTE=128-36"


def test_anticipation_ids_have_the_length_of_the_models():
    tokens = " ".join(f"TIME={i} DUR=10 NOTE=0-60" for i in range(1000))
    ids = mt.AnticipationTokenizer.to_ids(tokens)
    assert [len(s) for s in ids] == [1024, 1024, 958]
    assert all(s[0] == 55026 for s in ids)
    starts = [0, 340, 681]
    assert " ".join(mt.AnticipationTokenizer.from_ids(s, start) for s, start in zip(ids, starts)) == tokens


def test_anticipated_notes_go_to_their_place():
    controls = [27513 + 50, 27513 + 10010, 27513 + 11060]
    ids = [55027, *controls, 0, 10020, 11064, 5, 10000, 27512]  # the last one is a rest
    assert mt.AnticipationTokenizer.from_ids(ids) == "TIME=0 DUR=20 NOTE=0-64 TIME=50 DUR=10 NOTE=0-60"


def test_agogic_example_of_the_paper(tmp_path):
    piano = [(0, 100, p, 78) for p in (51, 58, 63, 67)] + [(100, 200, 53, 78)]
    tokens = _tokens(tmp_path, *RECENT[2], [(0, False, piano), (41, False, [(0, 100, 55, 78)])])
    assert tokens == (
        "TRACK=0 PROG=0 PITCH=51 DUR=49 VEL=19 PITCH=58 DUR=49 VEL=19 PITCH=63 DUR=49 VEL=19 PITCH=67 DUR=49 VEL=19 "
        "TRACK=1 PROG=41 PITCH=55 DUR=49 VEL=19 TSHIFT=49 TRACK=0 PROG=0 PITCH=53 DUR=49 VEL=19"
    )


def test_agogic_long_times(tmp_path):
    notes = [(0, 1000, 60, 127), (304, 305, 62, 1)]
    tokens = _tokens(tmp_path, *RECENT[2], [(0, True, notes)])
    assert tokens == "TRACK=0 PROG=128 PITCH=60 DUR=199 VEL=31 TSHIFT=99 TSHIFT=51 PITCH=62 DUR=0 VEL=0"


def test_beat(tmp_path):
    """A chord, a repeated note and one that goes on in the next beat."""
    piano = [(0, 100, 60, 80), (0, 100, 64, 90), (100, 125, 67, 70), (125, 225, 67, 71)]
    tokens = _tokens(tmp_path, *RECENT[1], [(0, False, piano), (9, True, [(50, 75, 36, 100)])])
    assert tokens == (
        "BAR TIME_SIG=4/4 TEMPO=120 "
        "INS=0 BEAT PIT=64 PAT=53 VEL=90 PIT=4 PAT=53 VEL=80 BEAT PIT=67 PAT=44 VEL=71 BEAT PIT=67 PAT=54 VEL=71 BEAT REST "
        "INS=128 BEAT PIT=36 PAT=3 VEL=100 BEAT REST BEAT REST BEAT REST"
    )
    notes = mt.BeatTokenizer.tokens_to_musa(tokens, resolution=100).to_score().tracks[0].notes
    assert sorted((n.start, n.end, n.pitch) for n in notes) == [(s, e, p) for s, e, p, _ in piano]


@pytest.mark.parametrize("meter, beats, ends", [((3, 8), 2, 150), ((7, 8), 4, 350), ((5, 4), 5, 500), ((1, 16), 1, 25)])
def test_beat_bars_without_whole_quarters(tmp_path, meter, beats, ends):
    tokens = _tokens(tmp_path, *RECENT[1], [(0, False, [(0, ends + 25, 60, 80)])], meter=meter)
    first, second = tokens.split("BAR ")[1:3]
    assert first.split().count("BEAT") == second.split().count("BEAT") == beats
    musa = mt.BeatTokenizer.tokens_to_musa(tokens, resolution=100)
    assert [(n.start_ticks, n.end_ticks) for n in musa.notes] == [(0, ends + 25)]
    assert musa.time_signature_changes[0]["time_sig"].time_sig == "%d/%d" % meter


@pytest.mark.parametrize("tokenizer, args", RECENT)
@pytest.mark.parametrize("name", ["midis/midi_changes.mid", "midis/midi_data.mid", "tokenizers/mmm_tokens.mid"])
def test_round_trip(fixture_dir, tokenizer, args, name):
    tokens = tokenizer(fixture_dir / name, args()).tokenize_file()
    again = tokenizer(tokenizer.tokens_to_musa(tokens), args()).tokenize_file()

    def notes(tokens):
        musa = tokenizer.tokens_to_musa(tokens)
        return sorted((n.start_ticks, n.end_ticks, n.pitch, n.instrument_prog, n.is_drum) for n in musa.notes)

    assert notes(tokens) and notes(again) == notes(tokens)
    assert tokenizer.get_tokens_analytics(tokens)["total_notes"] == len(notes(tokens))


@pytest.mark.parametrize("tokenizer, args", RECENT)
def test_what_is_not_valid(fixture_dir, tokenizer, args):
    file = fixture_dir / "midis" / "midi_changes.mid"
    with pytest.raises(ValueError):
        tokenizer(file)
    assert tokenizer(file, args(num_programs=[])).tokenize_file() == ""
    assert tokenizer(file, args(num_programs=[], prev_tokens=" GENRE=ROCK ")).tokenize_file() == "GENRE=ROCK"
    assert tokenizer(file, args(prev_tokens="GENRE=ROCK")).tokenize_file().startswith("GENRE=ROCK ")
    # only one pattern of BEAT is complete, with four short notes
    broken = "PAT=5 VEL=3 DUR=1 BAR INS=0 BEAT PIT=5 PAT=40 VEL=9 PIT=90 PAT=40 VEL=9 PAT=0 VEL=1 TIME=5 NOTE=0-60"
    assert len(tokenizer.tokens_to_musa(broken).notes) == (4 if tokenizer is mt.BeatTokenizer else 0)


def test_from_a_musa_object(fixture_dir):
    file = fixture_dir / "midis" / "midi_changes.mid"
    for name, (tokenizer, args) in zip(("anticipation", "beat", "agogic"), RECENT):
        assert mz.load(file).tokenize(name) == tokenizer(file, args()).tokenize_file()
