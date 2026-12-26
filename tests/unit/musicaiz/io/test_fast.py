"""The versions in C and in Python give the same, and what is made later is the same as what is made at once."""

import copy
import importlib.util
import pickle
import random
from pathlib import Path

import pytest

import musicaiz as mz
from musicaiz.io import TrackData, midi, read_score
from musicaiz.tokenizers import REMITokenizer, REMITokenizerArguments

FILES = sorted(p for p in Path("tests/fixtures").rglob("*.mid*") if p.is_file())
in_c = pytest.mark.skipif(midi._fast is None, reason="installed without a C compiler")


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("check_fast", "scripts/check_fast.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@in_c
@pytest.mark.parametrize("file", FILES, ids=lambda f: f.name)
def test_same_notes_and_tokens(script, file):
    assert script.check((file, True, True)) == "same"


@in_c
def test_same_with_random_bytes(script):
    rng = random.Random(0)
    header = b"MThd\0\0\0\6\0\1\0\1\0\x60MTrk\0\0\1\0"
    kinds = [0, 1, 60, 64, 0x80, 0x90, 0x99, 0xC0, 0xE0, 0xF0, 0xF7, 0xF8, 0xFF, 0x03, 0x51, 0x58, 0x59]
    for size in range(1000):
        data = bytes(rng.choice(kinds) for _ in range(size % 200))
        assert script.same_notes(header + data)


@in_c
@pytest.mark.parametrize("data", [
    b"", b"MThd", b"MThd\0\0\0\6\0\1\0\1\xe8\x28", b"MThd\0\0\0\6\0\1\0\1\0\0", b"MThd\xff\xff\xff\xff\0\1\0\1\0\x60",
    b"RIFF....MThd\0\0\0\6\0\1\0\1\0\x60MTrk\xff\xff\xff\xff\0\x90\x40\x40\x81",
])
def test_same_errors(script, data):
    assert script.same_notes(data)


def _state(musa):
    return (
        [{**vars(n), **{slot: getattr(n, slot) for slot in n.__slots__}} for n in musa.notes],
        [repr(x) for x in (*musa.bars, *musa.beats, *musa.subbeats, *musa.instruments)],
        [(t["tempo"], t["ms"]) for t in musa.tempo_changes], musa.instruments_progs, musa.total_bars, musa.resolution,
    )


@pytest.mark.parametrize("kwargs", [{}, {"quantize": True}, {"tonality": "E_FLAT_MAJOR", "resolution": 48}])
def test_a_file_loads_the_same_as_its_score(fixture_dir, kwargs):
    file = fixture_dir / "midis" / "midi_changes.mid"
    expected = _state(mz.Musa.from_score(read_score(file), **kwargs))
    for name in ("notes", "bars", "total_bars", "tempo_changes"):  # whatever is asked for first
        musa = mz.load(file, **kwargs)
        assert musa._untouched
        getattr(musa, name)
        assert not musa._untouched
        assert _state(musa) == expected
    assert _state(pickle.loads(pickle.dumps(mz.load(file, **kwargs)))) == expected
    assert _state(copy.deepcopy(mz.load(file, **kwargs))) == expected


def test_what_is_written_before_reading_stays(fixture_dir):
    file = fixture_dir / "midis" / "midi_changes.mid"
    musa = mz.load(file)
    musa.notes = []
    assert len(musa.bars) == len(mz.load(file).bars) and musa.notes == []
    assert REMITokenizer(musa, REMITokenizerArguments(quantize=False)).tokenize_file() == "\n"


def test_missing_attributes(fixture_dir):
    file = fixture_dir / "midis" / "midi_changes.mid"
    for obj in (mz.load(file), mz.load(file).to_score().tracks[0], read_score(file).tracks[0]):
        assert not hasattr(obj, "something")


def test_load_fails_at_once(fixture_dir, tmp_path):
    with pytest.raises(ValueError):
        mz.load(fixture_dir / "midis" / "midi_changes.mid", tonality="H_MAJOR")
    # a bar of 1/128 has less than a tick
    file = tmp_path / "short.mid"
    events = b"\0\xff\x58\x04\1\7\x18\x08\0\x90\x40\x40\x81\0\x80\x40\0"
    file.write_bytes(b"MThd\0\0\0\6\0\0\0\1\0\x10MTrk\0\0\0" + bytes([len(events)]) + events)
    with pytest.raises(ValueError):
        mz.load(file)


def test_lazy_track_equals_its_list(fixture_dir):
    data = (fixture_dir / "midis" / "midi_changes.mid").read_bytes()
    score, slow = midi.parse_midi(data), midi._parse_midi(data)
    assert score.end == slow.end
    assert pickle.loads(pickle.dumps(score)) == copy.deepcopy(score) == score == slow
    score.tracks[0].notes.clear()
    assert score.end == max(n.end for t in slow.tracks[1:] for n in t.notes)


def test_remi_needs_enough_resolution(fixture_dir):
    musa = mz.load(fixture_dir / "midis" / "midi_changes.mid", resolution=2)
    with pytest.raises(ValueError, match="too few"):
        REMITokenizer(musa, REMITokenizerArguments(sub_beat="SIXTY_FOUR")).tokenize_file()


def _file(*events):
    chunk = b"".join(events) + b"\0\xff\x2f\0"
    return b"MThd\0\0\0\6\0\1\0\1\0\x60MTrk" + len(chunk).to_bytes(4, "big") + chunk


@pytest.mark.parametrize("parse", [midi.parse_midi, midi._parse_midi])
def test_controls_go_to_the_track_of_their_program(parse):
    """The ones before the first note go to the track that starts after them, as in symusic."""
    note = b"\1\x90\x3c\x40\1\x80\x3c\0"
    score = parse(_file(
        b"\0\xb0\7\x64", b"\0\xc0\5", note, b"\1\xb0\7\x32", b"\0\xc0\6", b"\1\xb0\x0b\x09", b"\0\xe0\0\x40", note,
        b"\0\xb0\1\1", b"\0\xc0\5", b"\0\xb0\1\2", b"\0\xc0\7", b"\0\xb0\1\3", b"\0\xff\5\2la", b"\0\xff\6\1A", b"\0\xff\5\0",
    ))
    assert [(t.program, t.controls, t.pitch_bends) for t in score.tracks] == [
        (5, [(0, 7, 100), (3, 7, 50), (6, 1, 2)], []), (6, [(4, 11, 9), (6, 1, 1)], [(4, 0)]),
    ]
    assert score.tracks[0].lyrics == [(6, "la")] and score.markers == [(6, "A")]


def test_pedals():
    controls = [(0, 64, 0), (1, 64, 64), (2, 64, 100), (3, 7, 0), (4, 64, 63), (5, 64, 1), (6, 64, 127)]
    assert TrackData(controls=controls).pedals == [(1, 4)]
