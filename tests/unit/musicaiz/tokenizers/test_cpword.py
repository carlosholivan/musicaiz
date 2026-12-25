import pytest
import os
from pathlib import Path
import tempfile

from musicaiz.io import NoteEvent, ScoreData, TrackData
from musicaiz.loaders import Musa
from musicaiz.tokenizers import (
    CPWordTokenizer,
    CPWordTokenizerArguments
)


@pytest.fixture
def cpword_tokens(fixture_dir):
    tokens_path = fixture_dir / "tokenizers" / "cpword_tokens.txt"
    text_file = open(tokens_path, "r")
    # read whole file to a string
    yield text_file.read()


@pytest.fixture
def midi_sample(fixture_dir):
    return fixture_dir / "tokenizers" / "mmm_tokens.mid"


def test_CPWordTokenizer_tokenize(midi_sample, cpword_tokens):
    args = CPWordTokenizerArguments(sub_beat="SIXTEENTH", velocity=True)
    tokenizer = CPWordTokenizer(midi_sample, args)
    tokens = tokenizer.tokenize_file()
    assert tokens == cpword_tokens

    # write midi
    midi = CPWordTokenizer.tokens_to_musa(tokens)
    with tempfile.TemporaryDirectory() as output_path:
        path = os.path.join(output_path, 'midi.mid')
        midi.writemidi(path)
        assert Path(path).is_file()


def test_CPWordTokenizer_velocity_is_optional(midi_sample):
    musa = Musa(midi_sample)
    tokens = musa.tokenize("cpword")
    with_velocity = musa.tokenize("cpword", velocity=True)
    assert "VELOCITY=127" not in tokens and "VELOCITY=127" in with_velocity
    assert len(tokens.split()) == len(with_velocity.split())
    got = CPWordTokenizer.tokens_to_musa(tokens)
    assert [n.pitch for n in got.notes] == [n.pitch for n in musa.notes]


@pytest.mark.parametrize("sub_beat", ["SIXTEENTH", "THIRTY_SECOND", "SIXTY_FOUR"])
def test_CPWordTokenizer_sub_beat(sub_beat):
    # an empty bar, a change of time signature and tempo, and notes in thirty-seconds
    starts = [0, 24, 96] if sub_beat == "SIXTEENTH" else [0, 12, 24, 36, 96, 108]
    starts += [768, 960]
    score = ScoreData(
        resolution=96,
        tracks=[TrackData(program=5, notes=[NoteEvent(s, s + 48, 60 + i, 80) for i, s in enumerate(starts)])],
        time_signatures=[(0, 4, 4), (768, 3, 4)],
        tempos=[(0, 100), (768, 60)],
    )
    musa = Musa.from_score(score)
    tokens = musa.tokenize("cpword", sub_beat=sub_beat, quantize=False, velocity=True)
    got = CPWordTokenizer.tokens_to_musa(tokens, sub_beat=sub_beat, resolution=96)
    keys = ("start_ticks", "end_ticks", "pitch", "velocity", "instrument_prog", "bar_idx")
    assert [[getattr(n, k) for k in keys] for n in got.notes] == [[getattr(n, k) for k in keys] for n in musa.notes]
    assert [n.start_sec for n in got.notes] == pytest.approx([n.start_sec for n in musa.notes])
    assert [b.time_sig.time_sig for b in got.bars] == [b.time_sig.time_sig for b in musa.bars]


def test_CPWordTokenizer_num_programs(midi_sample):
    musa = Musa(midi_sample)
    program = musa.notes[0].instrument_prog
    assert musa.tokenize("cpword", num_programs=[program]) == musa.tokenize("cpword")
    assert musa.tokenize("cpword", num_programs=[program + 1]) == ""


def test_CPWordTokenizer_invalid_sub_beat(midi_sample):
    with pytest.raises(ValueError):
        CPWordTokenizer(midi_sample, CPWordTokenizerArguments(sub_beat="QUARTER"))
