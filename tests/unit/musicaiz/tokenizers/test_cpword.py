import pytest
import os
from pathlib import Path
import tempfile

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
