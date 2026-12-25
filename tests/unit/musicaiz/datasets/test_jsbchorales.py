import pytest

from .asserts import _assert_tokenize
from musicaiz.datasets import JSBChorales
from musicaiz.datasets.utils import tokenize_dataset_command
from musicaiz.tokenizers import MMMTokenizerArguments


@pytest.fixture
def dataset_path(fixture_dir):
    return fixture_dir / "datasets" / "jsbchorales"


def test_JSBChorales_tokenize(dataset_path):
    # initialize tokenizer args
    args = MMMTokenizerArguments(
        prev_tokens="",
        windowing=False,
        time_unit="SIXTEENTH",
        num_programs=None,
        shuffle_tracks=True,
        track_density=False,
        time_sig=True,
        velocity=True,
        tempo=False
    )
    # initialize dataset
    dataset = JSBChorales()
    assert dataset.name == "jsb_chorales"
    _assert_tokenize(dataset_path, dataset, args)


def test_JSBChorales_command(fixture_dir, tmp_path, capsys):
    argv = [str(fixture_dir / "datasets" / "jsbchorales"), str(tmp_path), "--window-size", "2", "--hop-length", "2"]
    tokenize_dataset_command(JSBChorales(), argv)
    tokens = (tmp_path / "train" / "token-sequences.txt").read_text()
    assert "TIME_SIG=4/4" in tokens and "VELOCITY=" in tokens
    assert (tmp_path / "vocabulary.txt").is_file()
    assert "tokens in the vocabulary" in capsys.readouterr().out
