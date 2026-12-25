import re

import pytest

import musicaiz


@pytest.fixture
def musa(fixture_dir):
    return musicaiz.load(fixture_dir / "midis" / "midi_changes.mid")


def test_pianoroll(musa, tmp_path):
    page = musa.plot(tmp_path / "roll.html").read_text(encoding="utf-8")
    assert "<title>midi_changes" in page
    assert "Phrase 1" in page
    # it must work without connection
    assert not re.search(r'(src|href)="https?:', page)


def test_title_is_escaped(musa):
    from musicaiz.plotters import pianoroll_html

    assert "<script>alert" not in pianoroll_html(musa, title="<script>alert(1)</script>")


def test_score(fixture_dir, tmp_path):
    pytest.importorskip("verovio")
    musa = musicaiz.load(fixture_dir / "scores" / "minuet.musicxml")
    page = musa.plot(tmp_path / "score.html", view="score").read_text(encoding="utf-8")
    assert "<svg" in page
    assert "Clarinet" in page


def test_unknown_view(musa, tmp_path):
    with pytest.raises(ValueError):
        musa.plot(tmp_path / "x.html", view="guitar")


@pytest.mark.parametrize("tokenizer", ["remi", "mmm", "cpword"])
def test_tokenize(musa, tokenizer):
    assert len(musa.tokenize(tokenizer).split()) > 100
