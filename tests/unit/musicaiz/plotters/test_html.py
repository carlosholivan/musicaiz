import re
from concurrent.futures import ThreadPoolExecutor

import pytest

import musicaiz
from musicaiz.io.musicxml import load_tree
from musicaiz.plotters.html import score_svg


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


@pytest.mark.parametrize("extension, start", [("png", b"\x89PNG"), ("svg", b"<?xml"), ("pdf", b"%PDF")])
def test_image(musa, tmp_path, extension, start):
    pytest.importorskip("matplotlib")
    path = musa.plot(tmp_path / f"roll.{extension}", bars=(2, 20), bars_per_row=8, dpi=50)
    assert path.read_bytes().startswith(start)


def test_score_image(musa, tmp_path):
    pytest.importorskip("verovio")
    pytest.importorskip("resvg_py")
    assert musa.plot(tmp_path / "s.png", view="score", bars=(3, 6)).read_bytes().startswith(b"\x89PNG")
    svg = musa.plot(tmp_path / "s.svg", view="score", bars=(3, 6)).read_text(encoding="utf-8")
    assert svg.count('class="measure') == 4
    assert "Phrase 1" in svg


def test_image_errors(musa, tmp_path):
    for options in ({"bars": (900, 901)}, {"bars": (5, 2)}, {"bars_per_row": 0}):
        with pytest.raises(ValueError):
            musa.plot(tmp_path / "roll.png", **options)
    with pytest.raises(ValueError):
        musa.plot(tmp_path / "score.pdf", view="score")
    with pytest.raises(ValueError):
        musa.plot(tmp_path / "roll.gif")


def test_unknown_view(musa, tmp_path):
    with pytest.raises(ValueError):
        musa.plot(tmp_path / "x.html", view="guitar")


@pytest.mark.parametrize("tokenizer", ["remi", "mmm", "cpword"])
def test_tokenize(musa, tokenizer):
    assert len(musa.tokenize(tokenizer).split()) > 100


def test_score_in_other_threads(fixture_dir):
    pytest.importorskip("verovio")
    score = musicaiz.load(fixture_dir / "scores/minuet.musicxml")
    for _ in range(2):  # each one is a new thread
        with ThreadPoolExecutor(1) as pool:
            assert pool.submit(score_svg, score).result()


def _elements(path):
    return [(e.tag, e.attrib, (e.text or "").strip()) for e in load_tree(path).iter()]


def test_changed_musicxml_is_written_again(fixture_dir, tmp_path):
    path = fixture_dir / "scores" / "minuet.musicxml"
    musa = musicaiz.load(path)
    musa.save(tmp_path / "same.musicxml")
    assert _elements(tmp_path / "same.musicxml") == _elements(path)
    musa.notes[0].pitch += 1
    expected = [(n.start_ticks, n.pitch) for n in musa.notes]
    musa.save(tmp_path / "changed.musicxml")
    assert [(n.start_ticks, n.pitch) for n in musicaiz.load(tmp_path / "changed.musicxml").notes] == expected
