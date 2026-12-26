import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import musicaiz
from musicaiz.io import NoteEvent, ScoreData, TrackData

DEMO = Path(__file__).parents[3] / "demo"


@pytest.fixture(scope="module")
def mz():
    sys.path.insert(0, str(DEMO))
    try:
        import analysis
        yield analysis
    finally:
        sys.path.remove(str(DEMO))


@pytest.mark.parametrize("name", ["minuet_in_g.musicxml", "minuet_performance.mid", "short_fugue.abc"])
def test_every_analysis_of_the_examples(mz, name, tmp_path):
    piece = mz.read_piece(str(DEMO / "examples" / name))
    assert "| **Key** |" in mz.summary(piece)
    assert "&lt;svg" in mz.draw_score(piece, 1, 8)
    for draw in (mz.draw_pianoroll, mz.draw_voices, mz.draw_melody):
        assert draw(piece).startswith('<iframe sandbox="allow-scripts"')
    chords, cadences = mz.harmony_tables(piece)
    assert chords and cadences and mz.segments_table(piece)
    image, table, _ = mz.motifs(piece, tmp_path)
    assert Path(image).exists() and table
    assert mz.difficulty_table(piece)[0]
    assert all(mz.tokenize(piece, t) for t in mz.TOKENIZERS)
    assert all(musicaiz.load(f).notes for f in mz.write_files(piece, tmp_path))
    assert mz.sound(piece)[1].any()
    assert ("align()" in mz.summary(piece)) == ("performance" in name)
    image, table, text = mz.fugue(piece, tmp_path)
    assert (image is not None) == ("fugue" in name)
    if image:
        assert [row[2] for row in table if row[0] == "subject"] == [1, 3, 5, 9, 12]
    else:
        assert "does not look like a fugue" in text


def test_the_text_of_a_file_cannot_leave_its_frame(mz):
    name = '"></iframe><script>alert(1)</script>'
    score = ScoreData(480, [TrackData(name, notes=[NoteEvent(480 * i, 480 * i + 480, 60 + i, 80) for i in range(10)])])
    piece = mz.Piece(name, musicaiz.Musa.from_score(score))
    for page in (mz.draw_pianoroll(piece), mz.draw_score(piece, 1, 3)):
        assert page.count("<") == 2 and page.count('"') == 6
    assert "<" not in mz.summary(piece)


def test_files_that_are_not_valid(mz, tmp_path):
    track = b"\x00\x90\x3c\x40\xff\xff\xff\x7f\x80\x3c\x00\x00\xff\x2f\x00"  # a note that lasts for years
    files = {
        "long.mid": b"MThd" + struct.pack(">IHHH", 6, 0, 1, 1) + b"MTrk" + struct.pack(">I", len(track)) + track,
        "damaged.mid": b"nothing", "page.html": b"", "big.xml": b" " * (mz.MAX_SCORE_BYTES + 1),
    }
    for name, contents in files.items():
        (tmp_path / name).write_bytes(contents)
        with pytest.raises(mz.DemoError, match=name) as error:
            mz.read_piece(str(tmp_path / name))
        assert str(tmp_path) not in str(error.value)


def test_evaluate(mz):
    files = [str(DEMO / "examples" / n) for n in ("minuet_in_g.musicxml", "short_fugue.abc")] * 2
    rows, text, latex = mz.evaluate(files, files, ["core"])
    assert len(rows) == 16 and "4 pieces against 4" in text and "tabular" in latex
    with pytest.raises(mz.DemoError, match="at least 4"):
        mz.evaluate(files[:3], files, ["core"])


def test_publish_tries_the_free_computers_too(capsys):
    errors = pytest.importorskip("huggingface_hub.errors")
    sys.path.insert(0, str(DEMO))
    try:
        import publish
    finally:
        sys.path.remove(str(DEMO))

    class Api:
        allowed = ("zero-a10g",)

        def repo_exists(self, repo, repo_type):
            return False

        def create_repo(self, repo, space_hardware, **_):
            if space_hardware not in self.allowed:
                response = type("Response", (), {"status_code": 402, "headers": {}, "request": None})()
                raise errors.HfHubHTTPError("It needs PRO.", response=response)

    publish.create(Api(), "someone/musicaiz", private=False)
    assert "zero-a10g" in capsys.readouterr().out
    Api.allowed = ()
    with pytest.raises(SystemExit, match="did not let this account"):
        publish.create(Api(), "someone/musicaiz", private=False)


def test_the_sound_of_a_video(mz, tmp_path):
    if shutil.which("ffmpeg") is None:
        pytest.skip("It needs ffmpeg.")
    video, silent = tmp_path / "video.mp4", tmp_path / "silent.mp4"
    image = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:d=2"]
    tone = ["-f", "lavfi", "-i", "sine=440:d=2", "-c:a", "aac"]
    subprocess.run([*image, *tone, "-c:v", "mpeg4", str(video)], check=True)
    subprocess.run([*image, "-c:v", "mpeg4", str(silent)], check=True)
    samples, rate, cut = mz._read_sound(video)
    assert abs(len(samples) / rate - 2) < 0.1 and not cut
    assert abs(np.abs(np.fft.rfft(samples[:rate, 0])).argmax() - 440) <= 1
    with pytest.raises(mz.DemoError, match="has no sound"):
        mz._read_sound(silent)
    playlist = tmp_path / "playlist.mp4"  # it must not open other files
    playlist.write_text(f"#EXTM3U\n#EXTINF:2,\n{video}\n#EXT-X-ENDLIST\n")
    with pytest.raises(mz.DemoError, match="has no sound"):
        mz._read_sound(playlist)
