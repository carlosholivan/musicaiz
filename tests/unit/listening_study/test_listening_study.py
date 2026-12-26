import json
import random
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

import musicaiz
from musicaiz.io import NoteEvent, ScoreData, TrackData

FOLDER = Path(__file__).parents[3] / "listening_study"


def write_pieces(folder, count, seed, bars=5):
    folder.mkdir()
    rng = random.Random(seed)
    for i in range(count):
        notes = [NoteEvent(k * 240, k * 240 + 240, rng.choice([60, 62, 64, 65, 67, 69, 71, 72])) for k in range(8 * bars)]
        score = ScoreData(480, [TrackData(notes=notes)], [(0, 90 + i)], [(0, 4, 4)])
        musicaiz.Musa.from_score(score).save(folder / f"secret_{folder.name}_{i}.mid")


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    pytest.importorskip("scipy")
    path = tmp_path_factory.mktemp("study")
    write_pieces(path / "reference", 24, 0)
    write_pieces(path / "real", 8, 1)
    write_pieces(path / "model", 8, 2)
    write_pieces(path / "short", 8, 3, bars=2)
    run("build.py", path / "out", "--reference", path / "reference", "--system", f"real={path / 'real'}",
        "--system", f"model={path / 'model'}", "--excerpts", 8, "--bars", 4, "--contact", "</script><b>")
    return path


def run(script, *args, check=True):
    done = subprocess.run([sys.executable, FOLDER / script, *map(str, args)], capture_output=True, text=True)
    assert not check or done.returncode == 0, done.stderr
    return done


def page_data(study):
    html = (study / "out" / "index.html").read_text(encoding="utf-8")
    return html, json.JSONDecoder().raw_decode(html, html.index("const DATA = ") + 13)[0]


def test_page_does_not_tell_the_systems(study):
    html, data = page_data(study)
    assert "secret" not in html and "model" not in json.dumps(data)
    assert data["contact"] == "</script><b>" and html.count("</script>") == 1
    # the notes and nothing else: without tempo nor files
    assert all(len(note) == 3 for notes in data["music"].values() for note in notes)


def test_everything_is_heard_the_same(study):
    _, data = page_data(study)
    key = json.loads((study / "out" / "key.json").read_text())["excerpts"]
    assert Counter(e["system"] for e in key.values()) == {"real": 8, "model": 8}
    for heard in data["lists"]:
        first, again = heard[:8], heard[8:]
        assert len(set(first)) == 8 and len(again) == 3 and set(again) <= set(first[:4])
        assert Counter(key[e]["system"] for e in first) == {"real": 4, "model": 4}
    # two participants hear all of them
    assert set(Counter(e for heard in data["lists"][:10] for e in heard[:8]).values()) == {5}


def test_pieces_that_are_too_short(study):
    done = run("build.py", study / "bad", "--reference", study / "reference", "--system", f"real={study / 'real'}",
               "--system", f"short={study / 'short'}", "--excerpts", 8, "--bars", 4, check=False)
    assert done.returncode and "short only has 0 pieces" in done.stderr


def test_analysis(study):
    _, data = page_data(study)
    answers = study / "answers"
    answers.mkdir()
    key = json.loads((study / "out" / "key.json").read_text())["excerpts"]
    for p in range(8):
        given = [
            {"excerpt": e, "like": 6 if key[e]["system"] == "real" else 2, "sense": 1 + (p + i) % 7,
             "human": 1 + (p * i) % 7, "known": False}
            for i, e in enumerate(data["lists"][p])
        ]
        person = {"study": data["study"], "id": str(p), "answers": given}
        (answers / f"{p}.json").write_text(json.dumps(person))
        (answers / f"{p} (1).json").write_text(json.dumps(person))  # sent twice
    # one that changes a lot when a piece comes back, one that left and one of another study
    for i, a in enumerate(given):
        a["like"] = 1 if i < 8 else 7
    (answers / "a.json").write_text(json.dumps({**person, "id": "a"}))
    (answers / "b.json").write_text(json.dumps({**person, "id": "b", "answers": given[:5]}))
    (answers / "c.json").write_text(json.dumps({**person, "id": "c", "study": "other"}))
    done = run("analyse.py", study / "out", answers, "--save", study / "result.json")
    assert "10 participants: 8 count, 1 did not finish and 1 were not consistent" in done.stdout
    assert "c.json does not count" in done.stderr
    result = json.loads((study / "result.json").read_text())
    assert result["questions"]["like"]["agreement"] == pytest.approx(1)
    assert re.search(r"real +\+2\.00 ", done.stdout) and re.search(r"model +-2\.00 ", done.stdout)
    assert not result["simulated"]


def test_adjusted_p_values():
    pytest.importorskip("scipy")
    sys.path.insert(0, str(FOLDER.parent / "scripts"))
    try:
        from validate_listeners import adjusted
    finally:
        sys.path.pop(0)
    np.testing.assert_allclose(adjusted([0.01, 0.04, 0.03, 0.5]), [0.04, 0.16 / 3, 0.16 / 3, 0.5])
