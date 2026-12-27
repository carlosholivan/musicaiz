import json
import shutil
import sys

import pytest

import musicaiz
from musicaiz.__main__ import main
from musicaiz.mcp import create_server
from tests.unit.musicaiz.features.test_fugue import _fugue

try:
    import anyio
    from mcp import Client, StdioServerParameters
except ImportError:
    Client = None

needs_mcp = pytest.mark.skipif(Client is None, reason="mcp needs Python 3.11 or later")


@pytest.fixture
def folder(tmp_path, fixture_dir):
    shutil.copy(fixture_dir / "scores/minuet.musicxml", tmp_path)
    shutil.copy(fixture_dir / "midis/midi_data.mid", tmp_path)
    _fugue().save(tmp_path / "fugue.mid")
    return tmp_path


def _run(server, *calls):
    """The results of several tools in a session. An error is an ``Exception`` with its text."""
    async def session():
        results = []
        async with Client(server) as client:
            for name, arguments in calls:
                answer = await client.call_tool(name, arguments)
                texts = [c.text for c in answer.content if c.type == "text"]
                if answer.is_error:
                    results.append(Exception(texts[0]))
                elif texts and texts[0].startswith("{"):
                    results.append(json.loads(texts[0]))
                else:
                    results.append(answer.content)
        return results
    return anyio.run(session)


@needs_mcp
def test_the_tools_explain_themselves(folder):
    async def tools():
        async with Client(create_server(folder)) as client:
            return (await client.list_tools()).tools
    found = {tool.name: tool for tool in anyio.run(tools)}
    assert {
        "load_score", "read_notes", "analyze_harmony", "find_segments", "find_fugue", "find_motifs", "rate_difficulty",
        "measure_score", "evaluate_folders", "check_score", "edit_notes", "undo", "save_score", "draw_score",
    } <= set(found)
    assert all(tool.description and tool.title for tool in found.values())
    assert found["read_notes"].annotations.read_only_hint
    assert found["save_score"].annotations.destructive_hint


@needs_mcp
def test_transcribe_a_recording(folder, monkeypatch):
    from musicaiz.mcp import server

    asked = []

    def transcribe(file, model):
        asked.append((file.name, model))
        return _fugue()

    monkeypatch.setattr(server.musicaiz, "transcribe", transcribe)
    (folder / "take.wav").write_bytes(b"")
    loaded, again, harmony, missing, outside = _run(
        create_server(folder), ("transcribe_recording", {"path": "take.wav", "model": "piano"}),
        ("transcribe_recording", {"path": "take.wav"}), ("analyze_harmony", {"score": "take"}),
        ("transcribe_recording", {"path": "other.wav"}), ("transcribe_recording", {"path": "../take.wav"}),
    )
    assert asked == [("take.wav", "piano"), ("take.wav", "basic-pitch")]
    assert (loaded["score"], again["score"]) == ("take", "take-2")
    assert harmony["local_keys"]
    assert "There is no file" in str(missing)
    assert "out of the folder" in str(outside)


@needs_mcp
def test_transcribe_a_link(folder, monkeypatch):
    from musicaiz.mcp import server

    def download(url, target, only_public):
        assert only_public
        (server.Path(target) / "sonata.ogg").write_bytes(b"")
        return server.Path(target) / "sonata.ogg"

    monkeypatch.setattr(server, "download_audio", download)
    monkeypatch.setattr(server.musicaiz, "transcribe", lambda file, model: _fugue())
    loaded, saved = _run(
        create_server(folder), ("transcribe_recording", {"path": "https://example.org/sonata.ogg"}),
        ("save_score", {"score": "sonata", "path": "sonata.mid"}),
    )
    assert loaded["score"] == "sonata"
    assert (folder / "sonata.mid").is_file()


@needs_mcp
def test_analyses(folder):
    score = {"score": "fugue"}
    loaded, harmony, segments, fugue, motifs, melody, difficulty, measures = _run(
        create_server(folder), ("load_score", {"path": "fugue.mid"}), ("analyze_harmony", score), ("find_segments", score),
        ("find_fugue", score), ("find_motifs", score), ("find_melody", score), ("rate_difficulty", score), ("measure_score", score),
    )
    assert loaded["score"] == "fugue"
    assert loaded["notes_follow_the_beats"]
    assert loaded["tempos"] == [{"bar": 1, "beat": 1, "bpm": 90}]
    assert len(loaded["tracks"]) == 4
    assert harmony["key_of_the_piece"] == "C minor"
    assert harmony["local_keys"][0]["chords"][0]["bar"] == 1
    assert segments["sections"][0]["start"] == {"bar": 1, "beat": 1}
    assert [(e["form"], e["bar"]) for e in fugue["entries"]] == [
        ("subject", 1), ("answer", 3), ("subject", 5), ("subject", 10), ("subject", 13),
    ]
    assert fugue["answer"] == "tonal"
    assert isinstance(motifs["motifs"], list)
    assert melody["notes"]
    assert difficulty["parts"]
    assert measures["note_count"] == loaded["notes"]


@needs_mcp
def test_correct_a_score_and_save_it(folder):
    score = {"score": "minuet"}
    server = create_server(folder)
    before = (folder / "minuet.musicxml").read_bytes()
    _, notes = _run(server, ("load_score", {"path": "minuet.musicxml"}), ("read_notes", {**score, "last_bar": 1}))
    note = notes["notes"][0]
    assert note["bar"] == 1
    edited, exists, saved, again, undone, copy = _run(
        server,
        ("edit_notes", {**score, "change": [{"id": note["id"], "pitch": "F#4"}]}),
        ("save_score", {**score, "path": "minuet.musicxml"}),
        ("save_score", {**score, "path": "new.musicxml", "segments": True, "harmony": True}),
        ("load_score", {"path": "new.musicxml"}),
        ("undo", score),
        ("save_score", {**score, "path": "copy.musicxml"}),
    )
    assert edited["changed"][0].endswith("-66")
    assert "already exists" in str(exists)
    assert (folder / "minuet.musicxml").read_bytes() == before
    assert "lost" in saved
    assert again["notes"] == undone["notes"]
    assert 66 in [n.pitch for n in musicaiz.load(folder / "new.musicxml").notes]
    assert "lost" not in copy
    original = musicaiz.load(folder / "minuet.musicxml").notes
    assert [n.pitch for n in musicaiz.load(folder / "copy.musicxml").notes] == [n.pitch for n in original]


@needs_mcp
def test_undo_after_replacing_the_file(folder):
    score = {"score": "minuet"}
    original = [n.pitch for n in musicaiz.load(folder / "minuet.musicxml").notes]
    results = _run(
        create_server(folder), ("load_score", {"path": "minuet.musicxml"}), ("transpose", {**score, "semitones": 2}),
        ("save_score", {**score, "path": "minuet.musicxml", "overwrite": True}), ("undo", score),
        ("save_score", {**score, "path": "copy.musicxml"}),
    )
    assert not any(isinstance(r, Exception) for r in results)
    assert [n.pitch for n in musicaiz.load(folder / "minuet.musicxml").notes] == [p + 2 for p in original]
    assert [n.pitch for n in musicaiz.load(folder / "copy.musicxml").notes] == original


@needs_mcp
def test_signatures(folder):
    _, new, wrong = _run(
        create_server(folder), ("load_score", {"path": "fugue.mid"}),
        ("set_signatures", {"score": "fugue", "bpm": 60, "time_signature": "2/4", "key": "Eb major"}),
        ("set_signatures", {"score": "fugue", "key": "H major"}),
    )
    assert new["bars"] == 28
    assert new["key_signatures"] == [{"bar": 1, "beat": 1, "key": "Eb major"}]
    assert new["tempos"][0]["bpm"] == 60
    assert "not a key" in str(wrong)


@needs_mcp
def test_check_finds_a_repeated_note(folder):
    _, edited, checked = _run(
        create_server(folder), ("load_score", {"path": "fugue.mid"}),
        ("edit_notes", {"score": "fugue", "add": [{"pitch": "C4", "bar": 1, "beat": 1, "quarters": 1, "track": 2}]}),
        ("check_score", {"score": "fugue"}),
    )
    assert edited["errors"] == {"repeated": ["2-0-60"]}
    assert checked["errors"]["repeated"]["first"] == [{"id": "2-0-60", "bar": 1, "beat": 1}]


@needs_mcp
def test_a_performance_is_aligned(folder):
    loaded, harmony, aligned = _run(
        create_server(folder), ("load_score", {"path": "midi_data.mid"}), ("analyze_harmony", {"score": "midi_data"}),
        ("align_score", {"score": "midi_data"}),
    )
    assert "align_score" in loaded["advice"][0]
    assert "sharps" in loaded["advice"][1]
    assert harmony["warnings"]
    assert aligned["notes"] == loaded["notes"]


@needs_mcp
def test_draw(folder):
    _, drawn, saved = _run(
        create_server(folder), ("load_score", {"path": "minuet.musicxml"}),
        ("draw_score", {"score": "minuet", "harmony": True}),
        ("save_score", {"score": "minuet", "path": "minuet.html", "view": "pianoroll"}),
    )
    assert [c.type for c in drawn] == ["text", "image"]
    assert drawn[0].text.startswith("Bars 1 to 3 of 3")
    assert (folder / "minuet.html").exists(), saved


@needs_mcp
def test_long_answers_stop_at_the_end_of_a_bar(folder, monkeypatch):
    monkeypatch.setattr("musicaiz.mcp.server.MAX_NOTES", 10)
    server = create_server(folder)
    _run(server, ("load_score", {"path": "fugue.mid"}))
    notes, bar = [], 1
    while bar:
        [answer] = _run(server, ("read_notes", {"score": "fugue", "first_bar": bar}))
        notes += answer["notes"]
        bar = answer.get("next_bar")
    assert len(notes) == len(_fugue().notes)
    assert len({n["id"] for n in notes}) == len(notes)


@needs_mcp
def test_evaluate(folder):
    for name in ("generated", "reference"):
        (folder / name).mkdir()
        for i in range(4):
            _fugue().save(folder / name / f"{i}.mid")
    report, option, missing = _run(
        create_server(folder), ("evaluate_folders", {"generated": "generated", "reference": "reference"}),
        ("evaluate_folders", {"generated": "generated", "reference": "reference", "metrics": ["--save=/tmp/other.json"]}),
        ("evaluate_folders", {"generated": "generated", "reference": "nothing"}),
    )
    assert "pitch_range" in report[0].text
    assert "Unknown metric" in str(option)
    assert "not a folder" in str(missing)


@needs_mcp
def test_errors_are_explained(folder):
    errors = _run(
        create_server(folder), ("read_notes", {"score": "other"}), ("load_score", {"path": "other.mid"}),
        ("load_score", {"path": str(folder.parent)}), ("load_score", {"path": "../other.mid"}),
        ("load_score", {"path": "minuet.musicxml"}), ("undo", {"score": "minuet"}),
        ("read_notes", {"score": "minuet", "first_bar": 9}), ("edit_notes", {"score": "minuet"}),
        ("save_score", {"score": "minuet", "path": "../minuet.mid"}),
        ("save_score", {"score": "minuet", "path": "minuet.txt"}),
        ("find_fugue", {"score": "minuet"}),
    )
    texts = [str(e) if isinstance(e, Exception) else None for e in errors]
    expected = [
        "not loaded", "no file", "out of the folder", "out of the folder", None, "nothing to undo", "not valid",
        "nothing to change",
        "out of the folder", "Cannot write", "fugue",
    ]
    for text, part in zip(texts, expected):
        assert text is None if part is None else part in text


@needs_mcp
def test_the_command_starts_it(folder):
    """The complete protocol, with another process, as an assistant does it."""
    server = StdioServerParameters(command=sys.executable, args=["-m", "musicaiz", "mcp", "--folder", str(folder)])
    loaded, segments = _run(server, ("load_score", {"path": "fugue.mid"}), ("find_segments", {"score": "fugue"}))
    assert loaded["bars"] == 14
    assert segments["phrases"]


def test_without_mcp(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "mcp.server", None)
    with pytest.raises(ImportError, match=r"musicaiz\[mcp\]"):
        create_server()
    assert main(["mcp"]) == 2
    assert "musicaiz[mcp]" in capsys.readouterr().err
