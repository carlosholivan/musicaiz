import dataclasses
import hashlib
import io
import json
import re
import tarfile
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import musicaiz
from musicaiz.datasets import DATASETS, load_dataset
from musicaiz.datasets import hub
from musicaiz.io import NoteEvent, ScoreData, TrackData, dump_midi


def midi(pitch=60):
    return dump_midi(ScoreData(480, [TrackData(notes=[NoteEvent(0, 480, pitch, 80)])]))


def zip_file(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, contents in files.items():
            archive.writestr(name, contents)
    return buffer.getvalue()


def tar_file(files):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, contents in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(contents)
            archive.addfile(member, io.BytesIO(contents))
    return buffer.getvalue()


@pytest.fixture
def publish(tmp_path, monkeypatch):
    """Serves a file as if it were the one of a dataset. Returns the requests that arrive."""
    monkeypatch.setenv("MUSICAIZ_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    served, requests = {}, []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            contents, wanted = served["contents"], self.headers.get("Range")
            requests.append(wanted)
            start = int(re.fullmatch(r"bytes=(\d+)-", wanted).group(1)) if wanted else 0
            if start >= len(contents):
                self.send_error(416)
                return
            self.send_response(206 if wanted else 200)
            self.send_header("Content-Length", str(len(contents) - start))
            self.end_headers()
            self.wfile.write(contents[start:])

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def publish(name, contents, **changes):
        served["contents"] = contents
        changes.setdefault("sha256", None)
        info = dataclasses.replace(DATASETS[name], url=f"http://127.0.0.1:{server.server_port}/file", **changes)
        monkeypatch.setitem(DATASETS, name, info)
        return requests

    yield publish
    server.shutdown()
    server.server_close()


def test_pop909_is_downloaded_once_and_only_has_the_songs(publish):
    requests = publish("pop909", zip_file({
        "repo-1/LICENSE": b"MIT",
        "repo-1/POP909.zip": b"a copy",
        "repo-1/POP909/001/001.mid": midi(60),
        "repo-1/POP909/001/beat_midi.txt": b"0.0 1.0 1.0",
        "repo-1/POP909/001/versions/001-v1.mid": midi(61),
        "repo-1/POP909/002/002.mid": midi(62),
    }))
    dataset = musicaiz.load_dataset("POP909")
    assert [f.name for f in dataset] == ["001.mid", "002.mid"]
    assert (dataset.path / "POP909/001/beat_midi.txt").exists()
    assert not (dataset.path / "POP909.zip").exists()
    assert dataset.license == "MIT" and "ISMIR" in dataset.citation
    assert [int(notes["pitch"][0]) for _, notes in dataset.load(workers=1)] == [60, 62]
    with pytest.raises(ValueError, match="no official splits"):
        dataset.split("train")
    load_dataset("pop909")
    assert len(requests) == 1


def test_splits_of_maestro(publish):
    table = "canonical_composer,split,midi_filename\nA,train,2004/a.midi\nB,validation,2004/b.midi\nC,test,2006/c.midi\n"
    publish("maestro", zip_file({
        "maestro-v3.0.0/maestro-v3.0.0.csv": table,
        **{f"maestro-v3.0.0/{name}.midi": midi() for name in ("2004/a", "2004/b", "2006/c")},
    }))
    dataset = load_dataset("maestro")
    assert [[f.name for f in dataset.split(s)] for s in hub.SPLITS] == [["a.midi"], ["b.midi"], ["c.midi"]]
    assert len(dataset.load("test", workers=1)) == 1
    with pytest.raises(ValueError, match="not a split"):
        dataset.split("dev")


def test_lakh_continues_a_download_that_was_cut(publish):
    contents = tar_file({f"lmd_full/{d}/{d}000.mid": midi() for d in "0ef"})
    requests = publish("lakh", contents)
    hub.cache_dir().mkdir(parents=True)
    (hub.cache_dir() / "lakh.download").write_bytes(contents[:100])
    dataset = load_dataset("lakh")
    assert requests == ["bytes=100-"]
    assert [[f.name for f in dataset.split(s)] for s in hub.SPLITS] == [["0000.mid"], ["e000.mid"], ["f000.mid"]]
    assert not list(hub.cache_dir().glob("*.download"))


def test_a_complete_download_is_not_repeated(publish):
    contents = tar_file({"lmd_full/0/0.mid": midi()})
    publish("lakh", contents)
    hub.cache_dir().mkdir(parents=True)
    (hub.cache_dir() / "lakh.download").write_bytes(contents)
    assert len(load_dataset("lakh")) == 1


def test_a_wrong_file_is_rejected(publish):
    contents = zip_file({"groove/info.csv": "", "groove/a.mid": midi()})
    publish("groove", contents, sha256="0" * 64)
    with pytest.raises(ValueError, match="not the expected one"):
        load_dataset("groove")
    assert not list(hub.cache_dir().iterdir())
    publish("groove", contents, sha256=hashlib.sha256(contents).hexdigest())
    assert len(load_dataset("groove")) == 1


@pytest.mark.parametrize("name", ["lakh/../../evil.mid", "/lakh/../evil.mid", "lakh/..\\evil.mid"])
def test_an_archive_cannot_write_out_of_its_folder(publish, tmp_path, name):
    publish("lakh", tar_file({name: midi(), "lakh/good.mid": midi()}))
    assert [f.name for f in load_dataset("lakh")] == ["good.mid"]
    assert not list(tmp_path.rglob("*evil*"))


def test_jsb_is_converted_to_midi(publish):
    frames = [[60, 55, 52, 48]] * 4 + [[62, 55, -1, 48]] * 4
    chorales = {"train": [frames], "valid": [frames], "test": [frames, frames]}
    publish("jsb", zip_file({"repo-1/jsb-chorales-16th.json": json.dumps(chorales), "repo-1/README.md": ""}))
    dataset = load_dataset("jsb")
    assert [len(dataset.split(s)) for s in hub.SPLITS] == [1, 1, 2]
    musa = musicaiz.load(dataset.files[0])
    assert len(musa.instruments) == 4
    assert [(n.pitch, n.start_ticks, n.end_ticks) for n in musa.notes if n.instrument_idx == 0] == [
        (60, 0, 480), (62, 480, 960)
    ]


def test_a_folder_that_you_already_have(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset("lakh", tmp_path / "missing")
    with pytest.raises(FileNotFoundError, match="no files of lakh"):
        load_dataset("lakh", tmp_path)
    (tmp_path / "a.mid").write_bytes(midi())
    assert len(load_dataset("lakh", tmp_path)) == 1


def test_unknown_dataset():
    with pytest.raises(ValueError, match="maestro"):
        load_dataset("unknown")


def test_every_dataset_says_its_license_and_paper():
    for info in DATASETS.values():
        assert info.license and info.citation and info.description and info.homepage.startswith("https://")
