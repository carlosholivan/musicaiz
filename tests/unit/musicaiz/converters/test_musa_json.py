import pytest

from musicaiz.converters import (
    MusaJSON,
    BarJSON,
    InstrumentJSON,
    NoteJSON
)
from musicaiz.loaders import Musa
from .test_musa_to_protobuf import midi_sample


def test_MusaJSON(midi_sample):
    midi = Musa(
        midi_sample,
    )
    got = MusaJSON.to_json(midi)

    assert got["tonality"] is None
    assert got["resolution"] == 480
    assert len(got["instruments"]) == 2
    assert len(got["bars"]) == 3
    assert len(got["notes"]) == 37

    for inst in got["instruments"]:
        assert set(inst.keys()) == set(InstrumentJSON.__dataclass_fields__.keys())
    for bar in got["bars"]:
        assert set(bar.keys()) == set(BarJSON.__dataclass_fields__.keys())
    for note in got["notes"]:
        assert set(note.keys()) == set(NoteJSON.__dataclass_fields__.keys())


@pytest.mark.parametrize("name", ["midi_data.mid", "midi_changes.mid"])
def test_MusaJSON_from_json(fixture_dir, tmp_path, name):
    musa_json = MusaJSON(Musa(fixture_dir / "midis" / name))
    assert MusaJSON.to_json(MusaJSON.from_json(musa_json.json)) == musa_json.json

    musa_json.save("piece", tmp_path)
    assert MusaJSON.to_json(MusaJSON.from_json(tmp_path / "piece.json")) == musa_json.json


def test_instrument_fields(midi_sample):
    got = MusaJSON(Musa(midi_sample))
    program = got.json["instruments"][0]["n_prog"]
    got.add_instrument_field(program, "player", "Ana")
    assert got.json["instruments"][0]["player"] == "Ana"
    got.delete_instrument_field(program, "player")
    assert "player" not in got.json["instruments"][0]
