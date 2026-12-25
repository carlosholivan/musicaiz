from typing import Dict, Union
from pathlib import Path
import json
from dataclasses import dataclass

from musicaiz.io import NoteEvent, ScoreData, TrackData
from musicaiz.loaders import Musa


@dataclass
class NoteJSON:
    start: int  # ticks
    end: int  # ticks
    pitch: int
    velocity: int
    bar_idx: int
    beat_idx: int
    subbeat_idx: int
    instrument_idx: int
    instrument_prog: int


@dataclass
class BarJSON:
    time_sig: str
    bpm: int
    start: int  # ticks
    end: int  # ticks


@dataclass
class InstrumentJSON:
    is_drum: bool
    name: str
    n_prog: int


@dataclass
class JSON:
    tonality: str
    time_sig: str


class MusaJSON:

    """
    This class converst a `musicaiz` :func:`~musicaiz.loaders.Musa` object
    into a JSON format.
    Note that this conversion is different that the .json method of Musa class,
    since that is intended for encoding musicaiz objects and this class here
    can be encoded and decoded with other softwares since it does not encode
    musicaiz objects.

    Examples
    --------

    >>> file = Path("../0.mid")
    >>> midi = Musa(file, structure="bars", absolute_timing=True)
    >>> musa_json = MusaJSON(midi)

    To add a field inside an instrument:

    >>> musa_json.add_instrument_field(
            n_program=0,
            field="hello",
            value=2
        )

    Save the json to disk:

    >>> musa_json.save("filename")

    Load it again:

    >>> midi = MusaJSON.from_json("filename.json")
    """

    def __init__(
        self,
        musa_obj,  # An initialized Musa object
    ):
        self.midi = musa_obj
        self.json = self.to_json(musa_obj=self.midi)

    def save(self, filename: str, path: Union[str, Path] = ""):
        """Saves the JSON into disk."""
        with open(Path(path, filename + ".json"), "w") as write_file:
            json.dump(self.json, write_file)

    @staticmethod
    def to_json(musa_obj):
        composition = {}

        # headers
        composition["tonality"] = musa_obj.tonality
        composition["resolution"] = musa_obj.resolution
        composition["instruments"] = []
        composition["bars"] = []
        composition["notes"] = []

        composition["instruments"] = []
        for _, instr in enumerate(musa_obj.instruments):
            composition["instruments"].append(
                {
                    "is_drum": instr.is_drum,
                    "name": instr.name,
                    "n_prog": int(instr.program),
                }
            )
        for _, bar in enumerate(musa_obj.bars):
            composition["bars"].append(
                {
                    "time_sig": bar.time_sig.time_sig,
                    "start": bar.start_ticks,
                    "end": bar.end_ticks,
                    "bpm": bar.bpm,
                }
            )
        for _, note in enumerate(musa_obj.notes):
            composition["notes"].append(
                {
                    "start": note.start_ticks,
                    "end": note.end_ticks,
                    "pitch": note.pitch,
                    "velocity": note.velocity,
                    "bar_idx": note.bar_idx,
                    "beat_idx": note.beat_idx,
                    "subbeat_idx": note.subbeat_idx,
                    "instrument_idx": note.instrument_idx,
                    "instrument_prog": note.instrument_prog,

                }
            )
        return composition

    @staticmethod
    def from_json(data: Union[Dict, str, Path]) -> Musa:
        """
        Builds a Musa object from the json of :meth:`to_json`.

        Parameters
        ----------

        data: Union[Dict, str, Path]
            The json, or the path of the file that :meth:`save` writes.

        Returns
        -------

        Musa
            The key signatures are not in the json, so they are lost.
        """
        if not isinstance(data, dict):
            with open(data) as read_file:
                data = json.load(read_file)

        score = ScoreData(resolution=data["resolution"])
        score.tracks = [
            TrackData(name=instr["name"] or "", program=instr["n_prog"], is_drum=bool(instr["is_drum"]))
            for instr in data["instruments"]
        ]
        for note in data["notes"]:
            score.tracks[note["instrument_idx"]].notes.append(
                NoteEvent(note["start"], note["end"], note["pitch"], note["velocity"])
            )
        for bar in data["bars"]:
            num, denom = bar["time_sig"].split("/")
            score.time_signatures.append((bar["start"], int(num), int(denom)))
            score.tempos.append((bar["start"], float(bar["bpm"])))
        if data["bars"]:
            score.bar_lines = [bar["start"] for bar in data["bars"]] + [data["bars"][-1]["end"]]
        return Musa.from_score(score)

    def add_instrument_field(self, n_program: int, field: str, value: Union[str, int, float]):
        """
        Adds a new key - value pair to the instrument which n_program is equal to the
        input ``n_program``.

        Parameters
        ----------

        n_program: int

        field: str

        value: Union[str, int, float]
        """
        self.__check_n_progr(n_program)
        for instr in self.json["instruments"]:
            if n_program != instr["n_prog"]:
                continue
            instr.update({str(field): value})

    def delete_instrument_field(self, n_program: int, field: str):
        """Deletes a field of the instruments with the program ``n_program``."""
        self.__check_n_progr(n_program)
        for instr in self.json["instruments"]:
            if n_program == instr["n_prog"]:
                instr.pop(field, None)

    def __check_n_progr(self, n_program: int):
        """
        Checks if the input ``n_program`` is in the current json.

        Parameters
        ----------

        n_program: int
            The program number corresponding to the instrument.

        Raises
        ------

        ValueError: _description_
        """
        progrs = [instr["n_prog"] for instr in self.json["instruments"]]
        # check if n_prog exists in the current json
        if n_program not in progrs:
            raise ValueError(f"The input n_program {n_program} is not in the current json. The n_programs of the instruments in the current json are {progrs}.")

    def add_bar_field():
        NotImplementedError

    def delete_bar_field():
        NotImplementedError

    def add_note_field():
        NotImplementedError

    def delete_note_field():
        NotImplementedError

    def add_header_field():
        NotImplementedError

    def delete_header_field():
        NotImplementedError
