"""
Loaders
-------

musicaiz main class in called Musa. This class loads a file and
initializes all the attributes at different levels depending on the
input params.

.. autosummary::
    :toctree: generated/

    Musa
"""

from __future__ import annotations
import warnings
from typing import TYPE_CHECKING, Any, TextIO, Union, List, Optional, Type
from bisect import bisect_right
from pathlib import Path
from enum import Enum

import numpy as np


# Our modules
from musicaiz._deprecation import warn_deprecated
from musicaiz.structure import Note, Instrument, Bar
from musicaiz.rhythm import (
    TimingConsts,
    TimeSignature,
    Beat,
    Subdivision,
    advanced_quantizer,
    QuantizerConfig,
)
from musicaiz.io import (
    EXTENSIONS, NoteEvent, ScoreData, TempoMap, TrackData, read_score, write_abc, write_midi
)
from musicaiz.io.score_data import STEPS, key_signature, spell
from musicaiz.structure.bars import get_harmonic_density

if TYPE_CHECKING:
    from musicaiz.features.difficulty import Difficulty
    from musicaiz.features.fugue import Fugue
    from musicaiz.features.motifs import Motif
    from musicaiz.features.structure import Segmentation
    from musicaiz.harmony.analysis import ChordLabel
    from musicaiz.harmony.cadences import Cadence
    from musicaiz.rhythm.beats import BeatTrack


# what a note of a score can have written, in the order of NoteEvent
_WRITTEN = ("articulations", "ornaments", "fingering", "voice", "staff")


class ValidFiles(Enum):
    MIDI = [".mid", ".midi"]
    MUSIC_XML = [".xml", ".musicxml", ".mxl"]
    ABC = [".abc"]
    MEI = [".mei"]
    KERN = [".krn", ".kern"]

    @classmethod
    def all_extensions(cls) -> List[str]:
        all = []
        for i in cls.__members__.values():
            for n in i.value:
                all.append(n)
        return all


def load(file: Union[str, Path, Any], **kwargs) -> Musa:
    """
    Loads a MIDI (.mid, .midi), MusicXML (.musicxml, .xml, .mxl), MEI (.mei), Humdrum (.krn, .kern) or ABC (.abc) file,
    or an object of symusic, muspy, pretty_midi or music21.

    Parameters
    ----------

    file: Union[str, Path, Any]

    kwargs
        Any argument of :func:`~musicaiz.loaders.Musa`, such as ``quantize=True``.

    Examples
    --------

    >>> import musicaiz as mz
    >>> score = mz.load("sonata.musicxml")
    >>> score.key()
    >>> score.segment().phrases
    >>> score.plot("sonata.html")
    """
    if file is not None and not isinstance(file, (str, Path)):
        from musicaiz.converters.libraries import find_reader

        reader = find_reader(file)
        if reader is None:
            raise TypeError(
                f"Cannot load a {type(file).__name__}. Use a path, or an object of "
                "symusic, muspy, pretty_midi or music21."
            )
        return reader(file, **kwargs)
    return Musa(file, **kwargs)


def _is_empty(musa: Musa, slot: str) -> bool:
    """If a slot does not have a value, without calling ``__getattr__``."""
    try:
        object.__getattribute__(musa, slot)
    except AttributeError:
        return True
    return False


class Musa:

    __slots__ = [
        "file",
        "tonality",
        "time_signature_changes",
        "resolution",
        "instruments",
        "is_quantized",
        "total_bars",
        "absolute_timing",
        "cut_notes",
        "notes",
        "bars",
        "tempo_changes",
        "instruments_progs",
        "general_midi",
        "subdivision_note",
        "subbeats",
        "beats",
        "quantizer_args",
        "key_signature_changes",
        "lyrics",
        "markers",
        "_score",
        "_tempo_map",
        "_pending",
    ]
    # What a file only fills when somebody asks for any of them. The rest of the slots are always set.
    _LAZY = (
        "notes", "bars", "beats", "subbeats", "total_bars", "instruments", "instruments_progs",
        "time_signature_changes", "tempo_changes", "key_signature_changes", "lyrics", "markers", "_tempo_map",
    )

    # subdivision_note and quantize_note
    # lower than a quarter note which is a beat in X/4 bars
    VALID_SUBDIVISIONS = [
        "eight",
        "sixteenth",
        "thirty_two",
        "sixty_four",
        "hundred_twenty_eight",
    ]
    _SUBDIVISIONS_PER_WHOLE = {
        "eight": 8,
        "sixteenth": 16,
        "thirty_two": 32,
        "sixty_four": 64,
        "hundred_twenty_eight": 128,
    }

    def __init__(
        self,
        file: Optional[Union[str, TextIO, Path]],
        quantize: bool = False,
        cut_notes: bool = False,
        tonality: Optional[str] = None,
        resolution: Optional[int] = None,
        absolute_timing: bool = True,
        general_midi: bool = False,
        subdivision_note: str = "sixteenth",
        quantizer_args: Type[QuantizerConfig] = QuantizerConfig,
    ):

        """
        Structure: attributes that contains lists of Note and Instrument objects.
        Time: attributes that contains lists of Bar, Beat and Subdivision
        objects.

        A MIDI file can contain time signature changes, so each Beat objects are equivalent
        to the Bar they belong to. Ex.: a 2/4 time signature will contain 2 beats = 2 quarter
        notes whereas a 3/8 bar will contain 3 beats = 3 eight notes.

        Note names: the notes of a score keep the names that are written. A MIDI file only has
        pitches, so the names follow ``tonality`` (for example ``"E_FLAT_MAJOR"``) or, if it is
        not given, the key signatures of the file. Without them, the black keys are sharps.

        ``markers`` are the names of places of a MIDI file, as (tick, text). Each instrument has its ``controls``,
        ``pedals``, ``pitch_bends`` and ``lyrics``, and ``lyrics`` has the ones that are not with the notes of any instrument.

        Speed: a MIDI file is read at once, but its notes, bars, beats and instruments are made the first
        time that one of them is used.
        """

        self.instruments = []
        self.notes = []
        self.total_bars = 0
        self.general_midi = general_midi
        self.absolute_timing = absolute_timing
        self.is_quantized = quantize
        self.subdivision_note = subdivision_note
        self.subbeats = []
        self.beats = []
        self.cut_notes = cut_notes
        self.time_signature_changes = []
        self.bars = []
        self.tempo_changes = []
        self.quantizer_args = quantizer_args
        self.tonality = tonality
        self.resolution = resolution
        self.instruments_progs = []
        self.key_signature_changes = []
        self.lyrics = []
        self.markers = []
        self.file = None
        self._score = None
        self._tempo_map = None
        self._pending = None

        if subdivision_note not in self.VALID_SUBDIVISIONS:
            raise ValueError(
                f"{subdivision_note} is not valid subdivision_note. "
                f"Valid values are: {self.VALID_SUBDIVISIONS}"
            )

        # File provided
        if file is not None:
            if isinstance(file, str):
                file = Path(file)
            if self.is_valid(file):
                self.file = file
            else:
                from musicaiz.audio.reader import EXTENSIONS as AUDIO

                hint = " To get the notes of a recording, use musicaiz.transcribe." if file.suffix.lower() in AUDIO else ""
                raise ValueError(f"Input file extension is not valid. Supported: {', '.join(EXTENSIONS)}.{hint}")
            score = read_score(file)
            if self.is_midi(file):
                self._load_later(score, resolution)
            else:
                self._load_score(score, resolution)

    def _load_later(self, score: ScoreData, resolution: Optional[int] = None):
        """Keeps the score. The notes, the bars and the rest are made the first time that one of them is used."""
        if resolution is not None:
            score = score.rescale(resolution)
        if self.tonality is not None:
            key_signature(self.tonality)  # a wrong name has to fail now
        if any(num * 4 * score.resolution < den for _, num, den in score.time_signatures):
            self._load_score(score)  # there are bars without length, which is an error
            return
        self._score, self.resolution = score, score.resolution
        # changing these later does not change what is loaded
        self._pending = {
            "quantize": self.is_quantized, "tonality": self.tonality, "general_midi": self.general_midi,
            "subdivision_note": self.subdivision_note, "quantizer_args": self.quantizer_args,
        }
        for name in self._LAZY:
            delattr(self, name)

    def __getattr__(self, name):
        # only called when a slot is empty
        pending = None if name not in self._LAZY or _is_empty(self, "_pending") else self._pending
        if pending is not None:
            loaded = Musa(None, **pending)
            loaded._load_score(self._score)
            for slot in self._LAZY:
                if _is_empty(self, slot):  # what somebody has written stays
                    setattr(self, slot, getattr(loaded, slot))
            self._pending = None
        if name in self._LAZY and not _is_empty(self, name):
            return object.__getattribute__(self, name)
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    @property
    def _untouched(self) -> bool:
        """If the notes are still the ones of the MIDI file, because nobody has used or changed anything."""
        return self._pending is not None and all(_is_empty(self, name) for name in self._LAZY)

    def __getstate__(self):
        # without this, sending it to another process would make all the notes
        return {name: getattr(self, name) for name in self.__slots__ if not _is_empty(self, name)}

    def __setstate__(self, state):
        for name, value in state.items():
            setattr(self, name, value)

    @classmethod
    def from_score(cls, score: ScoreData, **kwargs) -> Musa:
        """Builds a Musa object from an already parsed score."""
        musa = cls(file=None, **kwargs)
        musa._load_score(score, kwargs.get("resolution"))
        return musa

    def json(self):
        return {
            key: getattr(self, key, None) for key in self.__slots__ if not key.startswith("_")
        }

    @classmethod
    def _from_input(cls, file: Union[Musa, str, Path], quantize: bool, **kwargs) -> Musa:
        """Tokenizers accept files and Musa objects, which are never modified."""
        if not isinstance(file, cls):
            return cls(file=file, quantize=quantize, **kwargs)
        if quantize == file.is_quantized or not quantize:
            return file
        if file._untouched:
            musa = cls(None, quantize=quantize, **kwargs)
            musa._load_later(file._score)
        else:
            musa = cls.from_score(file.to_score(), quantize=quantize, **kwargs)
        musa.file = file.file
        return musa

    def _load_score(self, score: ScoreData, resolution: Optional[int] = None):
        """Fills every attribute from a tick-based score."""
        if resolution is not None:
            score = score.rescale(resolution)
        self._score = score
        self.resolution = score.resolution
        self._tempo_map = tempo_map = score.tempo_map

        self.time_signature_changes = [
            {"time_sig": TimeSignature((num, den)), "ms": float(tempo_map.to_sec(tick)) * 1000}
            for tick, num, den in score.meters()
        ]
        self.tempo_changes = [
            {"tempo": float(bpm), "ms": float(sec) * 1000}
            for bpm, sec in zip(tempo_map.bpms, tempo_map.secs)
        ]
        self.key_signature_changes = [
            {"fifths": fifths, "mode": mode, "ms": float(tempo_map.to_sec(tick)) * 1000}
            for tick, fifths, mode in score.key_signatures
        ]

        self.lyrics, self.markers = list(score.lyrics), list(score.markers)
        self._load_grid(score, tempo_map)
        self._load_instruments_and_notes(score, tempo_map)
        if self.is_quantized:
            self._quantize()
        self._fill_bar_notes_attributes()

    def _load_grid(self, score: ScoreData, tempo_map: TempoMap):
        """Loads the bars and their beats and subdivisions, all of them in ticks."""
        per_whole = self._SUBDIVISIONS_PER_WHOLE[self.subdivision_note]
        whole = 4 * self.resolution
        time_sigs = {}
        spans = {"bars": [], "beats": [], "subbeats": []}
        for bar_idx, (start, end, num, den) in enumerate(score.bars()):
            time_sig = time_sigs.setdefault((num, den), TimeSignature((num, den)))
            spans["bars"].append((start, end, time_sig, bar_idx, None))
            first_beat = len(spans["beats"])
            for a, b in self._split(start, end, whole / den):
                spans["beats"].append((a, b, time_sig, bar_idx, None))
            for a, b in self._split(start, end, whole / per_whole):
                beat = first_beat + int((a - start) / (whole / den) + 1e-9)
                spans["subbeats"].append((a, b, time_sig, bar_idx, beat))

        for name, items in spans.items():
            if not items:
                continue
            starts = np.array([i[0] for i in items])
            start_secs = tempo_map.to_sec(starts).tolist()
            end_secs = tempo_map.to_sec([i[1] for i in items]).tolist()
            bpms = tempo_map.bpm_at(starts).tolist()
            for idx, (start, end, time_sig, bar_idx, beat_idx) in enumerate(items):
                args = dict(
                    time_sig=time_sig, start=start, end=end,
                    bpm=bpms[idx], resolution=self.resolution,
                )
                if name == "bars":
                    obj = Bar(**args)
                elif name == "beats":
                    obj = Beat(**args, global_idx=idx, bar_idx=bar_idx)
                else:
                    obj = Subdivision(**args, global_idx=idx, bar_idx=bar_idx, beat_idx=beat_idx)
                obj.start_sec, obj.end_sec = start_secs[idx], end_secs[idx]
                getattr(self, name).append(obj)
        self.total_bars = len(self.bars)

    @staticmethod
    def _split(start: int, end: int, step: float):
        """Divides [start, end) in steps. The last one may be shorter."""
        k = 0
        while start + round(k * step) < end:
            a, b = start + round(k * step), min(start + round((k + 1) * step), end)
            if b > a:
                yield a, b
            k += 1

    def _load_instruments_and_notes(self, score: ScoreData, tempo_map: TempoMap):
        notes = []
        if self.tonality is not None:
            keys = [(0, *key_signature(self.tonality))]
        else:
            keys = sorted(score.key_signatures)
        key_ticks = [key[0] for key in keys]
        names = {}  # name of each pitch in each key
        for i, track in enumerate(score.tracks):
            self.instruments.append(
                Instrument(
                    program=track.program,
                    name=track.name,
                    is_drum=track.is_drum,
                    general_midi=self.general_midi,
                )
            )
            instrument = self.instruments[-1]
            instrument.controls = list(track.controls)
            instrument.pitch_bends = list(track.pitch_bends)
            instrument.lyrics = list(track.lyrics)
            instrument.grace_notes = list(track.grace_notes)
            instrument.slurs, instrument.directions = list(track.slurs), list(track.directions)
            starts = [n.start for n in track.notes]
            start_secs = tempo_map.to_sec(starts).tolist()
            end_secs = tempo_map.to_sec([n.end for n in track.notes]).tolist()
            bpms = tempo_map.bpm_at(starts).tolist()
            for k, event in enumerate(track.notes):
                pitch = event.pitch
                spelling = event.spelling
                if spelling is None and keys and not track.is_drum:
                    # the first key is also the one of the notes before it
                    key = keys[max(bisect_right(key_ticks, event.start) - 1, 0)][1:]
                    if (pitch, key) not in names:
                        names[pitch, key] = spell(pitch, *key)
                    spelling = names[pitch, key]
                if spelling is not None and abs(spelling[1]) <= 1:
                    step, alter, octave = spelling
                    pitch = f"{step}{('b', '', '#')[alter + 1]}{octave}"
                note = Note(
                    pitch=pitch,
                    start=event.start,
                    end=event.end,
                    velocity=event.velocity,
                    instrument_prog=track.program,
                    instrument_idx=i,
                    bpm=bpms[k],
                    resolution=self.resolution,
                    is_drum=track.is_drum,
                )
                note.start_sec, note.end_sec = start_secs[k], end_secs[k]
                for name in _WRITTEN:
                    value = getattr(event, name)
                    if value:
                        setattr(note, name, value)
                if spelling is not None and abs(spelling[1]) > 1:
                    note._spelling = spelling
                notes.append(note)
                instrument.notes.append(note)
        notes.sort(key=lambda x: x.start_ticks)
        self.notes = notes
        self.instruments_progs = [inst.program for inst in self.instruments]
        self._locate_notes()

    def _locate_notes(self):
        """Sets the bar, beat and subbeat indexes where each note starts."""
        starts = [note.start_ticks for note in self.notes]
        places = [
            (np.searchsorted([o.start_ticks for o in objs], starts, side="right") - 1).tolist()
            for objs in (self.bars, self.beats, self.subbeats)
        ]
        for note, *place in zip(self.notes, *places):
            note.bar_idx, note.beat_idx, note.subbeat_idx = place

    def _quantize(self):
        notes_by_bar = self._group_by_bar(self.notes)
        grids = self._group_by_bar(self.subbeats)
        for bar, notes, grid in zip(self.bars, notes_by_bar, grids):
            if notes:
                advanced_quantizer(
                    notes, [sb.start_ticks for sb in grid], config=self.quantizer_args,
                    bpm=bar.bpm, resolution=self.resolution
                )
        for notes in (self.notes, *(i.notes for i in self.instruments)):
            notes.sort(key=lambda x: x.start_ticks)
        start_secs = self._tempo_map.to_sec([n.start_ticks for n in self.notes]).tolist()
        end_secs = self._tempo_map.to_sec([n.end_ticks for n in self.notes]).tolist()
        for note, start, end in zip(self.notes, start_secs, end_secs):
            note.start_ticks, note.end_ticks = int(note.start_ticks), int(note.end_ticks)
            note.start_sec, note.end_sec = start, end
        self._locate_notes()

    def _group_by_bar(self, objs) -> list:
        groups = [[] for _ in self.bars]
        for obj in objs:
            groups[obj.bar_idx].append(obj)
        return groups

    def _fill_bar_notes_attributes(self):
        for bar, notes in zip(self.bars, self._group_by_bar(self.notes)):
            bar.note_density = len(notes)
            bar.harmonic_density = get_harmonic_density(notes)

    @classmethod
    def is_valid(cls, file: Union[str, Path]):
        extension = cls.get_file_extension(file)
        return True if extension in ValidFiles.all_extensions() else False

    @staticmethod
    def get_file_extension(file: Union[str, Path]):
        return Path(file).suffix.lower()

    @classmethod
    def is_midi(cls, file: Union[str, Path]):
        extension = cls.get_file_extension(file)
        return True if extension in ValidFiles.MIDI.value else False

    @classmethod
    def is_musicxml(cls, file: Union[str, TextIO]):
        extension = cls.get_file_extension(file)
        return True if extension in ValidFiles.MUSIC_XML.value else False

    @classmethod
    def _is_engraved(cls, file: Union[str, Path]) -> bool:
        """If a format has the written score, and not only its notes."""
        extensions = (*ValidFiles.MUSIC_XML.value, *ValidFiles.MEI.value, *ValidFiles.KERN.value)
        return cls.get_file_extension(file) in extensions

    def bar_beats_subdivs_analysis(self):
        """Deprecated. ``score.bars``, ``score.beats`` and ``score.time_signature_changes`` have the same."""
        warn_deprecated("Musa.bar_beats_subdivs_analysis()", "score.bars, score.beats and score.time_signature_changes")
        for i, time_sig in enumerate(self.time_signature_changes):
            if i + 1 == len(self.time_signature_changes):
                break
            sb_len = len([sb for sb in self.subbeats if sb.time_sig.time_sig == time_sig["time_sig"].time_sig])
            print(f"{sb_len} subdivisions in {time_sig['time_sig'].time_sig}")
            beat_len = len([beat for beat in self.beats if beat.time_sig.time_sig == time_sig["time_sig"].time_sig])
            print(f"{beat_len} beats in {time_sig['time_sig'].time_sig}")
            bar_len = len([bar for bar in self.bars if bar.time_sig.time_sig == time_sig["time_sig"].time_sig])
            print(f"{bar_len} bars in {time_sig['time_sig'].time_sig}")

    # subbeat
    def get_notes_in_subbeat(
        self,
        subbeat_idx: int,
        program: Optional[Union[List[int], int]] = None,
        instrument_idx: Optional[Union[List[int], int]] = None,
    ) -> List[Note]:
        notes = self._filter_by_instruments(program, instrument_idx, self.notes)
        return self._get_objs_in_subbeat(subbeat_idx, notes)

    def get_notes_in_subbeat_bar(
        self,
        subbeat_idx: int,
        bar_idx: int,
        program: Optional[Union[List[int], int]] = None,
        instrument_idx: Optional[Union[List[int], int]] = None,
    ) -> List[Note]:
        first_idx = len(self.get_subbeats_in_bars(0, bar_idx))
        global_idx = subbeat_idx + first_idx
        all_notes = self.get_notes_in_bar(bar_idx, program, instrument_idx)
        return self._get_objs_in_subbeat(global_idx, all_notes)

    def _get_objs_in_subbeat(self, subbeat_idx: int, objs):
        if subbeat_idx >= len(self.subbeats):
            raise ValueError(
                f"Not subbeat index {subbeat_idx} found in bars. The file has {len(self.subbeats)} subbeats."
            )
        return list(filter(lambda obj: obj.subbeat_idx == subbeat_idx, objs))

    # subbeats
    def get_notes_in_subbeats(
        self,
        subbeat_start: int,
        subbeat_end: int,
        program: Optional[Union[List[int], int]] = None,
        instrument_idx: Optional[Union[List[int], int]] = None,
    ) -> List[Note]:
        notes = self._filter_by_instruments(program, instrument_idx, self.notes)
        return self._get_objs_in_subbeats(
            subbeat_start, subbeat_end, notes
        )

    def _get_objs_in_subbeats(
        self,
        subbeat_start: int,
        subbeat_end: int,
        objs: List[Note]
    ):
        if subbeat_start > subbeat_end:
            raise ValueError("subbeat_start must be minor than subbeat_end.")
        return list(
            filter(
                lambda obj: obj.subbeat_idx >= subbeat_start and obj.subbeat_idx < subbeat_end, objs
            )
        )

    # beat
    def get_notes_in_beat(
        self,
        beat_idx: int,
        program: Optional[Union[List[int], int]] = None,
        instrument_idx: Optional[Union[List[int], int]] = None,
    ) -> List[Note]:
        """beat_idx is the global index of the beat in the file."""
        notes = self._filter_by_instruments(program, instrument_idx, self.notes)
        return self._get_objs_in_beat(beat_idx, notes) if notes is not None else []

    def get_notes_in_beat_bar(
        self,
        beat_idx: int,
        bar_idx: int,
        program: Optional[Union[List[int], int]] = None,
        instrument_idx: Optional[Union[List[int], int]] = None,
    ) -> List[Note]:
        """beat_idx is the local index of the beat in the file."""
        first_idx = self.get_subbeats_in_bar(bar_idx)[0].beat_idx
        global_idx = beat_idx + first_idx
        all_notes = self.get_notes_in_bar(bar_idx, program, instrument_idx)
        return self._get_objs_in_beat(global_idx, all_notes) if all_notes is not None else []

    def get_subbeats_in_beat(self, beat_idx: int) -> List[Subdivision]:
        return self._get_objs_in_beat(beat_idx, self.subbeats)

    def get_subbeat_in_beat(self, subbeat_idx: int, beat_idx: int) -> Subdivision:
        all_subbeats = self._get_objs_in_beat(beat_idx, self.subbeats)
        return self._get_obj(all_subbeats, subbeat_idx, "subbeat", f"beat {beat_idx}")

    @staticmethod
    def _get_obj(objs: list, idx: int, name: str, place: str):
        if not -len(objs) <= idx < len(objs):
            raise ValueError(f"Not {name} index {idx} found in {place}, which has {len(objs)} {name}s.")
        return objs[idx]

    def _get_objs_in_beat(self, beat_idx: int, objs):
        if beat_idx >= len(self.beats):
            raise ValueError(
                f"Not subbeat index {beat_idx} found in bars. The file has {len(self.beats)} beats."
            )
        return list(filter(lambda obj: obj.beat_idx == beat_idx, objs))

    # beats
    def get_notes_in_beats(
        self,
        beat_start: int,
        beat_end: int,
        program: Optional[Union[List[int], int]] = None,
        instrument_idx: Optional[Union[List[int], int]] = None,
    ) -> List[Note]:
        notes = self._filter_by_instruments(program, instrument_idx, self.notes)
        return self._get_objs_in_beats(
            beat_start, beat_end, notes
        ) if notes is not None else []

    def get_subbeats_in_beats(
        self,
        beat_start: int,
        beat_end: int,
    ) -> List[Subdivision]:
        return self._get_objs_in_beats(
            beat_start, beat_end, self.subbeats
        )

    def _get_objs_in_beats(
        self,
        beat_start: int,
        beat_end: int,
        objs,
    ):
        if beat_start > beat_end:
            raise ValueError("beat_start must be minor than beat_end.")
        return list(
            filter(
                lambda obj: obj.beat_idx >= beat_start and obj.beat_idx < beat_end, objs
            )
        )

    # Bar
    def get_notes_in_bar(
        self,
        bar_idx: int,
        program: Optional[Union[List[int], int]] = None,
        instrument_idx: Optional[Union[List[int], int]] = None,
    ) -> List[Note]:
        notes = self._filter_by_instruments(program, instrument_idx, self.notes)
        return self._get_objs_in_bar(bar_idx, notes) if notes is not None else []

    def get_beats_in_bar(
        self,
        bar_idx: int,
    ) -> List[Beat]:
        return self._get_objs_in_bar(bar_idx, self.beats)

    def get_beat_in_bar(self, beat_idx: int, bar_idx: int) -> Beat:
        all_beats = self._get_objs_in_bar(bar_idx, self.beats)
        return self._get_obj(all_beats, beat_idx, "beat", f"bar {bar_idx}")

    def get_subbeats_in_bar(self, bar_idx: int) -> List[Subdivision]:
        return self._get_objs_in_bar(bar_idx, self.subbeats)

    def get_subbeat_in_bar(self, subbeat_idx: int, bar_idx: int) -> Subdivision:
        all_subbeats = self._get_objs_in_bar(bar_idx, self.subbeats)
        return self._get_obj(all_subbeats, subbeat_idx, "subbeat", f"bar {bar_idx}")

    def _get_objs_in_bar(
        self,
        bar_idx: int,
        objs: List[Note]
    ):
        if bar_idx >= len(self.bars):
            raise ValueError(
            f"Not bar index {bar_idx} found in bars. The file has {len(self.bars)} bars."
        )
        return list(filter(lambda obj: obj.bar_idx == bar_idx, objs))

    # Bars
    def get_notes_in_bars(
        self,
        bar_start: int,
        bar_end: int,
        program: Optional[Union[List[int], int]] = None,
        instrument_idx: Optional[Union[List[int], int]] = None,
    ) -> List[Note]:
        notes = self._filter_by_instruments(program, instrument_idx, self.notes)
        return self._get_objs_in_bars(bar_start, bar_end, notes) if notes is not None else []

    def get_beats_in_bars(self, bar_start: int, bar_end: int) -> List[Beat]:
        return self._get_objs_in_bars(bar_start, bar_end, self.beats)

    def get_subbeats_in_bars(
        self,
        bar_start: int,
        bar_end: int,
    ) -> List[Subdivision]:
        return self._get_objs_in_bars(bar_start, bar_end, self.subbeats)

    def _get_objs_in_bars(
        self,
        bar_start: int,
        bar_end: int,
        obj
    ):
        if bar_start > bar_end:
            raise ValueError("subbeat_start must be minor than subbeat_end.")
        return list(
            filter(
                lambda obj: obj.bar_idx >= bar_start and obj.bar_idx < bar_end, obj
            )
        )

    # Instruments
    def _filter_by_instruments(
        self,
        program: Optional[Union[List[int], int]],
        instrument_idx: Optional[Union[List[int], int]],
        objs,
    ):
        if program is not None:
            if isinstance(program, list):
                return self._filter_instruments(program, instrument_idx)
            elif isinstance(program, int):
                return self._filter_instrument(program, instrument_idx, objs)
        else:
            return objs

    def _filter_instruments(
        self,
        program: Optional[int],
        instrument_idx: Optional[List[int]],
    ):
        if instrument_idx is not None and len(program) != len(instrument_idx):
            raise ValueError("programs and instrument_idxs must have the same length.")
        diff_progs = list(set(program).difference(set(self.instruments_progs)))
        # if there's one or more programs not found, error
        if len(diff_progs) != 0:
            raise ValueError(
                f"Programs {diff_progs} not found. Instruments programs are {self.instruments_progs}."
            )
        if instrument_idx is None:
            instrument_idx = [None for _ in range(len(program))]
        objs = []
        for p, i in zip(program, instrument_idx):
            objs.extend(self.get_notes_in_bars(0, len(self.bars), p, i))
        objs.sort(key=lambda x: x.start_sec, reverse=False)
        return objs

    def _filter_instrument(
        self,
        program: Optional[int],
        instrument_idx: Optional[List[int]],
        objs,
    ):
        if program not in self.instruments_progs:
            raise ValueError(
                f"Not program {program} found in instruments. The file has the following programs: {self.instruments_progs}."
            )
        filtered = list(filter(lambda obj: obj.instrument_prog == program, objs))
        if instrument_idx is None:
            return filtered
        else:
            idxs = [note.instrument_idx for note in filtered]
            idxs = list(dict.fromkeys(idxs))
            if instrument_idx not in idxs:
                raise ValueError(
                    f"program {program} does not match instrument with index {instrument_idx}. "
                    f"Instrument indexes for program {program} are {idxs}."
                )
            return list(
                filter(lambda obj: obj.instrument_idx == instrument_idx, filtered)
            )

    def to_score(self) -> ScoreData:
        """Returns the current notes as a tick-based score, ready to be written."""
        resolution = self.resolution or TimingConsts.RESOLUTION.value
        if self._score is not None:
            tempo_map = self._tempo_map
            score = ScoreData(
                resolution=resolution,
                tempos=[(int(t), float(b)) for t, b in zip(tempo_map.ticks, tempo_map.bpms)],
                time_signatures=self._score.meters(),
                key_signatures=list(self._score.key_signatures),
                bar_lines=self._score.bar_lines,
                pickup=self._score.pickup,
                repeats=list(self._score.repeats),
            )
        else:
            # built by hand or by a tokenizer: seconds are what the notes share
            changes = self.tempo_changes or [{"tempo": TimingConsts.DEFAULT_BPM.value, "ms": 0.0}]
            bpm = float(changes[0]["tempo"])
            tempo_map = TempoMap([(0, bpm)], resolution)
            score = ScoreData(resolution=resolution, tempos=[(0, bpm)])
            score.time_signatures = [
                (int(tempo_map.to_tick(c["ms"] / 1000)), c["time_sig"].num, c["time_sig"].denom)
                for c in self.time_signature_changes
            ]

        score.tracks = [
            TrackData(
                i.name or "", int(i.program), bool(i.is_drum), controls=list(i.controls),
                pitch_bends=list(i.pitch_bends), lyrics=list(i.lyrics), grace_notes=list(i.grace_notes),
                slurs=list(i.slurs), directions=list(i.directions),
            )
            for i in self.instruments
        ]
        score.lyrics, score.markers = list(self.lyrics), list(self.markers)
        # the names of a MIDI file are arbitrary, only scores have real ones
        spelled = self._is_engraved(self.file or "") or (
            self._score is not None and any(n.spelling for t in self._score.tracks for n in t.notes)
        )
        by_program = {}
        for i, track in enumerate(score.tracks):
            by_program.setdefault(track.program, i)
        for note in self.notes:
            track = note.instrument_idx
            if track is None or track >= len(score.tracks):
                program = int(note.instrument_prog or 0)
                if program not in by_program:
                    by_program[program] = len(score.tracks)
                    score.tracks.append(TrackData(program=program, is_drum=note.is_drum))
                track = by_program[program]
            if self._score is not None:
                start, end = note.start_ticks, note.end_ticks
            else:
                start, end = tempo_map.to_tick([note.start_sec, note.end_sec]).tolist()
            _, accidental = note.split_note_name(note.note_name)
            alter = {None: 0, "#": 1, "b": -1}[accidental]
            spelling = note._spelling or (note.note_name[0], alter, int(note.octave)) if spelled else None
            if spelled and 12 * (spelling[2] + 1) + STEPS[spelling[0]] + spelling[1] != note.pitch:
                spelling = None  # the pitch was changed, and the key gives it a new name
            score.tracks[track].notes.append(
                NoteEvent(
                    int(start), max(int(end), int(start) + 1), note.pitch, note.velocity, spelling,
                    *(getattr(note, name) for name in _WRITTEN),
                )
            )
        return score

    def tick_to_sec(self, ticks) -> List[float]:
        """Converts ticks to seconds, following the tempo changes."""
        tempo_map = self._tempo_map or self.to_score().tempo_map
        return tempo_map.to_sec(ticks).tolist()

    def writemidi(self, filename: Union[str, Path]):
        """Deprecated. Use :meth:`save`."""
        warn_deprecated("Musa.writemidi()", "score.save()")
        write_midi(self.to_score(), filename)

    def save(self, filename: Union[str, Path], segments: bool = False, harmony: bool = False):
        """
        Writes a MIDI (.mid), MusicXML (.musicxml, .xml, .mxl), MEI (.mei), Humdrum (.krn) or ABC (.abc) file,
        or its sound (.wav).

        Parameters
        ----------

        filename: Union[str, Path]
            The extension chooses the format.

        segments, harmony: bool
            Write the sections, phrases and motifs, or the Roman numerals, on
            the score. Only for MusicXML and MEI.
        """
        extension = self.get_file_extension(filename)
        if extension in ValidFiles.MIDI.value:
            if segments or harmony:
                raise ValueError("Only MusicXML and MEI files can store the segments and the harmony.")
            write_midi(self.to_score(), filename)
        elif extension in ValidFiles.ABC.value:
            if segments or harmony:
                raise ValueError("Only MusicXML and MEI files can store the segments and the harmony.")
            write_abc(self.to_score(), filename)
        elif self._is_engraved(filename):
            from musicaiz.io.kern import save_kern_tree
            from musicaiz.io.mei import save_mei_tree
            from musicaiz.io.musicxml import save_tree
            from musicaiz.plotters.html import annotated_musicxml

            save = save_tree
            if extension in ValidFiles.KERN.value:
                if segments or harmony:
                    raise ValueError("Only MusicXML and MEI files can store the segments and the harmony.")
                save = save_kern_tree
            elif extension in ValidFiles.MEI.value:
                save = save_mei_tree
            save(annotated_musicxml(
                self,
                self.segment() if segments else None,
                self.harmony() if harmony else None,
            ), filename)
        elif extension == ".wav":
            if segments or harmony:
                raise ValueError("Only MusicXML and MEI files can store the segments and the harmony.")
            from musicaiz.synthesis import write_wav

            write_wav(filename, self.synthesize())
        else:
            raise ValueError(f"Cannot write '{extension}' files. Use .mid, .musicxml, .mxl, .mei, .krn, .abc or .wav.")

    def to_symusic(self) -> Any:
        """The piece as a ``symusic.Score``."""
        from musicaiz.converters import to_symusic

        return to_symusic(self)

    def to_muspy(self) -> Any:
        """The piece as a ``muspy.Music``."""
        from musicaiz.converters import to_muspy

        return to_muspy(self)

    def to_pretty_midi(self) -> Any:
        """The piece as a ``pretty_midi.PrettyMIDI``."""
        from musicaiz.converters import to_pretty_midi

        return to_pretty_midi(self)

    def to_music21(self) -> Any:
        """The piece as a ``music21.stream.Score``."""
        from musicaiz.converters import to_music21

        return to_music21(self)

    def key(self, method: str = "k-k") -> str:
        """
        The key of the piece, such as ``F_MINOR``, which is one of the names of :class:`~musicaiz.harmony.Tonality`.

        Parameters
        ----------

        method: str
            The profiles of the keys: ``k-k`` (Krumhansl and Kessler), ``temperley`` or ``a-s`` (Albrecht and
            Shanahan). Or ``5ths``, the signature of fifths, which only uses the first two bars.
            All the names are in :class:`~musicaiz.algorithms.KeyDetectionAlgorithms`.

        Raises
        ------

        ValueError
            If no key is better than the others: there are no pitched notes, or the 12 pitch classes last the same.
        """
        from musicaiz.algorithms import KeyDetectionAlgorithms, key_detection

        if method not in KeyDetectionAlgorithms.all_values():
            raise ValueError(f"Method {method} not found. Valid values are: {KeyDetectionAlgorithms.all_values()}")
        only_start = method in KeyDetectionAlgorithms.SIGNATURE_FIFTHS.value and self.bars
        notes = self.get_notes_in_bars(0, 2) if only_start else self.notes
        notes = [note for note in notes if not note.is_drum]
        if not notes:
            raise ValueError("The key cannot be predicted: there are no pitched notes.")
        return key_detection(notes, method)

    def segment(self, method: str = "learned") -> Segmentation:
        """Sections, phrases and motifs. ``method`` is ``learned`` or ``gpelt``.

        See :func:`~musicaiz.features.segment`.
        """
        from musicaiz.features.structure import segment

        self._warn_if_not_aligned()
        return segment(self, method)

    def _warn_if_not_aligned(self):
        from musicaiz.rhythm.beats import is_aligned

        if not is_aligned(self):
            warnings.warn(
                "The notes do not follow the beats of the file, as in a recorded performance. "
                "Use score.align() first to get better results.", stacklevel=3,
            )

    def harmony(self, method: str = "learned") -> List[ChordLabel]:
        """Local keys and Roman numerals. ``method`` is ``learned``, ``noncommercial`` or ``rules``.

        See :func:`~musicaiz.harmony.analyze_harmony`.
        """
        from musicaiz.harmony.analysis import analyze_harmony

        self._warn_if_not_aligned()
        return analyze_harmony(self, method=method)

    def cadences(self) -> List[Cadence]:
        """The cadence that closes each phrase. See :func:`~musicaiz.harmony.find_cadences`."""
        from musicaiz.harmony.cadences import find_cadences

        return find_cadences(self)

    def voices(self) -> List[List[Note]]:
        """The notes of each voice, from the highest one. See :func:`~musicaiz.features.separate_voices`."""
        from musicaiz.features.voices import separate_voices

        return separate_voices(self)

    def melody(self) -> List[Note]:
        """The notes of the main melody. See :func:`~musicaiz.features.find_melody`."""
        from musicaiz.features.melody import find_melody

        return find_melody(self)

    def fugue(self, subject_notes: Optional[int] = None) -> Fugue:
        """The subject, the countersubjects and the episodes of a fugue. See :func:`~musicaiz.features.find_fugue`."""
        from musicaiz.features.fugue import find_fugue

        return find_fugue(self, subject_notes)

    def motifs(self, number: int = 10) -> List[Motif]:
        """The motifs, with all the times that each one appears. See :func:`~musicaiz.features.find_motifs`."""
        from musicaiz.features.motifs import find_motifs

        return find_motifs(self, number)

    def difficulty(self) -> Difficulty:
        """How difficult each instrument is, and why. See :func:`~musicaiz.features.find_difficulty`."""
        from musicaiz.features.difficulty import find_difficulty

        return find_difficulty(self)

    def tension(self, window: float = 1.0) -> np.ndarray:
        """The tonal tension at each moment, in three measures. See :func:`~musicaiz.features.tonal_tension`."""
        from musicaiz.features.tension import tonal_tension

        return tonal_tension(self, window)

    def note_features(self) -> np.ndarray:
        """A table with what the score says about each note. See :func:`~musicaiz.features.note_features`."""
        from musicaiz.features.note_features import note_features

        return note_features(self)

    def spell(self) -> Musa:
        """A copy whose notes have the names that fit the music, such as Gb or F#. See :func:`~musicaiz.features.spell`."""
        from musicaiz.features.spelling import spell

        return spell(self)

    def detect_beats(self) -> BeatTrack:
        """The real beats and bars of a performance. See :func:`~musicaiz.rhythm.detect_beats`."""
        from musicaiz.rhythm.beats import detect_beats

        return detect_beats(self)

    def align(self, beats: Optional[BeatTrack] = None) -> Musa:
        """A performance written again with its real beats and bars. See :func:`~musicaiz.rhythm.align`."""
        from musicaiz.rhythm.beats import align

        return align(self, beats)

    def unfold(self, grace_notes: bool = False) -> Musa:
        """
        The piece as it is played, with its repeats, endings and jumps (D.C., D.S., coda) one after the other.

        Only the scores of MusicXML have them. Any other piece is the same.

        Parameters
        ----------

        grace_notes: bool
            Also turn the grace notes into normal notes. One without a slash takes half of the next note, and the
            others are short and sound before the beat.
        """
        from musicaiz.io.repeats import play_grace_notes, unfold

        score = unfold(self.to_score())
        if grace_notes:
            score = play_grace_notes(score)
        return Musa.from_score(score, **{name: getattr(self, name) for name in (
            "tonality", "absolute_timing", "general_midi", "subdivision_note", "quantizer_args")})

    def synthesize(self, sample_rate: int = 22050, soundfont: Optional[Union[str, Path]] = None) -> np.ndarray:
        """The sound of the piece. See :func:`~musicaiz.synthesis.synthesize`."""
        from musicaiz.synthesis import synthesize

        return synthesize(self, sample_rate, soundfont)

    def tokenize(self, tokenizer: Any = "remi", **args) -> Any:
        """
        Converts the piece in tokens.

        Parameters
        ----------

        tokenizer: Any
            ``remi``, ``mmm``, ``cpword``, ``octuple``, ``music_transformer``, ``anticipation``, ``beat`` or
            ``agogic``, or a tokenizer of ``miditok``, configured or trained.
            ``miditok`` returns its own ``TokSequence`` objects. One of
            :func:`~musicaiz.train_tokenizer` gives a list of numbers.

        args
            The arguments of the tokenizer, such as ``velocity=True``. With
            ``miditok``, the ones of its ``encode`` method.
        """
        if not isinstance(tokenizer, str):
            from musicaiz.tokenizers import TrainedTokenizer

            if isinstance(tokenizer, TrainedTokenizer):
                if args:
                    raise TypeError("A trained tokenizer already has its arguments.")
                return tokenizer.encode(self)
            from musicaiz.converters import to_miditok

            return to_miditok(self, tokenizer, **args)
        from musicaiz.tokenizers import TOKENIZERS, Tokenizers

        classes = {t.value[0].lower(): t.value[1] for t in Tokenizers.__members__.values()}
        if tokenizer.lower() not in classes:
            raise ValueError(f"Tokenizer {tokenizer} not found. Valid values are: {list(classes)}")
        arguments = classes[tokenizer.lower()](**args)
        return TOKENIZERS[type(arguments)](self, arguments).tokenize_file()

    def plot(
        self,
        filename: Union[str, Path],
        view: str = "pianoroll",
        segments: bool = True,
        harmony: bool = True,
        fugue: bool = False,
        motifs: Union[bool, int] = False,
        **options,
    ) -> Path:
        """
        Draws the piece with its segments and its harmony.

        Parameters
        ----------

        filename: Union[str, Path]
            Where to write it. The extension is the format: ``.html`` for an
            interactive page, or ``.png``, ``.svg`` and ``.pdf`` for an image
            (the score has no ``.pdf``). Images of the pianoroll need
            ``musicaiz[plots]``.

        view: str
            ``pianoroll`` or ``score``. The score needs ``musicaiz[score]``.

        segments, harmony: bool
            What to show together with the notes.

        fugue: bool
            Gives a color to the subject and the countersubjects of a fugue. Only in images of the pianoroll.

        motifs: Union[bool, int]
            Gives a color to each motif, and it can be how many of them. Only in images of the pianoroll.

        options
            The other arguments of :func:`~musicaiz.plotters.pianoroll_image`
            and :func:`~musicaiz.plotters.score_image`, such as ``bars=(1, 16)``.
        """
        from musicaiz.plotters.html import pianoroll_html, score_html
        from musicaiz.plotters.image import IMAGE_EXTENSIONS, pianoroll_image, score_image

        views = {"pianoroll": pianoroll_html, "score": score_html}
        if view not in views:
            raise ValueError(f"View {view} not found. Valid values are: {list(views)}")
        path = Path(filename)
        suffix = path.suffix.lower()
        if suffix not in (".html", ".htm", *IMAGE_EXTENSIONS):
            raise ValueError(f"Format {suffix} not valid. Use .html, {', '.join(IMAGE_EXTENSIONS)}")
        if suffix == ".pdf" and view == "score":
            raise ValueError("The score cannot be plotted in PDF. Use .html, .png or .svg")
        if fugue or motifs:
            if suffix not in IMAGE_EXTENSIONS or view == "score":
                raise ValueError(f"A fugue and the motifs are drawn in the pianoroll, in {', '.join(IMAGE_EXTENSIONS)}")
            if fugue and motifs:
                raise ValueError("Choose the fugue or the motifs. They cannot be in the same image.")
            options["themes"] = self.fugue() if fugue else self.motifs(10 if motifs is True else motifs)
        found = self.segment() if segments else None
        chords = self.harmony() if harmony else None
        if suffix in IMAGE_EXTENSIONS:
            draw = score_image if view == "score" else pianoroll_image
            return draw(self, path, found, chords, **options)
        page = views[view](self, found, chords, **options)
        path.write_text(page, encoding="utf-8")
        return path

    def __repr__(self) -> str:
        name = Path(self.file).name if self.file else None
        return (
            f"Musa(file={name!r}, instruments={len(self.instruments)}, "
            f"bars={len(self.bars)}, notes={len(self.notes)})"
        )

    def predict_key(self, method: str) -> str:
        """Deprecated. Use :meth:`key`."""
        warn_deprecated("Musa.predict_key()", "score.key()")
        return self.key(method)
