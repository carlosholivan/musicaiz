"""The tools of the MCP server. ``musicaiz.mcp.create_server`` checks first that ``mcp`` is installed."""

from __future__ import annotations

import functools
import json
import math
import shutil
import subprocess
import sys
import tempfile
import threading
import warnings
from bisect import bisect_right
from pathlib import Path
from typing import Annotated, Any, Callable, Dict, List, Literal, Optional, Union

from mcp.server import MCPServer
from mcp.server.mcpserver import Image
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field

import musicaiz
from musicaiz.audio.reader import download_audio, is_link
from musicaiz.io.score_data import key_signature, spell
from musicaiz.loaders import Musa, ValidFiles
from musicaiz.mcp import editing
from musicaiz.structure.instruments import InstrumentMidiPrograms

INSTRUCTIONS = """\
Tools to analyze, correct and export music that is written in notes: MIDI, MusicXML and ABC files.

Start with load_score, or with transcribe_recording if it is a sound file. The other tools take the name that they return. Bars, tracks and voices are counted from 1, and so
are the beats of a bar, whose unit is the denominator of the time signature (an eighth note in 6/8). An incomplete bar
at the start is the bar 1. Durations are in quarter notes.

If load_score says that the notes do not follow the beats, it is a recorded performance: use align_score before the analyses.

The analyses are predictions and make mistakes. Say so when it matters, and check with read_notes before you correct a note
because of them. The changes stay in memory, and undo takes them back, until save_score writes a file.
"""
MAX_NOTES = 300  # of each answer of read_notes
MAX_ITEMS = 50  # of each list of problems
MAX_IMAGES = 4
MAX_UNDO = 50
DRAWINGS = (".html", ".png", ".svg", ".pdf")

Score = Annotated[str, Field(description="The name that load_score returned.")]
FirstBar = Annotated[int, Field(description="First bar, from 1.", ge=1)]
LastBar = Annotated[Optional[int], Field(description="Last bar, included. By default, the last one of the piece.", ge=1)]
Track = Annotated[Optional[int], Field(description="Only this track, from 1. By default, all of them.", ge=1)]
Pitch = Annotated[Union[str, int], Field(description="A name with its octave, such as C#4 or Bb3, or a MIDI number. C4 is 60.")]
Quarters = Annotated[float, Field(description="Duration in quarter notes.", gt=0)]
Beat = Annotated[float, Field(description="Beat of the bar, from 1. It can have decimals.", ge=1)]
Velocity = Annotated[int, Field(description="How loud it is.", ge=1, le=127)]


class NoteChange(BaseModel):
    """What is not given stays the same."""
    model_config = ConfigDict(extra="forbid")
    id: str = Field(description="The id of the note in read_notes.")
    pitch: Optional[Pitch] = None
    bar: Optional[Annotated[int, Field(ge=1)]] = None
    beat: Optional[Beat] = None
    quarters: Optional[Quarters] = None
    velocity: Optional[Velocity] = None


class NewNote(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pitch: Pitch
    bar: int = Field(ge=1)
    beat: Beat
    quarters: Quarters
    track: int = Field(default=1, ge=1)
    velocity: Velocity = 80


class Session:
    """The scores that are loaded, with their previous versions, and the folder where the files can be."""

    def __init__(self, folder: Optional[Union[str, Path]] = None):
        self.folder = None if folder is None else Path(folder).expanduser().resolve()
        if self.folder is not None and not self.folder.is_dir():
            raise ValueError(f"'{folder}' is not a directory.")
        self.versions: Dict[str, List[Musa]] = {}
        self.sources: Dict[str, Path] = {}
        self.originals = tempfile.TemporaryDirectory(prefix="musicaiz-", ignore_cleanup_errors=True)
        # the tools run in threads, and a piece makes its notes the first time that they are used
        self.lock = threading.RLock()

    def path(self, name: str) -> Path:
        path = ((self.folder or Path.cwd()) / Path(name).expanduser()).resolve()
        if self.folder is not None and not path.is_relative_to(self.folder):
            raise ValueError(f"'{name}' is out of the folder of this server, which is {self.folder}.")
        return path

    def open(self, name: str) -> str:
        path = self.path(name)
        if not path.is_file():
            raise ValueError(f"There is no file '{path}'.")
        musa = musicaiz.load(path)
        if not musa.notes:
            raise ValueError(f"'{path.name}' has no notes.")
        if Musa._is_engraved(path):
            # saving it without changes takes the engraving from its file, which can be another one by then
            copies = Path(self.originals.name)
            musa.file = copies / f"{sum(1 for _ in copies.iterdir())}{path.suffix}"
            shutil.copyfile(path, musa.file)
        for score, source in self.sources.items():
            if source == path:  # the changes that were not saved can still be recovered with undo
                self.update(score, musa)
                return score
        return self.add(path, musa)

    def add(self, path: Path, musa: Musa) -> str:
        score, k = path.stem, 2
        while score in self.versions:
            score, k = f"{path.stem}-{k}", k + 1
        self.versions[score], self.sources[score] = [musa], path
        return score

    def __getitem__(self, score: str) -> Musa:
        if score not in self.versions:
            loaded = ", ".join(self.versions) or "none"
            raise ValueError(f"The score '{score}' is not loaded. Use load_score first. Loaded: {loaded}.")
        return self.versions[score][-1]

    def update(self, score: str, musa: Musa) -> None:
        self[score]
        self.versions[score] = [*self.versions[score], musa][-MAX_UNDO:]

    def undo(self, score: str) -> None:
        self[score]
        if len(self.versions[score]) == 1:
            raise ValueError("There is nothing to undo.")
        self.versions[score].pop()

    def edit(self, score: str, change: Callable[[editing.Editor], Any]) -> Any:
        musa, result = editing.edit(self[score], change)
        self.update(score, musa)
        return result


class _Places:
    """Bars and beats, from 1, of the ticks of a piece."""

    def __init__(self, musa: Musa):
        self.musa = musa
        self.starts = [bar.start_ticks for bar in musa.bars]

    def __call__(self, tick: int) -> Dict[str, Any]:
        bar = max(bisect_right(self.starts, tick) - 1, 0)
        beat = 4 * self.musa.resolution / self.musa.bars[bar].time_sig.denom
        return {"bar": bar + 1, "beat": _number(1 + (tick - self.starts[bar]) / beat)}

    def range(self, first_bar: int, last_bar: Optional[int]) -> range:
        """Bars from 0."""
        total = len(self.starts)
        if first_bar > total or (last_bar is not None and last_bar < first_bar):
            raise ValueError(f"The bars {first_bar} to {last_bar or total} are not valid: the piece has {total}.")
        return range(first_bar - 1, min(last_bar or total, total))


def _number(value: float, digits: int = 4) -> Optional[Union[int, float]]:
    """Without decimals that say nothing. JSON has no nan."""
    if not math.isfinite(value):
        return None
    value = round(float(value), digits)
    return int(value) if value == int(value) else value


def _pitch_name(note) -> str:
    return f"{note.note_name}{note.octave}"


def _note(note, place: _Places) -> Dict[str, Any]:
    track = note.instrument_idx or 0
    return {
        "id": f"{track + 1}-{note.start_ticks}-{note.pitch}", **place(note.start_ticks),
        "pitch": note.pitch if note.is_drum else _pitch_name(note),
        "quarters": _number((note.end_ticks - note.start_ticks) / place.musa.resolution),
        "velocity": note.velocity, "track": track + 1,
    }


def _in_order(folder: str) -> List[Path]:
    """The images of a score: ``name.png``, ``name-2.png``... ``name-10.png``."""
    return sorted(Path(folder).iterdir(), key=lambda f: (len(f.name), f.name))


def _limited(items: List[Any]) -> Dict[str, Any]:
    return {"count": len(items), "first": items[:MAX_ITEMS]}


def _describe(score: str, musa: Musa) -> Dict[str, Any]:
    from musicaiz.rhythm.beats import is_aligned

    data, place = musa.to_score(), _Places(musa)
    program = InstrumentMidiPrograms.get_name_from_program
    tracks = []
    for k, (instrument, track) in enumerate(zip(musa.instruments, data.tracks)):
        pitches = [n.pitch for n in track.notes]
        tracks.append({
            "track": k + 1, "name": instrument.name or None,
            "instrument": "drums" if instrument.is_drum else program(track.program).name.lower(),
            "notes": len(pitches), "midi_range": [min(pitches), max(pitches)] if pitches else None,
        })
    keys = [
        {**place(tick), "key": _key_name(fifths, mode)} for tick, fifths, mode in sorted(data.key_signatures)
    ]
    aligned = is_aligned(musa)
    advice = []
    if not aligned:
        advice.append("It is a recorded performance. Use align_score before the analyses.")
    if not keys and not any(n.spelling for t in data.tracks for n in t.notes):
        advice.append(
            "The file has no key signature, so all the black keys are named with sharps. "
            "To get the right names, use analyze_harmony and then set_signatures with the key."
        )
    tempos = [{**place(tick), "bpm": _number(bpm, 2)} for tick, bpm in data.tempos]
    return {
        "score": score, "bars": len(musa.bars), "notes": len(musa.notes),
        "seconds": _number(max(n.end_sec for n in musa.notes), 1),
        "time_signatures": [{**place(tick), "time_signature": f"{num}/{den}"} for tick, num, den in data.meters()],
        "tempos": tempos if len(tempos) <= 10 else {"changes": len(tempos), "first": tempos[:3]},
        "key_signatures": keys, "tracks": tracks, "notes_follow_the_beats": aligned,
        **({"advice": advice} if advice else {}),
    }


def _key_name(fifths: int, mode: str) -> str:
    line = fifths + (3 if mode == "minor" else 0)
    step, alter, _ = spell(60 + 7 * line % 12, fifths, mode)
    return f"{step}{'#' * alter if alter > 0 else 'b' * -alter} {mode}"


def _find_errors(musa: Musa) -> Dict[str, Any]:
    data, place = musa.to_score(), _Places(musa)
    found = {
        name: _limited([{"id": editing.note_id(t, note), **place(note.start)} for _, t, note in notes])
        for name, notes in editing.find_errors(data).items()
    }
    bars = [bar + 1 for bar in editing.irregular_bars(data)]
    if bars:
        found["irregular_bars"] = _limited(bars)
    return found


def build(folder: Optional[Union[str, Path]] = None) -> MCPServer:
    session = Session(folder)
    server = MCPServer("musicaiz", version=musicaiz.__version__, instructions=INSTRUCTIONS, log_level="WARNING")

    def tool(title: str, read_only: bool = True, destructive: bool = False, lock: bool = True, internet: bool = False):
        """Registers a function. Its errors arrive to the assistant, and its warnings go with the result."""
        def register(function):
            @functools.wraps(function)
            def run(*args, **kwargs):
                try:
                    if not lock:
                        return function(*args, **kwargs)
                    with session.lock:
                        return _with_warnings(function, *args, **kwargs)
                except (ValueError, OSError, ImportError, TypeError) as error:
                    raise ToolError(str(error)) from error  # the message of any other exception would not arrive

            hints = ToolAnnotations(read_only_hint=read_only, destructive_hint=destructive, open_world_hint=internet)
            server.tool(title=title, annotations=hints, structured_output=False)(run)
            return function
        return register

    # -- Files ---------------------------------------------------------------

    @tool("Load a score")
    def load_score(
        path: Annotated[str, Field(description="A .mid, .midi, .musicxml, .xml, .mxl, .mei, .krn (Humdrum) or .abc file.")],
    ) -> Any:
        """Opens a file and describes it: bars, tempos, time and key signatures, and tracks. The other tools need it first."""
        score = session.open(path)
        return _describe(score, session[score])

    @tool("Transcribe a recording", read_only=False, internet=True)
    def transcribe_recording(
        path: Annotated[str, Field(description=(
            "A .wav, .mp3, .flac or .ogg file, or the direct https link to one."
        ))],
        model: Annotated[Literal["basic-pitch", "piano", "multi"], Field(description=(
            "piano is the best one, but only for a piano alone. multi is for groups and songs, and writes each instrument "
            "in its track. basic-pitch is faster, for any instrument with pitch, and makes more mistakes."
        ))] = "basic-pitch",
    ) -> Any:
        """Writes the notes of a recording, with its beats and bars, and loads them as a score, which has some wrong notes and
        beats. It takes from seconds to minutes, and the first time it downloads the model. The pages that play a recording, such as YouTube,
        do not work: ask the user for the file."""
        if is_link(path):
            file = download_audio(path, tempfile.mkdtemp(dir=session.originals.name), only_public=True)
        else:
            file = session.path(path)
        if not file.is_file():
            raise ValueError(f"There is no file '{file}'.")
        musa = musicaiz.transcribe(file, model=model)
        if not musa.notes:
            raise ValueError(f"No notes were heard in '{file.name}'.")
        score = session.add(file, musa)
        return _describe(score, musa)

    @tool("Describe a score")
    def describe_score(score: Score) -> Any:
        """The same summary as load_score, with the changes that have been made."""
        return _describe(score, session[score])

    @tool("Read the notes")
    def read_notes(score: Score, first_bar: FirstBar = 1, last_bar: LastBar = None, track: Track = None) -> Any:
        """The notes that start in some bars, with the id that edit_notes needs. A long answer stops at the end of a bar."""
        musa = session[score]
        place = _Places(musa)
        bars = place.range(first_bar, last_bar)
        by_bar: Dict[int, list] = {bar: [] for bar in bars}
        for note in musa.notes:
            if note.bar_idx in by_bar and (track is None or note.instrument_idx == track - 1):
                by_bar[note.bar_idx].append(note)
        notes: List[Any] = []
        for bar in bars:
            if notes and len(notes) + len(by_bar[bar]) > MAX_NOTES:
                return {"notes": notes, "next_bar": bar + 1}
            notes += [_note(note, place) for note in by_bar[bar]]
        return {"notes": notes}

    @tool("Save a file", read_only=False, destructive=True)
    def save_score(
        score: Score,
        path: Annotated[str, Field(description=(
            "Its extension is the format: .mid, .musicxml, .mxl, .mei, .krn (Humdrum), .abc, .wav to listen to it, "
            "or a drawing in .html, .png, .svg or .pdf (.pdf only for the pianoroll)."
        ))],
        segments: Annotated[
            bool, Field(description="Write the sections, phrases and motifs. Only in MusicXML, MEI and drawings."),
        ] = False,
        harmony: Annotated[bool, Field(description="Write the Roman numerals. Only in MusicXML, MEI and drawings.")] = False,
        view: Annotated[Literal["score", "pianoroll"], Field(description="What to draw.")] = "score",
        overwrite: Annotated[bool, Field(description="Replace the file if it exists. Ask the user first.")] = False,
    ) -> Any:
        """Writes the piece in a file, with the changes that have been made."""
        musa, target = session[score], session.path(path)
        suffix = target.suffix.lower()
        if not target.parent.is_dir():
            raise ValueError(f"There is no folder '{target.parent}'.")
        with tempfile.TemporaryDirectory() as temporary:
            # a long score has several images, whose names are not known before
            file = Path(temporary) / f"{target.stem}{suffix}"
            if suffix in DRAWINGS:
                musa.plot(file, view=view, segments=segments, harmony=harmony, title=score)
            elif suffix in ValidFiles.MUSIC_XML.value:
                from musicaiz.io.musicxml import save_tree
                from musicaiz.plotters.html import annotated_musicxml

                save_tree(annotated_musicxml(
                    musa, musa.segment() if segments else None, musa.harmony() if harmony else None, title=score,
                ), file)
            else:
                musa.save(file, segments=segments, harmony=harmony)
            files = [(f, target.with_name(target.name if f == file else f.name)) for f in _in_order(temporary)]
            existing = [str(new) for _, new in files if new.exists()]
            if existing and not overwrite:
                raise ValueError(f"{', '.join(existing)} already exists. Choose another name, or ask the user to replace it.")
            for made, new in files:
                shutil.copyfile(made, new)
        result: Dict[str, Any] = {"saved": [str(new) for _, new in files]}
        source = session.sources[score]
        if Musa._is_engraved(target) and musa.file is None and Musa._is_engraved(source):
            result["lost"] = (
                "The score was written again because it has changes. It keeps the notes, slurs, articulations, dynamics, "
                "pedals and the first verse, but not the layout of the pages, the chord symbols, the figured bass nor the "
                "other verses of the original file. Tell the user."
            )
        return result

    @tool("Draw a score")
    def draw_score(
        score: Score, first_bar: FirstBar = 1,
        last_bar: Annotated[Optional[int], Field(description="Last bar, included. By default, 16 bars are drawn.", ge=1)] = None,
        view: Literal["score", "pianoroll"] = "score",
        segments: Annotated[bool, Field(description="Show the sections (S), phrases (P) and motifs (m).")] = False,
        harmony: Annotated[bool, Field(description="Show the Roman numerals.")] = False,
    ) -> Any:
        """An image of some bars, to look at them. To give it to the user, use save_score."""
        musa = session[score]
        bars = _Places(musa).range(first_bar, last_bar or first_bar + 15)
        options = {"zoom": 1.5} if view == "score" else {"dpi": 80}
        with tempfile.TemporaryDirectory() as temporary:
            musa.plot(
                Path(temporary) / "score.png", view=view, segments=segments, harmony=harmony, title=score,
                bars=(bars.start + 1, bars.stop), **options,
            )
            files = _in_order(temporary)
            images = [Image(data=f.read_bytes(), format="png") for f in files[:MAX_IMAGES]]
        note = "" if len(files) <= MAX_IMAGES else " There are more images: ask for fewer bars."
        return [f"Bars {bars.start + 1} to {bars.stop} of {len(musa.bars)}.{note}", *images]

    # -- Analysis ------------------------------------------------------------

    @tool("Analyze the harmony")
    def analyze_harmony(score: Score, first_bar: FirstBar = 1, last_bar: LastBar = None) -> Any:
        """The key of the piece, and the local keys, Roman numerals and cadences of some bars. The inversions fail the most."""
        musa = session[score]
        place = _Places(musa)
        bars = place.range(first_bar, last_bar)
        keys: List[Any] = []
        for chord in musa.harmony():
            if chord.bar not in bars:
                continue
            if not keys or keys[-1]["key"] != chord.key:
                keys.append({"key": chord.key, "chords": []})
            keys[-1]["chords"].append({**place(chord.start_tick), "numeral": chord.numeral})
        return {
            "key_of_the_piece": _key_name(*key_signature(musa.key())),
            "local_keys": keys,
            "cadences": [
                {**place(c.tick), "type": c.type.name.lower(), "key": c.key, "chords": list(c.numerals)}
                for c in musa.cadences() if c.bar in bars
            ],
        }

    @tool("Find the form")
    def find_segments(score: Score) -> Any:
        """The sections, phrases and motifs of the piece, with their first and last bar."""
        musa = session[score]
        place = _Places(musa)
        return {
            f"{level}s": [
                {"name": s.label, "start": place(s.start_tick), "last_bar": s.end_bar + 1} for s in items
            ]
            for level, items in musa.segment().levels().items()
        }

    def occurrence(o, place: _Places) -> Dict[str, Any]:
        return {
            "form": o.form, **place(o.start_tick), "voice": o.voice + 1, "semitones": o.interval,
            "likeness": _number(o.likeness, 2),
        }

    @tool("Analyze a fugue")
    def find_fugue(
        score: Score,
        subject_notes: Annotated[Optional[int], Field(description="How many notes the subject has, if it is known.", ge=2)] = None,
    ) -> Any:
        """The subject, answers, countersubjects, strettos and episodes. It fails if the piece does not start like a fugue."""
        musa = session[score]
        place, fugue = _Places(musa), musa.fugue(subject_notes)
        return {
            "subject": [_pitch_name(n) for n in fugue.subject],
            "answer": "tonal" if fugue.tonal_answer else "real",
            "entries": [occurrence(o, place) for o in fugue.entries],
            "countersubjects": [[occurrence(o, place) for o in c] for c in fugue.countersubjects],
            "transformed": [occurrence(o, place) for o in fugue.transformed],
            "strettos": [[place(a.start_tick), place(b.start_tick)] for a, b in fugue.strettos],
            "episodes": [{"start": place(start), "end": place(end)} for start, end in fugue.episodes],
        }

    @tool("Find the motifs")
    def find_motifs(
        score: Score,
        number: Annotated[int, Field(description="How many motifs, from the most important one.", ge=1, le=20)] = 5,
    ) -> Any:
        """The motifs that come back, also transposed, varied or inverted, and every place where they are."""
        musa = session[score]
        place = _Places(musa)
        return {"motifs": [
            {
                "name": m.name, "notes": [_pitch_name(n) for n in m.notes],
                "occurrences": _limited([occurrence(o, place) for o in m.occurrences]),
                "inverted": _limited([occurrence(o, place) for o in m.inverted]),
            }
            for m in musa.motifs(number)
        ]}

    @tool("Find the melody")
    def find_melody(score: Score, first_bar: FirstBar = 1, last_bar: LastBar = None) -> Any:
        """The notes of the main melody in some bars. It was only measured in songs."""
        musa = session[score]
        place = _Places(musa)
        bars = place.range(first_bar, last_bar)
        notes = [_note(n, place) for n in musa.melody() if n.bar_idx in bars]
        more = {"next_bar": notes[MAX_NOTES]["bar"]} if len(notes) > MAX_NOTES else {}
        return {"notes": [n for n in notes if not more or n["bar"] < more["next_bar"]] or notes[:MAX_NOTES], **more}

    @tool("Rate the difficulty")
    def rate_difficulty(score: Score) -> Any:
        """How difficult each instrument is, from 0 to 100, and how many points come from each cause.

        The level was only checked with piano. For other instruments, use the points to compare pieces of the same one.
        """
        difficulty = session[score].difficulty()
        return {"parts": [
            {
                "name": part.name, "tracks": [i + 1 for i in part.instruments], "points": _number(part.score, 1), "level": part.level,
                "causes": {cause: _number(points, 1) for cause, points in part.causes.items()},
            }
            for part in difficulty.parts
        ]}

    # -- Evaluation ----------------------------------------------------------

    @tool("Measure a score")
    def measure_score(score: Score) -> Any:
        """Statistics of a piece, such as its pitch range, polyphony, empty bars and groove. They do not say if it is good."""
        from musicaiz.evaluation import describe

        features = describe(session[score], "all")
        return {name: _number(value) for name, value in features.items() if not getattr(value, "ndim", 0)}

    @tool("Evaluate generated music", lock=False)
    def evaluate_folders(
        generated: Annotated[str, Field(description="Folder with the generated files, at least 4.")],
        reference: Annotated[str, Field(description="Folder with real music to compare with, at least 4 files.")],
        metrics: Annotated[
            List[str], Field(description="core, harmony, structure, all, or names of metrics. Only core is fast.", min_length=1),
        ] = ["core"],
    ) -> Any:
        """Says if two sets of pieces are alike, with 20 metrics. It does not say if the music is good."""
        names = musicaiz.evaluation._metric_names(metrics)  # so they are not options of the command
        folders = [session.path(generated), session.path(reference)]
        for given in folders:
            if not given.is_dir():
                raise ValueError(f"'{given}' is not a folder.")
        with tempfile.TemporaryDirectory() as temporary:
            # another program, because this one has threads and its input and output are the ones of the protocol
            report = Path(temporary) / "report.json"
            done = subprocess.run(
                [sys.executable, "-m", "musicaiz", "evaluate", *map(str, folders), f"--save={report}", "--metrics", *names],
                cwd=temporary,  # Python would import modules from the folder of the user
                stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace",
            )
            if done.returncode or not report.exists():
                raise ValueError(done.stderr.strip()[-1000:] or "The evaluation failed.")
            return musicaiz.evaluation.Report.load(report).summary() + ("\n" + done.stderr[:2000] if done.stderr else "")

    # -- Changes -------------------------------------------------------------

    @tool("Look for errors")
    def check_score(score: Score) -> Any:
        """Where to look to correct a score. Nothing is changed.

        errors: repeated or overlapped notes, very short ones, and bars that are longer or shorter than their time signature.
        In piano music, a repeated note can be right: both hands or two voices play it.
        strange_notes: they are neither in the chord nor in the scale of the key. Many are right, such as chromatic passing
        notes, and it finds about half of the notes that are wrong by a semitone. Decide with read_notes and the music around.
        """
        musa = session[score]
        place = _Places(musa)
        strange = [
            {**_note(note, place), "chord": chord.numeral, "key": chord.key} for note, chord in editing.strange_notes(musa)
        ]
        return {"errors": _find_errors(musa), "strange_notes": _limited(strange)}

    @tool("Edit the notes", read_only=False)
    def edit_notes(
        score: Score, change: List[NoteChange] = [], add: List[NewNote] = [],
        remove: Annotated[List[str], Field(description="Ids of notes.")] = [],
    ) -> Any:
        """Changes, adds and removes notes, all at once or none. Returns the new ids, because they change with the note."""
        if not (change or add or remove):
            raise ValueError("There is nothing to change.")
        if {c.id for c in change} & set(remove):
            raise ValueError("The same note cannot be changed and removed.")

        def apply(editor: editing.Editor):
            editor.remove(remove)
            changed = editor.change([c.model_dump() for c in change])
            return changed, editor.add([n.model_dump() for n in add])

        changed, added = session.edit(score, apply)
        new = {*changed, *added}
        errors = {
            kind: names for kind, notes in editing.find_errors(session[score].to_score()).items()
            if (names := sorted(new & {editing.note_id(t, note) for _, t, note in notes}))
        }
        return {"changed": changed, "added": added, "removed": len(remove), "errors": errors}

    @tool("Transpose", read_only=False)
    def transpose(
        score: Score, semitones: Annotated[int, Field(description="Negative to go down.", ge=-60, le=60)],
        first_bar: FirstBar = 1, last_bar: LastBar = None, track: Track = None,
    ) -> Any:
        """Moves the notes of the piece, or of some bars or a track. The key signature only changes with the whole piece."""
        return {"moved": session.edit(score, lambda editor: editor.transpose(semitones, first_bar, last_bar, track))}

    @tool("Change the tempo, the metre or the key signature", read_only=False)
    def set_signatures(
        score: Score, first_bar: FirstBar = 1, last_bar: LastBar = None,
        bpm: Annotated[Optional[float], Field(description="Quarter notes per minute.", ge=1, le=1000)] = None,
        time_signature: Annotated[Optional[str], Field(description="Such as 3/4. The bars are divided again.")] = None,
        key: Annotated[Optional[str], Field(description="Key signature, such as 'Eb major'. The notes do not change.")] = None,
    ) -> Any:
        """Changes what is written from a bar to another one, instead of what was there. By default, in the whole piece."""
        if bpm is None and time_signature is None and key is None:
            raise ValueError("There is nothing to change.")
        signature = None
        if key is not None:
            tonic, _, mode = key.strip().replace("_", " ").partition(" ")
            name = tonic[:1].upper() + tonic[1:].replace("#", "_SHARP").replace("b", "_FLAT")
            try:
                signature = key_signature(f"{name}_{mode.upper()}")
            except ValueError:
                raise ValueError(f"'{key}' is not a key. Use a name such as C major, Eb major or F# minor.") from None

        def apply(editor: editing.Editor):
            if bpm is not None:
                editor.set_tempo(bpm, first_bar, last_bar)
            if signature is not None:
                editor.set_key_signature(*signature, first_bar, last_bar)
            if time_signature is not None:  # the last one, because the numbers of the bars change
                editor.set_time_signature(time_signature, first_bar, last_bar)

        session.edit(score, apply)
        return _describe(score, session[score])

    @tool("Align a performance", read_only=False)
    def align_score(score: Score) -> Any:
        """Finds the real beats and bars of a recorded performance and writes it again with them. The ids of the notes change."""
        aligned = session[score].align()
        aligned.file = None  # so a MusicXML file is not written with the engraving of the original one
        session.update(score, aligned)
        return _describe(score, session[score])

    @tool("Undo", read_only=False)
    def undo(score: Score) -> Any:
        """Takes back the last change of a score. It does not change the files."""
        session.undo(score)
        return _describe(score, session[score])

    return server


def _with_warnings(function: Callable, *args, **kwargs) -> Any:
    """Calls a tool and puts its warnings in the result, which is written as short as possible."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("ignore")
        warnings.simplefilter("always", UserWarning)
        result = function(*args, **kwargs)
    if not isinstance(result, dict):
        return result
    if caught:
        result = {**result, "warnings": list(dict.fromkeys(str(w.message) for w in caught))}
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))
