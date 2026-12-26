"""What the demo does with a piece. There is nothing of Gradio here, so it can be tested without it."""

from __future__ import annotations

import html
import os
import shutil
import subprocess
import tempfile
import threading
import warnings
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLBACKEND", "Agg")  # there are no windows in a server

import numpy as np  # noqa: E402

import musicaiz  # noqa: E402
from musicaiz.io import NoteEvent, ScoreData, TrackData, read_score  # noqa: E402
from musicaiz.plotters.html import pianoroll_html, score_html  # noqa: E402

SCORES = [".mid", ".midi", ".musicxml", ".xml", ".mxl", ".abc"]
RECORDINGS = [".wav", ".mp3", ".flac", ".ogg", ".opus", ".aif", ".aiff"]
CONVERTED = [".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi", ".3gp", ".m4a", ".aac"]  # with ffmpeg
# What ffmpeg can open. A playlist, for example, could make it read other files of the server
FORMATS = "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,aac"
# The demo runs in a small computer that many people share. musicaiz does not have these limits
MAX_SCORE_BYTES = 5_000_000
MAX_UNZIPPED_BYTES = 60_000_000
MAX_QUARTERS = 10_000
MAX_NOTES = 15_000
MAX_SECONDS = 90  # of a recording
MAX_BARS = 60  # of the score that is drawn at once
MAX_FILES = 50  # of each set to evaluate
TOKENIZERS = ["remi", "mmm", "cpword", "octuple", "music_transformer", "anticipation", "beat", "agogic"]
CADENCES = {
    "PERFECT": "perfect", "IMPERFECT": "imperfect", "HALF": "half", "DECEPTIVE": "deceptive", "PLAGAL": "plagal",
}
QUALITIES = {
    "M": "major", "m": "minor", "d": "diminished", "a": "augmented", "D7": "dominant seventh", "M7": "major seventh",
    "m7": "minor seventh", "h7": "half-diminished", "d7": "diminished seventh", "a6": "augmented sixth",
}
_DRAWING = threading.Lock()  # matplotlib cannot draw two images at once


class DemoError(ValueError):
    """Its message is for the person who uses the demo."""


@dataclass
class Piece:
    name: str
    musa: Any
    notices: List[str] = field(default_factory=list)


@contextmanager
def _notices(found: List[str]):
    """The warnings of musicaiz, to show them."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield
    found += [str(w.message) for w in caught if w.category is UserWarning and str(w.message) not in found]


# ---------------------------------------------------------------- reading
def read_piece(file: str) -> Piece:
    """Reads a score or a MIDI file. If it is a performance, it also finds its beats."""
    path = Path(file)
    piece = Piece(path.stem, None)
    score = _read_score(path)
    with _notices(piece.notices):
        musa = musicaiz.Musa.from_score(score)
        musa.file = path  # a MusicXML score keeps its engraving
        from musicaiz.rhythm.beats import is_aligned

        if not is_aligned(musa):
            musa = musa.align()
            piece.notices.append(
                "The notes did not follow the beats of the file, as in a recorded performance, so the beats and the bars "
                "were found with `score.align()`."
            )
    piece.musa = musa
    return piece


def _read_score(path: Path) -> ScoreData:
    if path.suffix.lower() not in SCORES:
        raise DemoError(f"'{path.name}' is not a score. Use one of these formats: {', '.join(SCORES)}.")
    if path.stat().st_size > MAX_SCORE_BYTES:
        raise DemoError(f"'{path.name}' is too big for this demo. The limit is {MAX_SCORE_BYTES // 1_000_000} MB.")
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as contents:
            if sum(i.file_size for i in contents.infolist()) > MAX_UNZIPPED_BYTES:
                raise DemoError(f"'{path.name}' is too big for this demo.")
    try:
        score = read_score(path)
    except Exception as error:  # a damaged file can fail in any way
        raise DemoError(f"'{path.name}' cannot be read: {_reason(error, path)}") from error
    notes = sum(len(t.notes) for t in score.tracks)
    if not notes:
        raise DemoError(f"'{path.name}' has no notes.")
    # a small file can say that it lasts for years, and each beat takes memory
    if notes > MAX_NOTES or score.end > MAX_QUARTERS * score.resolution:
        raise DemoError(
            f"'{path.name}' is too long for this demo: the limit is {MAX_NOTES:,} notes and {MAX_QUARTERS:,} beats. "
            "The library has no limit: pip install musicaiz"
        )
    return score


def _reason(error: Exception, path: Path) -> str:
    """Without the folders of the server."""
    return str(error).replace(str(path), path.name) or type(error).__name__


def _convert(path: Path, target: Path) -> None:
    """Writes the sound of a video in a WAV file. The image is not decoded."""
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file", "-format_whitelist", FORMATS,
        "-i", f"file:{path}", "-map", "0:a:0", "-t", str(MAX_SECONDS + 1), "-ac", "2", "-ar", "44100", str(target),
    ]
    try:
        done = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, timeout=120)
    except FileNotFoundError as error:
        raise DemoError("Videos and M4A files need ffmpeg, and it is not installed.") from error
    except subprocess.TimeoutExpired as error:
        raise DemoError(f"'{path.name}' takes too long to read. Try with a shorter one.") from error
    if done.returncode or not target.exists():
        raise DemoError(f"'{path.name}' has no sound that can be read.")


def _read_sound(path: Path) -> Tuple[np.ndarray, int, bool]:
    """Samples, how many there are per second, and if the recording was longer."""
    import soundfile

    if path.suffix.lower() in CONVERTED:
        with tempfile.TemporaryDirectory() as folder:
            wav = Path(folder) / "sound.wav"
            _convert(path, wav)
            return _read_sound(wav)
    try:
        with soundfile.SoundFile(str(path)) as sound:
            limit = MAX_SECONDS * sound.samplerate
            return sound.read(min(sound.frames, limit), dtype="float32", always_2d=True), sound.samplerate, sound.frames > limit
    except (RuntimeError, TypeError) as error:
        raise DemoError(f"'{path.name}' cannot be read. Convert it to WAV, MP3, M4A, FLAC or OGG.") from error


def read_recording(file: str, model: str) -> Piece:
    """The notes of a recording or of a video. Only its first seconds are used."""
    path = Path(file)
    piece = Piece(path.stem, None)
    samples, rate, cut = _read_sound(path)
    if cut:
        piece.notices.append(f"This demo only listens to the first {MAX_SECONDS} seconds. The library has no limit.")
    with _notices(piece.notices):
        piece.musa = musicaiz.transcribe((samples, rate), model=model)
    if not piece.musa.notes:
        raise DemoError("The model did not hear any note in this recording.")
    piece.notices.append(
        "The notes come from a model, so some are wrong, and the written rhythm would need to be corrected by hand."
    )
    return piece


# ---------------------------------------------------------------- pages and tables
def frame(page: str, height: int) -> str:
    """A page inside another one. It cannot touch the demo, because it has text of the files of other people."""
    return (
        f'<iframe sandbox="allow-scripts" srcdoc="{html.escape(page, quote=True)}" '
        f'style="width:100%;height:{height}px;border:0;border-radius:8px"></iframe>'
    )


def attempt(function: Callable, *args, **kwargs) -> Tuple[Any, Optional[str]]:
    """The result, or why there is none. An analysis that does not make sense in a piece must not stop the others."""
    try:
        return function(*args, **kwargs), None
    except (ValueError, IndexError, ZeroDivisionError) as error:
        return None, str(error)


def _key(name: str) -> str:
    """``E_FLAT_MAJOR`` -> ``E♭ major``."""
    *tonic, mode = name.split("_")
    return " ".join(tonic).replace(" FLAT", "♭").replace(" SHARP", "♯") + f" {mode.lower()}"


def _time(seconds: float) -> str:
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


def _count(number: int, one: str, many: Optional[str] = None) -> str:
    return f"{number} {one if number == 1 else many or one + 's'}"


def _clean(text: str) -> str:
    """The names of the instruments come from the files, and they go in Markdown."""
    return "".join(c for c in text if c.isalnum() or c in " .,'-()#").strip()[:40]


def summary(piece: Piece) -> str:
    musa = piece.musa
    meters = list(dict.fromkeys(t["time_sig"].time_sig for t in musa.time_signature_changes))
    names = [_clean(i.name or "") for i in musa.instruments]
    key, _ = attempt(musa.key)
    difficulty, _ = attempt(musa.difficulty)
    rows = [
        ("Key", _key(key) if key else "not clear"),
        ("Length", f"{len(musa.bars)} bars, {_time(max(n.end_sec for n in musa.notes))}"),
        ("Notes", f"{len(musa.notes):,}"),
        ("Metre", ", ".join(map(str, meters[:4])) + (" and others" if len(meters) > 4 else "")),
        ("Tracks", f"{len(names)}" + (f": {', '.join(n for n in names[:8] if n)}" if any(names[:8]) else "")),
        ("Difficulty", f"{difficulty.score:.0f} of 100, {difficulty.level}" if difficulty else "too few notes to know it"),
    ]
    lines = ["| | |", "|---|---|", *(f"| **{name}** | {value} |" for name, value in rows)]
    return "\n".join(lines) + "".join(f"\n\n> {notice}" for notice in piece.notices)


def draw_score(piece: Piece, first: int, last: int, segments: bool = True, harmony: bool = True) -> str:
    musa = piece.musa
    total = len(musa.bars)
    first = min(max(int(first), 1), total)
    last = min(max(int(last), first), total, first + MAX_BARS - 1)
    page = score_html(
        musa, musa.segment() if segments else None, musa.harmony() if harmony else None, piece.name, bars=(first, last),
    )
    return frame(page, 760)


def draw_pianoroll(piece: Piece) -> str:
    musa = piece.musa
    return frame(pianoroll_html(musa, musa.segment(), attempt(musa.harmony)[0], piece.name), 760)


def harmony_tables(piece: Piece, method: str = "learned") -> Tuple[List[list], List[list]]:
    chords = [
        [c.bar + 1, _time(c.start_sec), c.key, c.numeral, QUALITIES.get(c.quality, c.quality)]
        for c in piece.musa.harmony(method)
    ]
    cadences = [
        [c.bar + 1, _time(c.sec), CADENCES.get(c.type.name, c.type.name.lower()), c.key, " - ".join(c.numerals)]
        for c in piece.musa.cadences()
    ]
    return chords, cadences


def segments_table(piece: Piece) -> List[list]:
    return [
        [s.label, s.start_bar + 1, s.end_bar + 1, _time(s.start_sec), _time(s.end_sec)]
        for level in piece.musa.segment().levels().values() for s in level
    ]


def _occurrence(o) -> list:
    return [o.theme, o.form, o.start_bar + 1, o.voice + 1, f"{o.interval:+d}", f"{100 * o.likeness:.0f} %"]


def _draw(piece: Piece, folder: Path, themes: Any, name: str) -> str:
    from musicaiz.plotters.image import pianoroll_image

    with _DRAWING:
        return str(pianoroll_image(piece.musa, folder / f"{name}.png", title=piece.name, themes=themes, dpi=90))


def motifs(piece: Piece, folder: Path, number: int = 5) -> Tuple[Optional[str], List[list], str]:
    found, reason = attempt(piece.musa.motifs, number)
    if not found:
        return None, [], reason or "No motif comes back in this piece."
    table = [_occurrence(o) for m in found for o in sorted([*m.occurrences, *m.inverted], key=lambda o: o.start_tick)]
    text = "\n".join(
        f"- **{m.name}**: {' '.join(n.pitch_name for n in m.notes[:16])}. It appears {_count(len(m.occurrences), 'time')}"
        + (f", and {len(m.inverted)} upside down" if m.inverted else "") for m in found
    )
    return _draw(piece, folder, found, "motifs"), table, text


def fugue(piece: Piece, folder: Path) -> Tuple[Optional[str], List[list], str]:
    found, reason = attempt(piece.musa.fugue)
    if found is None:
        return None, [], reason
    text = (
        f"**Subject**: {' '.join(n.pitch_name for n in found.subject)}. The answer is {'tonal' if found.tonal_answer else 'real'}. "
        f"It has {_count(len(found.entries), 'entry', 'entries')}, "
        f"{_count(len(found.countersubjects), 'countersubject')}, {_count(len(found.strettos), 'stretto')} "
        f"and {_count(len(found.episodes), 'episode')}."
    )
    return _draw(piece, folder, found, "fugue"), [_occurrence(o) for o in found.occurrences()], text


def _with_tracks(piece: Piece, tracks: Sequence[Tuple[str, Sequence[Any]]], title: str) -> str:
    """The pianoroll with a color for each group of notes, whatever instrument they had."""
    score = piece.musa.to_score()
    grouped = [
        TrackData(name, notes=[NoteEvent(n.start_ticks, n.end_ticks, n.pitch, n.velocity) for n in notes])
        for name, notes in tracks if notes
    ]
    new = ScoreData(
        score.resolution, grouped, score.tempos, score.time_signatures, score.key_signatures, score.bar_lines, score.pickup,
    )
    return frame(pianoroll_html(musicaiz.Musa.from_score(new), title=title), 640)


def draw_voices(piece: Piece) -> str:
    voices = piece.musa.voices()
    return _with_tracks(piece, [(f"Voice {i + 1}", v) for i, v in enumerate(voices)], f"{piece.name}: {len(voices)} voices")


def draw_melody(piece: Piece) -> str:
    melody = piece.musa.melody()
    chosen = {(n.start_ticks, n.pitch, n.instrument_idx) for n in melody}
    rest = [
        n for n in piece.musa.notes if not n.is_drum and (n.start_ticks, n.pitch, n.instrument_idx) not in chosen
    ]
    return _with_tracks(piece, [("Melody", melody), ("Accompaniment", rest)], f"{piece.name}: melody")


def difficulty_table(piece: Piece) -> Tuple[List[list], str]:
    found, reason = attempt(piece.musa.difficulty)
    if found is None:
        return [], reason
    rows = [
        [_clean(part.name) or f"Part {i + 1}", cause, round(points, 1)]
        for i, part in enumerate(found.parts) for cause, points in sorted(part.causes.items(), key=lambda c: -c[1])
    ]
    parts = [f"- **{_clean(p.name) or f'Part {i + 1}'}**: {p.score:.0f} of 100, {p.level}" for i, p in enumerate(found.parts)]
    return rows, "\n".join(parts)


def tokenize(piece: Piece, tokenizer: str) -> str:
    return str(piece.musa.tokenize(tokenizer))


def write_files(piece: Piece, folder: Path) -> List[str]:
    """The piece with its analysis, to correct it in another program."""
    from musicaiz.io.musicxml import save_tree
    from musicaiz.plotters.html import annotated_musicxml

    musa = piece.musa
    stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in piece.name)[:60] or "piece"
    files = [folder / f"{stem}-analysis.musicxml", folder / f"{stem}.mid"]
    save_tree(annotated_musicxml(musa, musa.segment(), musa.harmony(), piece.name), files[0])
    musa.save(files[1])
    return [str(f) for f in files]


def sound(piece: Piece) -> Tuple[int, np.ndarray]:
    rate = 22050
    return rate, (np.clip(piece.musa.synthesize(rate), -1, 1) * 32767).astype(np.int16)


# ---------------------------------------------------------------- evaluation
def evaluate(generated: Sequence[str], reference: Sequence[str], groups: Sequence[str], label: str = "generated"):
    """Compares two sets of files. Returns the rows of the table and a text."""
    pieces: Dict[str, List[Any]] = {}
    failed = []
    for name, files in (("generated", generated), ("reference", reference)):
        if len(files) > MAX_FILES:
            raise DemoError(f"The limit of this demo is {MAX_FILES} files in each set. The library has no limit.")
        pieces[name] = []
        for file in files:
            try:
                pieces[name].append(musicaiz.Musa.from_score(_read_score(Path(file))))
            except DemoError as error:
                failed.append(str(error))
        if len(pieces[name]) < 4:
            raise DemoError(f"The {name} set needs at least 4 files that can be read. {' '.join(failed[:3])}")
    notices: List[str] = []
    with _notices(notices):
        report = musicaiz.evaluate(pieces["generated"], pieces["reference"], metrics=list(groups) or "core", label=label)
    rows = [
        [r.name, r.group, _round(r.generated), _round(r.reference), _round(r.oa),
         "" if r.oa_interval is None else "{:.2f} to {:.2f}".format(*r.oa_interval), _round(r.oa_floor), _round(r.kld)]
        for r in report
    ]
    text = f"{report.generated_pieces} pieces against {report.reference_pieces} of reference, protocol {report.protocol}."
    return rows, text + "".join(f"\n\n> {notice}" for notice in [*notices, *failed[:5]]), report.to_latex()


def _round(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(value, 3)


def example_sets(folder: Path, number: int = 25) -> Tuple[List[str], List[str]]:
    """Folk tunes, and other ones whose pitches have been changed at random, as if a bad model had written them."""
    files = musicaiz.load_dataset("nottingham").files
    chosen = [files[i] for i in np.random.RandomState(0).permutation(len(files))[:2 * number]]
    random = np.random.RandomState(1)
    damaged, real = [], []
    for name in ("random", "real"):
        (folder / name).mkdir()
    for file in chosen[:number]:
        score = read_score(file)
        for track in score.tracks:
            track.notes = [
                NoteEvent(n.start, n.end, int(np.clip(n.pitch + random.randint(-4, 5), 0, 127)), n.velocity) for n in track.notes
            ]
        damaged.append(folder / "random" / file.name)
        musicaiz.Musa.from_score(score).save(damaged[-1])
    for file in chosen[number:]:  # Gradio only shows files of the temporary folder
        real.append(shutil.copyfile(file, folder / "real" / file.name))
    return [str(f) for f in damaged], [str(f) for f in real]
