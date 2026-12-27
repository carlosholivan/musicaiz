"""From a recording to a score that can be analyzed."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Tuple, Union

import numpy as np

from musicaiz.audio import basic_pitch, transkun, yourmt3
from musicaiz.audio.reader import read_audio, resample
from musicaiz.io import NoteEvent, ScoreData, TrackData
from musicaiz.io.score_data import key_signature
from musicaiz.structure.instruments import InstrumentMidiPrograms

if TYPE_CHECKING:
    from musicaiz.loaders import Musa

MODELS = ("basic-pitch", "piano", "multi")
RESOLUTION, TEMPO = 480, 120  # of the notes before align(). A tick is about a millisecond
TICKS_PER_SECOND = RESOLUTION * TEMPO // 60
VELOCITY = 80  # of the notes of "multi", which does not say how strong they are
# Name and program of the ones that General MIDI does not have, or that it writes in another way
_INSTRUMENTS = {yourmt3.DRUMS: ("Drums", 0), yourmt3.VOICE: ("Voice", 53), yourmt3.CHOIR: ("Choir", 52)}


def transcribe(
    audio: Union[str, Path, Tuple[np.ndarray, int]],
    model: str = "basic-pitch",
    align: bool = True,
    onset_threshold: float = 0.5,
    note_threshold: float = 0.3,
    min_length: float = 0.128,
) -> Musa:
    """
    Writes the notes of a recording, to analyze it as any other piece.

    The first time, it downloads the weights of the model (0.1 MB, 59 MB for ``piano`` or 190 MB for ``multi``).

    Parameters
    ----------

    audio: Union[str, Path, Tuple[np.ndarray, int]]
        A WAV file, or an MP3, FLAC or OGG file with ``pip install "musicaiz[audio]"``. It can also be the samples, with
        the shape [sample] or [sample, channel], and how many there are per second. Or the direct link to a file, which
        starts with ``https://``. The link of a page that plays it, such as YouTube, does not work.

    model: str
        ``basic-pitch``, for any instrument with pitch, or ``piano``, which is much better but only for recordings of
        a piano alone. It needs ``pip install "musicaiz[piano]"``. Or ``multi``, for groups and songs: it writes each
        instrument in its own track, with the drums and the voice. It needs ``pip install "musicaiz[multi]"``.

    align: bool
        Find the beats and the bars, and write the notes in their place, as :func:`~musicaiz.rhythm.align`.
        Without it, the notes have their exact seconds, but the bars mean nothing.

    onset_threshold: float
        From 0 to 1. A higher value finds fewer notes. Only for ``basic-pitch``, as the next two.

    note_threshold: float
        From 0 to 1. A higher value finds shorter notes, and fewer.

    min_length: float
        In seconds. The shorter notes are ignored.

    Returns
    -------

    score: Musa
        With ``multi``, it has the instruments that the model hears, with their names. With the other models, all the
        notes are in one instrument.

    Examples
    --------

    >>> import musicaiz
    >>> score = musicaiz.transcribe("recording.wav")
    >>> score.harmony()
    >>> score.save("recording.musicxml")
    """
    from musicaiz.loaders import Musa

    if model not in MODELS:
        raise ValueError(f"Model '{model}' is not valid. Use one of: {', '.join(MODELS)}.")
    if isinstance(audio, (str, Path)):
        samples, sample_rate = read_audio(audio)
    else:
        samples, sample_rate = audio
        samples = np.asarray(samples)
        if not np.issubdtype(samples.dtype, np.floating):
            raise ValueError("The samples have to be decimal numbers between -1 and 1.")
        samples = (samples[:, None] if samples.ndim == 1 else samples).astype(np.float32)

    track = TrackData()
    tracks = [track]
    if len(samples) and np.ptp(samples) > 0:
        if model == "multi":
            tracks = _write_instruments(samples, sample_rate) or tracks
        elif model == "piano":
            _write_piano(samples, sample_rate, track)
        else:
            _write_notes(samples, sample_rate, track, onset_threshold, note_threshold, min_length)
    score = ScoreData(resolution=RESOLUTION, tempos=[(0, TEMPO)], tracks=tracks)
    musa = Musa.from_score(score)
    if align and any(t.notes for t in tracks):
        musa = musa.align()
        if any(t.notes and not t.is_drum for t in tracks):
            # with the key signature, the black keys have the names that a score would have
            aligned = musa.to_score()
            aligned.key_signatures = [(0, *key_signature(musa.key()))]
            musa = Musa.from_score(aligned)
    if isinstance(audio, (str, Path)):
        musa.file = Path(audio)
    return musa


def _event(start: float, end: float, pitch: int, velocity: float) -> NoteEvent:
    first = max(round(start * TICKS_PER_SECOND), 0)
    last = max(round(end * TICKS_PER_SECOND), first + 1)
    return NoteEvent(first, last, pitch, int(np.clip(round(velocity), 1, 127)))


def _write_notes(
    samples: np.ndarray, sample_rate: int, track: TrackData, onset_threshold: float, note_threshold: float, min_length: float
):
    audio = resample(samples.mean(1, keepdims=True), sample_rate, basic_pitch.SAMPLE_RATE)[:, 0]
    notes, onsets = basic_pitch.note_probabilities(audio)
    times = basic_pitch.frame_times(len(notes))
    min_frames = round(min_length * basic_pitch.SAMPLE_RATE / basic_pitch.HOP)
    found: List[Tuple[int, int, int, float]] = basic_pitch.find_notes(
        notes, onsets, onset_threshold, note_threshold, min_frames
    )
    track.notes = sorted(
        (_event(times[start], times[end], pitch, 127 * strength) for start, end, pitch, strength in found),
        key=lambda n: (n.start, n.pitch),
    )


def _write_piano(samples: np.ndarray, sample_rate: int, track: TrackData):
    for event in transkun.transcribe_piano(resample(samples, sample_rate, transkun.SAMPLE_RATE)):
        if event.pitch > 0:
            track.notes.append(_event(event.start, event.end, event.pitch, event.velocity))
        else:
            down, up = (round(seconds * TICKS_PER_SECOND) for seconds in (event.start, event.end))
            track.controls += [(down, -event.pitch, max(event.velocity, 64)), (up, -event.pitch, 0)]
    track.controls.sort(key=lambda control: control[:1])


def _write_instruments(samples: np.ndarray, sample_rate: int) -> List[TrackData]:
    audio = resample(samples.mean(1, keepdims=True), sample_rate, yourmt3.SAMPLE_RATE)[:, 0]
    tracks: Dict[int, TrackData] = {}
    for note in sorted(yourmt3.transcribe_instruments(audio), key=lambda n: (n.program, n.start, n.pitch)):
        if note.program not in tracks:
            name, program = _INSTRUMENTS.get(note.program, (None, note.program))
            tracks[note.program] = TrackData(
                name or InstrumentMidiPrograms(program).name.replace("_", " ").capitalize(), program,
                note.program == yourmt3.DRUMS,
            )
        tracks[note.program].notes.append(_event(note.start, note.end, note.pitch, VELOCITY))
    return list(tracks.values())
