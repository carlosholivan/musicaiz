"""
Synthesis
=========

Listen to a piece, a chord, an interval or a scale without installing anything else.
The sounds are simple: a decaying tone for the piano, the guitars and the other
instruments that are struck or plucked, a steady tone for the rest, and noise for
the drums. For realistic sounds, give a SoundFont to ``synthesize``.

.. autosummary::
    :toctree: generated/

    synthesize
    synthesize_pitches
    synthesize_chord
    synthesize_interval
    synthesize_scale
    write_wav
"""

from __future__ import annotations

import wave
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple, Union

import numpy as np

from musicaiz.harmony import Chord, Interval, ModeConstructors, Tonality
from musicaiz.structure import Note, NoteValue

if TYPE_CHECKING:
    from musicaiz.loaders import Musa

SAMPLE_RATE = 22050

# General MIDI programs that keep sounding while the note is held: organs, strings, voices, winds and synths.
# The harp, the pizzicato and the timpani are the exception.
_SUSTAINED = (set(range(16, 24)) | set(range(40, 104))) - {45, 46, 47} | {109, 110, 111}
_RELEASE = {True: 0.06, False: 0.12}  # seconds that a note takes to fade out, by whether it is sustained
_KICKS, _SNARES, _TOMS = {35, 36}, {37, 38, 39, 40}, {41: 90, 43: 110, 45: 130, 47: 155, 48: 180, 50: 210}
_LONG_CYMBALS = {46, 49, 51, 52, 53, 55, 57, 59}


def synthesize(
    music: Union[Musa, List[Note]], sample_rate: int = SAMPLE_RATE, soundfont: Optional[Union[str, Path]] = None,
) -> np.ndarray:
    """
    Converts the notes into sound, with the instruments, the velocities and the tempo changes.

    Parameters
    ----------

    music: Union[Musa, List[Note]]
        The piece, or some of its notes. The sound starts at the second 0 of the piece.

    sample_rate: int
        Samples per second.

    soundfont: Optional[Union[str, Path]]
        A file of recorded instruments, ``.sf2`` or ``.sf3``, to get realistic sounds with the pedal. It needs a
        complete piece and ``pip install "symusic<0.6"``, since the version 0.6.0 does not return the sound.

    Returns
    -------

    audio: np.ndarray
        One channel, between -1 and 1. Save it with :func:`~musicaiz.synthesis.write_wav`.

    Examples
    --------

    >>> import musicaiz
    >>> score = musicaiz.load("song.mid")
    >>> audio = synthesize(score)
    >>> score.save("song.wav")  # the same, to a file
    >>> piano = synthesize(score, soundfont="piano.sf2")
    """
    if soundfont is not None:
        return _play(music, sample_rate, soundfont)
    notes = getattr(music, "notes", music)
    events = [
        (n.start_sec, n.end_sec, n.pitch, n.velocity, int(n.instrument_prog or 0), bool(n.is_drum)) for n in notes
    ]
    return _render(events, sample_rate)


def synthesize_pitches(
    pitches: List[Union[int, str]],
    duration: float = 1.0,
    together: bool = True,
    program: int = 0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """
    Synthesizes some notes given their pitch or their name, such as ``["C4", "E4", 67]``.

    Parameters
    ----------

    pitches: List[Union[int, str]]
        The notes.

    duration: float
        Seconds of each note.

    together: bool
        Whether the notes sound at the same time or one after the other.

    program: int
        The General MIDI program, from 0 to 127. By default, a piano.

    sample_rate: int
        Samples per second.

    Returns
    -------

    audio: np.ndarray
        One channel, between -1 and 1.
    """
    events = []
    for i, pitch in enumerate(pitches):
        start = 0 if together else i * duration
        events.append((start, start + duration, NoteValue(pitch).pitch, 90, program, False))
    return _render(events, sample_rate)


def synthesize_chord(chord: Union[str, Chord], octave: int = 4, inversion: int = 0, **options) -> np.ndarray:
    """
    Synthesizes a chord given its name, such as ``"Cm7"`` or ``"F#sus4"``.

    Parameters
    ----------

    chord: Union[str, Chord]
        The chord.

    octave: int
        The octave of its root.

    inversion: int
        The notes that are moved an octave up, from the lowest one.

    options
        The other arguments of :func:`~musicaiz.synthesis.synthesize_pitches`. With
        ``together=False`` the chord is an arpeggio.
    """
    chord = Chord(chord) if isinstance(chord, str) else chord
    chord._check_inversion_with_quality(inversion)
    root = NoteValue(f"{chord.root_note}{octave}").pitch
    pitches = [root] + [root + interval.semitones for interval in chord.chord.intervals]
    return synthesize_pitches(pitches[inversion:] + [p + 12 for p in pitches[:inversion]], **options)


def synthesize_interval(note: Union[int, str], interval: Union[str, Interval], **options) -> np.ndarray:
    """
    Synthesizes a note and the one that is at an interval above it, such as ``"C4"`` and ``"5P"``.

    Parameters
    ----------

    note: Union[int, str]
        The lowest note.

    interval: Union[str, Interval]
        The interval.

    options
        The other arguments of :func:`~musicaiz.synthesis.synthesize_pitches`.
    """
    interval = Interval(interval) if isinstance(interval, str) else interval
    pitch = NoteValue(note).pitch
    return synthesize_pitches([pitch, pitch + interval.semitones], **options)


def synthesize_scale(
    tonality: Union[str, Tonality],
    scale: Optional[Union[str, ModeConstructors]] = None,
    octave: int = 4,
    duration: float = 0.4,
    **options,
) -> np.ndarray:
    """
    Synthesizes a scale from its tonic to the next one.

    Parameters
    ----------

    tonality: Union[str, Tonality]
        For example ``"C_MAJOR"`` or ``"F_SHARP_MINOR"``.

    scale: Optional[Union[str, ModeConstructors]]
        Such as ``"HARMONIC"`` or ``"DORIAN"``. By default the major or the natural minor scale.

    octave: int
        The octave of the first note.

    duration: float
        Seconds of each note.

    options
        The other arguments of :func:`~musicaiz.synthesis.synthesize_pitches`.
    """
    tonality = Tonality[tonality] if isinstance(tonality, str) else tonality
    notes = tonality.notes if scale is None else tonality.scale_notes(scale)
    tonic = notes[0].chromatic_scale_index
    steps = [(note.chromatic_scale_index - tonic) % 12 for note in notes] + [12]
    pitches = [12 * (octave + 1) + tonic + step for step in steps]
    return synthesize_pitches(pitches, duration, **{"together": False, **options})


def write_wav(file: Union[str, Path], audio: np.ndarray, sample_rate: int = SAMPLE_RATE):
    """Writes the sound in a WAV file of 16 bits."""
    samples = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    with wave.open(str(file), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        f.writeframes(samples.tobytes())


def _play(musa: Musa, sample_rate: int, soundfont: Union[str, Path]) -> np.ndarray:
    """The sound of a SoundFont."""
    if not hasattr(musa, "to_symusic"):
        raise ValueError("A SoundFont plays a complete piece, not a list of notes.")
    if not Path(soundfont).is_file():
        raise FileNotFoundError(f"There is no SoundFont in {soundfont}.")
    score = musa.to_symusic()
    from symusic import Synthesizer

    try:
        audio = np.asarray(Synthesizer(str(soundfont), sample_rate).render(score, True), dtype=np.float32).mean(0)
    except TypeError as error:  # it cannot turn its sound into numpy
        raise RuntimeError(
            "symusic 0.6.0 does not return the sound of a SoundFont. Use pip install 'symusic<0.6'.") from error
    peak = np.abs(audio).max(initial=0)
    return audio * (0.9 / peak) if peak > 0 else audio


def _render(events: List[Tuple[float, float, int, int, int, bool]], sample_rate: int) -> np.ndarray:
    """Adds the sound of each (start, end, pitch, velocity, program, is_drum)."""
    if not events:
        return np.zeros(0, dtype=np.float32)
    # each different sound is computed once, with the length of its longest note
    longest: Dict[tuple, float] = {}
    for start, end, pitch, _, program, is_drum in events:
        key = ("drum", pitch) if is_drum else (program in _SUSTAINED, pitch)
        longest[key] = max(longest.get(key, 0), end - start)
    sounds = {}
    for (kind, pitch), length in longest.items():
        if kind == "drum":
            sounds[kind, pitch] = _drum(pitch, sample_rate)
        else:
            sounds[kind, pitch] = _tone(pitch, length + _RELEASE[kind], kind, sample_rate)

    total = max(end for _, end, *_ in events) + 0.8
    audio = np.zeros(int(total * sample_rate) + 1, dtype=np.float32)
    for start, end, pitch, velocity, program, is_drum in events:
        key = ("drum", pitch) if is_drum else (program in _SUSTAINED, pitch)
        sound = sounds[key]
        if not is_drum:
            release = int(_RELEASE[key[0]] * sample_rate)
            sound = sound[:int((end - start) * sample_rate) + release].copy()
            sound[-release:] *= np.linspace(1, 0, len(sound[-release:]), dtype=np.float32)
        first = int(start * sample_rate)
        part = audio[first:first + len(sound)]
        part += (velocity / 127) ** 1.5 * sound[:len(part)]
    peak = np.abs(audio).max()
    return audio * (0.9 / peak) if peak > 0 else audio


def _tone(pitch: int, seconds: float, sustained: bool, sample_rate: int) -> np.ndarray:
    """The sum of the harmonics of a note."""
    t = np.arange(int(np.ceil(seconds * sample_rate)) + 1, dtype=np.float32) / sample_rate
    frequency = 440 * 2 ** ((pitch - 69) / 12)
    tone = np.zeros_like(t)
    for harmonic in range(1, 9):
        if harmonic * frequency >= sample_rate / 2:
            break
        partial = np.sin(2 * np.pi * harmonic * frequency * t, dtype=np.float32) / harmonic ** 1.6
        if not sustained:
            # the high notes and the high harmonics fade out before
            partial *= np.exp(-t * (0.8 + 0.5 * harmonic) * 2 ** ((pitch - 60) / 24))
        tone += partial
    attack = int((0.03 if sustained else 0.004) * sample_rate)
    tone[:attack] *= np.linspace(0, 1, attack, dtype=np.float32)[:len(tone)]
    return tone * (0.5 if sustained else 1)


def _drum(pitch: int, sample_rate: int) -> np.ndarray:
    """A falling tone for the kick and the toms, and noise for the snare and the cymbals."""
    noise = np.random.default_rng(pitch)
    if pitch in _KICKS or pitch in _TOMS:
        t = np.arange(int(0.35 * sample_rate), dtype=np.float32) / sample_rate
        frequency = _TOMS.get(pitch, 50)
        phase = frequency * t + 0.04 * 2 * frequency * (1 - np.exp(-t / 0.04))
        return (1.2 * np.sin(2 * np.pi * phase) * np.exp(-t * 11)).astype(np.float32)
    length = 0.7 if pitch in _LONG_CYMBALS else 0.2 if pitch in _SNARES else 0.08
    t = np.arange(int(length * sample_rate), dtype=np.float32) / sample_rate
    sound = noise.uniform(-1, 1, len(t))
    if pitch in _SNARES:
        sound = 0.6 * sound + 0.5 * np.sin(2 * np.pi * 190 * t)
    else:
        sound = 0.35 * np.diff(sound, prepend=0)  # without the low frequencies
    return (sound * np.exp(-t * 5 / length)).astype(np.float32)
