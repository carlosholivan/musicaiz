"""YourMT3+, a transformer that writes the notes of each instrument of a recording, with the drums and the voice.

    Chang, S., Benetos, E., Kirchhoff, H., & Dixon, S. (2024). YourMT3+: Multi-instrument music transcription with
    enhanced transformer architectures and cross-dataset stem augmentation. MLSP. https://arxiv.org/abs/2407.04822

The network is the one that its authors call YPTF.MoE+Multi (noPS), under the Apache License 2.0. It is in ONNX format,
from https://huggingface.co/ONLY4DarkKnight/YourMT3-plus-onnx, so it needs onnxruntime but not PyTorch. The spectrogram,
the search and the reading of its tokens are here, only with numpy. See ``scripts/check_transcription.py`` for the
comparison with the original.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from musicaiz._nn import download
from musicaiz._optional import LazyModule

onnxruntime = LazyModule("onnxruntime", "multi")

SAMPLE_RATE = 16000
SEGMENT = 32767  # samples. The network reads the segments apart, one after another
HOP, SIZE = 300, 2048  # samples
CHANNELS = 13  # the network writes 13 lists of tokens at once, one for each family of instruments
LAYERS, HEADS, HEAD_SIZE = 8, 6, 64  # of the decoder
MAX_TOKENS = 256  # of each channel in a segment
TICKS_PER_SECOND = 100
BATCH = 4  # segments
END = 1  # the token
# First token of each kind. The number of the token minus this one is its value
SHIFT, PITCH, STRENGTH, TIE, PROGRAM, DRUM = 3, 209, 337, 339, 340, 468
DRUMS, VOICE, CHOIR = 128, 100, 101  # programs with another meaning than in General MIDI


@dataclass
class Note:
    """The times are in seconds. The program is the one of General MIDI, or DRUMS, VOICE or CHOIR."""
    start: float
    end: float
    pitch: int
    program: int


@lru_cache(maxsize=None)
def _session(name: str):
    return onnxruntime.InferenceSession(str(download(name)), providers=["CPUExecutionProvider"])


def _spectrogram(segments: np.ndarray) -> np.ndarray:
    """The magnitudes in decibels from 0 to 1 [segment, frame, frequency]."""
    # with double precision, because the network chooses which part of it works with very small differences
    padded = np.pad(segments.astype(float), ((0, 0), (SIZE // 2, SIZE // 2)), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, SIZE, axis=1)[:, ::HOP]
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(SIZE) / SIZE)
    logarithm = np.log(np.abs(np.fft.rfft(frames * window))[:, :, 1:] + 1e-5)
    low, high = (f(logarithm, axis=(1, 2), keepdims=True) for f in (np.min, np.max))
    return ((logarithm - low) / (high - low + 0.008)).astype(np.float32)


def _write_tokens(segments: np.ndarray) -> List[List[int]]:
    """The tokens of the channels of the first segment, then the ones of the second, etc."""
    context = _session("yourmt3-encoder").run(None, {"spec": _spectrogram(segments)})
    result: List[List[int]] = [[] for _ in range(len(context[0]))]
    rows = np.arange(len(result))  # the ones that have not finished
    tokens = np.zeros(len(result), np.int64)
    # keys and values of the tokens that are already written. There is more space when it is needed
    keys = [np.zeros((len(result), HEADS, HEAD_SIZE, 64), np.float32) for _ in range(LAYERS)]
    values = [np.zeros((len(result), HEADS, 64, HEAD_SIZE), np.float32) for _ in range(LAYERS)]
    for position in range(MAX_TOKENS):
        space = keys[0].shape[3]
        if position == space:
            keys = [np.pad(k, ((0, 0), (0, 0), (0, 0), (0, space))) for k in keys]
            values = [np.pad(v, ((0, 0), (0, 0), (0, space), (0, 0))) for v in values]
        inputs = {"ids": tokens, "pos": np.array([position])}
        for i in range(LAYERS):
            inputs.update({
                f"pk_{i}": keys[i], f"pv_{i}": values[i], f"ck_{i}": context[i], f"cv_{i}": context[LAYERS + i],
            })
        output = _decoder(inputs)
        tokens = output[0].astype(np.int64)
        for i in range(LAYERS):
            keys[i][:, :, :, position] = output[2 + i]
            values[i][:, :, position] = output[2 + LAYERS + i]
        for row, token in zip(rows.tolist(), tokens.tolist()):
            result[row].append(token)
        left = tokens != END
        if position == 0:
            left[:] = True
        if not left.any():
            break
        if not left.all():
            rows, tokens = rows[left], tokens[left]
            keys, values, context = ([x[left] for x in arrays] for arrays in (keys, values, context))
    return result


def _decoder(inputs: Dict[str, np.ndarray]) -> List[np.ndarray]:
    return _session("yourmt3-decoder").run(None, inputs)


def read_tokens(segments: List[List[int]], end: float) -> List[Note]:
    """
    The notes of the tokens of a channel, given the ones of each segment and the seconds of the recording.

    A segment starts with the notes that were already sounding, until the token TIE. Then there are the time, the
    program, if the note starts or ends, and the pitch. What does not change is not written again.
    """
    events: List[Tuple[int, int, bool, int]] = []  # tick, pitch, if it starts, and program
    hits: Set[Tuple[int, int]] = set()
    sounding: Set[Tuple[int, int]] = set()  # program and pitch
    for i, tokens in enumerate(segments):
        first = tick = round(i * SEGMENT / SAMPLE_RATE * TICKS_PER_SECOND)
        program: Optional[int] = None
        starts: Optional[bool] = None
        tied: Set[Tuple[int, int]] = set()
        place = 0
        for token in tokens:
            if token == TIE or SHIFT <= token < PITCH:
                break
            if PROGRAM <= token < DRUM:
                program = token - PROGRAM
            elif PITCH <= token < STRENGTH and program is not None:
                tied.add((program, token - PITCH))
            place += 1
        complete = place < len(tokens) and tokens[place] == TIE
        if not complete:
            tied = set()
        events.extend((first, pitch, False, of) for of, pitch in sounding - tied)
        sounding = tied
        for token in tokens[place + 1:] if complete else []:
            if token == END:
                break
            if SHIFT < token < PITCH:
                tick = first + token - SHIFT
            elif token >= DRUM:
                hits.add((tick, token - DRUM))
            elif token >= PROGRAM:
                program = token - PROGRAM
            elif STRENGTH <= token < TIE:
                starts = token > STRENGTH
            elif PITCH <= token < STRENGTH and program is not None and starts is not None:
                note = (program, token - PITCH)
                if starts:
                    sounding.add(note)
                elif note in sounding:
                    sounding.remove(note)
                else:
                    continue
                events.append((tick, note[1], starts, program))

    notes = [Note(tick / TICKS_PER_SECOND, (tick + 1) / TICKS_PER_SECOND, pitch, DRUMS) for tick, pitch in hits]
    active: Dict[Tuple[int, int], int] = {}
    for tick, pitch, is_start, of in sorted(events):  # when they are at the same time, the ends are first
        begin = active.pop((of, pitch), None)
        if begin is not None and tick > begin:
            notes.append(Note(begin / TICKS_PER_SECOND, tick / TICKS_PER_SECOND, pitch, of))
        if is_start:
            active[of, pitch] = tick
    for (of, pitch), tick in active.items():
        start = tick / TICKS_PER_SECOND
        notes.append(Note(start, max(end, start + 1 / TICKS_PER_SECOND), pitch, of))
    return notes


def transcribe_instruments(audio: np.ndarray) -> List[Note]:
    """The notes of a sound of 16000 Hz [sample], sorted."""
    segments = np.pad(audio, (0, -len(audio) % SEGMENT)).reshape(-1, SEGMENT)
    rows: List[List[int]] = []
    for i in range(0, len(segments), BATCH):
        rows += _write_tokens(segments[i:i + BATCH])
    found: Dict[Tuple[int, int], List[Note]] = {}
    for channel in range(CHANNELS):
        for note in read_tokens(rows[channel::CHANNELS], len(audio) / SAMPLE_RATE):
            found.setdefault((note.program, note.pitch), []).append(note)
    result = []
    for notes in found.values():  # two channels can write the same note
        notes.sort(key=lambda n: (n.start, n.end))
        for note, following in zip(notes, notes[1:]):
            note.end = min(note.end, following.start)
        result += [n for n in notes if n.start < n.end]
    return sorted(result, key=lambda n: (n.start, n.program, n.pitch))
