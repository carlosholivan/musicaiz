"""Reads the samples of a recording and changes how many there are per second."""

from __future__ import annotations

import wave
from math import gcd
from pathlib import Path
from typing import Tuple, Union

import numpy as np

from musicaiz._optional import LazyModule

soundfile = LazyModule("soundfile", "audio")

EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg", ".opus", ".aif", ".aiff")
ZEROS = 32  # zero crossings of the filter at each side. More is more precise, and slower


def _read_wav(file: Path) -> Tuple[np.ndarray, int]:
    with wave.open(str(file), "rb") as f:
        width, channels, sample_rate = f.getsampwidth(), f.getnchannels(), f.getframerate()
        contents = f.readframes(f.getnframes())
    contents = contents[:len(contents) // (width * channels) * width * channels]  # a file can be cut
    if width == 1:
        x = np.frombuffer(contents, np.uint8).astype(np.float32) / 128 - 1
    elif width == 3:
        parts = np.frombuffer(contents, np.uint8).reshape(-1, 3)
        x = np.zeros((len(parts), 4), np.uint8)
        x[:, 1:] = parts
        x = x.view("<i4")[:, 0].astype(np.float32) / 2 ** 31
    else:
        x = np.frombuffer(contents, f"<i{width}").astype(np.float32) / 2 ** (8 * width - 1)
    return x.reshape(-1, channels), sample_rate


def read_audio(file: Union[str, Path]) -> Tuple[np.ndarray, int]:
    """
    Reads a recording.

    A WAV file of integers needs nothing else. The rest of the formats (MP3, FLAC, OGG...) need the package soundfile,
    which is installed with ``pip install "musicaiz[audio]"``.

    Returns
    -------

    audio: np.ndarray
        Between -1 and 1 [sample, channel].

    sample_rate: int
    """
    file = Path(file)
    if not file.exists():
        raise FileNotFoundError(f"There is no file '{file}'.")
    if file.suffix.lower() == ".wav":
        try:
            return _read_wav(file)
        except (wave.Error, EOFError):
            pass  # it has decimal numbers or it is compressed
    try:
        return soundfile.read(str(file), dtype="float32", always_2d=True)
    except RuntimeError as error:
        raise ValueError(f"'{file.name}' cannot be read. Convert it to WAV, MP3, FLAC or OGG.") from error


def resample(audio: np.ndarray, origin: int, target: int) -> np.ndarray:
    """Changes the samples per second of [sample, channel], with a windowed sinc filter."""
    if origin == target or not len(audio):
        return audio
    factor = gcd(origin, target)
    up, down = target // factor, origin // factor
    # the cut is a little below the highest frequency that both have
    cut = 0.95 * min(1.0, target / origin)
    side = int(np.ceil(ZEROS / cut))
    length = -(-len(audio) * up // down)
    result = np.empty((length, audio.shape[1]), np.float32)
    padded = np.pad(audio, ((side, side + down), (0, 0)))
    for phase in range(min(up, length)):
        # these results are at the same distance of their closest sample, so they share the filter
        first, rest = divmod(phase * down, up)
        distance = np.arange(-side + 1, side + 1) - rest / up
        window = np.i0(10 * np.sqrt(np.maximum(1 - (distance / side) ** 2, 0)))  # of Kaiser
        kernel = np.sinc(cut * distance) * window
        kernel = (kernel / kernel.sum()).astype(np.float32)
        count = len(range(phase, length, up))
        for channel in range(audio.shape[1]):
            seen = np.lib.stride_tricks.sliding_window_view(padded[first + 1:, channel], 2 * side)[::down][:count]
            for start in range(0, count, 1 << 16):
                result[phase + up * start:phase + up * (start + (1 << 16)):up, channel] = seen[start:start + (1 << 16)] @ kernel
    return result
