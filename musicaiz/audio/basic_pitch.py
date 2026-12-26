"""Basic Pitch, the network of Spotify that finds the notes of a recording, only with numpy.

    Bittner, R. M., Bosch, J. J., Rubinstein, D., Meseguer-Brocal, G., & Ewert, S. (2022). A lightweight
    instrument-agnostic model for polyphonic note transcription and multipitch estimation. ICASSP.
    https://arxiv.org/abs/2203.09893

This file is a translation of the code and the network of https://github.com/spotify/basic-pitch (version 0.4.0), which
are Copyright 2022 Spotify AB, under the Apache License 2.0. The changes are that it does not need TensorFlow, librosa or
scipy, and that the search of the notes is faster. The results are the same, see ``scripts/check_transcription.py``.
The weights and their license are in ``third_party_weights``, and they are downloaded the first time.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from musicaiz._nn import load_weights, relu, sigmoid

SAMPLE_RATE = 22050
HOP = 256  # samples of a frame
WINDOW = 2 * SAMPLE_RATE - HOP  # samples that the network sees at once
WINDOW_FRAMES = 172
OVERLAP = 30  # frames that two windows share
FRAMES_PER_SECOND = SAMPLE_RATE // HOP
OCTAVES = 9
CONTOUR_BINS = 88 * 3
# How far the harmonics are, in thirds of a semitone. The first one is an octave below
HARMONICS = [round(36 * np.log2(h)) for h in (0.5, 1, 2, 3, 4, 5, 6, 7)]
LOWEST = 21  # MIDI number of the first pitch
RELEASE = 11  # frames under the threshold that end a note


def _frames(x: np.ndarray, size: int, step: int) -> np.ndarray:
    return np.lib.stride_tricks.sliding_window_view(x, size)[::step]


def _cqt(x: np.ndarray, w: Dict[str, np.ndarray]) -> np.ndarray:
    """The constant-Q transform of a window [frame, bin], from 0 to 1.

    The filters are the ones of the highest octave. For each octave below, the sound has half of the samples.
    """
    filters = (w["cqt.real"] + 1j * w["cqt.imaginary"]).astype(np.complex64).T
    size = len(filters)
    octaves, hop = [], HOP
    for octave in range(OCTAVES):
        if octave:
            n = 2 * len(x)
            spectrum = np.fft.rfft(x, n) * np.fft.rfft(w["cqt.lowpass"][::-1], n)
            x = np.fft.irfft(spectrum, n)[size // 2:size // 2 + len(x) - 1:2].astype(np.float32)
            hop //= 2
        octaves.append(_frames(np.pad(x, size // 2, mode="reflect"), size, hop)[:WINDOW_FRAMES] @ filters)
    magnitude = np.abs(np.concatenate(octaves[::-1], axis=1)[:, -len(w["cqt.scale"]):]) * w["cqt.scale"]
    decibels = 10 * np.log10(magnitude ** 2 + 1e-10)
    decibels -= decibels.min()
    return decibels / (decibels.max() or 1)


def _conv2d(x: np.ndarray, w: Dict[str, np.ndarray], layer: str, stride: int = 1) -> np.ndarray:
    """Convolution of [frame, bin, input]. The stride is only of the bins."""
    weight, bias = w[layer + ".weight"], w[layer + ".bias"]
    outputs, inputs, times, bins = weight.shape
    side = max(bins - stride, 0) // 2
    padded = np.pad(x, ((0, 0), (side, side), (0, 0)))
    # each row has everything that the filter sees in one frame [frame, bin, input * bins of the filter]
    seen = np.lib.stride_tricks.sliding_window_view(padded, bins, axis=1)[:, ::stride]
    n_frames, n_bins = seen.shape[:2]
    seen = np.ascontiguousarray(seen).reshape(n_frames, n_bins, inputs * bins)
    y = np.zeros((n_frames, n_bins, outputs), np.float32)
    for i in range(times):
        shift = i - times // 2
        to = slice(max(0, -shift), n_frames - max(0, shift))
        origin = slice(max(0, shift), n_frames + min(0, shift))
        block = seen[origin]
        y[to] += (block.reshape(-1, inputs * bins) @ weight[:, :, i].reshape(outputs, -1).T).reshape(
            block.shape[0], n_bins, outputs)
    return y + bias


def _network(window: np.ndarray, w: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """The probability that each pitch sounds, and that it starts [frame, pitch]."""
    scale, offset = w["normalization"]
    x = _cqt(window, w).astype(np.float32) * scale + offset
    stacked = np.zeros((WINDOW_FRAMES, CONTOUR_BINS, len(HARMONICS)), np.float32)
    for i, shift in enumerate(HARMONICS):
        source = x[:, max(shift, 0):CONTOUR_BINS + shift]
        first = max(-shift, 0)
        stacked[:, first:first + source.shape[1], i] = source
    contours = sigmoid(_conv2d(relu(_conv2d(stacked, w, "contour_1")), w, "contour_2"))
    notes = sigmoid(_conv2d(relu(_conv2d(contours, w, "note_1", stride=3)), w, "note_2"))
    onsets = relu(_conv2d(stacked, w, "onset_1", stride=3))
    onsets = sigmoid(_conv2d(np.concatenate([notes, onsets], axis=2), w, "onset_2"))
    return notes[:, :, 0], onsets[:, :, 0]


def note_probabilities(audio: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The probability that each of the 88 pitches sounds, and that it starts [frame, pitch], in a sound of 22050 Hz."""
    w = load_weights("basic-pitch")
    x = np.concatenate([np.zeros(OVERLAP * HOP // 2, np.float32), audio])
    results = []
    for start in range(0, len(x), WINDOW - OVERLAP * HOP):
        window = x[start:start + WINDOW]
        window = np.pad(window, (0, WINDOW - len(window)))
        results.append([y[OVERLAP // 2:-OVERLAP // 2] for y in _network(window, w)])
    length = int(len(audio) * (FRAMES_PER_SECOND / SAMPLE_RATE))
    notes, onsets = (np.concatenate(y)[:length] for y in zip(*results))
    return notes, onsets


def frame_times(n_frames: int) -> np.ndarray:
    """The second of each frame. The windows are a little shorter than their frames, so each one is moved."""
    frames = np.arange(n_frames)
    shift = HOP / SAMPLE_RATE * (WINDOW_FRAMES - WINDOW / HOP) + 0.0018
    return frames * HOP / SAMPLE_RATE - shift * (frames // WINDOW_FRAMES)


def _all_onsets(onsets: np.ndarray, notes: np.ndarray) -> np.ndarray:
    """Adds the moments where the probability of a note grows fast."""
    before = [np.concatenate([np.zeros((n, notes.shape[1])), notes])[:-n] for n in (1, 2)]
    growth = np.maximum(np.minimum(notes - before[0], notes - before[1]), 0)
    growth[:2] = 0
    return np.maximum(onsets, onsets.max() * growth / (growth.max() or 1))


def find_notes(
    notes: np.ndarray, onsets: np.ndarray, onset_threshold: float, note_threshold: float, min_frames: int
) -> List[Tuple[int, int, int, float]]:
    """The first and last frame, the pitch and the strength from 0 to 1 of each note."""
    n_frames = len(notes)
    if n_frames < 3:
        return []
    onsets = _all_onsets(onsets, notes)
    peaks = np.zeros(onsets.shape, bool)
    peaks[1:-1] = (onsets[1:-1] > onsets[:-2]) & (onsets[1:-1] > onsets[2:])
    left = notes.astype(float)  # what no note explains yet
    found = []

    def remove(start: int, end: int, pitch: int):
        left[start:end, max(pitch - 1, 0):pitch + 2] = 0

    # First, the notes with an onset, from the end to the start
    for start, pitch in np.argwhere(peaks & (onsets >= onset_threshold))[::-1].tolist():
        end, quiet = start + 1, 0
        column = left[:, pitch]
        while end < n_frames - 1 and quiet < RELEASE:
            quiet = quiet + 1 if column[end] < note_threshold else 0
            end += 1
        end -= quiet
        if end - start > min_frames:
            remove(start, end, pitch)
            found.append((start, end, pitch + LOWEST, float(notes[start:end, pitch].mean())))

    # Then, the ones that sound clearly but whose onset was not found, from the clearest one
    loudest = left.max(1)
    while loudest.max() > note_threshold:
        middle = int(loudest.argmax())
        pitch = int(left[middle].argmax())
        column = left[:, pitch]
        column[middle] = 0
        end, quiet = middle + 1, 0
        while end < n_frames - 1 and quiet < RELEASE:
            quiet = quiet + 1 if column[end] < note_threshold else 0
            end += 1
        last, silence = end, quiet
        start, quiet = middle - 1, 0
        while start > 0 and quiet < RELEASE:
            quiet = quiet + 1 if column[start] < note_threshold else 0
            start -= 1
        remove(start + 1, middle, pitch)
        remove(middle + 1, last, pitch)
        loudest[start + 1:last] = left[start + 1:last].max(1)
        start, end = start + 1 + quiet, last - 1 - silence
        if end - start > min_frames:
            found.append((start, end, pitch + LOWEST, float(notes[start:end, pitch].mean())))
    return found
