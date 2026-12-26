"""Transkun, a transformer that writes the notes, the strength and the pedals of a recording of a piano.

    Yan, Y., & Duan, Z. (2024). Scoring time intervals using non-hierarchical transformer for automatic piano
    transcription. ISMIR. https://arxiv.org/abs/2404.09466
    Yan, Y., Cwitkowitz, F., & Duan, Z. (2021). Skipping the frame-level: Event-based piano transcription with neural
    semi-CRFs. NeurIPS. https://openreview.net/forum?id=DGA8XbJ8FVd

The network and its search are the ones of https://github.com/Yujia-Yan/Transkun (version 2.0.1), Copyright (c) 2021
Yujia Yan, under the MIT license. The network is in ONNX format, from https://huggingface.co/TuesdayCrowd/transkun-onnx,
so it needs onnxruntime but not PyTorch. The rest is here, only with numpy. The notes are the same, see
``scripts/check_transcription.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import numpy as np

from musicaiz._nn import download
from musicaiz._optional import LazyModule

onnxruntime = LazyModule("onnxruntime", "piano")

SAMPLE_RATE = 44100
HOP, SIZE = 1024, 4096  # samples
SEGMENT, STEP = 16, 8  # seconds
TRACKS = [-64, -67, *range(21, 109)]  # the two pedals, by the number of their control, and the pitches
EPSILON = 1e-5


@dataclass
class Event:
    """A note, or a pedal if the pitch is negative. The times are in seconds."""
    start: float
    end: float
    pitch: int
    velocity: int
    has_start: bool = True  # False if it started before the segment
    has_end: bool = True


@lru_cache(maxsize=None)
def _session(name: str):
    return onnxruntime.InferenceSession(str(download(name)), providers=["CPUExecutionProvider"])


@lru_cache(maxsize=None)
def _filters() -> Tuple[np.ndarray, np.ndarray]:
    windows = np.fromfile(download("transkun-windows"), "<f4").reshape(6, SIZE)
    return windows, np.fromfile(download("transkun-mel"), "<f4").reshape(SIZE // 2 + 1, -1)


def _features(audio: np.ndarray) -> np.ndarray:
    """The six mel spectrograms, one for each window [1, frame, frequency, window], of [sample, channel]."""
    windows, mel = _filters()
    n_frames = -(-len(audio) // HOP) + 1
    padded = np.pad(audio, ((SIZE // 2, (n_frames - 1) * HOP + SIZE // 2 - len(audio)), (0, 0)))
    frames = np.lib.stride_tricks.sliding_window_view(padded, SIZE, axis=0)[::HOP]  # [frame, channel, sample]
    frames = (frames - frames.mean()) / (frames.std() + 1e-8)
    power = np.empty((n_frames, mel.shape[1], len(windows)), np.float32)
    for i, window in enumerate(windows):
        spectrum = np.fft.rfft(frames * window, norm="ortho")
        power[:, :, i] = (spectrum.real ** 2 + spectrum.imag ** 2).mean(1).astype(np.float32) @ mel
    return (1 - np.log(power + EPSILON) / np.log(EPSILON)).astype(np.float32)[None]


def best_intervals(scores: np.ndarray, first: List[int]) -> List[List[Tuple[int, int]]]:
    """The intervals of each track with the highest total score, given the score of [last frame, first frame, track].

    Two intervals of a track can only share a frame. ``first`` is the frame where each track starts to be searched.
    """
    n_frames, _, n_tracks = scores.shape
    alone = np.einsum("iik->ik", scores)  # intervals of only one frame
    best = np.zeros((n_frames, n_tracks), np.float32)  # from each frame to the end
    after = np.zeros((n_frames, n_tracks), int)  # last frame of the interval that starts in each frame. 0 if none
    best[-1] = np.maximum(alone[-1], 0)
    for t in range(n_frames - 2, -1, -1):
        options = best[t + 1:] + scores[t + 1:, t]
        chosen = options.argmax(0)
        total = np.take_along_axis(options, chosen[None], 0)[0]
        after[t] = np.where(total > best[t + 1], chosen + t + 1, 0)
        best[t] = np.maximum(total, best[t + 1]) + np.maximum(alone[t], 0)
    result = []
    for track in range(n_tracks):
        found, t = [], first[track]
        ends, single = after[:, track].tolist(), (alone[:, track] > 0).tolist()
        while t < n_frames - 1:
            if single[t]:
                found.append((t, t))
            if ends[t]:
                found.append((t, ends[t]))
                t = ends[t]
            else:
                t += 1
        if single[-1]:
            found.append((n_frames - 1, n_frames - 1))
        result.append(found)
    return result


def _mean(logits: np.ndarray) -> np.ndarray:
    """The mean of a continuous Bernoulli distribution."""
    x = np.where(abs(logits) < 1e-2, 1e-2, logits).astype(float)
    return np.where(abs(logits) < 1e-2, 0.5 + logits / 12, 1 / (1 - np.exp(-np.clip(x, -500, 500))) - 1 / x)


def _segment(audio: np.ndarray, first: List[int]) -> Tuple[List[List[Event]], List[int]]:
    """The events of each track in a segment, and the frame where the last complete one ends."""
    scores, context = _session("transkun").run(["S", "ctx"], {"featuresBatch": _features(audio)})
    found = best_intervals(scores, first)
    rows = np.array([(track, a, b) for track, intervals in enumerate(found) for a, b in intervals]).reshape(-1, 3)
    events: List[List[Event]] = [[] for _ in TRACKS]
    if not len(rows):
        return events, [0] * len(TRACKS)
    a, b = context[rows[:, 0], rows[:, 1]], context[rows[:, 0], rows[:, 2]]
    velocities, moves = _session("transkun-heads").run(["velLogits", "ofRaw"], {"attr": np.concatenate([a, b, a * b], 1)})
    places = rows[:, 1:] + np.clip((_mean(moves[:, :2]) - 0.5) / 0.99, -0.5, 0.5)
    last_frame, last = round(SEGMENT * SAMPLE_RATE / HOP), [0] * len(TRACKS)
    for (track, a, b), velocity, place, inside in zip(
        rows.tolist(), velocities.argmax(1).tolist(), (places * HOP / SAMPLE_RATE).tolist(), (moves[:, 2:] > 0).tolist()
    ):
        start = max(place[0], events[track][-1].end if events[track] else 0)
        event = Event(
            start, max(place[1], start + 1e-8), TRACKS[track], velocity, a > 0 or inside[0], b < last_frame or inside[1],
        )
        events[track].append(event)
        if event.has_end:
            last[track] = b
    return events, last


def transcribe_piano(audio: np.ndarray) -> List[Event]:
    """The notes and the pedals of a sound of 44100 Hz [sample, channel], sorted."""
    margin = (SEGMENT - STEP) * SAMPLE_RATE
    audio = np.pad(audio, ((margin, margin), (0, 0)))
    step = -(-STEP * SAMPLE_RATE // HOP) * HOP
    size = SEGMENT * SAMPLE_RATE
    first = [margin // HOP] * len(TRACKS)
    tracks: Dict[int, List[Event]] = {i: [] for i in range(len(TRACKS))}
    for begin in range(0, len(audio), step):
        segment = audio[begin:begin + size]
        segment = np.pad(segment, ((0, size - len(segment)), (0, 0)))
        found, last = _segment(segment, first)
        first = [max(frame - step // HOP, 0) for frame in last]
        seconds = (begin - margin) / SAMPLE_RATE
        for track, events in enumerate(found):
            known = tracks[track]
            for event in events:
                event.start = max(event.start + seconds, 0)
                event.end = max(event.end + seconds, event.start)
                previous: Optional[Event] = known[-1] if known else None
                if previous is not None and event.start < previous.end:
                    if event.has_start:
                        known[-1] = event
                    else:  # the second part of the same note
                        previous.has_end, previous.end = event.has_end, max(event.end, previous.end)
                elif event.has_start:
                    known.append(event)
    result = []
    for events in tracks.values():
        if events:
            events[-1].has_end = True
        events = sorted((e for e in events if e.has_end), key=lambda e: (e.start, e.end))
        for event, following in zip(events, events[1:]):
            event.end = min(event.end, following.start)
        result.extend(e for e in events if e.start < e.end)
    return sorted(result, key=lambda e: (e.start, e.end, e.pitch))
