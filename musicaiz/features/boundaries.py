"""Boundaries of sections, phrases and motifs with a trained model, only with numpy.

Each beat gets a score, which is how likely a segment starts there. It is a
logistic regression over local signals: silences, metre, changes of texture,
the graph novelty of G-PELT and the start and end of repeated passages. The best
segmentation is then found with dynamic programming, which adds the usual
length of the segments of a level. Nothing has to be adjusted for each piece.

The weights are in ``_boundary_weights.py``, which is written by
``scripts/train_segmentation.py``.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence

import numpy as np

from .changepoints import graph_novelty

if TYPE_CHECKING:
    from musicaiz.loaders import Musa


TEXTURE_BARS = (1, 2, 4, 8, 16)
NOVELTY_BARS = (1, 4, 16)
REPEAT_BARS = (1, 2, 4, 8, 16)
# Logarithm of the bars of a piece of average length, 33 bars
MEAN_LOG_BARS = 3.5


@dataclass
class BoundaryModel:
    """The parameters of one level, the same for every piece."""
    weights: Sequence[float]
    # how the weights change with the logarithm of the bars of the piece
    length_weights: Sequence[float]
    length_bias: float
    bias: float
    # the mean logarithm of the bars of a segment is slope * log(bars of the piece) + intercept
    slope: float
    intercept: float
    deviation: float
    strength: float


@dataclass
class BeatGrid:
    """Notes of a piece with times in beats."""
    starts: np.ndarray
    ends: np.ndarray
    pitches: np.ndarray
    novelty: np.ndarray
    downbeats: np.ndarray  # one value per beat
    last_beats: np.ndarray
    beats_per_bar: int

    @property
    def n_beats(self) -> int:
        return len(self.downbeats)

    @property
    def bars(self) -> float:
        return self.n_beats / self.beats_per_bar

    @classmethod
    def from_musa(cls, musa: Musa) -> BeatGrid:
        # the pitch of a drum is not a pitch
        notes = [n for n in musa.notes if not n.is_drum] or musa.notes
        ticks = np.array([[n.start_ticks, n.end_ticks] for n in notes], dtype=float)
        beat_ticks = np.array([b.start_ticks for b in musa.beats] + [musa.beats[-1].end_ticks], dtype=float)
        positions = np.interp(ticks, beat_ticks, np.arange(len(beat_ticks)))
        n_beats = int(positions[:, 0].max() + 1e-6) + 1
        bars = np.array([b.bar_idx for b in musa.beats])
        change = np.flatnonzero(np.diff(bars)) + 1
        downbeats, last_beats = np.zeros(len(bars)), np.zeros(len(bars))
        downbeats[np.concatenate([[0], change])] = 1
        last_beats[np.concatenate([change - 1, [len(bars) - 1]])] = 1
        return cls(
            starts=positions[:, 0],
            ends=positions[:, 1],
            pitches=np.array([n.pitch for n in notes], dtype=int),
            novelty=graph_novelty(ticks[:, 0], ticks[:, 1]),
            downbeats=downbeats[:n_beats],
            last_beats=last_beats[:n_beats],
            beats_per_bar=Counter(np.bincount(bars).tolist()).most_common(1)[0][0],
        )


def _windows(values: np.ndarray, size: int):
    """Sums of the ``size`` beats before and after each beat."""
    n = len(values)
    total = np.vstack([np.zeros(values.shape[1]), np.cumsum(values, axis=0)])
    beats = np.arange(n)
    return total[beats] - total[np.maximum(beats - size, 0)], total[np.minimum(beats + size, n)] - total[beats]


def _repetitions(descriptors: np.ndarray, beats_per_bar: int):
    """
    How clearly a repeated passage starts and ends at each beat.

    A passage of some bars starts at a beat if those bars are like the ones that
    follow another beat, but what comes before both beats is different. It goes
    diagonal by diagonal, so the self-similarity matrix is never stored.
    """
    n = len(descriptors)
    norms = np.linalg.norm(descriptors, axis=1, keepdims=True)
    unit = descriptors / np.maximum(norms, 1e-9)
    starts, ends = np.zeros((len(REPEAT_BARS), n)), np.zeros((len(REPEAT_BARS), n))
    sizes = [(k, bars * beats_per_bar) for k, bars in enumerate(REPEAT_BARS) if 2 * bars * beats_per_bar < n]
    for lag in range(beats_per_bar, n):
        size = n - lag
        total = np.concatenate([[0.0], np.cumsum(np.einsum("ij,ij->i", unit[:size], unit[lag:]))])
        for k, length in sizes:
            if lag < length:
                continue
            after, before = np.zeros(size), np.zeros(size)
            if size >= length:
                means = (total[length:] - total[:-length]) / length
                after[:size - length + 1] = means
                before[length:] = means[:size - length]
            change = after - before
            for beats in (slice(0, size), slice(lag, n)):
                np.maximum(starts[k, beats], change, out=starts[k, beats])
                np.maximum(ends[k, beats], -change, out=ends[k, beats])
    return starts, ends


def boundary_features(grid: BeatGrid) -> Dict[str, np.ndarray]:
    """Signals that may show a boundary at the start of each beat."""
    n, bar = grid.n_beats, grid.beats_per_bar
    starts, ends, pitches = grid.starts, grid.ends, grid.pitches
    beats = np.arange(n)
    index = (starts + 1e-6).astype(int)
    features = {}

    # Silences and long notes
    first = np.minimum(np.searchsorted(starts, beats - 1e-6), len(starts) - 1)
    has_previous = first > 0
    previous = np.where(has_previous, starts[first - 1], 0)
    last_end = np.where(has_previous, np.maximum.accumulate(ends)[first - 1], 0)
    silence = starts[first] - last_end
    features["rest"] = np.clip(silence, 0, bar) / bar
    features["has_rest"] = (silence > 0.05).astype(float)
    onsets, onset_index = np.unique(starts, return_inverse=True)
    gaps = np.append(np.diff(onsets), 1.0)
    onset = np.searchsorted(onsets, beats - 1e-6)
    usual_gap = np.maximum([np.mean(gaps[max(0, k - 12):k + 12]) for k in onset], 0.05)
    features["onset_gap"] = np.log1p(np.clip(starts[first] - previous, 0, 2 * bar) / usual_gap)
    # the melody is the highest note of each onset
    order = np.lexsort((-pitches, onset_index))
    highest = order[np.searchsorted(onset_index[order], np.arange(len(onsets)))]
    melody, durations = pitches[highest], (ends - starts)[highest]
    if len(onsets) > 1:
        k = np.clip(onset, 1, len(onsets) - 1)
        features["leap"] = np.clip(np.abs(melody[k] - melody[k - 1]), 0, 24) / 12
        features["long_note"] = np.log1p(durations[k - 1] / usual_gap)
    else:
        features["leap"] = features["long_note"] = np.zeros(n)

    # Metre
    counts = np.bincount(index, minlength=n).astype(float)
    features["downbeat"] = grid.downbeats
    features["last_beat"] = grid.last_beats
    features["onset"] = (counts > 0).astype(float)

    # Changes between the bars before and after the beat
    quarter = np.clip(((starts - index) * 4 + 1e-6).astype(int), 0, 3)
    attacks = np.zeros((n, 48))
    np.add.at(attacks, (index, pitches % 12 * 4 + quarter), 1)
    chroma, rhythm = np.zeros((n, 12)), np.zeros((n, 4))
    np.add.at(chroma, (index, pitches % 12), np.minimum(ends - starts, 2))
    np.add.at(rhythm, (index, quarter), 1)
    sums = np.stack([
        counts,
        np.bincount(index, weights=pitches, minlength=n),
        np.bincount(index, weights=np.append(grid.novelty, 0), minlength=n),
    ], axis=1)
    curves = {}
    for bars in TEXTURE_BARS:
        for name, values in (("chroma", chroma), ("rhythm", rhythm), ("attacks", attacks)):
            a, b = _windows(values, bars * bar)
            norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
            curves[f"{name}_{bars}"] = 1 - (a * b).sum(axis=1) / np.maximum(norms, 1e-9)
        a, b = _windows(sums, bars * bar)
        mean_a, mean_b = a / np.maximum(a[:, :1], 1), b / np.maximum(b[:, :1], 1)
        curves[f"density_{bars}"] = np.abs(np.log((b[:, 0] + 1) / (a[:, 0] + 1)))
        curves[f"register_{bars}"] = np.abs(mean_b[:, 1] - mean_a[:, 1]) / 12
    for bars in NOVELTY_BARS:
        a, b = _windows(sums, bars * bar)
        curves[f"novelty_{bars}"] = np.abs(b[:, 2] / np.maximum(b[:, 0], 1) - a[:, 2] / np.maximum(a[:, 0], 1))
    for bars, start, end in zip(REPEAT_BARS, *_repetitions(attacks, bar)):
        curves[f"repeat_start_{bars}"], curves[f"repeat_end_{bars}"] = start, end

    # and how much each curve stands out from the beats around it
    width = max(2, bar)
    low, high = np.maximum(beats - width, 0), np.minimum(beats + width + 1, n)
    for name, curve in curves.items():
        total = np.concatenate([[0.0], np.cumsum(curve)])
        features[name] = curve
        features[f"{name}_peak"] = curve - (total[high] - total[low]) / (high - low)
    return features


_NOT_SCALED = ("downbeat", "last_beat", "onset")


def feature_matrix(grid: BeatGrid) -> np.ndarray:
    """Features with zero mean and unit deviation in the piece, so its scale does not matter."""
    columns = []
    for name, values in boundary_features(grid).items():
        if name not in _NOT_SCALED:
            values = np.clip((values - values.mean()) / max(values.std(), 1e-6), -4, 6)
        columns.append(values)
    return np.stack(columns, axis=1)


def boundary_scores(matrix: np.ndarray, bars: float, model: BoundaryModel) -> np.ndarray:
    """Log-odds of a boundary at the start of each beat."""
    length = np.log(bars) - MEAN_LOG_BARS
    weights = np.asarray(model.weights) + length * np.asarray(model.length_weights)
    return matrix @ weights + model.bias + length * model.length_bias


def best_boundaries(
    scores: np.ndarray, beats_per_bar: int, model: BoundaryModel, fixed: Sequence[int] = ()
) -> List[int]:
    """
    Beats where the segments start, without the first one, for the segmentation
    with the highest sum of scores and log-probabilities of the lengths.

    The beats of ``fixed`` are always boundaries.
    """
    n = len(scores)
    mean = model.slope * np.log(n / beats_per_bar) + model.intercept
    lengths = np.log(np.arange(1, n + 1) / beats_per_bar)
    prior = -model.strength * ((lengths - mean) / model.deviation) ** 2 / 2
    best, previous = np.zeros(n + 1), np.zeros(n + 1, dtype=int)
    first = 0  # a segment cannot start before the last fixed boundary
    fixed = set(fixed)
    for end in range(1, n + 1):
        totals = best[first:end] + prior[end - first - 1::-1][:end - first]
        previous[end] = first + int(np.argmax(totals))
        best[end] = totals[previous[end] - first] + (scores[end] if end < n else 0)
        if end in fixed:
            first = end
    found, beat = [], previous[n]
    while beat > 0:
        found.append(int(beat))
        beat = previous[beat]
    return found[::-1]


def learned_boundaries(musa: Musa, models: Optional[Dict[str, BoundaryModel]] = None) -> Dict[str, List[int]]:
    """
    Beats where the segments of each level start, without the first one.

    The levels are found from the longest segments to the shortest ones, and
    the boundaries of a level are always boundaries of the shorter ones.
    """
    if models is None:
        from ._boundary_weights import MODELS as models
    grid = BeatGrid.from_musa(musa)
    matrix = feature_matrix(grid)
    found: Dict[str, List[int]] = {}
    longer: List[int] = []
    for level in ("section", "phrase", "motif"):
        scores = boundary_scores(matrix, grid.bars, models[level])
        longer = found[level] = best_boundaries(scores, grid.beats_per_bar, models[level], longer)
    return found
