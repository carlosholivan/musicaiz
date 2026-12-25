"""PELT changepoint detection with an RBF kernel cost, only with numpy.

The signals used here (novelty curves of graphs) have few distinct values.
Costs are computed with histograms of those values instead of the full
``n x n`` Gram matrix, so memory grows linearly with the number of notes.
It gives the changepoints of ``ruptures.Pelt(model="rbf")``, except when two
solutions have the same cost.
"""

from __future__ import annotations

import math
from typing import List

import numpy as np


def _median_distance(values: np.ndarray, counts: np.ndarray) -> float:
    """Median of the squared distances between every pair of samples."""
    i, j = np.triu_indices(len(values), 1)
    distances = np.concatenate([[0.0], (values[i] - values[j]) ** 2])
    pairs = np.concatenate([[np.sum(counts * (counts - 1) // 2)], counts[i] * counts[j]])
    order = np.argsort(distances, kind="stable")
    distances, cumulative = distances[order], np.cumsum(pairs[order])
    total = int(cumulative[-1])
    if total == 0:
        return 0.0
    middle = [(total - 1) // 2, total // 2]
    return float(np.mean(distances[np.searchsorted(cumulative, middle, side="right")]))


def pelt_rbf(signal: np.ndarray, penalty: float, min_size: float = 2, jump: int = 1) -> List[int]:
    """
    Detects where the distribution of a one-dimensional signal changes.

    Killick, R., Fearnhead, P., & Eckley, I. A. (2012). Optimal detection of
    changepoints with a linear computational cost.
    Journal of the American Statistical Association, 107(500), 1590-1598.

    Parameters
    ----------

    signal: np.ndarray [shape=(n,)]

    penalty: float
        The higher, the fewer changepoints.

    min_size: float
        Minimum number of samples between changepoints.

    jump: int
        Only the multiples of this number can be changepoints.

    Returns
    -------

    changepoints: List[int]
        The end of each segment. The last one is always ``n``.
    """
    signal = np.asarray(signal, dtype=float).ravel()
    n = len(signal)
    jump = max(1, int(jump))
    min_size = max(1, min_size)
    if n < 2 * min_size:
        return [n]

    values, index = np.unique(signal, return_inverse=True)
    counts = np.bincount(index)
    median = _median_distance(values, counts)
    gamma = 1 / median if median else 1.0
    distances = np.clip((values[:, None] - values[None, :]) ** 2 * gamma, 1e-2, 1e2)
    gram = np.exp(-distances)
    # a sample with itself is exactly 1, although two equal samples are not
    self_similarity = 1 - math.exp(-1e-2)
    histogram = np.zeros((n + 1, len(values)))
    histogram[np.arange(1, n + 1), index] = 1
    histogram = np.cumsum(histogram, axis=0)

    ends = [k for k in range(0, n, jump) if k >= min_size] + [n]
    best = {0: 0.0}
    previous = {}
    admissible: List[int] = []
    for end in ends:
        admissible.append(math.floor((end - min_size) / jump) * jump)
        starts = [s for s in dict.fromkeys(admissible) if s in best]
        h = histogram[end] - histogram[starts]
        sizes = end - np.array(starts)
        similarity = np.einsum("ij,ij->i", h @ gram, h) + sizes * self_similarity
        costs = np.array([best[s] for s in starts]) + sizes - similarity / sizes + penalty
        i = int(np.argmin(costs))
        best[end], previous[end] = float(costs[i]), starts[i]
        admissible = [s for s, c in zip(starts, costs) if c <= best[end] + penalty]

    changepoints = [n]
    while previous[changepoints[-1]] > 0:
        changepoints.append(previous[changepoints[-1]])
    return changepoints[::-1]


def graph_novelty(starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """
    Novelty curve of the adjacency matrix of the graph of a piece.

    It is the same curve as ``get_novelty_func`` over the adjacency matrix of
    :func:`~musicaiz.features.musa_to_graph`, but the matrix is never built.

    Parameters
    ----------

    starts, ends: np.ndarray [shape=(n_notes,)]
        Note times, sorted by start.

    Returns
    -------

    novelty: np.ndarray [shape=(n_notes - 1,)]
        Values between 0 and 1.
    """
    starts, ends = np.asarray(starts), np.asarray(ends)
    n = len(starts)
    if n < 2:
        return np.zeros(0)
    # Edges join a note with the ones contained in it, and consecutive notes.
    # Candidates are the later notes that start before it ends.
    first = np.arange(n) + 1
    last = np.maximum(np.searchsorted(starts, ends, side="right"), first)
    sizes = last - first
    left = np.repeat(np.arange(n), sizes)
    right = np.arange(sizes.sum()) - np.repeat(np.cumsum(sizes) - sizes, sizes) + left + 1
    contained = ends[right] <= ends[left]
    pairs = np.concatenate([left[contained] * n + right[contained], np.arange(n - 1) * n + np.arange(1, n)])
    pairs = np.unique(pairs)
    left, right = pairs // n, pairs % n
    entries = np.sort(np.concatenate([pairs, right * n + left]))  # symmetric

    degree = np.bincount(entries % n, minlength=n)
    # rows connected with both the notes j and j + 1
    shared = entries[1:][(np.diff(entries) == 1) & (entries[1:] % n != 0)] % n - 1
    common = np.bincount(shared, minlength=n)[:n - 1]
    novelty = np.sqrt(degree[:-1] + degree[1:] - 2 * common)
    spread = novelty.max() - novelty.min()
    return (novelty - novelty.min()) / spread if spread else np.zeros(n - 1)
