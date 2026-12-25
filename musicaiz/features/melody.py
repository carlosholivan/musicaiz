"""Finds the notes of the main melody, with a small trained model and only with numpy.

Each note is described by its place among the notes around it, and a convolutional
network over the sequence of notes gives the probability of being part of the melody.
Then the most probable note of each moment is chosen. The idea of learning it with a
convolutional network, and that the melody is one line of single notes, come from:

Simonetta, F., Cancino-Chacón, C., Ntalampiras, S., & Widmer, G. (2019). A convolutional
approach to melody line identification in symbolic scores. ISMIR, 924-931.
https://arxiv.org/abs/1906.10547

The usual reference is to take the highest note, which is called the skyline:

Uitdenbogerd, A., & Zobel, J. (1999). Melodic matching techniques for large music
databases. ACM Multimedia, 57-66.

The weights are written by ``scripts/train_melody.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Tuple

import numpy as np

from musicaiz._nn import conv1d, layer_norm, load_weights, relu, sigmoid

if TYPE_CHECKING:
    from musicaiz.loaders import Musa
    from musicaiz.structure import Note

TOGETHER = 0.03  # seconds. Notes that start closer than this start together
START, END, PITCH, VELOCITY = range(4)


def onset_index(starts: np.ndarray) -> np.ndarray:
    """Number of the onset of each note. The starts must be sorted."""
    return np.concatenate([[0], np.cumsum(np.diff(starts) > TOGETHER)])


def melody_order(notes: np.ndarray) -> np.ndarray:
    """The positions of the notes sorted by onset, and from high to low in each one."""
    order = np.argsort(notes[:, START], kind="stable")
    return order[np.lexsort((-notes[order, PITCH], onset_index(notes[order, START])))]


def _moving_average(values: np.ndarray, size: int = 33) -> np.ndarray:
    return np.convolve(np.pad(values, size // 2, "edge"), np.ones(size) / size, "valid")


def _log_seconds(times: np.ndarray) -> np.ndarray:
    return np.log(np.clip(times, 0.03, 8))


def melody_features(notes: np.ndarray) -> np.ndarray:
    """Description of each note, given start, end (in seconds), pitch and velocity in the order of ``melody_order``."""
    start, end, pitch, velocity = notes.T
    onset = onset_index(start)
    first = np.flatnonzero(np.r_[True, np.diff(onset) > 0])
    size = np.diff(np.r_[first, len(notes)])[onset]
    rank = np.arange(len(notes)) - first[onset]
    wait = np.diff(np.r_[start[first], start[first[-1]] + 1])

    # notes over this one, that started before or start with it
    above, distance = np.zeros(len(notes)), np.full(len(notes), 24.0)
    for i in range(len(notes)):
        j = max(0, i - 60)
        higher = pitch[j:i][(end[j:i] > start[i] + TOGETHER) & (pitch[j:i] > pitch[i])]
        above[i] = len(higher)
        if len(higher):
            distance[i] = higher.min() - pitch[i]

    top = pitch[first]
    previous_top, next_top = np.r_[top[0], top[:-1]][onset], np.r_[top[1:], top[-1]][onset]
    lower = np.where(rank < size - 1, pitch - np.r_[pitch[1:], pitch[-1]], 24)
    length = _log_seconds(end - start)
    return np.stack([
        (pitch - 60) / 12,
        rank == 0,
        np.minimum(rank, 5) / 5,
        rank == size - 1,
        np.minimum(size, 8) / 8,
        _log_seconds(wait)[onset],
        _log_seconds(np.r_[1, wait[:-1]])[onset],
        length,
        length - _log_seconds(wait)[onset],
        (pitch - _moving_average(pitch)) / 12,
        (velocity - _moving_average(velocity)) / 20,
        np.minimum(above, 4) / 4,
        np.minimum(distance, 24) / 12,
        np.clip(lower, 0, 24) / 12,
        np.clip(pitch - previous_top, -24, 24) / 12,
        np.clip(pitch - next_top, -24, 24) / 12,
    ], axis=1).astype(np.float32)


def melody_probabilities(notes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """For each note, in the order of ``melody_order``: the probability of being the melody if there is one, and of
    not being in a passage only for the accompaniment."""
    weights = load_weights("melody")
    x = relu(melody_features(notes) @ weights["input.weight"].T + weights["input.bias"])
    for i, dilation in enumerate(weights["dilations"]):
        h = layer_norm(x, weights[f"norms.{i}.weight"], weights[f"norms.{i}.bias"])
        x = x + relu(conv1d(h, weights[f"convolutions.{i}.weight"], weights[f"convolutions.{i}.bias"], int(dilation)))
    is_melody, is_sung = sigmoid(x @ weights["output.weight"].T + weights["output.bias"]).T
    return is_melody, is_sung


def choose_melody(notes: np.ndarray, probabilities: np.ndarray, is_sung: np.ndarray) -> np.ndarray:
    """True in the notes of the melody: at most one in each onset."""
    onset = onset_index(notes[:, START])
    best = np.zeros(onset[-1] + 1)
    np.maximum.at(best, onset, probabilities)
    chosen = (probabilities > 0.5) & (probabilities == best[onset])
    # in a piece for instruments nothing looks like a song, and the melody does not stop
    if np.mean(is_sung > 0.5) > 0.5:
        chosen &= is_sung > 0.5
    # two equal notes at the same time are only one
    return chosen & np.r_[True, ~(chosen[:-1] & (np.diff(onset) == 0))]


def find_melody(musa: Musa) -> List[Note]:
    """
    The notes of the main melody, in order.

    It ignores the tracks and the drums, so it also works when the melody and the accompaniment are in the same track.

    Parameters
    ----------

    musa: Musa

    Returns
    -------

    melody: List[Note]
        Never two notes that start together. In a song, there are gaps where only the accompaniment sounds.
    """
    notes = [n for n in musa.notes if not n.is_drum]
    if not notes:
        return []
    table = np.array([(n.start_sec, n.end_sec, n.pitch, n.velocity) for n in notes], dtype=float)
    order = melody_order(table)
    table = table[order]
    return [notes[order[i]] for i in np.flatnonzero(choose_melody(table, *melody_probabilities(table)))]
