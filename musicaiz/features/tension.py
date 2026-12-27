"""How far the notes of each moment are from each other, from the previous ones and from the key.

The three measures are the ones of Herremans, D., & Chew, E. (2016). Tension ribbons: Quantifying and visualising
tonal tension. In TENOR (pp. 8-18). They use the spiral array of Chew, E. (2000). Towards a mathematical model of
tonality. PhD thesis, MIT, where the notes are on a helix and a fifth is a quarter of a turn.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import numpy as np

from musicaiz.io.score_data import BeatMap, key_signature

if TYPE_CHECKING:
    from musicaiz.loaders import Musa

TENSION_DTYPE = np.dtype([
    ("start_tick", "i8"), ("start_sec", "f8"), ("start_beat", "f8"),
    ("diameter", "f8"), ("momentum", "f8"), ("strain", "f8"),
])
RISE = np.sqrt(2 / 15) * (np.pi / 2) ** 2  # height of each fifth, with the constants of the paper of the ribbons
WEIGHTS = np.array([0.516, 0.315, 0.168])  # of the root, the fifth and the third, and of the tonic, V and IV
WEIGHTS = WEIGHTS / WEIGHTS.sum()
MIXTURE = 0.75  # of the major V and of the minor iv in a minor key


def _place(fifths) -> np.ndarray:
    """The points of the helix, given the position in the line of fifths (C = 0)."""
    fifths = np.asarray(fifths, dtype=float)
    return np.stack([np.sin(fifths * np.pi / 2), np.cos(fifths * np.pi / 2), fifths * RISE], axis=-1)


_UNIT = float(np.linalg.norm(_place(12) - _place(0)))  # from C to B#


def _chord(root: int, minor: bool) -> np.ndarray:
    return WEIGHTS @ _place([root, root + 1, root - 3 if minor else root + 4])


def _key(fifths: int, mode: str) -> np.ndarray:
    if mode != "minor":
        return WEIGHTS @ np.array([_chord(fifths, False), _chord(fifths + 1, False), _chord(fifths - 1, False)])
    tonic = fifths + 3
    fifth = MIXTURE * _chord(tonic + 1, False) + (1 - MIXTURE) * _chord(tonic + 1, True)
    fourth = MIXTURE * _chord(tonic - 1, True) + (1 - MIXTURE) * _chord(tonic - 1, False)
    return WEIGHTS @ np.array([_chord(tonic, True), fifth, fourth])


def tonal_tension(musa: Musa, window: float = 1.0) -> np.ndarray:
    """
    The tonal tension at each moment where a note starts.

    Parameters
    ----------

    musa: Musa
        The names of the notes matter: Gb and F# are at different places. If the file does not have them, as in MIDI,
        they are the ones of :func:`~musicaiz.features.spell`.

    window: float
        Beats around each moment whose notes count.

    Returns
    -------

    tension: np.ndarray
        A structured array with the moment (``start_tick``, ``start_sec`` and ``start_beat``) and:

        - ``diameter``: distance between the two notes that are the farthest, which is how dissonant they are.
        - ``momentum``: how much the center of the notes moves from the previous moment.
        - ``strain``: distance to the key, which is the one of the key signature or, without it, ``musa.key()``.

        A distance of 1 is the one between two enharmonic notes, such as C and B#.

    Examples
    --------

    >>> import musicaiz
    >>> tension = musicaiz.load("sonata.musicxml").tension()
    >>> tension["start_beat"][tension["strain"].argmax()]  # the farthest moment from the key
    """
    from musicaiz.features.spelling import spell

    score = musa.to_score()
    notes = [n for t in score.tracks if not t.is_drum for n in t.notes]
    if not notes:
        return np.zeros(0, dtype=TENSION_DTYPE)
    if any(n.spelling is None for n in notes):
        score = spell(musa).to_score()
        notes = [n for t in score.tracks if not t.is_drum for n in t.notes]
    beats = BeatMap(score)
    ticks = np.unique([n.start for n in notes])
    result = np.zeros(len(ticks), dtype=TENSION_DTYPE)
    result["start_tick"], result["start_sec"] = ticks, score.tempo_map.to_sec(ticks)
    result["start_beat"] = [beats.at(t) for t in ticks]
    spans = np.array([(beats.at(n.start), beats.at(n.end)) for n in notes])
    order = np.argsort(spans[:, 0], kind="stable")
    spans = spans[order]
    points = _place([
        "FCGDAEB".index(notes[i].spelling[0]) - 1 + 7 * notes[i].spelling[1] for i in order])
    if score.key_signatures:
        signatures = [(t, k, m) for t, k, m in score.key_signatures]
    else:
        signatures = [(0, *key_signature(musa.key()))]
    keys = [_key(k, m) for _, k, m in signatures]
    which = np.maximum(np.searchsorted([t for t, _, _ in signatures], ticks, side="right") - 1, 0)

    longest = (spans[:, 1] - spans[:, 0]).max()
    previous = None
    for row, k in zip(result, which):
        start, end = row["start_beat"] - window / 2, row["start_beat"] + window / 2
        first, last = np.searchsorted(spans[:, 0], [start - longest - 1e-6, end + 1e-6])
        cloud, lengths = _sounding(spans[first:last], points[first:last], start, end)
        if not len(cloud):  # a window of 0
            continue
        center = lengths @ cloud / lengths.sum()
        different = np.unique(cloud.round(9), axis=0)
        row["diameter"] = np.linalg.norm(different[:, None] - different, axis=-1).max() / _UNIT
        row["momentum"] = 0 if previous is None else np.linalg.norm(center - previous) / _UNIT
        row["strain"] = np.linalg.norm(center - keys[k]) / _UNIT
        previous = center
    return result


def _sounding(spans: np.ndarray, points: np.ndarray, start: float, end: float) -> Tuple[np.ndarray, np.ndarray]:
    """The notes that sound in the window, and for how long."""
    lengths = np.minimum(spans[:, 1], end) - np.maximum(spans[:, 0], start)
    inside = lengths > 1e-9
    return points[inside], lengths[inside]
