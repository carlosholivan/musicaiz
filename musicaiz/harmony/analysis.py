"""Key and Roman numeral analysis with the Viterbi algorithm.

The states are the pairs of key and chord, as in the hidden Markov model of:

Raphael, C., & Stoddard, J. (2004). Functional Harmonic Analysis Using
Probabilistic Models. Computer Music Journal, 28(3), 45-52.

Each chord type has fixed notes, an idea taken from:

Uehara, Y. (2024). Unsupervised Learning of Harmonic Analysis Based on Neural
HSMM with Code Quality Templates. https://arxiv.org/abs/2403.04135

The rest is our own: the scores are weights instead of probabilities, and the
progressions come from a table of functional harmony written by hand, so it
needs no training and only numpy.

This is the method ``rules``. The default one is in :mod:`musicaiz.harmony.learned`,
where a trained network replaces the scores.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Iterable, List, Optional, Tuple

import numpy as np

from musicaiz._results import AsDict

if TYPE_CHECKING:
    from musicaiz.loaders import Musa

QUALITIES = {
    "M": (0, 4, 7), "m": (0, 3, 7), "d": (0, 3, 6), "a": (0, 4, 8),
    "D7": (0, 4, 7, 10), "M7": (0, 4, 7, 11), "m7": (0, 3, 7, 10),
    "h7": (0, 3, 6, 10), "d7": (0, 3, 6, 9), "a6": (0, 4, 10),
}

# name, semitones from the tonic, quality, function, how common it is (0 to 1)
_MAJOR = [
    ("I", 0, "M", "T", 1.0), ("ii", 2, "m", "S", .7), ("iii", 4, "m", "T", .2), ("IV", 5, "M", "S", .7),
    ("V", 7, "M", "D", .9), ("vi", 9, "m", "T", .5), ("viio", 11, "d", "D", .4),
    ("I7", 0, "M7", "T", .1), ("ii7", 2, "m7", "S", .5), ("IV7", 5, "M7", "S", .1),
    ("V7", 7, "D7", "D", 1.0), ("vi7", 9, "m7", "T", .1), ("viiø7", 11, "h7", "D", .3), ("viio7", 11, "d7", "D", .5),
    ("iv", 5, "m", "S", .2), ("iiø7", 2, "h7", "S", .2),
    ("V7/IV", 0, "D7", "S'", .4), ("V7/V", 2, "D7", "D'", .5), ("V/V", 2, "M", "D'", .4),
    ("viio7/V", 6, "d7", "D'", .4), ("viio/V", 6, "d", "D'", .2),
    ("V7/ii", 9, "D7", "ii'", .4), ("V/ii", 9, "M", "ii'", .1), ("viio7/ii", 1, "d7", "ii'", .3),
    ("V7/vi", 4, "D7", "vi'", .3), ("V/vi", 4, "M", "vi'", .2), ("viio7/vi", 8, "d7", "vi'", .2),
    ("Ger6", 8, "D7", "D'", .1), ("N", 1, "M", "S", .1),
]
_MINOR = [
    ("i", 0, "m", "T", 1.0), ("iio", 2, "d", "S", .5), ("III", 3, "M", "T", .3), ("iv", 5, "m", "S", .7),
    ("V", 7, "M", "D", .9), ("v", 7, "m", "T", .1), ("VI", 8, "M", "T", .4), ("viio", 11, "d", "D", .4), ("VII", 10, "M", "T", .1),
    ("i7", 0, "m7", "T", .1), ("iiø7", 2, "h7", "S", .5), ("iv7", 5, "m7", "S", .2),
    ("V7", 7, "D7", "D", 1.0), ("viio7", 11, "d7", "D", .7), ("VI7", 8, "M7", "T", .1),
    ("V7/iv", 0, "D7", "S'", .4), ("V/iv", 0, "M", "S'", .2), ("viio7/iv", 4, "d7", "S'", .2),
    ("V7/V", 2, "D7", "D'", .3), ("V/V", 2, "M", "D'", .2), ("viio7/V", 6, "d7", "D'", .4),
    ("V7/III", 10, "D7", "III'", .3), ("V7/VI", 3, "D7", "vi'", .2),
    ("Ger6", 8, "D7", "D'", .3), ("N", 1, "M", "S", .2),
]
_VOCABULARY = {"major": _MAJOR, "minor": _MINOR}

_KEY_NAMES = {
    "major": ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"],
    "minor": ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B"],
}


@dataclass
class Parameters:
    """Weights of the analysis, in units of sounding quarter notes."""
    outside: float = 0.8    # cost of a sounding note that is not in the chord
    missing: float = 0.4   # cost of a chord tone that does not sound
    bass: float = 0.15      # reward of having the root in the bass
    change: float = 1.8     # cost of changing the chord
    weak: float = 1.4       # extra cost of changing it out of a strong beat
    progression: float = 1.0  # weight of functional harmony
    common: float = 1.4     # weight of how common each chord is
    modulation: float = 5.0  # cost of changing the key
    scale: float = 0.35     # cost of notes outside the scale of the key


@dataclass
class ChordLabel(AsDict):
    """A chord with its function in the local key. ``end_tick`` is not included and ``end_bar`` is.

    ``bar`` is the one where it starts, and ``start_bar`` is the same.
    """
    start_tick: int
    end_tick: int
    start_sec: float
    end_sec: float
    bar: int
    key: str             # "C major", "F# minor"...
    numeral: str         # with inversion: "V65", "viio7/V"...
    degree: str          # without inversion: "V7"
    quality: str
    root: int            # pitch class
    inversion: int
    end_bar: Optional[int] = None

    _properties = ("start_bar",)

    @property
    def start_bar(self) -> int:
        return self.bar

    @property
    def tonic(self) -> str:
        return self.key.split()[0]

    @property
    def tonality(self) -> str:
        """The key with the name that ``score.key()`` and ``Tonality`` use, such as ``F_SHARP_MINOR``."""
        return tonality_name(self.key)


def tonality_name(key: str) -> str:
    """``F# minor`` is ``F_SHARP_MINOR``."""
    tonic, mode = key.split()
    return f"{tonic[0]}{tonic[1:].replace('#', '_SHARP').replace('b', '_FLAT')}_{mode.upper()}"


_FOLLOWS = {
    # function: functions that usually come next
    "T": {"S", "D", "D'", "S'", "ii'", "vi'", "III'", "T"},
    "S": {"D", "D'", "T", "S"},
    "D": {"T", "D", "vi'"},
}
_RESOLUTIONS = {"S'": {"IV", "iv", "iv7", "IV7"}, "D'": {"V", "V7", "viio7", "I", "i"},
                "ii'": {"ii", "ii7"}, "vi'": {"vi", "vi7", "VI", "VI7"}, "III'": {"III"}}


@lru_cache(maxsize=None)
def _progressions(mode: str) -> np.ndarray:
    """1 where a chord usually follows another one, -1 where it is unusual."""
    chords = _VOCABULARY[mode]
    table = np.zeros((len(chords), len(chords)))
    for i, (name, root, _, function, _) in enumerate(chords):
        for j, (following, next_root, _, next_function, _) in enumerate(chords):
            if function in _RESOLUTIONS:
                good = following in _RESOLUTIONS[function] or next_function == function
            else:
                good = next_function in _FOLLOWS[function]
            table[i, j] = 1.0 if good else -1.0
            if root == next_root and i != j:
                table[i, j] = 1.0  # the same chord with or without its seventh
            if (root - next_root) % 12 == 7 and good:
                table[i, j] = 1.5  # descending fifth
    return table


def _key_distances() -> np.ndarray:
    """Distance between keys: changes in the signature, plus the mode."""
    keys = [(t, m) for m in (0, 1) for t in range(12)]
    distances = np.zeros((24, 24))
    for i, (a, m) in enumerate(keys):
        for j, (b, n) in enumerate(keys):
            relative = (a + 3 * m) % 12, (b + 3 * n) % 12
            fifths = abs(((relative[0] - relative[1]) * 7 + 6) % 12 - 6)
            distances[i, j] = min(fifths, 1 if a == b else 12) + (m != n) * 0.5
    return distances


def _frames(musa: Musa):
    """Splits every beat in two and gets the pitch classes that sound."""
    step = musa.resolution // 2 or 1
    notes = [n for n in musa.notes if not n.is_drum]
    end = max(n.end_ticks for n in notes)
    n_frames = -(-end // step)
    chroma = np.zeros((n_frames, 12))
    bass = np.full(n_frames, 128)
    for note in notes:
        first, last = note.start_ticks // step, (note.end_ticks - 1) // step
        for f in range(first, last + 1):
            sounding = min(note.end_ticks, (f + 1) * step) - max(note.start_ticks, f * step)
            chroma[f, note.pitch % 12] += sounding / step
            if sounding * 3 >= step or note.end_ticks - note.start_ticks <= step:
                bass[f] = min(bass[f], note.pitch)
    chroma = np.minimum(chroma, 1.0)
    strong = np.zeros(n_frames)
    for beat in musa.beats:
        if beat.start_ticks % step == 0 and beat.start_ticks // step < n_frames:
            strong[beat.start_ticks // step] = 0.7
    for bar in musa.bars:
        if bar.start_ticks // step < n_frames:
            strong[bar.start_ticks // step] = 1.0
    return chroma, bass, strong, step


@lru_cache(maxsize=None)
def _templates() -> np.ndarray:
    """Chord tones for each quality and root [quality, root, pitch class]."""
    table = np.zeros((len(QUALITIES), 12, 12))
    for q, tones in enumerate(QUALITIES.values()):
        for root in range(12):
            table[q, root, [(root + t) % 12 for t in tones]] = 1
    return table


_SCALES = {"major": (0, 2, 4, 5, 7, 9, 11), "minor": (0, 2, 3, 5, 7, 8, 10, 11)}


def analyze_harmony(
    musa: Musa, parameters: Optional[Parameters] = None, method: str = "learned"
) -> List[ChordLabel]:
    """
    Finds the local keys and the chords of a piece as Roman numerals.

    Parameters
    ----------

    musa: Musa
        The piece. Drums are ignored.

    parameters: Optional[Parameters]
        Weights of the rules. With them, the method is always ``rules``.

    method: str
        ``learned`` is a small trained network, see :mod:`musicaiz.harmony.learned`. ``noncommercial`` is the same
        network with other weights, more accurate, that are downloaded the first time. Their license, CC BY-NC-SA 4.0,
        does not allow the commercial use. ``rules`` was the only method until version 0.4, and it does not need any
        training.

    Returns
    -------

    chords: List[ChordLabel]
        One item per chord, in order.
    """
    weights = {"learned": "harmony", "noncommercial": "harmony-noncommercial"}
    if method != "rules" and method not in weights:
        raise ValueError(f"'{method}' is not a valid method. Use 'learned', 'noncommercial' or 'rules'.")
    if method in weights and parameters is None:
        from musicaiz.harmony.learned import learned_harmony

        return learned_harmony(musa, weights[method])
    p = parameters or Parameters()
    if all(n.is_drum for n in musa.notes):
        return []
    chroma, bass, strong, step = _frames(musa)
    n_frames = len(chroma)

    # how well each chord explains each frame [frame, quality, root]
    templates = _templates()
    inside = np.einsum("fp,qrp->fqr", chroma, templates)
    total = chroma.sum(1)[:, None, None]
    sizes = templates.sum(2)[None]
    present = np.einsum("fp,qrp->fqr", (chroma > 0).astype(float), templates)
    fit = inside - p.outside * (total - inside) - p.missing * (sizes - present) * (total > 0)
    has_bass = bass < 128
    fit[np.flatnonzero(has_bass), :, bass[has_bass] % 12] += p.bass

    names = list(QUALITIES)
    vocabularies = [_VOCABULARY["major"], _VOCABULARY["minor"]]
    emissions, common = [], []
    for mode, chords in zip(("major", "minor"), vocabularies):
        q = np.array([names.index(c[2]) for c in chords])
        roots = (np.arange(12)[:, None] + np.array([c[1] for c in chords])) % 12
        scale = np.zeros((12, 12))
        for tonic in range(12):
            scale[tonic, [(tonic + s) % 12 for s in _SCALES[mode]]] = 1
        foreign = chroma @ (1 - scale).T  # [frame, tonic]
        emissions.append(fit[:, q[None, :], roots] - p.scale * foreign[:, :, None])
        common.append(p.common * (np.array([c[4] for c in chords]) - 1))

    # Viterbi over (key, chord). Staying costs nothing, so chords last as long
    # as they explain the music.
    move = [
        p.progression * _progressions(m) - p.change for m in ("major", "minor")
    ]
    keys = _key_distances()
    key_cost = np.where(keys > 0, p.modulation + 0.6 * keys, np.inf)
    scores = [emissions[m][0] + common[m] for m in (0, 1)]
    pointers = []
    for f in range(1, n_frames):
        weak = p.weak * (1 - strong[f])
        best_chord = [s.argmax(1) for s in scores]
        best = np.concatenate([s.max(1) for s in scores])
        arriving = best[:, None] - key_cost
        from_key = arriving.argmax(0)
        arriving = arriving.max(0)
        new_scores, pointer = [], []
        for m in (0, 1):
            s = scores[m]
            changes = s[:, :, None] + move[m][None]
            previous = changes.argmax(1)
            changed = np.take_along_axis(changes, previous[:, None], 1)[:, 0] + common[m] - weak
            key_change = arriving[12 * m:12 * m + 12, None] + common[m] - p.change - weak
            options = np.stack([s, changed, np.broadcast_to(key_change, s.shape)])
            choice = options.argmax(0)
            new_scores.append(options.max(0) + emissions[m][f])
            pointer.append((choice.astype(np.int8), previous.astype(np.int16)))
        pointers.append((pointer, from_key, best_chord))
        scores = new_scores

    mode = int(scores[1].max() > scores[0].max())
    tonic, chord = np.unravel_index(scores[mode].argmax(), scores[mode].shape)
    path = [(mode, int(tonic), int(chord))]
    for pointer, from_key, best_chord in reversed(pointers):
        choice, previous = pointer[mode]
        kind = choice[tonic, chord]
        if kind == 1:
            chord = previous[tonic, chord]
        elif kind == 2:
            key = from_key[12 * mode + tonic]
            mode, tonic = int(key // 12), int(key % 12)
            chord = best_chord[mode][tonic]
        path.append((mode, int(tonic), int(chord)))
    path.reverse()

    return _labels(musa, path, bass, step)


def _labels(musa: Musa, path: List[Tuple[int, int, int]], bass: np.ndarray, step: int) -> List[ChordLabel]:
    chords = []
    starts = [0] + [f for f in range(1, len(path)) if path[f] != path[f - 1]] + [len(path)]
    for a, b in zip(starts, starts[1:]):
        mode, tonic, chord = path[a]
        mode_name = ("major", "minor")[mode]
        name, interval, quality, _, _ = _VOCABULARY[mode_name][chord]
        root = (tonic + interval) % 12
        tones = QUALITIES[quality]
        # the lowest chord tone of the whole chord is its bass
        lowest = min(
            (int(n) for n in bass[a:b] if n < 128 and (int(n) - root) % 12 in tones), default=root
        )
        chords.append(
            (a * step, b * step, mode_name, tonic, name, quality, root, tones.index((lowest - root) % 12))
        )
    return make_labels(musa, chords)


def make_labels(musa: Musa, chords: Iterable[Tuple[int, int, str, int, str, str, int, int]]) -> List[ChordLabel]:
    """Adds the bars, the seconds and the names to the chords, given as (start tick, end tick, mode, tonic, degree,
    quality, root, inversion)."""
    last_tick = max(n.end_ticks for n in musa.notes)
    bar_starts = [b.start_ticks for b in musa.bars]
    labels = []
    for start, end, mode, tonic, degree, quality, root, inversion in chords:
        end = min(end, last_tick)
        start_sec, end_sec = musa.tick_to_sec([start, end])
        labels.append(ChordLabel(
            start_tick=start, end_tick=end, start_sec=start_sec, end_sec=end_sec,
            bar=max(bisect_right(bar_starts, start) - 1, 0), key=f"{_KEY_NAMES[mode][tonic]} {mode}",
            numeral=_figure(degree, quality, inversion), degree=degree, quality=quality, root=root,
            inversion=inversion, end_bar=max(bisect_right(bar_starts, max(end - 1, start)) - 1, 0),
        ))
    return labels


def _figure(name: str, quality: str, inversion: int) -> str:
    """Adds the figured bass of an inversion: V7 -> V65, V7/V -> V65/V."""
    if name.startswith("Ger6"):
        return name
    if name == "N":
        return ("N", "N6", "N64")[inversion]
    numeral, slash, target = name.partition("/")
    if len(QUALITIES[quality]) == 4:
        numeral = numeral[:-1] + ("7", "65", "43", "42")[inversion]
    else:
        numeral += ("", "6", "64")[inversion]
    return numeral + slash + target
