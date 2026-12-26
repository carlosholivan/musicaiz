"""
Evaluation of generated music
=============================

:func:`evaluate` compares a set of generated pieces with a reference set, with formulas
that never change inside a protocol, so the results of different papers can be compared.

How the ``mz-1`` protocol works
-------------------------------

1. Each piece is described with the features of the table below. Times are in quarter
   notes or bars, so the tempo does not matter, and drums only count in the rhythm.
2. As in Yang and Lerch (2020), the distances between every two pieces of the same set are
   compared with the distances between each generated piece and each reference one. If both
   sets are alike, the distributions overlap. This is done with the pieces of each set, and
   the worst of the two results counts, since a model with very varied music would hide
   its errors if only its own pieces were used.
3. The distributions are Gaussian kernel densities with the same bandwidth (Scott's rule),
   evaluated at the same 512 points. ``OA`` is their overlapping area (1 is the best) and ``KLD`` the
   Kullback-Leibler divergence in nats (0 is the best).
4. ``floor`` is the result of real music: the mean of 20 random splits of the reference
   in two halves that are compared with each other. No model should be expected to beat it.
5. The 95% intervals are 1.96 times the deviation of 200 bootstrap samples of the pieces.
6. Sets with more than 1,000 pieces are sampled. Files that cannot be read are reported.

The original code of Yang and Lerch evaluates each density of the KLD in its own range, so
it hardly notices a feature that is shifted. This one uses the same points for both. It also
measures the lengths of the notes in quarters instead of in bars, and counts the notes of a
chord as one onset, so the numbers are not the ones of that code.

============================  =========  ====================================================
Metric                        Group      Feature of each piece
============================  =========  ====================================================
``pitch_count``               core       different pitches [1]
``pitch_class_histogram``     core       share of time of each pitch class [1]
``pitch_class_transitions``   core       share of each pair of consecutive pitch classes [1]
``pitch_range``               core       semitones from the lowest to the highest pitch [1]
``pitch_interval``            core       mean interval between consecutive notes [1]
``note_count``                core       notes [1]
``ioi``                       core       mean time between onsets, in quarters [1]
``note_length_histogram``     core       share of each of 12 note lengths [1]
``note_length_transitions``   core       share of each pair of consecutive lengths [1]
``pitch_entropy_1``           core       mean entropy of the pitch classes of each bar [2]
``pitch_entropy_4``           core       the same, every 4 bars [2]
``groove_similarity``         core       how alike the onsets of every two bars are [2]
``polyphony``                 core       mean number of pitches that sound together [3]
``scale_consistency``         core       share of notes in the scale that fits best [3]
``empty_bars``                core       share of bars where nothing sounds
``copied_notes``              core       share of notes in fragments of the other set
``chord_degrees``             harmony    share of time of each degree, in major and minor
``chord_transitions``         harmony    share of each pair of consecutive degrees
``chords_per_bar``            harmony    harmonic rhythm
``motif_repetition``          structure  how alike each motif is to its most similar one
============================  =========  ====================================================

``copied_notes`` finds memorized music: it is the share of generated notes that belong to
a fragment of 12 notes that is also in a reference piece, in any transposition. Its floor is the
same share for each reference piece in the rest of the reference. It has no OA or KLD.

``harmony`` and ``structure`` use the analysis of musicaiz, which makes mistakes and was
adjusted with classical music. Compare only results of the same version of musicaiz.

[1] Yang, L. C., & Lerch, A. (2020). On the evaluation of generative models in music.
Neural Computing and Applications, 32(9), 4773-4784. https://doi.org/10.1007/s00521-018-3849-7

[2] Wu, S. L., & Yang, Y. H. (2020). The Jazz Transformer on the front line: Exploring the
shortcomings of AI-composed music through quantitative measures. ISMIR.
https://arxiv.org/abs/2008.01307

[3] Dong, H. W., Chen, K., McAuley, J., & Berg-Kirkpatrick, T. (2020). MusPy: A toolkit for
symbolic music generation. ISMIR. https://arxiv.org/abs/2008.01951
"""

from __future__ import annotations

import hashlib
import json
import math
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from musicaiz.batch import load_many
from musicaiz.io import ScoreData, read_score
from musicaiz.loaders import Musa, load
from musicaiz.version import __version__

GROUPS = {
    "core": [
        "pitch_count", "pitch_class_histogram", "pitch_class_transitions", "pitch_range", "pitch_interval",
        "note_count", "ioi", "note_length_histogram", "note_length_transitions",
        "pitch_entropy_1", "pitch_entropy_4", "groove_similarity",
        "polyphony", "scale_consistency", "empty_bars", "copied_notes",
    ],
    "harmony": ["chord_degrees", "chord_transitions", "chords_per_bar"],
    "structure": ["motif_repetition"],
}

# ---------------------------------------------------------------- protocol mz-1
# Changing any of these values, or a formula, needs a new protocol
PROTOCOLS = ("mz-1",)
_GRID = 512
_EPSILON = 1e-10  # keeps the KLD finite where a density vanishes
_SPLITS = 20
_BOOTSTRAP = 200
_MAX_PIECES = 1000
_FRAGMENT = 12  # notes
_FEW_PIECES = 100
# in quarters: whole to 16th notes, the same with a dot, and triplets
_LENGTHS = np.array([4, 2, 1, 1 / 2, 1 / 4, 3, 3 / 2, 3 / 4, 3 / 8, 4 / 3, 2 / 3, 1 / 3])
_SCALES = [{(root + step) % 12 for step in steps} for root in range(12) for steps in (
    (0, 2, 4, 5, 7, 9, 11), (0, 2, 3, 5, 7, 8, 10),
)]
_DEGREE_PITCH_CLASS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

Pieces = Union[str, Path, Iterable[Any]]


# ---------------------------------------------------------------- features of a piece
def _transitions(sequences: List[np.ndarray], size: int) -> np.ndarray:
    matrix = np.zeros((size, size))
    for s in sequences:
        np.add.at(matrix, (s[:-1], s[1:]), 1)
    total = matrix.sum()
    return (matrix / total if total else matrix * np.nan).ravel()


def _histogram(classes: np.ndarray, size: int, weights: np.ndarray) -> np.ndarray:
    counts = np.bincount(classes, weights, size)
    total = counts.sum()
    return counts / total if total else counts * np.nan


def _mean(values) -> float:
    return float(np.mean(values)) if len(values) else math.nan


def _entropy(pitches: np.ndarray) -> float:
    p = np.bincount(pitches % 12, minlength=12) / len(pitches)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def _polyphony(pitch: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    """Time of every sounding pitch over the time where something sounds."""
    def covered(s, e):
        order = np.argsort(s, kind="stable")
        s, e = s[order], np.maximum.accumulate(e[order])
        gaps = np.maximum(0, s[1:] - e[:-1]).sum()
        return e[-1] - s[0] - gaps

    if not len(pitch):
        return math.nan
    return float(sum(covered(start[pitch == p], end[pitch == p]) for p in np.unique(pitch)) / covered(start, end))


def _bar_features(score: ScoreData, start, end, pitch, melodic) -> Dict[str, float]:
    bars = score.bars()
    lines = np.array([b[0] for b in bars] + [bars[-1][1]])
    bar_of = np.searchsorted(lines, start, side="right") - 1
    empty = [not np.any((start < b) & (end > a)) for a, b in zip(lines, lines[1:])]

    entropies = {}
    for size in (1, 4):
        n = max(1, len(bars) - size + 1)
        inside = [pitch[melodic & (bar_of >= i) & (bar_of < i + size)] for i in range(n)]
        entropies[size] = _mean([_entropy(p) for p in inside if len(p)])

    # bars are only compared with the ones of the same length
    grooves: Dict[int, List[np.ndarray]] = {}
    sixteenth = score.resolution / 4
    for i, (a, b, *_) in enumerate(bars):
        size = max(1, math.ceil((b - a) / sixteenth - 1e-9))
        onsets = np.zeros(size, dtype=int)
        position = np.floor((start[bar_of == i] - a) / sixteenth + 0.5).astype(int)
        onsets[np.minimum(position, size - 1)] = 1
        grooves.setdefault(size, []).append(onsets)
    similar = pairs = 0.0
    for size, patterns in grooves.items():
        n = len(patterns)
        on = np.sum(patterns, axis=0)
        # pairs of bars that are different in each position
        similar += n * (n - 1) / 2 - (on * (n - on)).sum() / size
        pairs += n * (n - 1) / 2
    return {
        "pitch_entropy_1": entropies[1], "pitch_entropy_4": entropies[4],
        "groove_similarity": similar / pairs if pairs else math.nan,
        "empty_bars": _mean(empty),
    }


def _core(score: ScoreData) -> Dict[str, Any]:
    notes = score.note_array()
    start, end, pitch = notes["start_tick"], notes["end_tick"], notes["pitch"].astype(int)
    melodic = ~notes["is_drum"]
    lengths = np.abs((end - start)[:, None] / score.resolution - _LENGTHS).argmin(axis=1)
    # notes are sorted by onset and pitch, and followed inside each track
    tracks = [notes["track"] == t for t in np.unique(notes["track"])]
    voices = [pitch[t] for t in tracks if melodic[t].all()]
    intervals = [np.abs(np.diff(v)) for v in voices if len(v) > 1]
    pitches = pitch[melodic]
    onsets = np.unique(start)
    some = len(pitches) > 0
    return {
        "pitch_count": float(len(np.unique(pitches))) if some else math.nan,
        "pitch_class_histogram": _histogram(pitches % 12, 12, (end - start)[melodic]),
        "pitch_class_transitions": _transitions([v % 12 for v in voices], 12),
        "pitch_range": float(np.ptp(pitches)) if some else math.nan,
        "pitch_interval": _mean(np.concatenate(intervals)) if intervals else math.nan,
        "note_count": float(len(notes)),
        "ioi": _mean(np.diff(onsets) / score.resolution),
        "note_length_histogram": _histogram(lengths, 12, np.ones(len(lengths))),
        "note_length_transitions": _transitions([lengths[t] for t in tracks], 12),
        "polyphony": _polyphony(pitches, start[melodic], end[melodic]),
        "scale_consistency": max(_mean(np.isin(pitches % 12, list(s))) for s in _SCALES),
        **_bar_features(score, start, end, pitch, melodic),
    }


def _fragments(score: ScoreData) -> np.ndarray:
    """A hash of the fragment that starts at each note, and 0 at the last notes of each track.

    It has the intervals and the times between the notes, so transpositions are equal.
    """
    notes = score.note_array()
    size = _FRAGMENT - 1
    # a fixed odd multiplier, since the hashes of Python are different in each run
    powers = np.array([pow(6364136223846793005, i + 1, 2 ** 64) for i in range(size)], dtype=np.uint64)
    result = []
    for t in np.unique(notes["track"]):
        track = notes[notes["track"] == t]
        hashes = np.zeros(len(track), dtype=np.uint64)
        if len(track) >= _FRAGMENT:
            times = np.rint(np.diff(track["start_tick"]) * 24 / score.resolution).astype(np.int64)
            steps = np.diff(track["pitch"].astype(np.int64)) + 128
            # drums are never equal to the notes of other instruments
            tokens = (times * 512 + steps + 256 * int(track["is_drum"][0]) + 1).astype(np.uint64)
            windows = np.lib.stride_tricks.sliding_window_view(tokens, size)
            hashes[:len(windows)] = np.maximum((windows * powers).sum(axis=1, dtype=np.uint64), np.uint64(1))
        result.append(hashes)
    return np.concatenate(result)


def _copied(fragments: np.ndarray, known: np.ndarray) -> float:
    """Share of the notes that are inside of a known fragment."""
    found = np.isin(fragments, known) & (fragments != 0)
    # each fragment covers its first note and the next ones
    ends = np.cumsum(np.concatenate([[0], found]))
    first = np.maximum(0, np.arange(len(found)) - _FRAGMENT + 1)
    return float(np.mean(ends[1:] > ends[first]))


def _harmony(musa: Musa) -> Dict[str, Any]:
    chords = musa.harmony("rules")  # the protocol is fixed, so its method does not change
    if not chords:
        return {
            "chord_degrees": np.full(24, math.nan), "chord_transitions": np.full(144, math.nan),
            "chords_per_bar": math.nan,
        }
    degrees = np.zeros(24)
    transitions = np.zeros((12, 12))
    previous = None
    for c in chords:
        tonic = _DEGREE_PITCH_CLASS[c.tonic[0]] + c.tonic.count("#") - c.tonic[1:].count("b")
        degree = (c.root - tonic) % 12
        degrees[degree + 12 * c.key.endswith("minor")] += c.end_tick - c.start_tick
        if previous is not None and previous[0] == c.key:
            transitions[previous[1], degree] += 1
        previous = c.key, degree
    total = transitions.sum()
    return {
        "chord_degrees": degrees / degrees.sum(),
        "chord_transitions": (transitions / total if total else transitions * np.nan).ravel(),
        "chords_per_bar": len(chords) / len(musa.bars),
    }


def _structure(musa: Musa) -> Dict[str, float]:
    from musicaiz.features.structure import segment_mz1

    step = musa.resolution / 4
    motifs = [
        {(round((n.start_ticks - m.start_tick) / step), n.pitch % 12) for n in musa.notes[m.first_note:m.last_note + 1]}
        for m in segment_mz1(musa).motifs
    ]
    best = [
        max(len(a & b) / len(a | b) for j, b in enumerate(motifs) if j != i)
        for i, a in enumerate(motifs) if a and len(motifs) > 1
    ]
    return {"motif_repetition": _mean(best)}


def describe(piece: Any, metrics: Union[str, Sequence[str]] = "core") -> Dict[str, Any]:
    """The features of one piece that :func:`evaluate` compares.

    ``piece`` is a file, a ``Musa`` object or anything that :func:`~musicaiz.loaders.load`
    accepts. Features that a piece does not have, like the pitches of a drum loop, are ``nan``.
    """
    names = _metric_names(metrics)
    features = _describe(piece, names)["features"]
    return {name: features[name] for name in names if name in features}


def _describe(piece: Any, names: Sequence[str]) -> Dict[str, Any]:
    needs = {group for group, members in GROUPS.items() if set(names) & set(members)}
    if isinstance(piece, ScoreData):
        score, musa = piece, None
    elif isinstance(piece, (str, Path)):
        score, musa = read_score(piece), None
    else:
        musa = piece if isinstance(piece, Musa) else load(piece)
        score = musa.to_score()
    if not any(t.notes for t in score.tracks):
        raise ValueError("The piece has no notes.")
    if needs & {"harmony", "structure"} and musa is None:
        musa = Musa.from_score(score)
    features = {}
    if "core" in needs:
        features.update(_core(score))
    if "harmony" in needs:
        features.update(_harmony(musa))
    if "structure" in needs:
        features.update(_structure(musa))
    notes = score.note_array()
    content = np.stack([
        np.rint(notes["start_tick"] * 960 / score.resolution), np.rint(notes["end_tick"] * 960 / score.resolution),
        notes["pitch"], notes["program"], notes["is_drum"],
    ], axis=1).astype("<i8")
    content = content[np.lexsort(content.T[::-1])]
    return {
        "features": {name: features[name] for name in names if name in features},
        "fragments": _fragments(score) if "copied_notes" in names else None,
        "digest": hashlib.sha256(content.tobytes()).hexdigest(),
    }


class _Describer:
    """``_describe`` with its metrics, that can be sent to other processes."""

    def __init__(self, names: Sequence[str]):
        self.names = names

    def __call__(self, piece: Any) -> Dict[str, Any]:
        return _describe(piece, self.names)


# ---------------------------------------------------------------- comparing two sets
def _distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    # row by row, so big sets of long vectors fit in memory
    return np.stack([np.sqrt(((b - row) ** 2).sum(axis=1)) for row in a])


class _Overlap:
    """OA and KLD of the distances inside each set and between them, for any sample of their pieces."""

    def __init__(self, generated: np.ndarray, reference: np.ndarray):
        self.pairs = [np.triu_indices(len(x), 1) for x in (generated, reference)]
        distances = [_distances(x, x)[pairs] for x, pairs in zip((generated, reference), self.pairs)]
        distances.append(_distances(generated, reference).ravel())
        joined = np.concatenate(distances)
        low, high = joined.min(), joined.max()
        self.same = high - low < 1e-12
        if self.same:
            return
        # with a width for each one, a feature that is almost always the same would look different
        width = float(joined.std()) * min(map(len, distances)) ** -0.2
        low, high = low - 3 * width, high + 3 * width
        step = (high - low) / (_GRID - 1)
        self.bins = [_bins(d, low, step) for d in distances]
        self.kernel = np.exp(-0.5 * (np.arange(-(_GRID - 1), _GRID) * step / width) ** 2)

    def __call__(self, generated: np.ndarray, reference: np.ndarray) -> Tuple[float, float]:
        """Takes how many times each piece is in the sample."""
        if self.same:
            return 1.0, 0.0
        weights = [x[i] * x[j] for x, (i, j) in zip((generated, reference), self.pairs)]
        weights.append(np.outer(generated, reference).ravel())
        *inside, between = (_density(*bins, self.kernel, w) for bins, w in zip(self.bins, weights))
        return (
            min(float(np.minimum(p, between).sum()) for p in inside),
            max(float((p * np.log((p + _EPSILON) / (between + _EPSILON))).sum()) for p in inside),
        )


def _bins(distances: np.ndarray, low: float, step: float) -> Tuple[np.ndarray, np.ndarray]:
    position = (distances - low) / step
    left = np.clip(np.floor(position).astype(int), 0, _GRID - 2)
    return left, position - left


def _density(left: np.ndarray, fraction: np.ndarray, kernel: np.ndarray, weights: np.ndarray) -> np.ndarray:
    # each distance is shared by its two closest points
    counts = np.bincount(left, weights * (1 - fraction), _GRID) + np.bincount(left + 1, weights * fraction, _GRID)
    density = np.maximum(np.convolve(counts, kernel, "valid"), 0)
    total = density.sum()
    return density / total if total else np.full(_GRID, 1 / _GRID)


@dataclass
class Result:
    """The result of a metric. ``generated`` and ``reference`` are the means of each set."""
    name: str
    group: str
    generated: Optional[float] = None
    reference: Optional[float] = None
    oa: Optional[float] = None
    oa_interval: Optional[Tuple[float, float]] = None
    oa_floor: Optional[float] = None
    kld: Optional[float] = None
    kld_interval: Optional[Tuple[float, float]] = None
    kld_floor: Optional[float] = None
    # pieces that have the feature
    generated_pieces: int = 0
    reference_pieces: int = 0


@dataclass
class Report:
    """The results of :func:`evaluate`. ``report["pitch_range"].oa`` is one of them."""
    protocol: str
    version: str
    seed: int
    generated_pieces: int
    reference_pieces: int
    generated_sha256: str
    reference_sha256: str
    results: Dict[str, Result]
    errors: Dict[str, str] = field(default_factory=dict)
    label: str = "generated"

    def __getitem__(self, name: str) -> Result:
        return self.results[name]

    def __iter__(self):
        return iter(self.results.values())

    def summary(self) -> str:
        """The results as a table of text."""
        header = ["metric", "generated", "reference", "OA", "95%", "OA floor", "KLD", "KLD floor"]
        rows = [
            [
                r.name, _text(r.generated), _text(r.reference), _text(r.oa),
                "-" if r.oa_interval is None else "{:.3f}-{:.3f}".format(*r.oa_interval),
                _text(r.oa_floor), _text(r.kld), _text(r.kld_floor),
            ]
            for r in self
        ]
        widths = [max(len(row[i]) for row in [header, *rows]) for i in range(len(header))]
        lines = [
            "  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(row, widths)))
            for row in [header, *rows]
        ]
        errors = f", {len(self.errors)} files not read" if self.errors else ""
        title = (
            f"{self.label}: {self.generated_pieces} pieces against {self.reference_pieces} of reference "
            f"(musicaiz {self.version}, protocol {self.protocol}{errors})"
        )
        return "\n".join([title, "", *lines])

    __str__ = summary

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_latex(self) -> str:
        """A table for a paper. It needs the ``booktabs`` package."""
        return _latex([self])

    def save(self, file: Union[str, Path]) -> None:
        """Writes the results as JSON. The same pieces always give the same file."""
        Path(file).write_text(json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, file: Union[str, Path]) -> Report:
        """Reads a file of :meth:`save`."""
        data = json.loads(Path(file).read_text(encoding="utf-8"))
        for r in data["results"].values():
            for name in ("oa_interval", "kld_interval"):
                r[name] = r[name] and tuple(r[name])
        data["results"] = {name: Result(**r) for name, r in data["results"].items()}
        return cls(**data)


def _text(value: Optional[float]) -> str:
    return "-" if value is None else f"{value:.3f}"


def _latex(reports: Sequence[Report]) -> str:
    def escape(text: str) -> str:
        return "".join("\\" + c if c in "_%&#$" else c for c in text)

    first = reports[0]
    names = [r.name for r in first if r.oa is not None]
    lines = [
        f"% musicaiz {first.version}, protocol {first.protocol}, reference {first.reference_sha256[:12]}",
        "\\begin{tabular}{l" + "rr" * len(reports) + "rr}",
        "\\toprule",
        " & ".join(["", *(f"\\multicolumn{{2}}{{c}}{{{escape(r.label)}}}" for r in reports),
                    "\\multicolumn{2}{c}{Real music}"]) + " \\\\",
        " & ".join(["Metric"] + ["OA", "KLD"] * (len(reports) + 1)) + " \\\\",
        "\\midrule",
    ]
    for name in names:
        cells = [_text(v) for r in reports for v in (r[name].oa, r[name].kld)]
        cells += [_text(first[name].oa_floor), _text(first[name].kld_floor)]
        title = "Inter-onset interval" if name == "ioi" else name.replace("_", " ").capitalize()
        lines.append(" & ".join([title, *cells]) + " \\\\")
    if "copied_notes" in first.results:
        cells = [f"\\multicolumn{{2}}{{r}}{{{_text(r['copied_notes'].generated)}}}" for r in reports]
        cells.append(f"\\multicolumn{{2}}{{r}}{{{_text(first['copied_notes'].reference)}}}")
        lines += ["\\midrule", " & ".join(["Copied notes", *cells]) + " \\\\"]
    return "\n".join([*lines, "\\bottomrule", "\\end{tabular}"])


# ---------------------------------------------------------------- public functions
def _metric_names(metrics: Union[str, Sequence[str]]) -> List[str]:
    wanted = [metrics] if isinstance(metrics, str) else list(metrics)
    everything = [name for members in GROUPS.values() for name in members]
    chosen = set()
    for name in wanted:
        if name == "all":
            chosen.update(everything)
        elif name in GROUPS:
            chosen.update(GROUPS[name])
        elif name in everything:
            chosen.add(name)
        else:
            raise ValueError(f"Unknown metric '{name}'. Valid values are: {['all', *GROUPS, *everything]}")
    return [name for name in everything if name in chosen]


def _read(pieces: Pieces, names: List[str], workers: Optional[int], errors: Dict[str, str], label: str):
    describer = _Describer(names)
    if not isinstance(pieces, (str, Path)):
        pieces = list(pieces)
    if isinstance(pieces, (str, Path)) or all(isinstance(p, (str, Path)) for p in pieces):
        batch = load_many(pieces, func=describer, workers=workers)
        result = [description for _, description in batch]
        errors.update((str(path), reason) for path, reason in batch.errors.items())
    else:
        result = []
        for i, piece in enumerate(pieces):
            try:
                result.append(describer(piece))
            except Exception as error:  # the same as with files
                errors[f"{label} {i}"] = f"{type(error).__name__}: {error}"
    # so the order of the files does not matter
    return sorted(result, key=lambda d: d["digest"])


def _sha256(pieces: List[Dict[str, Any]]) -> str:
    return hashlib.sha256("".join(p["digest"] for p in pieces).encode()).hexdigest()


def _rounded(value: float) -> float:
    # beyond this, the results depend on the processor
    return round(float(value), 6)


def evaluate(
    generated: Pieces,
    reference: Pieces,
    metrics: Union[str, Sequence[str]] = "core",
    protocol: str = "mz-1",
    label: str = "generated",
    workers: Optional[int] = None,
    seed: int = 0,
) -> Report:
    """
    Compares generated music with a reference set.

    Parameters
    ----------

    generated, reference: Union[str, Path, Iterable]
        A directory (searched recursively), or a list of files, ``Musa`` objects or
        objects of symusic, muspy, pretty_midi or music21.

    metrics: Union[str, Sequence[str]]
        Groups (``core``, ``harmony``, ``structure`` or ``all``) or names of metrics.

    protocol: str
        The version of the formulas. Mention it with the results.

    label: str
        The name of the model in the tables.

    workers: Optional[int]
        Number of processes to read the files. By default, one per CPU.

    seed: int
        Of the random samples. Keep the default one to compare with others.

    Examples
    --------

    >>> report = musicaiz.evaluate("generated/", "reference/")
    >>> print(report.summary())
    >>> report["pitch_range"].oa
    >>> report.save("report.json")
    """
    if protocol not in PROTOCOLS:
        raise ValueError(f"Unknown protocol '{protocol}'. Valid values are: {list(PROTOCOLS)}")
    names = _metric_names(metrics)
    errors: Dict[str, str] = {}
    sets = {}
    totals = {}
    for i, (name, pieces) in enumerate((("generated", generated), ("reference", reference))):
        found = _read(pieces, names, workers, errors, name)
        if len(found) < 4:
            raise ValueError(f"The {name} set has {len(found)} readable pieces, and at least 4 are needed.")
        totals[name] = len(found), _sha256(found)
        if len(found) > _MAX_PIECES:
            chosen = np.random.RandomState([seed, i]).permutation(len(found))[:_MAX_PIECES]
            found = [found[k] for k in sorted(chosen)]
        sets[name] = found
    if errors:
        warnings.warn(f"{len(errors)} pieces could not be read. See the errors of the report.", stacklevel=2)
    few = [name for name, (n, _) in totals.items() if n < _FEW_PIECES]
    if few:
        warnings.warn(
            f"Less than {_FEW_PIECES} pieces in the {' and the '.join(few)} set: "
            "look at the intervals before drawing conclusions.", stacklevel=2,
        )

    groups = {name: group for group, members in GROUPS.items() for name in members}
    results = {}
    for name in names:
        if name == "copied_notes":
            results[name] = _compare_copies(sets["generated"], sets["reference"])
        else:
            a, b = (np.array([np.atleast_1d(p["features"][name]) for p in sets[s]]) for s in ("generated", "reference"))
            results[name] = _compare(name, groups[name], a, b, seed)
    return Report(
        protocol, __version__, seed, totals["generated"][0], totals["reference"][0],
        totals["generated"][1], totals["reference"][1], results, errors, label,
    )


def _compare_copies(generated, reference) -> Result:
    known = np.unique(np.concatenate([p["fragments"] for p in reference]))
    # fragments that are in two reference pieces or more
    fragments, counts = np.unique(np.concatenate([np.unique(p["fragments"]) for p in reference]), return_counts=True)
    shared = fragments[counts > 1]
    return Result(
        "copied_notes", "core",
        generated=_rounded(_mean([_copied(p["fragments"], known) for p in generated])),
        reference=_rounded(_mean([_copied(p["fragments"], shared) for p in reference])),
        generated_pieces=len(generated), reference_pieces=len(reference),
    )


def _compare(name: str, group: str, generated: np.ndarray, reference: np.ndarray, seed: int) -> Result:
    generated, reference = (x[np.isfinite(x).all(axis=1)] for x in (generated, reference))
    n, m = len(generated), len(reference)
    result = Result(name, group, generated_pieces=n, reference_pieces=m)
    if generated.shape[1] == 1:
        result.generated = _rounded(generated.mean()) if n else None
        result.reference = _rounded(reference.mean()) if m else None
    if n < 4 or m < 4:
        return result

    overlap = _Overlap(generated, reference)
    result.oa, result.kld = map(_rounded, overlap(np.ones(n), np.ones(m)))
    # RandomState gives the same numbers in every version of numpy
    random = np.random.RandomState(seed)
    samples = np.array([
        overlap(*(np.bincount(random.randint(0, k, k), minlength=k).astype(float) for k in (n, m)))
        for _ in range(_BOOTSTRAP)
    ])
    # samples repeat pieces, which lowers every OA, so only their deviation is used
    margin = 1.96 * samples.std(axis=0, ddof=1)
    result.oa_interval = _rounded(max(0, result.oa - margin[0])), _rounded(min(1, result.oa + margin[0]))
    result.kld_interval = _rounded(max(0, result.kld - margin[1])), _rounded(result.kld + margin[1])

    floor = []
    for _ in range(_SPLITS):
        order = random.permutation(m)
        a, b = reference[order[:m // 2]], reference[order[m // 2:]]
        floor.append(_Overlap(a, b)(np.ones(len(a)), np.ones(len(b))))
    result.oa_floor, result.kld_floor = map(_rounded, np.mean(floor, axis=0))
    return result


def compare(reports: Sequence[Report]) -> str:
    """A LaTeX table with several models, evaluated with the same reference and protocol."""
    reports = list(reports)
    if not reports:
        raise ValueError("There are no reports to compare.")
    fields = ["protocol", "reference_sha256", "seed"]
    if any(r.group != "core" for r in reports[0]):
        fields.append("version")  # the core metrics are fixed by the protocol
    for what in fields:
        if len({getattr(r, what) for r in reports}) > 1:
            raise ValueError(f"The reports cannot be compared, since their {what} is different.")
    if len({tuple(r.results) for r in reports}) > 1:
        raise ValueError("The reports cannot be compared, since their metrics are different.")
    return _latex(reports)
