"""
Benchmarks
==========

:func:`load` gives the pieces of a public dataset, divided in fixed folds, and scores the
predictions of any system in the same way. The predictions are saved in a file, so
anybody can check the results.

The only benchmark for now is ``bps-fh``, with the annotations of the first movements of
the 32 piano sonatas of Beethoven:

Chen, T. P., & Su, L. (2018). Functional harmony recognition of symbolic music data with
multi-task recurrent neural networks. ISMIR.

The folds and the accuracy of the key and the Roman numerals are the ones of:

Chen, T. P., & Su, L. (2021). Attend to chords: Improving harmonic analysis of symbolic
music using transformer-based models. Transactions of the ISMIR, 4(1), 1-13.
https://doi.org/10.5334/tismir.65
"""

from __future__ import annotations

import io
import json
import os
import urllib.request
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np

from musicaiz._optional import LazyModule
from musicaiz.harmony.analysis import ChordLabel
from musicaiz.io import NoteEvent, ScoreData, TrackData
from musicaiz.loaders import Musa

pd = LazyModule("pandas", "datasets")

BENCHMARKS = ("bps-fh",)
TASKS = ("harmony", "phrases", "motifs")
FOLDS = 4
RESOLUTION = 480
QUALITIES = ("M", "m", "d", "a", "D7", "M7", "m7", "h7", "d7", "a6")

# a fixed version, so the annotations never change
_BPS_FH_COMMIT = "8351e9e947c09e86bbf365266a555bf1e582c46c"
_BPS_FH_URL = f"https://codeload.github.com/Tsung-Ping/functional-harmony/zip/{_BPS_FH_COMMIT}"
_BPS_FH_FILES = ("notes.csv", "chords.xlsx", "phrases.xlsx", "dbeats.xlsx")
_EIGHTHS = {4, 12, 23, 28}  # movements in 3/8, 6/8 and 12/8

_LETTERS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_NUMERALS = {"i": "1", "ii": "2", "iii": "3", "iv": "4", "v": "5", "vi": "6", "vii": "7"}

Boundaries = Sequence[float]
Predictions = Mapping[str, Mapping[str, Sequence]]


class Chord(NamedTuple):
    """
    A chord with the notation of the dataset. Times are in quarter notes from the first downbeat.

    ``key`` is a note, in lower case in minor (``"f+"`` or ``"f#"`` is F# minor, ``"B-"`` or ``"Bb"`` is
    B flat major). ``degree`` goes from 1 to 7, with ``-`` or ``+`` if it is altered and the
    degree that it is applied to, as in ``"7/5"``. ``quality`` is one of ``M``, ``m``, ``d``, ``a``, ``D7``,
    ``M7``, ``m7``, ``h7`` (half diminished), ``d7`` and ``a6`` (augmented sixth).
    """
    start: float
    end: float
    key: str
    degree: str
    quality: str
    inversion: int


def _parse_key(name: str) -> Tuple[int, bool]:
    """Pitch class of the tonic, and if it is minor."""
    alteration = sum({"+": 1, "#": 1, "-": -1, "b": -1}[c] for c in name[1:])
    return (_LETTERS[name[0].upper()] + alteration) % 12, name[0].islower()


def _comparable(chord: Chord) -> Tuple[Tuple[int, bool], str, str, int]:
    """Raises an error if the chord is not well written."""
    try:
        key = _parse_key(chord.key)
    except (KeyError, IndexError, TypeError):
        raise ValueError(f"'{chord.key}' is not a key, in {tuple(chord)}.") from None
    if chord.quality not in QUALITIES:
        raise ValueError(f"'{chord.quality}' is not one of {QUALITIES}, in {tuple(chord)}.")
    parts = str(chord.degree).split("/")
    if len(parts) > 2 or not all(p.lstrip("+-") in tuple("1234567") for p in parts):
        raise ValueError(f"'{chord.degree}' is not a degree, in {tuple(chord)}.")
    if chord.inversion not in (0, 1, 2, 3):
        raise ValueError(f"'{chord.inversion}' is not an inversion, in {tuple(chord)}.")
    return key, "/".join(parts), chord.quality, int(chord.inversion)


@dataclass
class Piece:
    """A piece of a benchmark. Its annotations are ``chords``, ``phrases`` and ``motifs``."""
    id: str
    fold: int
    #: duration of the most common bar, in quarter notes
    bar: float
    #: quarter notes before the first downbeat of the scores that musicaiz builds
    offset: float
    score: ScoreData
    chords: List[Chord]
    #: where each phrase starts and ends, without the start and the end of the piece
    phrases: List[float]
    motifs: List[float]
    #: end of the last annotated phrase. The second sonata does not have the ones of its last repeat
    phrases_end: float

    @cached_property
    def musa(self) -> Musa:
        """The piece, to analyze it. It does not have the annotations."""
        return Musa.from_score(self.score)

    def beats(self, ticks) -> Any:
        """From ticks of ``musa`` to quarter notes from the first downbeat, the unit of the predictions."""
        return np.asarray(ticks) / RESOLUTION - self.offset

    def chords_from(self, labels: Iterable[ChordLabel]) -> List[Chord]:
        """Converts the result of ``Musa.harmony`` to the notation of the benchmark."""
        return [_from_label(c, *map(float, self.beats([c.start_tick, c.end_tick]))) for c in labels]


def _degree(name: str) -> str:
    """The degree of a numeral with the notation of the dataset: bIII is -3."""
    sign = {"b": "-", "#": "+"}.get(name[0], "")
    return sign + _NUMERALS.get(name[len(sign):].rstrip("o7ø+").lower(), "")


def _from_label(label: ChordLabel, start: float, end: float) -> Chord:
    tonic, mode = label.key.split()
    minor = mode == "minor"
    key = tonic.lower().replace("#", "+") if minor else tonic.replace("#", "+")
    key = key[0] + key[1:].replace("b", "-")
    if label.degree == "N":
        return Chord(start, end, key, "-2", "M", label.inversion)
    degree, *target = (_degree(part) for part in label.degree.split("/"))
    if label.degree.startswith("Ger6"):
        # its bass is the sixth degree, the first inversion of the raised fourth
        return Chord(start, end, key, "/".join(["+4", *target]), "a6", 1)
    # in minor, the seventh degree of the dataset is the leading tone
    if minor and label.degree in ("VII", "VII7", "vii", "vii7"):
        degree = "-7"
    elif minor and degree == "+7":
        degree = "7"
    parts = [degree, *target]
    return Chord(start, end, key, "/".join(parts), label.quality, label.inversion)


# ---------------------------------------------------------------- reading the dataset
def _cache() -> Path:
    root = os.environ.get("MUSICAIZ_CACHE") or Path(os.environ.get("XDG_CACHE_HOME") or "~/.cache") / "musicaiz"
    return Path(root).expanduser()


def _download_bps_fh() -> Path:
    directory = _cache() / f"bps-fh-{_BPS_FH_COMMIT[:7]}"
    if directory.is_dir():
        return directory
    with urllib.request.urlopen(_BPS_FH_URL, timeout=60) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    partial = directory.with_name(f"{directory.name}-{os.getpid()}")
    for name in archive.namelist():
        parts = PurePosixPath(name).parts
        if len(parts) == 4 and parts[1] == "BPS_FH_Dataset" and parts[2].isdigit() and parts[3].lower() in _BPS_FH_FILES:
            file = partial / parts[2] / parts[3].lower()
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(archive.read(name))
    try:
        partial.rename(directory)
    except OSError:  # another process was faster
        if not directory.is_dir():
            raise
    return directory


def _meters(downbeats: np.ndarray, unit: int, end: float) -> List[Tuple[float, int, int]]:
    """The time signatures, from the distances between the downbeats."""
    usual = Counter(np.diff(downbeats).tolist()).most_common(1)[0][0]
    lengths: List[Tuple[float, float]] = []
    for start, length in zip(downbeats, np.append(np.diff(downbeats), max(usual, end - downbeats[-1]))):
        if length > 2 * usual:  # some downbeats are missing
            lengths.append((start, usual))
            rest = length % usual
            if rest:
                lengths.append((start + length - rest, rest))
        else:
            lengths.append((start, length if start != downbeats[-1] else usual))
    changes = [(s, d) for i, (s, d) in enumerate(lengths) if i == 0 or d != lengths[i - 1][1]]
    return [(start, round(length * unit / 4), unit) for start, length in changes]


def _boundaries(phrases, column: int) -> List[float]:
    """Where the label of a level changes, or the one of the longer levels that contain it."""
    names = phrases[list(range(2, column + 1))].astype(str).agg("|".join, axis=1).tolist()
    return [float(phrases[0][i]) for i in range(1, len(names)) if names[i] != names[i - 1]]


def _read_bps_fh(directory: Path, number: int) -> Piece:
    files = {file.name.lower(): file for file in (directory / str(number)).iterdir()}
    missing = [name for name in _BPS_FH_FILES if name not in files]
    if missing:
        raise FileNotFoundError(f"{', '.join(missing)} not found in {directory / str(number)}.")
    notes = pd.read_csv(files["notes.csv"], header=None)
    downbeats = pd.read_excel(files["dbeats.xlsx"], header=None)[0].to_numpy(dtype=float)
    bar = float(Counter(np.diff(downbeats).tolist()).most_common(1)[0][0])
    offset = bar if notes[0].min() < 0 else 0.0
    end = float((notes[0] + notes[3]).max())

    # two tracks, as the staves
    tracks = [TrackData(name) for name in ("Right hand", "Left hand")]
    for onset, pitch, _, duration, staff, *_ in notes.itertuples(index=False):
        a, b = round((onset + offset) * RESOLUTION), round((onset + duration + offset) * RESOLUTION)
        if b > a:  # the ornaments have no duration
            tracks[min(int(staff), 1)].notes.append(NoteEvent(a, b, int(pitch), 80))
    for track in tracks:
        track.notes.sort(key=lambda n: (n.start, n.pitch))
    unit = 8 if number in _EIGHTHS else 4
    meters = _meters(downbeats, unit, end)
    signatures = [(0, *meters[0][1:])] + [(round((s + offset) * RESOLUTION), n, d) for s, n, d in meters[1:]]

    chords, last = [], -np.inf
    first = float(notes[0].min())
    for start, stop, key, degree, quality, inversion, *_ in pd.read_excel(
        files["chords.xlsx"], header=None, dtype={3: str}
    ).itertuples(index=False):
        # where two annotations overlap, the first one counts. There are only two cases
        start, stop = max(float(start), last, first), min(float(stop), end)
        if stop > start:
            chords.append(Chord(start, stop, key, str(degree), quality, int(inversion)))
            last = stop
    phrases = pd.read_excel(files["phrases.xlsx"], header=None)
    return Piece(
        str(number), number % FOLDS, bar, offset, ScoreData(RESOLUTION, tracks, [(0, 120)], signatures),
        chords, _boundaries(phrases, 3), _boundaries(phrases, 4), float(phrases[1].max()),
    )


# ---------------------------------------------------------------- scores
def _harmony_hits(annotated: Sequence[Chord], predicted: Sequence[Chord]) -> np.ndarray:
    """Quarter notes with the right key, degree, quality, inversion, numeral and everything, and the total."""
    truth = [_comparable(c) for c in annotated]
    found = [_comparable(c) for c in predicted]
    for c in predicted:
        if not -np.inf < c.start < c.end < np.inf:
            raise ValueError(f"The start and the end of {tuple(c)} are not right.")
    for a, b in zip(predicted, predicted[1:]):
        if b.start < a.end - 1e-6:
            raise ValueError(f"The chords {tuple(a)} and {tuple(b)} overlap.")
    result = np.zeros(7)
    j = 0
    for chord, (key, degree, quality, inversion) in zip(annotated, truth):
        result[6] += chord.end - chord.start
        while j and predicted[j - 1].end > chord.start:
            j -= 1
        while j < len(predicted) and predicted[j].start < chord.end:
            together = min(chord.end, predicted[j].end) - max(chord.start, predicted[j].start)
            if together > 0:
                hits = [a == b for a, b in zip((key, degree, quality, inversion), found[j])]
                result[:6] += together * np.array([*hits, all(hits[1:]), all(hits)])
            j += 1
    return result


def _f1(annotated: Boundaries, predicted: Boundaries, tolerance: float) -> float:
    """Both lists are sorted, so matching each boundary with the first possible one is the best option."""
    i = j = hits = 0
    while i < len(annotated) and j < len(predicted):
        distance = predicted[j] - annotated[i]
        if abs(distance) <= tolerance + 1e-6:
            hits, i, j = hits + 1, i + 1, j + 1
        elif distance < 0:
            j += 1
        else:
            i += 1
    total = len(annotated) + len(predicted)
    return 2 * hits / total if total else 1.0


_HARMONY = ("key", "degree", "quality", "inversion", "roman", "all")
_SEGMENTS = ("f1_beat", "f1_bar")


@dataclass
class Score:
    """The scores of a system. ``score["harmony"]["roman"]`` is one of them, from 0 to 1."""
    benchmark: str
    values: Dict[str, Dict[str, float]]
    #: 95% confidence interval of each value
    intervals: Dict[str, Dict[str, Tuple[float, float]]] = field(default_factory=dict)

    def __getitem__(self, task: str) -> Dict[str, float]:
        return self.values[task]

    def summary(self) -> str:
        """The scores as a table of text."""
        lines = [self.benchmark]
        for task, values in self.values.items():
            for name, value in values.items():
                low, high = self.intervals[task][name]
                lines.append(f"{task:8} {name:10} {100 * value:5.1f}  ({100 * low:.1f}-{100 * high:.1f})")
        return "\n".join(lines)

    __str__ = summary


@dataclass
class Benchmark:
    """The pieces of a benchmark. :func:`load` creates it."""
    name: str
    pieces: List[Piece]

    def __iter__(self):
        return iter(self.pieces)

    def __len__(self) -> int:
        return len(self.pieces)

    def __getitem__(self, name: str) -> Piece:
        return next(p for p in self.pieces if p.id == str(name))

    def folds(self) -> List[Tuple[List[Piece], List[Piece]]]:
        """The pieces to train and to test in each of the 4 folds."""
        return [
            ([p for p in self.pieces if p.fold != k], [p for p in self.pieces if p.fold == k]) for k in range(FOLDS)
        ]

    def predict(self, system: Callable[[Piece], Mapping[str, Sequence]]) -> Dict[str, Dict[str, Sequence]]:
        """Runs a function that returns the tasks of one piece, as ``{"harmony": [...], "phrases": [...]}``."""
        predictions: Dict[str, Dict[str, Sequence]] = {}
        for piece in self.pieces:
            for task, value in system(piece).items():
                predictions.setdefault(task, {})[piece.id] = value
        return predictions

    def score(self, predictions: Predictions) -> Score:
        """
        Scores the predictions of any of the tasks. Every piece is needed.

        ``harmony`` has the accuracy over the time of the test pieces of each fold, and the mean of the
        folds: ``key``, ``degree``, ``quality``, ``inversion``, ``roman`` (the last three) and ``all``.
        Enharmonic keys are equal.

        ``phrases`` and ``motifs`` have the F1 of the boundaries with a tolerance of a quarter
        note (``f1_beat``) and of a bar (``f1_bar``), and the mean of the pieces. The start and the end
        of the piece do not count, since every system would find them.
        """
        unknown = set(predictions) - set(TASKS)
        if unknown or not predictions:
            raise ValueError(f"The tasks must be some of {TASKS}, not {sorted(unknown)}.")
        folds = np.array([p.fold for p in self.pieces])
        random = np.random.RandomState(0)
        values, intervals = {}, {}
        for task in (t for t in TASKS if t in predictions):
            found = {str(k): v for k, v in predictions[task].items()}
            missing = [p.id for p in self.pieces if p.id not in found]
            if missing:
                raise ValueError(f"The pieces {missing} are missing in '{task}'.")
            if task == "harmony":
                names = _HARMONY
                rows = np.array([
                    _harmony_hits(p.chords, sorted(Chord(*c) for c in found[p.id])) for p in self.pieces
                ])
            else:
                names = _SEGMENTS
                rows = np.array([self._segments(p, task, found[p.id]) for p in self.pieces])

            def total(sample):
                if task != "harmony":
                    return rows[sample].mean(0)
                sums = [rows[sample[folds[sample] == k]].sum(0) for k in np.unique(folds)]
                return np.mean([s[:-1] / s[-1] for s in sums], axis=0)

            result = total(np.arange(len(rows)))
            groups = [np.flatnonzero(folds == k) for k in np.unique(folds)]
            samples = [total(np.concatenate([random.choice(g, len(g)) for g in groups])) for _ in range(1000)]
            low, high = np.percentile(samples, [2.5, 97.5], axis=0)
            values[task] = {n: round(float(v), 6) for n, v in zip(names, result)}
            intervals[task] = {n: (round(float(a), 6), round(float(b), 6)) for n, a, b in zip(names, low, high)}
        return Score(self.name, values, intervals)

    @staticmethod
    def _segments(piece: Piece, task: str, found: Boundaries) -> List[float]:
        found = np.unique(np.asarray(found, dtype=float))
        found = found[(found > 0) & (found < piece.phrases_end)].tolist()
        return [_f1(getattr(piece, task), found, tolerance) for tolerance in (1.0, piece.bar)]

    def save(
        self, predictions: Predictions, file: Union[str, Path], system: str, url: str = "", description: str = "",
        trained_on_test: bool = False,
    ) -> Score:
        """
        Writes the predictions to send them to the public table, and returns their scores.

        ``url`` is the code or the paper of the system. ``trained_on_test`` is true if it has seen
        annotations of these sonatas outside of the folds, also from other datasets.
        """
        score = self.score(predictions)
        data = {
            "benchmark": self.name, "system": system, "url": url, "description": description,
            "trained_on_test": trained_on_test,
            "predictions": {
                task: {p.id: [_plain(x) for x in predictions[task][p.id]] for p in self.pieces}
                for task in TASKS if task in predictions
            },
        }
        Path(file).write_text(_one_piece_per_line(data), encoding="utf-8")
        return score


def _plain(value) -> Any:
    if isinstance(value, (tuple, list)):
        c = Chord(*value)
        return [round(float(c.start), 4), round(float(c.end), 4), c.key, str(c.degree), c.quality, int(c.inversion)]
    return round(float(value), 4)


def _one_piece_per_line(data: Dict[str, Any]) -> str:
    """JSON that can be read and compared with git."""
    head = {k: v for k, v in data.items() if k != "predictions"}
    lines = json.dumps(head, indent=2, ensure_ascii=False)[:-2] + ',\n  "predictions": {\n'
    tasks = []
    for task, pieces in data["predictions"].items():
        rows = [f'      "{name}": {json.dumps(v, separators=(",", ":"))}' for name, v in pieces.items()]
        tasks.append(f'    "{task}": {{\n' + ",\n".join(rows) + "\n    }")
    return lines + ",\n".join(tasks) + "\n  }\n}\n"


def read(file: Union[str, Path]) -> Dict[str, Any]:
    """Reads a file of :meth:`Benchmark.save`. Its ``predictions`` can be scored again."""
    data = json.loads(Path(file).read_text(encoding="utf-8"))
    missing = [k for k in ("benchmark", "system", "url", "description", "trained_on_test", "predictions") if k not in data]
    if missing:
        raise ValueError(f"{', '.join(missing)} not found in {file}.")
    return data


def load(name: str = "bps-fh", path: Optional[Union[str, Path]] = None) -> Benchmark:
    """
    Loads a benchmark. It needs ``pip install "musicaiz[datasets]"``.

    Parameters
    ----------

    name: str
        ``bps-fh`` is the only one for now.

    path: Optional[Union[str, Path]]
        The ``BPS_FH_Dataset`` directory. By default, it is downloaded from the
        repository of its authors the first time (its license is GPL-3.0).

    Examples
    --------

    >>> benchmark = musicaiz.benchmarks.load("bps-fh")
    >>> predictions = benchmark.predict(lambda piece: {
    ...     "harmony": piece.chords_from(piece.musa.harmony()),
    ... })
    >>> print(benchmark.score(predictions))
    """
    if name not in BENCHMARKS:
        raise ValueError(f"Unknown benchmark '{name}'. Valid values are: {list(BENCHMARKS)}")
    directory = _download_bps_fh() if path is None else Path(path)
    return Benchmark(name, [_read_bps_fh(directory, number) for number in range(1, 33)])
