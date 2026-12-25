"""Trains the model of ``Musa.segment`` and measures it with cross-validation.

    pip install -e .[datasets] mir_eval music21 scikit-learn
    python scripts/train_segmentation.py path/to/BPS_FH_Dataset [--write]

It uses the 32 movements of BPS-FH, and the chorales of Bach that come with
music21, where the phrases end at the fermatas. The chorales are only used in
the level of the motifs, since their phrases have around 2 bars. With
``--write`` the model trained with every piece is saved in the library.
"""

import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import astuple, dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.linear_model import LogisticRegression

import musicaiz
from musicaiz.datasets import BPSFH
from musicaiz.features.boundaries import (
    MEAN_LOG_BARS, BeatGrid, BoundaryModel, best_boundaries, boundary_scores, feature_matrix
)
from musicaiz.io import NoteEvent, ScoreData, TrackData

LEVELS = {"section": "high", "phrase": "mid", "motif": "low"}  # from the longest to the shortest
OUTPUT = Path(musicaiz.__file__).parent / "features" / "_boundary_weights.py"
FOLDS = 8
CHORALES = 200
RESOLUTION = 480


@dataclass
class Piece:
    corpus: str
    name: str
    matrix: np.ndarray
    beats_per_bar: int
    boundaries: Dict[str, List[int]]

    @property
    def bars(self):
        return len(self.matrix) / self.beats_per_bar


def f1(found, reference, window):
    """F1 of the inner boundaries. Both lists are sorted, so a greedy match is the best one."""
    if not found or not reference:
        return 0.0
    i = j = hits = 0
    while i < len(found) and j < len(reference):
        distance = found[i] - reference[j]
        if abs(distance) <= window:
            hits, i, j = hits + 1, i + 1, j + 1
        elif distance < 0:
            i += 1
        else:
            j += 1
    return 2 * hits / (len(found) + len(reference))


def score(found, piece, level):
    """F1 with a tolerance of 1 beat and of 1 bar."""
    return [f1(found, piece.boundaries[level], window) for window in (1, piece.beats_per_bar)]


def sonata(args):
    root, number = args
    grid = BeatGrid.from_musa(musicaiz.load(root / str(number) / f"{number}.mid"))
    return Piece("sonatas", str(number), feature_matrix(grid), grid.beats_per_bar, {})


def load_sonatas(root, pool):
    pieces = list(pool.map(sonata, [(root, i) for i in range(1, 33)]))
    for level, name in LEVELS.items():
        annotations = BPSFH(root).parse_anns(name)
        for piece in pieces:
            starts = annotations[piece.name].iloc[1:, 0].to_numpy(dtype=float).astype(int)
            piece.boundaries[level] = sorted({int(b) for b in starts if 0 < b < len(piece.matrix)})
    return pieces


def chorale(path):
    from music21 import converter, expressions, meter

    try:
        score21 = converter.parse(path)
    except Exception:
        return None
    signatures = {s.ratioString: s for s in score21.recurse().getElementsByClass(meter.TimeSignature)}
    if len(score21.parts) != 4 or len(signatures) != 1:
        return None
    signature, = signatures.values()
    bar = signature.barDuration.quarterLength
    first = score21.parts[0].getElementsByClass("Measure")[0]
    pickup = float(first.paddingLeft or max(0, bar - first.duration.quarterLength))
    track, ends = TrackData(), set()
    for i, part in enumerate(score21.parts):
        for note in part.flatten().stripTies().notes:
            start, end = float(note.offset) + pickup, float(note.offset + note.quarterLength) + pickup
            for pitch in note.pitches:
                track.notes.append(NoteEvent(round(start * RESOLUTION), round(end * RESOLUTION), pitch.midi))
            if i == 0 and any(isinstance(e, expressions.Fermata) for e in note.expressions):
                ends.add(int(end * signature.denominator / 4 + 1e-6))
    track.notes = sorted((n for n in track.notes if n.end > n.start), key=lambda n: (n.start, n.pitch))
    signatures = [(0, signature.numerator, signature.denominator)]
    grid = BeatGrid.from_musa(musicaiz.Musa.from_score(ScoreData(RESOLUTION, [track], [(0, 120)], signatures)))
    ends = sorted(b for b in ends if 0 < b < grid.n_beats)
    if len(ends) < 2:
        return None
    return Piece("chorales", Path(path).stem, feature_matrix(grid), grid.beats_per_bar, {"motif": ends})


def load_chorales(pool):
    from music21 import corpus

    paths = sorted(str(p) for p in corpus.getComposer("bach") if p.name.startswith("bwv") and p.suffix == ".mxl")
    paths = np.random.default_rng(0).permutation(paths)[:CHORALES]
    return [p for p in pool.map(chorale, paths, chunksize=4) if p]


def weights_per_corpus(pieces, sizes):
    """Every corpus counts the same."""
    totals = {}
    for piece, size in zip(pieces, sizes):
        totals[piece.corpus] = totals.get(piece.corpus, 0) + size
    return np.array([1 / totals[p.corpus] for p in pieces])


def fit(pieces, level) -> BoundaryModel:
    # only the motifs are trained with pieces of very different lengths
    several = len({p.corpus for p in pieces}) > 1
    rows, targets = [], []
    for p in pieces:
        length = np.log(p.bars) - MEAN_LOG_BARS
        rows.append(np.c_[p.matrix, p.matrix * length, np.full(len(p.matrix), length)] if several else p.matrix)
        target = np.zeros(len(p.matrix))
        target[p.boundaries[level]] = 1
        targets.append(target)
    sizes = [len(r) for r in rows]
    if several:
        weights = np.repeat(weights_per_corpus(pieces, sizes), sizes)
    else:
        weights = np.repeat(np.array(sizes) ** -0.5, sizes)
    regression = LogisticRegression(C=0.03, max_iter=1000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)  # C has another name in the newest versions
        regression.fit(np.concatenate(rows), np.concatenate(targets), sample_weight=weights / weights.mean())
    coefficients, n = regression.coef_[0], pieces[0].matrix.shape[1]

    # the lengths of the segments
    logs = [np.log(np.diff([0, *p.boundaries[level], len(p.matrix)]) / p.beats_per_bar) for p in pieces]
    counts = [len(x) for x in logs]
    if several:
        weights = np.repeat(weights_per_corpus(pieces, np.ones(len(pieces))) / counts, counts)
        x = np.repeat([np.log(p.bars) for p in pieces], counts)
    else:
        weights, x = np.ones(sum(counts)), np.zeros(sum(counts))
    y, design = np.concatenate(logs), np.c_[x, np.ones(len(x))]
    slope, intercept = np.linalg.lstsq(design * weights[:, None] ** 0.5, y * weights ** 0.5, rcond=None)[0]
    residual = y - slope * x - intercept
    deviation = np.sqrt((weights * residual ** 2).sum() / weights.sum())
    return BoundaryModel(
        weights=coefficients[:n], length_weights=coefficients[n:2 * n] if several else np.zeros(n),
        length_bias=float(coefficients[-1]) if several else 0.0, bias=float(regression.intercept_[0]),
        slope=float(slope), intercept=float(intercept), deviation=max(float(deviation), 0.3), strength=1.0,
    )


def decode(piece, model, longer=()):
    scores = boundary_scores(piece.matrix, piece.bars, model)
    return best_boundaries(scores, piece.beats_per_bar, model, longer)


def train(args) -> BoundaryModel:
    """The offset and the strength of the lengths are chosen with an inner cross-validation."""
    pieces, level = args
    groups = [pieces[i::4] for i in range(4)]
    inner = [(fit([p for g in groups if g is not group for p in g], level), group) for group in groups]
    # most of the chorales are not needed to choose two numbers
    inner = [(m, [p for i, p in enumerate(g) if p.corpus == "sonatas" or i % 2]) for m, g in inner]
    corpora = {p.corpus for p in pieces}
    best = -1.0, 0.0, 0.0
    for offset in np.arange(0, 4.6, 0.75):
        for strength in (0, 0.5, 1, 2):
            results = {c: [] for c in corpora}
            for model, group in inner:
                shifted = BoundaryModel(**{**vars(model), "bias": model.bias + offset, "strength": strength})
                for p in group:
                    results[p.corpus].append(np.mean(score(decode(p, shifted), p, level)))
            best = max(best, (np.mean([np.mean(r) for r in results.values()]), offset, strength))
    model = fit(pieces, level)
    model.bias, model.strength = model.bias + best[1], float(best[2])
    return model


def pieces_of(level, sonatas, chorales):
    return sonatas + chorales if level == "motif" else sonatas


def cross_validate(sonatas, chorales, pool):
    def split(pieces):
        order = np.random.default_rng(1).permutation(len(pieces))
        return [[pieces[i] for i in order[f::FOLDS]] for f in range(FOLDS)]

    folds = list(zip(split(sonatas), split(chorales)))
    jobs = []
    for f in range(FOLDS):
        rest = [folds[g] for g in range(FOLDS) if g != f]
        for level in LEVELS:
            jobs.append((pieces_of(level, [p for s, _ in rest for p in s], [p for _, c in rest for p in c]), level))
    models = iter(pool.map(train, jobs))
    results, counts = {}, {}
    for test in folds:
        trained = {level: next(models) for level in LEVELS}
        for piece in test[0] + test[1]:
            found = []
            for level in LEVELS:
                found = decode(piece, trained[level], found)
                if level in piece.boundaries:
                    key = piece.corpus, level
                    results.setdefault(key, []).append(score(found, piece, level))
                    counts.setdefault(key, []).append((len(found) + 1, len(piece.boundaries[level]) + 1))
    print(f"F1 of the inner boundaries, with {FOLDS}-fold cross-validation")
    for key, values in results.items():
        one_beat, one_bar = np.mean(values, axis=0)
        n_found, annotated = np.mean(counts[key], axis=0)
        print(f"  {key[0]:9} {key[1]:8} 1 beat {one_beat:.3f}  1 bar {one_bar:.3f}  "
              f"segments {n_found:.1f}, annotated {annotated:.1f}")


def write(models):
    lines = ['"""Written by scripts/train_segmentation.py, do not edit."""', "",
             "from .boundaries import BoundaryModel", "", "MODELS = {"]
    for level, model in models.items():
        lines.append(f'    "{level}": BoundaryModel(')
        for name, value in zip(vars(model), astuple(model)):
            if np.ndim(value):
                lines.append(f"        {name}=[")
                numbers = [f"{v:.4g}" for v in value]
                lines += ["            " + ", ".join(numbers[i:i + 10]) + "," for i in range(0, len(numbers), 10)]
                lines.append("        ],")
            else:
                lines.append(f"        {name}={value:.4g},")
        lines.append("    ),")
    OUTPUT.write_text("\n".join(lines + ["}", ""]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bps_fh", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", module="music21")
    with ProcessPoolExecutor() as pool:
        sonatas, chorales = load_sonatas(args.bps_fh, pool), load_chorales(pool)
        print(f"{len(sonatas)} sonatas, {len(chorales)} chorales")
        cross_validate(sonatas, chorales, pool)
        if args.write:
            jobs = [(pieces_of(level, sonatas, chorales), level) for level in LEVELS]
            write(dict(zip(LEVELS, pool.map(train, jobs))))


if __name__ == "__main__":
    main()
