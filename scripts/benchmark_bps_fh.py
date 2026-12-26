"""Writes the predictions of musicaiz for the public table of the BPS-FH benchmark.

    pip install -e .[datasets] music21 scikit-learn
    python scripts/benchmark_bps_fh.py [harmony] [segments] [baselines]

The weights of ``Musa.harmony`` are chosen again for each fold, only with its training
pieces: first at random in wide ranges that do not depend on the values of the
library, and then around the best ones. It takes around 20 minutes with 4 processes.

The model of ``Musa.segment`` is trained again for each fold, with
``train_segmentation.py``.
"""

import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from musicaiz import benchmarks
from musicaiz.features.boundaries import BeatGrid, feature_matrix
from musicaiz.harmony.analysis import Parameters, analyze_harmony

RANGES = {
    "outside": (0.2, 2), "missing": (0, 1), "bass": (0, 0.6), "change": (0.5, 4), "weak": (0, 3),
    "progression": (0, 2), "common": (0, 3), "modulation": (2, 12), "scale": (0, 1),
}
RANDOM, AROUND = 160, 48
OUTPUT = Path(__file__).parent.parent / "benchmarks" / "bps-fh"
URL = "https://github.com/carlosholivan/musicaiz"
_benchmark = None


def start(path):
    global _benchmark
    _benchmark = benchmarks.load("bps-fh", path)


def predict(number, values):
    piece = _benchmark[number]
    return piece.chords_from(analyze_harmony(piece.musa, Parameters(*values)))


def measure(job):
    """Time with the right key and numeral in each piece, and the total time."""
    values, numbers = job
    rows = [benchmarks._harmony_hits(_benchmark[n].chords, predict(n, values)) for n in numbers]
    return [(row[5], row[6]) for row in rows]


def accuracy(rows):
    right, total = np.sum(rows, axis=0)
    return right / total


def harmony(benchmark, path):
    random = np.random.RandomState(0)
    low, high = np.array(list(RANGES.values())).T
    everything = [p.id for p in benchmark]
    predictions = {}
    with ProcessPoolExecutor(initializer=start, initargs=(path,)) as pool:
        options = random.uniform(low, high, (RANDOM, len(RANGES)))
        rows = np.array(list(pool.map(measure, [(o, everything) for o in options])))
        for fold, (train, test) in enumerate(benchmark.folds()):
            ids = [p.id for p in train]
            index = [everything.index(i) for i in ids]
            scores = [accuracy(r[index]) for r in rows]
            best, best_score = options[np.argmax(scores)], max(scores)
            for width in (0.12, 0.06):
                around = np.clip(best + random.normal(0, width, (AROUND // 2, len(low))) * (high - low), low, high)
                scores = [accuracy(r) for r in pool.map(measure, [(o, ids) for o in around])]
                if max(scores) > best_score:
                    best, best_score = around[np.argmax(scores)], max(scores)
            print(f"Fold {fold}: {best_score:.3f} in training,",
                  ", ".join(f"{n} {v:.2f}" for n, v in zip(RANGES, best)), flush=True)
            for piece, chords in zip(test, pool.map(predict, [p.id for p in test], [best] * len(test))):
                predictions[piece.id] = chords
    return {"harmony": predictions}


def segments(benchmark, path):
    import train_segmentation as training

    # the phrases first, and the motifs inside of them
    levels = {"phrases": "phrase", "motifs": "motif"}
    pieces = {}
    for piece in benchmark:
        grid = BeatGrid.from_musa(piece.musa)
        starts = piece.beats([b.start_ticks for b in piece.musa.beats[:grid.n_beats]])
        boundaries = {
            level: sorted({int(np.searchsorted(starts, t + 1e-6)) - 1 for t in getattr(piece, task)} - {-1, 0})
            for task, level in levels.items()
        }
        data = training.Piece("sonatas", piece.id, feature_matrix(grid), grid.beats_per_bar, boundaries)
        pieces[piece.id] = data, starts
    predictions = {task: {} for task in levels}
    with ProcessPoolExecutor() as pool:
        chorales = training.load_chorales(pool)
        jobs = [
            (training.pieces_of(level, [pieces[p.id][0] for p in train], chorales), level)
            for train, _ in benchmark.folds() for level in levels.values()
        ]
        models = iter(pool.map(training.train, jobs))
        for _, test in benchmark.folds():
            trained = {task: next(models) for task in levels}
            for piece in test:
                data, starts = pieces[piece.id]
                found = []
                for task, model in trained.items():
                    found = training.decode(data, model, found)
                    predictions[task][piece.id] = starts[found].tolist()
    return predictions


def gpelt(piece):
    found = piece.musa.segment("gpelt")
    return {
        task: piece.beats([s.start_tick for s in getattr(found, task)][1:]).tolist() for task in ("phrases", "motifs")
    }


def equal_parts(benchmark):
    predictions = {"phrases": {}, "motifs": {}}
    for train, test in benchmark.folds():
        for task in predictions:
            usual = np.median(np.concatenate([np.diff([0, *getattr(p, task)]) / p.bar for p in train]))
            bars = max(1, round(usual))
            for piece in test:
                predictions[task][piece.id] = np.arange(bars, piece.chords[-1].end / piece.bar, bars) * piece.bar
    return predictions


def always_the_tonic(piece):
    tonic, mode = piece.musa.key().rsplit("_", 1)
    tonic = tonic.replace("_SHARP", "+").replace("_FLAT", "-")
    key = tonic.lower() if mode == "MINOR" else tonic
    end = piece.chords[-1].end
    return {"harmony": [(piece.chords[0].start, end, key, "1", "m" if mode == "MINOR" else "M", 0)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("parts", nargs="*", default=["harmony", "segments", "baselines"])
    parser.add_argument("--path", type=Path, help="BPS_FH_Dataset directory, to not download it")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", module="music21")
    benchmark = benchmarks.load("bps-fh", args.path)
    OUTPUT.mkdir(parents=True, exist_ok=True)

    def save(predictions, name, system, description, **options):
        print(system, benchmark.save(predictions, OUTPUT / name, system, URL, description, **options), "", sep="\n")

    if "harmony" in args.parts:
        save(harmony(benchmark, args.path), "musicaiz_harmony.json", 'musicaiz, harmony("rules")',
             "Rules and Viterbi, no neural network. Weights chosen in each fold, but the rules were designed with "
             "the odd sonatas", trained_on_test=True)
    if "segments" in args.parts:
        save(segments(benchmark, args.path), "musicaiz_segments.json", "musicaiz, segment()",
             "The regression of version 0.8, trained in each fold. The motifs, also with chorales of Bach")
    if "baselines" in args.parts:
        save(benchmark.predict(gpelt), "gpelt.json", "G-PELT, segment('gpelt')",
             "Default parameters, adjusted with these sonatas", trained_on_test=True)
        save(equal_parts(benchmark), "equal_parts.json", "Equal parts", "Segments of the usual length in the other folds")
        save(benchmark.predict(always_the_tonic), "tonic.json", "Always the tonic", "The tonic chord of the main key")


if __name__ == "__main__":
    main()
