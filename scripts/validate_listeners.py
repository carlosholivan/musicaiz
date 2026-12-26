"""Compares the metrics of ``musicaiz.evaluate`` with the opinion of listeners.

    pip install -e . music21 scipy
    python scripts/validate_listeners.py doodle bach-doodle.jsonl-000*-of-00192.gz
    python scripts/validate_listeners.py chorales js-fakes

``evaluate`` only uses the distances between pieces. If listeners prefer music that is like the
reference, the pieces that they like more should be closer to it. This is what is measured, with
the same features and distances as the ``mz-1`` protocol and without adjusting anything.

- ``doodle``: the Bach Doodle Dataset of Google (CC BY 4.0), where people wrote a melody of two bars,
  a model harmonized it and they said if the result was poor, neutral or good. Two harmonies of the same
  melody are compared, one that a person called poor and one that the same person called good.
- ``chorales``: JS Fake Chorales (CC BY 4.0), 500 generated chorales with how many people thought that
  each one was by Bach.
"""

import argparse
import gzip
import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats

from musicaiz.evaluation import _Overlap, _copied, _describe, _metric_names
from musicaiz.io import read_score
from musicaiz.io.score_data import NoteEvent, ScoreData, TrackData

NAMES = _metric_names("all")
STEP = 120  # ticks of a 16th
BARS = 2


def describe(piece):
    return _describe(piece, NAMES)


def bach_files():
    import music21

    return sorted(str(p) for p in music21.corpus.getComposer("bach") if str(p).endswith(".mxl"))


def excerpts(file):
    """The fragments of two bars of a chorale in 4/4, one after another."""
    score = read_score(file)
    bars = [b[:2] for b in score.bars()]
    size = 4 * score.resolution
    result = []
    i = 0
    while i + BARS <= len(bars):
        start, end = bars[i][0], bars[i + BARS - 1][1]
        if any(b - a != size for a, b in bars[i:i + BARS]):
            i += 1
            continue
        tracks = [TrackData(notes=[
            NoteEvent(max(n.start, start) - start, min(n.end, end) - start, n.pitch)
            for n in t.notes if n.start < end and n.end > start
        ]) for t in score.tracks]
        tracks = [t for t in tracks if t.notes]
        if len(tracks) == 4:
            result.append(ScoreData(score.resolution, tracks, time_signatures=[(0, 4, 4)]))
        i += BARS
    return result


# ---------------------------------------------------------------- distances to the reference
def distances(pieces, reference):
    """The mean distance of each piece to the reference in each metric, and the share of copied notes."""
    result = {}
    for name in NAMES:
        if name == "copied_notes":
            known = np.unique(np.concatenate([p["fragments"] for p in reference]))
            result[name] = np.array([_copied(p["fragments"], known) for p in pieces])
            continue
        a, b = (np.array([np.atleast_1d(p["features"][name]) for p in s]) for s in (pieces, reference))
        b = b[np.isfinite(b).all(axis=1)]
        if not len(b):
            continue
        result[name] = np.array([np.sqrt(((b - row) ** 2).sum(axis=1)).mean() for row in a])
    return result


def adjusted(p):
    """The p values of Benjamini and Hochberg, for many metrics at once."""
    p = np.asarray(p)
    order = np.argsort(p)[::-1]
    q = np.minimum.accumulate(p[order] * len(p) / np.arange(len(p), 0, -1))
    return q[np.argsort(order)]


# ---------------------------------------------------------------- Bach Doodle
def to_score(sequence):
    tracks = {}
    for n in sequence["notes"]:
        start, end = (int(n.get(k, 0)) * STEP for k in ("quantizedStartStep", "quantizedEndStep"))
        tracks.setdefault(n.get("instrument", 0), TrackData()).notes.append(NoteEvent(start, end, n["pitch"]))
    for t in tracks.values():
        t.notes.sort(key=lambda n: (n.start, n.pitch))
    return ScoreData(4 * STEP, [tracks[k] for k in sorted(tracks)], time_signatures=[(0, 4, 4)])


def parallels(score):
    """Parallel fifths and octaves, the errors that the paper of the dataset counts. It checks the data."""
    voices = np.full((len(score.tracks), 16 * BARS), -1)
    for v, t in zip(voices, score.tracks):
        for n in t.notes:
            v[n.start // STEP:n.end // STEP] = n.pitch
    count = 0
    for i, a in enumerate(voices):
        for b in voices[i + 1:]:
            both = (a >= 0) & (b >= 0)
            moves = both[1:] & both[:-1] & (a[1:] != a[:-1]) & (b[1:] != b[:-1])
            interval = np.abs(a - b) % 12
            count += int((moves & (interval[1:] == interval[:-1]) & np.isin(interval[1:], (0, 7))).sum())
    return count


def read_pairs(file):
    """One pair of each session: a poor and a good harmony of the same melody."""
    result = []
    with gzip.open(file, "rt") as lines:
        for line in lines:
            i = line.index('"feedback"')
            given = line[i:line.index("]", i)]
            if '"0"' not in given or '"2"' not in given:
                continue
            session = json.loads(line)
            seen = {}
            for vote, melody, output in zip(*(session[k] for k in ("feedback", "input_sequence", "output_sequence"))):
                if vote in ("0", "2") and output.get("notes") and output.get("totalQuantizedSteps") == str(16 * BARS):
                    key = tuple((n["pitch"], n.get("quantizedStartStep"), n["quantizedEndStep"])
                                for n in melody.get("notes", []))
                    seen.setdefault(key, {}).setdefault(vote, output)
            pair = next((v for v in seen.values() if len(v) == 2), None)
            if pair:
                scores = [to_score(pair[v]) for v in "02"]
                if all(len(s.tracks) == 4 for s in scores):
                    result.append([(describe(s), parallels(s)) for s in scores])
    return result


def doodle(files, pool):
    bach = [e for piece in pool.map(excerpts, bach_files(), chunksize=8) for e in piece]
    reference = list(pool.map(describe, bach, chunksize=50))
    pairs = [p for found in pool.map(read_pairs, files) for p in found]
    pairs = [p for p in pairs if p[0][0]["digest"] != p[1][0]["digest"]]
    print(f"{len(pairs)} pairs of different harmonies, {len(reference)} fragments of Bach\n")
    poor, good = (distances([p[i][0] for p in pairs], reference) for i in (0, 1))
    rows = {name: poor[name] - good[name] for name in poor}
    rows["copied_notes"] = -rows["copied_notes"]  # here, more is closer. Two bars rarely have 12 notes in a voice
    rows["(parallels)"] = np.array([p[0][1] - p[1][1] for p in pairs], dtype=float)
    table = {}
    for name, d in rows.items():
        d = d[np.isfinite(d)]
        d = np.where(np.abs(d) < 1e-12, 0, d)
        moved = d[d != 0]
        if len(moved):
            won = (np.sign(d) + 1) / 2  # a draw is half a win
            p = stats.binomtest(int((moved > 0).sum()), len(moved)).pvalue
            table[name] = won.mean(), 1.96 * won.std() / np.sqrt(len(d)), len(d), len(moved) / len(d), p
    q = adjusted([row[-1] for row in table.values()])
    print(f"{'metric':25} {'closer = good':>13} {'95%':>7} {'pairs':>6} {'differ':>7} {'p (BH)':>9}")
    for (name, (wins, margin, n, differ, _)), p in zip(table.items(), q):
        print(f"{name:25} {wins:13.3f} {margin:7.3f} {n:6} {differ:7.1%} {p:9.2g}")

    # all the metrics together, with other sessions than the ones that chose the weights
    x = np.stack([rows[n] for n in table if n != "(parallels)" and np.isfinite(rows[n]).mean() > 0.95], axis=1)
    x = x[np.isfinite(x).all(axis=1)]
    x = x / np.maximum(x.std(axis=0), 1e-12)
    fold = np.random.RandomState(0).permutation(len(x)) % 10
    right = np.concatenate([(x[fold == f] @ logistic(x[fold != f]) > 0) for f in range(10)])
    print(f"\nAll together, 10 folds: {right.mean():.3f} +- {0.98 / np.sqrt(len(x)):.3f} ({len(x)} pairs)\n")

    # what evaluate says of the poor ones and of the good ones
    groups = np.array_split(np.random.RandomState(0).permutation(len(pairs)), max(1, len(pairs) // 1000))
    sample = [reference[i] for i in np.random.RandomState(1).permutation(len(reference))[:1000]]
    print(f"OA of the poor and of the good ones, mean of {len(groups)} groups of about {len(groups[0])} pairs")
    for name in NAMES:
        if name != "copied_notes":
            oa = np.array([[overlap([pairs[i][k][0] for i in g], sample, name) for k in (0, 1)] for g in groups])
            print(f"{name:25} {oa[:, 0].mean():.3f} {oa[:, 1].mean():.3f}  "
                  f"the good ones win {(oa[:, 1] > oa[:, 0]).sum()} of {len(groups)}")


def overlap(pieces, reference, name):
    """The OA of ``evaluate``, without its intervals, which take long."""
    a, b = (np.array([np.atleast_1d(p["features"][name]) for p in s]) for s in (pieces, reference))
    a, b = (x[np.isfinite(x).all(axis=1)] for x in (a, b))
    return _Overlap(a, b)(np.ones(len(a)), np.ones(len(b)))[0]


def logistic(x, penalty=1.0):
    """Weights without intercept, since each pair could be in the other order."""
    w = np.zeros(x.shape[1])
    for _ in range(20):
        p = 1 / (1 + np.exp(-x @ w))
        gradient = x.T @ (1 - p) - penalty * w
        hessian = (x * (p * (1 - p))[:, None]).T @ x + penalty * np.eye(len(w))
        w += np.linalg.solve(hessian, gradient)
    return w


# ---------------------------------------------------------------- JS Fake Chorales
class _Numbers(pickle.Unpickler):
    """The file only has dictionaries and numbers, so nothing else is allowed."""

    def find_class(self, module, name):
        if (module, name) == ("numpy", "dtype"):
            return np.dtype
        if module.endswith("multiarray") and name == "scalar":
            return np.float64(0).__reduce__()[0]
        raise pickle.UnpicklingError(f"{module}.{name} is not allowed")


def chorales(folder, pool):
    folder = Path(folder)
    with open(folder / "metadata" / "js-fakes-dataset.pkl", "rb") as f:
        votes = _Numbers(f).load()
    names = sorted(votes)
    total = np.array([votes[n]["total"]["responses"] for n in names])
    bach = total - np.array([votes[n]["total"]["correct"] for n in names])
    share = bach.sum() / total.sum()
    # if listeners do not agree on which ones are better, no metric can predict it
    chi2 = ((bach - total * share) ** 2 / (total * share * (1 - share))).sum()
    print(f"{int(total.sum())} answers, {share:.1%} say Bach. Do some chorales convince more than others? "
          f"chi2 = {chi2:.0f} with {len(names) - 1} degrees, p = {stats.chi2.sf(chi2, len(names) - 1):.2f}\n")
    pieces = list(pool.map(describe, [str(folder / n) for n in names], chunksize=8))
    reference = list(pool.map(describe, bach_files(), chunksize=8))
    rows = {}
    for name, d in distances(pieces, reference).items():
        d = d if name == "copied_notes" else -d
        ok = np.isfinite(d) & (total >= 4)
        if np.ptp(d[ok]) > 1e-12:
            rows[name] = stats.spearmanr(d[ok], (bach / total)[ok])
    print(f"{'metric':25} {'Spearman':>8} {'p (BH)':>7}")
    for (name, r), q in zip(rows.items(), adjusted([r.pvalue for r in rows.values()])):
        print(f"{name:25} {r.statistic:+8.3f} {q:7.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", choices=["doodle", "chorales"])
    parser.add_argument("paths", nargs="+")
    args = parser.parse_args()
    with ProcessPoolExecutor() as pool:
        if args.data == "doodle":
            doodle(args.paths, pool)
        else:
            chorales(args.paths[0], pool)


if __name__ == "__main__":
    main()
