"""What each metric of ``musicaiz.evaluate`` notices, and which ones measure the same.

    pip install -e . music21
    python scripts/describe_metrics.py                        # the chorales of Bach of music21
    python scripts/describe_metrics.py path/to/POP909/*/???.mid   # or any other pieces

Half of the pieces are damaged in a single way and compared with the other half, for each damage and each share of notes
or bars. The first table has the OA of every metric with every damage. The floor is the result of real music, and the
column without damage shows how alike the two halves are.

The second table is the Spearman correlation between the metrics. ``evaluate`` only looks at the distances between
pieces, so those distances are what is compared: with a correlation of 1, two metrics put every pair of pieces in the same
order, and one of them would be enough.
"""

import argparse
import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import musicaiz
from musicaiz.evaluation import GROUPS, _compare, _compare_copies, _describe, _distances
from musicaiz.io import NoteEvent
from validate_evaluation import all_notes, chorales, pitches, rhythm, shuffle, silence, thin

LEVELS = (0.1, 0.3, 0.6)
PIECES = 354
METRICS = [name for members in GROUPS.values() for name in members]
GROUP = {name: group for group, members in GROUPS.items() for name in members}


def semitones(score, level, random):
    """Wrong notes that are close: a semitone up or down."""
    for note in all_notes(score):
        if random.random_sample() < level:
            note.pitch = int(np.clip(note.pitch + random.choice([-1, 1]), 0, 127))
            note.spelling = None


def lengths(score, level, random):
    """Cuts notes to a half, so the starts stay in their place."""
    for note in all_notes(score):
        if random.random_sample() < level:
            note.end = note.start + max(1, (note.end - note.start) // 2)


def loop(score, level, random):
    """A model that gets stuck: the last bars are copies of the bar before them."""
    bars = [bar[:2] for bar in score.bars()]
    usual = np.median([b - a for a, b in bars])
    first = max(1, round(len(bars) * (1 - level)))
    a, b = bars[first - 1]
    if b - a != usual or first == len(bars):
        return
    for track in score.tracks:
        source = [n for n in track.notes if a <= n.start < b]
        track.notes = [n for n in track.notes if n.start < b]
        for start, end in bars[first:]:
            for n in source:
                if start + n.start - a < end:
                    track.notes.append(NoteEvent(start + n.start - a, min(end, start + n.end - a), n.pitch, n.velocity))


def keys(score, level, random):
    """A model that forgets the key: from some point, everything is in another one."""
    bars = score.bars()
    first = bars[min(len(bars) - 1, round(len(bars) * (1 - level)))][0]
    shift = int(random.choice([-5, -4, -3, -2, -1, 1, 2, 3, 4, 5]))
    for note in all_notes(score):
        if note.start >= first:
            note.pitch = int(np.clip(note.pitch + shift, 0, 127))
            note.spelling = None


DAMAGES = {
    "pitches up to an octave away": pitches, "pitches a semitone away": semitones, "change of key": keys,
    "starts and lengths": rhythm, "shorter notes": lengths, "missing notes": thin, "empty bars": silence,
    "bars in another order": shuffle, "stuck in a loop": loop,
}


def describe(job):
    file, damage, level = job
    warnings.simplefilter("ignore")
    score = musicaiz.load(file).to_score()
    if damage:
        seed = [list(DAMAGES).index(damage), round(level * 100), *Path(file).name.encode()]
        DAMAGES[damage](score, level, np.random.RandomState(seed))
        for track in score.tracks:
            track.notes.sort(key=lambda n: n.start)
    result = _describe(musicaiz.Musa.from_score(score), METRICS)
    return result["features"], result["fragments"]


def overlap(generated, reference):
    """The OA of each metric, and for the copies the share of copied notes."""
    result = {}
    for name in METRICS:
        if name == "copied_notes":
            copies = _compare_copies(*([{"fragments": f} for _, f in s] for s in (generated, reference)))
            result[name] = copies.generated, copies.reference
        else:
            a, b = (np.array([np.atleast_1d(f[name]) for f, _ in s]) for s in (generated, reference))
            compared = _compare(name, GROUP[name], a, b, 0)
            result[name] = compared.oa, compared.oa_floor
    return result


def compare(job):
    return overlap(*job)


def ranks(x):
    order = np.argsort(x, kind="stable")
    result = np.empty(len(x))
    result[order] = np.arange(len(x))
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (np.bincount(inverse, result) / counts)[inverse]  # ties share their mean


def correlations(pieces):
    names = [n for n in METRICS if n != "copied_notes"]
    pairs = np.triu_indices(len(pieces), 1)
    rows = []
    for name in names:
        x = np.array([np.atleast_1d(f[name]) for f, _ in pieces])
        # a piece without the feature is as far as the mean of the others
        x = np.where(np.isfinite(x), x, np.nanmean(np.where(np.isfinite(x), x, np.nan), axis=0))
        rows.append(ranks(_distances(x, x)[pairs]))
    with np.errstate(invalid="ignore"):  # a metric that is equal in every piece has no correlation
        return names, np.corrcoef(rows)


def table(header, rows):
    print("| " + " | ".join(header) + " |\n" + "|---" * len(header) + "|")
    for row in rows:
        print("| " + " | ".join(row) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*")
    parser.add_argument("--pieces", type=int, default=PIECES)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    files = sorted(args.files) or chorales()
    if args.pieces and len(files) > args.pieces:
        files = [files[int(i)] for i in np.linspace(0, len(files) - 1, args.pieces)]
    half, reference = files[::2], files[1::2]
    cases = [("", 0.0), *((d, x) for d in DAMAGES for x in LEVELS)]
    with ProcessPoolExecutor() as pool:
        real = list(pool.map(describe, [(f, "", 0) for f in reference], chunksize=8))
        damaged = list(pool.map(describe, [(f, d, x) for d, x in cases for f in half], chunksize=8))
        n = len(half)
        sets = [damaged[i * n:(i + 1) * n] for i in range(len(cases))]
        results = dict(zip(cases, pool.map(compare, [(s, real) for s in sets])))
    names, matrix = correlations(sets[0] + real)

    print(f"{len(half)} pieces against {len(real)}. musicaiz {musicaiz.__version__}\n")
    for level in LEVELS:
        print(f"\nOA with {level:.0%} damaged (copied_notes: share of copied notes)\n")
        real_music = results["", 0.0]
        table(["Metric", "Floor", "No damage", *DAMAGES], [
            [name, *(f"{x:.2f}" for x in (*reversed(real_music[name]), *(results[d, level][name][0] for d in DAMAGES)))]
            for name in METRICS
        ])
    print("\nSpearman correlation of the distances\n")
    cells = np.where(np.isnan(matrix), "-", np.char.mod("%.2f", matrix))
    table(["", *map(str, range(1, len(names) + 1))], [
        [f"{i + 1} {name}", *cells[i, :i + 1], *[""] * (len(names) - i - 1)] for i, name in enumerate(names)
    ])
    if args.save:
        args.save.write_text(json.dumps({
            "pieces": [n, len(real)], "version": musicaiz.__version__, "names": names,
            "correlation": np.where(np.isnan(matrix), None, matrix).tolist(),
            "oa": [{"damage": d, "level": x, **{k: v for k, v in r.items()}} for (d, x), r in results.items()],
        }, indent=1))


if __name__ == "__main__":
    main()
