"""Learns how much each measure of `difficulty()` counts, and checks it with other composers.

The data are the scores of PDMX (Long et al., 2024) for one instrument, which are in the public domain and have the level that
MuseScore gives them: beginner, intermediate or advanced.

    curl -L -o PDMX.tar.gz https://huggingface.co/datasets/openmusic/pdmx/resolve/main/PDMX.tar.gz
    pip install scipy
    python scripts/train_difficulty.py PDMX.tar.gz

It prints the numbers of musicaiz/features/difficulty.py, and with --write it changes them. It takes 3 minutes.
"""

import argparse
import csv
import hashlib
import io
import json
import random
import re
import tarfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr

from musicaiz.features import difficulty

MAX_EASY = 7000  # pieces of the first level
STRENGTH = 0.002
# collections that teachers use in this order, or that are known to be difficult, to look for in the titles
COLLECTIONS = {
    "Piano": {
        "Beyer": r"beyer", "Burgmüller, op. 100": r"op\W*100\b.*burgm|burgm.*op\W*100\b", "Lemoine, op. 37": r"lemoine.*37",
        "Czerny, op. 299": r"czerny.*299|299.*czerny", "Czerny, op. 740": r"finger dexterity|czerny.*740",
        "Chopin, studies": r"chopin.*[eé]tude|[eé]tude.*chopin", "Liszt": r"liszt",
    },
    "Violin": {
        "Wohlfahrt, op. 45": r"wohlfa", "Kreutzer, 42 studies": r"kreutzer 42", "Bach, sonatas and partitas": r"bwv ?100[1-6]",
        "Paganini, caprices": r"paganini.*capr|capr.*paganini",
    },
}


def group(row: dict) -> int:
    """From 0 to 9. All the pieces of a composer are in the same group."""
    composer = re.sub(r"[^a-z]", "", row["composer_name"].lower())
    if len(composer) <= 4 or composer in ("traditional", "unknown", "anonymous"):
        composer = re.sub(r"\W", "", row["title"].lower())[:14]
    return int(hashlib.md5(composer.encode()).hexdigest(), 16) % 10


def collection(row: dict):
    """Instrument and name of the collection of a piece."""
    title = f"{row['title']} {row['composer_name']}".lower()
    violin = row["tracks"] in ("40", "41")  # some studies are written for viola
    for instrument, names in COLLECTIONS.items():
        if row["n_tracks"] == "1" and (violin if instrument == "Violin" else row["tracks"] == "0"):
            for name, words in names.items():
                if re.search(words, title):
                    return instrument, name
    return None


def choose(table) -> dict:
    csv.field_size_limit(10 ** 9)
    levels = {"1": [], "2": [], "3": []}
    known = {}
    for row in csv.DictReader(io.StringIO(table.read().decode())):
        if row["subset:deduplicated"] != "True" or int(row["n_notes"] or 0) < 50:
            continue
        found = collection(row)
        if found:
            known[row["path"][2:]] = (0, group(row), found)
        if row["complexity"] in levels:
            levels[row["complexity"]].append((row["path"][2:], int(row["complexity"]), group(row), found))
    random.Random(0).shuffle(levels["1"])
    return {**known, **{path: rest for path, *rest in levels["1"][:MAX_EASY] + levels["2"] + levels["3"]}}


def measure(job):
    level, part, found_in, text = job
    piece = json.loads(text)
    resolution = piece["resolution"]
    tracks = [t for t in piece["tracks"] if not t["is_drum"]]
    if len(tracks) != 1:
        return None
    notes = np.array([(n["time"], n["pitch"]) for n in tracks[0]["notes"] if not n["is_grace"]], dtype=float).reshape(-1, 2)
    if len(notes) < 30:
        return None
    tempos = sorted((t["time"] / resolution, max(t["qpm"], 10)) for t in piece["tempos"]) or [(0, 120)]
    where, qpm = np.array(tempos).T
    where[0] = 0
    until = np.concatenate([[0], np.cumsum(np.diff(where) * 60 / qpm[:-1])])
    start = notes[:, 0] / resolution
    i = np.searchsorted(where, start, side="right") - 1
    keyboard = tracks[0]["program"] < 24
    found = difficulty.measure_part(start, until[i] + (start - where[i]) * 60 / qpm[i], notes[:, 1].astype(int), keyboard)
    return found and (level, part, keyboard, found, found_in)


def fit(values: np.ndarray, levels: np.ndarray):
    """Weights that can only add, and the two limits. Each level counts the same."""
    weight = 1 / np.bincount(levels, minlength=4)[levels]
    weight /= weight.sum()

    def loss(p):
        rates, limits = np.exp(p[:-2]), (p[-2], p[-2] + np.exp(p[-1]))
        total, slope = STRENGTH * (rates ** 2).sum(), np.zeros_like(p)
        slope[:-2] = 2 * STRENGTH * rates ** 2
        for k, limit in enumerate(limits):
            x = np.clip(values @ rates - limit, -500, 500)
            higher = levels > k + 1
            total += (weight * (np.logaddexp(0, x) - higher * x)).sum()
            error = weight * (1 / (1 + np.exp(-x)) - higher)
            slope[:-2] += rates * (values.T @ error)
            slope[-2] -= error.sum()
            slope[-1] -= error.sum() * np.exp(p[-1]) * k
        return total, slope

    p = minimize(loss, np.concatenate([np.zeros(values.shape[1]), [2.0, 1.0]]), jac=True, method="L-BFGS-B").x
    return np.exp(p[:-2]), (p[-2], p[-2] + np.exp(p[-1]))


def report(name: str, scores: np.ndarray, levels: np.ndarray, limits):
    ours = 1 + (scores >= limits[0]).astype(int) + (scores >= limits[1])
    each = [np.mean(ours[levels == k] == k) for k in (1, 2, 3)]
    print(f"| {name} | {len(levels)} | {np.mean(each):.1%} | " + " | ".join(f"{x:.1%}" for x in each)
          + f" | {np.mean(abs(ours - levels) <= 1):.1%} | {spearmanr(scores, levels)[0]:.3f} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()

    def pieces():
        chosen = {}
        with tarfile.open(args.file, "r|gz") as tar:
            for member in tar:
                name = member.name.split("PDMX/", 1)[-1]
                if name == "PDMX.csv":
                    chosen = choose(tar.extractfile(member))
                elif name in chosen:
                    yield (*chosen[name], tar.extractfile(member).read())

    with Pool() as pool:
        measured = [r for r in pool.imap(measure, pieces(), chunksize=20) if r]
    rows = [r for r in measured if r[0]]
    levels, parts, keyboard = (np.array([r[i] for r in rows]) for i in range(3))
    names = list(rows[0][3])
    values = np.array([[r[3][n] for n in names] for r in rows])
    train = (parts < 6) & keyboard
    easy, hard = np.percentile(values[train], [10, 97], axis=0)
    weights, limits = fit(np.clip((values[train] - easy) / (hard - easy), 0, 1), levels[train])
    scale = 100 / weights.sum()
    written = {
        n: (round(float(a), 3), round(float(b), 3), round(float(w * scale), 1)) for n, a, b, w in zip(names, easy, hard, weights)
    }
    lines = "".join(f'    "{n}": {v},\n' for n, v in written.items())
    text = f"MEASURES = {{\n{lines}}}\nLIMITS = ({limits[0] * scale:.1f}, {limits[1] * scale:.1f})"
    print(text)
    if args.write:
        file = Path(difficulty.__file__)
        file.write_text(re.sub(r"MEASURES = \{\n.*?\}\nLIMITS = \(.*?\)", lambda _: text, file.read_text(), flags=re.S))
    difficulty.MEASURES = written
    limits = [round(x * scale, 1) for x in limits]
    scores = np.array([sum(difficulty.rate(r[3], r[2]).values()) for r in rows])
    new = parts >= 6
    two = values[:, names.index("second hand")] > 0
    print("\n| | Pieces | Mean of the 3 levels | Beginner | Intermediate | Advanced | At one level at most | Spearman |")
    print("|---|---|---|---|---|---|---|---|")
    report("New composers", scores[new & keyboard], levels[new & keyboard], limits)
    report("New composers, two hands", scores[new & keyboard & two], levels[new & keyboard & two], limits)
    report("Composers of the training", scores[train], levels[train], limits)
    report("Other instruments", scores[~keyboard], levels[~keyboard], limits)
    for name in ("speed", "range"):
        column = values[:, names.index(name)]
        cuts = [np.mean([np.median(column[train & (levels == k)]) for k in (a, a + 1)]) for a in (1, 2)]
        report(f"Only the {name}", column[new & keyboard], levels[new & keyboard], cuts)

    print("\n| Collection | Instrument | Pieces | Lowest | Median | Highest |\n|---|---|---|---|---|---|")
    for instrument, names in COLLECTIONS.items():
        for name in names:
            found = [sum(difficulty.rate(r[3], r[2]).values()) for r in measured if r[4] == (instrument, name)]
            print(f"| {name} | {instrument} | {len(found)} | {min(found):.0f} | {np.median(found):.0f} | {max(found):.0f} |")


if __name__ == "__main__":
    main()
