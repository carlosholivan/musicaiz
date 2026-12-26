"""Compares the repeats of MusicXML scores with music21, bar by bar as they are played, and the grace notes with partitura.

    pip install -e . partitura music21
    python scripts/check_repeats.py path/to/openscore/lieder path/to/asap-dataset --limit 100

Only the scores with some sign of repetition are used for the first check, and only their first part, which is enough to
know the order and much faster to read with music21. music21 does not know where a movement starts, so the files with
several ones are counted apart. ``--limit`` takes scores at regular steps, and 0 takes all of them.
"""

import argparse
import tempfile
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from musicaiz.io import read_score
from musicaiz.io.musicxml import load_tree, save_tree
from musicaiz.io.repeats import play_order


def music21_order(path):
    """The bars as music21 plays them, or None if it says that the signs are not right."""
    import music21

    root = load_tree(path)
    first = root.find("part")
    for part in root.findall("part")[1:]:
        root.remove(part)
    parts = root.find("part-list")
    for info in list(parts):
        if info.get("id") != first.get("id"):
            parts.remove(info)
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "part.musicxml"
        save_tree(root, file)
        part = music21.converter.parse(str(file), forceSource=True).parts[0]
    for i, measure in enumerate(part.getElementsByClass("Measure")):
        measure.editorial.position = i
    expander = music21.repeat.Expander(part)
    if not expander.isExpandable():
        return None
    return [m.editorial.position for m in expander.process().getElementsByClass("Measure")]


def compare_order(path):
    warnings.filterwarnings("ignore")
    score = read_score(path)
    if not score.repeats:
        return None
    ours = play_order(score.repeats, len(score.bar_lines) - 1)
    kinds = {m.kind for m in score.repeats}
    kind = "several movements" if "movement" in kinds else \
        "with D.C. or D.S." if kinds & {"dacapo", "dalsegno"} else "only repeats and endings"
    try:
        theirs = music21_order(path)
    except Exception:
        return path, kind, "error", len(ours), 0
    if theirs is None:
        return path, kind, "not expandable", len(ours), 0
    return path, kind, "same" if ours == theirs else "different", len(ours), len(theirs)


def compare_graces(path):
    import partitura

    warnings.filterwarnings("ignore")
    score = read_score(path)
    ours = Counter((round((g.tick - score.pickup) / score.resolution, 2), g.spelling[0], g.spelling[2])
                   for t in score.tracks for g in t.grace_notes if g.spelling)
    if not ours:
        return None
    theirs = Counter()
    try:
        parts = partitura.load_musicxml(str(path)).parts
    except Exception:
        return None
    for part in parts:
        quarter = part.quarter_map
        zero = quarter(part.first_point.t)
        for g in part.iter_all(partitura.score.GraceNote):
            theirs[(round(float(quarter(g.start.t) - zero), 2), g.step.upper(), g.octave)] += 1
    return path, ours == theirs, sum(ours.values()), sum((ours & theirs).values())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--show", action="store_true", help="write the scores that are different")
    args = parser.parse_args()
    files = [str(f) for folder in args.folders for f in sorted(folder.rglob("*"))
             if f.suffix in (".mxl", ".musicxml", ".xml")]
    files = files[::max(1, len(files) // args.limit)] if args.limit else files
    with ProcessPoolExecutor(args.workers) as pool:
        orders = [r for r in pool.map(compare_order, files) if r]
        graces = [r for r in pool.map(compare_graces, files) if r]
    print(f"{len(files)} scores, {len(orders)} with signs of repetition")
    for name in ("only repeats and endings", "with D.C. or D.S.", "several movements"):
        print(f"  {name}: {dict(Counter(r[2] for r in orders if r[1] == name))}")
    print(f"{len(graces)} with grace notes: {sum(r[1] for r in graces)} are equal to partitura, "
          f"and {sum(r[3] for r in graces)} of {sum(r[2] for r in graces)} grace notes")
    if args.show:
        for r in orders:
            if r[2] == "different":
                print(r)


if __name__ == "__main__":
    main()
