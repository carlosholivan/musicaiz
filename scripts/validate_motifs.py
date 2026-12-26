"""Compares `motifs()` with the motifs of the first movements of the 32 piano sonatas of Beethoven.

They are the annotations of Hsiao, Hung, Chen and Su (2023), BPS-Motif:

    git clone https://github.com/Wiilly07/Beethoven_motif
    python scripts/validate_motifs.py Beethoven_motif

The sonatas with an even number were used to choose how the function works, and the other ones only to measure it.
The measures are the ones of the task of repeated patterns of MIREX, as in `mir_eval.pattern`. It takes less than a minute.
"""

import argparse
import csv
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import musicaiz
from musicaiz.io import NoteEvent, ScoreData, TrackData

RESOLUTION = 480
COLUMNS = ["Establishment, P", "R", "F1", "Occurrence, P", "R", "F1", "Three layers, P", "R", "F1"]


def rows(file: Path, names=None) -> list:
    with open(file, encoding="utf-8-sig") as f:
        return [r for r in (csv.DictReader(f) if names is None else csv.DictReader(f, names))]


def f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if p + r else 0.0


def measure(reference: list, found: list, same: float = 0.75) -> list:
    """Each motif is a list of occurrences, and each occurrence a set of (start, pitch)."""
    if not found:
        return [0.0] * 9
    shape = len(reference), len(found)
    best, precision, recall, layers = (np.zeros(shape) for _ in range(4))
    for i, theirs in enumerate(reference):
        for j, ours in enumerate(found):
            shared = np.array([[len(a & b) for b in ours] for a in theirs])
            sizes = np.array([len(a) for a in theirs])[:, None], np.array([len(b) for b in ours])[None]
            likeness = shared / np.maximum(*sizes)
            best[i, j], precision[i, j], recall[i, j] = likeness.max(), likeness.max(0).mean(), likeness.max(1).mean()
            each = 2 * shared / (sizes[0] + sizes[1])
            layers[i, j] = f1(each.max(0).mean(), each.max(1).mean())
    established = best >= same
    p = r = 0.0
    if established.any():
        p = np.where(established, precision, 0).max(0)[established.any(0)].mean()
        r = np.where(established, recall, 0).max(1)[established.any(1)].mean()
    result = []
    for p, r in ((best.max(0).mean(), best.max(1).mean()), (p, r), (layers.max(0).mean(), layers.max(1).mean())):
        result += [p, r, f1(p, r)]
    return result


def compare(job) -> list:
    folder, number = job
    notes = rows(folder / "csv_notes" / f"{number:02d}-1.csv")
    first = min(float(n["onset"]) for n in notes)

    def tick(quarters) -> int:
        return round((float(quarters) - first) * RESOLUTION)

    events = sorted({
        (tick(n["onset"]), tick(float(n["onset"]) + float(n["duration"])), int(float(n["midi_number"]))) for n in notes
    }, key=lambda e: (e[0], e[2]))
    beats, unit = map(int, next(
        r["TS"] for r in rows(folder / "pickup.csv") if int(r["no"]) == number).split("/"))
    piece = musicaiz.Musa.from_score(ScoreData(
        resolution=RESOLUTION, tempos=[(0, 120.0)], time_signatures=[(0, beats, unit)],
        tracks=[TrackData(notes=[NoteEvent(s, max(e, s + 1), p, 80) for s, e, p in events])],
    ))
    reference = defaultdict(list)
    for file in sorted((folder / "motif_notes" / f"{number:02d}").glob("*.csv")):
        found = rows(file, ["onset", "midi_number", "morphetic", "duration", "staff", "measure"])
        reference[file.stem.rsplit("-", 1)[0]].append({(tick(n["onset"]), int(float(n["midi_number"]))) for n in found})
    ours = [[{(n.start_ticks, n.pitch) for n in o.notes} for o in motif.occurrences] for motif in piece.motifs()]
    return measure(list(reference.values()), ours)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    with Pool() as pool:
        results = np.array(pool.map(compare, [(args.folder, n) for n in range(1, 33)]))
    print("| | " + " | ".join(COLUMNS) + " |\n|" + "---|" * (len(COLUMNS) + 1))
    for name, chosen in (("16 new sonatas", results[::2]), ("16 of the design", results[1::2]), ("All", results)):
        print(f"| {name} | " + " | ".join(f"{x:.3f}" for x in chosen.mean(0)) + " |")


if __name__ == "__main__":
    main()
