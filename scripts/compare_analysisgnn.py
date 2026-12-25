"""Compares musicaiz with AnalysisGNN in the pieces of the Distant Listening Corpus that AnalysisGNN kept for its test.

    git clone https://github.com/johentsch/dilemmadata
    pip install -e . mir_eval pandas
    python scripts/compare_analysisgnn.py path/to/dilemmadata

The predictions of AnalysisGNN are in benchmarks/dlc/analysisgnn.npz, written by ``predict_analysisgnn.py``.
Both systems get the same notes, and the harmony is measured over time against the labels of the corpus. The key is only
its tonic, since the labels that AnalysisGNN was trained with do not have the mode.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

import mir_eval
import numpy as np
import pandas as pd

import musicaiz
from musicaiz.io import NoteEvent, ScoreData, TrackData

PREDICTIONS = Path(__file__).parent.parent / "benchmarks" / "dlc" / "analysisgnn.npz"
# first movements of Beethoven that are also in BPS-FH, which trained the segmentation of musicaiz
SEEN = {f"beethoven_piano_sonatas_{name}" for name in ("08-1", "09-1", "19-1", "21-1")}
RESOLUTION = 480
FRAMES = 8  # per quarter note
QUALITIES = {
    "major triad": "M", "minor triad": "m", "diminished triad": "d", "augmented triad": "a",
    "minor seventh chord": "m7", "major seventh chord": "M7", "dominant seventh chord": "D7",
    "incomplete dominant-seventh chord": "D7", "diminished seventh chord": "d7",
    "half-diminished seventh chord": "h7",
}
METRICS = ("key", "root", "quality", "inversion", "chord", "all at once")
SYSTEMS = ("musicaiz", "AnalysisGNN")


def pitch_class(name) -> int:
    if not isinstance(name, str) or name in ("None", "nan"):
        return -1
    natural = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[name[0].upper()]
    return (natural + name.count("#") - name[1:].count("b") - name.count("-")) % 12


def simple_quality(name) -> str:
    return QUALITIES.get(name, "a6" if "sixth" in str(name) else str(name))


def same_names(root: int, quality: str, inversion: int):
    """The chord with the names of musicaiz, which calls the augmented sixths by their lowest note. The corpus calls
    the French one by its second degree, and the others by the raised fourth."""
    if "sixth" not in quality:
        return root, simple_quality(quality), inversion
    return (root + (6 if "French" in quality else 2)) % 12, "a6", 0


def notes_file(root: Path, name: str) -> Path:
    folders = [f for f in (root / "pitch_arrays" / "DLC").iterdir() if f.is_dir() and name.startswith(f.name + "_")]
    folder = max(folders, key=lambda f: len(f.name))
    return folder / f"{name[len(folder.name) + 1:]}.tsv"


def read_notes(path: Path) -> pd.DataFrame:
    """One row per note, with ``onset`` and ``length`` in quarter notes from the first note."""
    notes = pd.read_csv(path, sep="\t", low_memory=False)
    notes = notes[notes.tpc.notna()].reset_index(drop=True)
    onset = np.array([float(Fraction(str(x))) for x in notes.quarterbeats_playthrough])
    notes["onset"] = onset - onset.min()
    notes["length"] = [4 * float(Fraction(str(x))) for x in notes.duration]
    return notes


def to_musa(notes: pd.DataFrame):
    """The piece, and the quarter notes of silence that complete its pickup bar."""
    bars = notes.mn_playthrough.astype(str).to_numpy()
    starts = [0, *(np.flatnonzero(bars[1:] != bars[:-1]) + 1)]
    onset, beats, unit = notes.onset.to_numpy(), notes.ts_beats.astype(int), notes.ts_beat_type.astype(int)
    first = beats[0] * 4 / unit[0]
    pickup = (first - onset[starts[1]] % first) % first if len(starts) > 1 else 0
    track = TrackData()
    for start, length, pitch in zip(onset, notes.length, notes.pitch):
        start, end = round((start + pickup) * RESOLUTION), round((start + pickup + length) * RESOLUTION)
        if end > start:
            track.notes.append(NoteEvent(start, end, int(pitch), 80))
    track.notes.sort(key=lambda n: (n.start, n.pitch))
    signatures = [(0, beats[0], unit[0])]
    for i in starts:
        if (beats[i], unit[i]) != signatures[-1][1:]:
            signatures.append((round((onset[i] + pickup) * RESOLUTION), beats[i], unit[i]))
    signatures = [tuple(int(x) for x in s) for s in signatures]
    return musicaiz.Musa.from_score(ScoreData(RESOLUTION, [track], [(0, 120)], signatures)), pickup


def boundary_f1(reference, found, window) -> float:
    if not len(reference) or not len(found):
        return 0.0
    hits = len(mir_eval.util.match_events(np.array(reference, float), np.array(found, float), window))
    return 2 * hits / (len(reference) + len(found))


def score_piece(job):
    """Accuracy of each system over time, and the F1 of its phrases with a tolerance of 1 beat and 1 bar."""
    root, name, gnn, qualities, method = job
    notes = read_notes(notes_file(root, name))
    musa, pickup = to_musa(notes)
    frames = (notes.onset * FRAMES).round().astype(int).to_numpy()
    if gnn.shape[1] != len(notes):
        raise ValueError(f"The predictions of {name} are of another version of the corpus")

    # the label of an onset lasts until the next onset
    onsets = np.unique(frames)
    end = int(round((notes.onset + notes.length).max() * FRAMES))
    following = dict(zip(onsets, [*onsets[1:], end]))
    labelled = notes[
        notes.valid_chord_label.astype(bool) & notes.a_quality.notna() & notes.a_root.notna() & notes.a_localKey.notna()
    ]
    annotated, predicted = {}, {system: {} for system in SYSTEMS}
    votes = pd.DataFrame(gnn[:4].T).groupby(frames).agg(lambda x: x.mode().iloc[0])
    for index, row in labelled.groupby(frames[labelled.index]).head(1).iterrows():
        frame = frames[index]
        inversion = int(row.a_inversion) if row.a_inversion <= 3 else 0
        label = pitch_class(row.a_localKey), *same_names(pitch_class(row.a_root), row.a_quality, inversion)
        tonic, chord_root, quality, inversion = votes.loc[frame]
        for f in range(frame, following[frame]):
            annotated[f] = label
            predicted["AnalysisGNN"][f] = tonic, *same_names(chord_root, qualities[quality], inversion)
    for c in musa.harmony(method):
        augmented = c.degree.startswith("Ger6")
        label = pitch_class(c.tonic), c.root, "a6" if augmented else c.quality, 0 if augmented else c.inversion
        start, stop = ((tick / RESOLUTION - pickup) * FRAMES for tick in (c.start_tick, c.end_tick))
        predicted["musicaiz"].update(dict.fromkeys(range(round(start), round(stop)), label))

    frames = [f for f in annotated if f in predicted["musicaiz"]]
    pairs = {s: [(p.get(f), annotated[f]) for f in frames] for s, p in predicted.items()}
    harmony = [
        np.mean([(*(x == y for x, y in zip(p, a)), p[1:] == a[1:], p == a) for p, a in pairs[s]], axis=0)
        for s in SYSTEMS
    ]

    # each system against what it finds: musicaiz the starts of the phrases, and AnalysisGNN their ends
    last = notes.onset.max()

    def inner(times):
        return sorted({float(t) for t in times if 1e-6 < t < last - 1e-6})

    marks = notes.phraseend.fillna("").astype(str)
    starts, ends = (inner(notes.onset[marks.str.contains(m, regex=False)]) for m in "{}")
    bar = float((notes.ts_beats * 4 / notes.ts_beat_type).mode()[0])
    found = {
        "musicaiz": (starts, inner(p.start_tick / RESOLUTION - pickup for p in musa.segment().phrases)),
        "AnalysisGNN": (ends, inner(notes.onset[gnn[4] == 1])),
    }
    windows = 4 / int(notes.ts_beat_type[0]), bar
    phrases = [[boundary_f1(*found[s], w) for w in windows] for s in SYSTEMS] if starts else None
    return notes_file(root, name).parent.name, harmony, phrases


def interval(differences, corpora, repetitions=4000):
    """95% bootstrap interval of the mean, choosing collections and then pieces of each one."""
    random = np.random.default_rng(0)
    groups = [differences[corpora == c] for c in np.unique(corpora)]
    means = [
        np.concatenate([random.choice(groups[g], len(groups[g])) for g in random.integers(0, len(groups), len(groups))]
                       ).mean() for _ in range(repetitions)
    ]
    return np.percentile(means, [2.5, 97.5])


def report(title, names, values, corpora):
    """``values`` has the shape (pieces, systems, metrics)."""
    print(f"{title}, mean of {len(values)} pieces of {len(set(corpora))} collections")
    print(f"  {'':12}" + "".join(f"{s:>13}" for s in SYSTEMS) + "   difference, 95% interval")
    for i, name in enumerate(names):
        difference = values[:, 0, i] - values[:, 1, i]
        low, high = interval(difference, corpora)
        print(f"  {name:12}" + "".join(f"{v:13.3f}" for v in values[:, :, i].mean(axis=0))
              + f"   {difference.mean():+.3f} [{low:+.3f}, {high:+.3f}]")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dilemmadata", type=Path)
    parser.add_argument("--predictions", type=Path, default=PREDICTIONS)
    parser.add_argument("--method", default="learned", help="the one of harmony(): learned, noncommercial or rules")
    args = parser.parse_args()
    with np.load(args.predictions) as data:
        qualities = [str(q) for q in data["qualities"]]
        jobs = [
            (args.dilemmadata, n, data[n], qualities, args.method)
            for n in data.files if n != "qualities" and n not in SEEN
        ]
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(score_piece, jobs))
    corpora = np.array([r[0] for r in results])
    report("Harmony", METRICS, np.array([r[1] for r in results]), corpora)
    annotated = np.array([r[2] is not None for r in results])
    report("F1 of the phrases", ("1 beat", "1 bar"), np.array([r[2] for r in results if r[2]]), corpora[annotated])


if __name__ == "__main__":
    main()
