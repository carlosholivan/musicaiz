"""Evaluates ``Musa.segment`` and ``Musa.harmony`` on the BPS-FH dataset.

    pip install -e .[datasets] mir_eval
    python scripts/evaluate_bps_fh.py path/to/BPS_FH_Dataset

Each piece of the dataset is a directory (1 to 32) with the MIDI file, the
notes and the annotations of the movement.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mir_eval
import numpy as np
import pandas as pd

import musicaiz
from musicaiz.datasets import BPSFH
from musicaiz.features.structure import SEGMENT_LEVELS, detect_boundaries
from musicaiz.io import NoteEvent, ScoreData, TrackData

RESOLUTION = 480
FRAME = RESOLUTION // 8  # a 32nd note
PITCH_CLASSES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
SCALES = {False: [0, 2, 4, 5, 7, 9, 11], True: [0, 2, 3, 5, 7, 8, 11]}
TRIADS = {"D7": "M", "M7": "M", "m7": "m", "h7": "d", "d7": "d", "a6": "M"}
HARMONY_METRICS = ["key", "root", "triad", "quality", "inversion", "all"]
# The harmony parameters were tuned with the odd pieces, so only the even ones are a fair test
HARMONY_TEST = range(2, 33, 2)


def boundaries(annotations):
    # the first two rows are skipped, as in the evaluation of the paper
    return annotations.iloc[:, :2].to_numpy(dtype=float)[2:].astype(int)


def evaluate_segments(root: Path, piece: int):
    """F1 per level and tolerance."""
    musa = musicaiz.load(root / str(piece) / f"{piece}.mid")
    beats, unit = map(int, BPSFH.TIME_SIGS[str(piece)].split("/"))
    tolerances = {
        # The published evaluation measured the tolerance in eighth notes, but
        # the boundaries of x/4 pieces are in quarter notes
        "1 beat (paper)": 2 if unit == 4 else 1,
        "1 bar (paper)": beats * 8 / unit,
        "1 beat": 1,
        "1 bar": beats,
    }
    result = {}
    for (level, args), name in zip(SEGMENT_LEVELS.items(), ("high", "mid", "low")):
        reference = boundaries(BPSFH(str(root) + "/").parse_anns(name)[str(piece)])
        ends = detect_boundaries(musa, args)
        found = [musa.notes[min(i, len(musa.notes) - 1)].beat_idx for i in ends]
        found = list(dict.fromkeys(found))
        estimated = np.array(list(zip(found, found[1:])), dtype=int).reshape(-1, 2)
        for tolerance, window in tolerances.items():
            f1 = 0.0
            if len(estimated) and len(reference):
                f1 = mir_eval.segment.detection(reference, estimated, window=window)[2]
            result[level, tolerance] = f1
    return result


def degree_root(degree: str, quality: str, tonic: int, minor: bool) -> int:
    def offset(text, scale, natural_seventh=False):
        number = int(text[-1])
        if natural_seventh and number == 7 and len(text) == 1:
            return 10
        return scale[number - 1] + text.count("+") - text.count("-")

    if quality == "a6":
        return (tonic + 8) % 12
    if "/" in degree:
        chord, target = degree.split("/")
        return (tonic + offset(target, SCALES[minor], minor) + offset(chord, SCALES[False])) % 12
    return (tonic + offset(degree, SCALES[minor], minor and quality in ("D7", "M"))) % 12


def pitch_class(name: str) -> int:
    return PITCH_CLASSES[name[0].upper()] + name.count("+") + name.count("#") - name.count("-") - name[1:].count("b")


def evaluate_harmony(root: Path, piece: int):
    """Accuracy per 32nd note."""
    beats, unit = map(int, BPSFH.TIME_SIGS[str(piece)].split("/"))
    ticks = RESOLUTION * 4 // unit
    track = TrackData()
    notes = pd.read_csv(root / str(piece) / "notes.csv", header=None)
    for onset, pitch, _, duration, *_ in notes.itertuples(index=False):
        # onsets are negative in the pickup bar
        start, end = round((onset + beats) * ticks), round((onset + beats + duration) * ticks)
        if end > start:
            track.notes.append(NoteEvent(start, end, int(pitch), 80))
    track.notes.sort(key=lambda n: n.start)
    musa = musicaiz.Musa.from_score(ScoreData(RESOLUTION, [track], [(0, 120)], [(0, beats, unit)]))

    predicted, annotated = {}, {}
    for c in musa.harmony():
        key = pitch_class(c.tonic) % 12, c.key.endswith("minor")
        quality = "a6" if c.degree == "Ger6" else c.quality
        for frame in range(c.start_tick // FRAME, c.end_tick // FRAME):
            predicted[frame] = key, c.root, quality, c.inversion
    chords = pd.read_excel(root / str(piece) / "chords.xlsx", header=None)
    for start, end, key, degree, quality, inversion, _ in chords.itertuples(index=False):
        minor = key[0].islower()
        tonic = pitch_class(key) % 12
        label = (tonic, minor), degree_root(str(degree), quality, tonic, minor), quality, int(inversion)
        for frame in range(int((start + beats) * ticks // FRAME), int((end + beats) * ticks // FRAME)):
            annotated[frame] = label
    pairs = [(predicted[f], annotated[f]) for f in annotated if f in predicted]
    hits = [
        (
            p[0] == a[0], p[1] == a[1],
            p[1] == a[1] and TRIADS.get(p[2], p[2]) == TRIADS.get(a[2], a[2]),
            p[2] == a[2], p[3] == a[3], p == a,
        )
        for p, a in pairs
    ]
    return np.mean(hits, axis=0)


def main(root: Path):
    with ProcessPoolExecutor() as pool:
        segments = list(pool.map(evaluate_segments, [root] * 32, range(1, 33)))
        harmony = list(pool.map(evaluate_harmony, [root] * len(HARMONY_TEST), HARMONY_TEST))
    print("Segmentation, mean F1 of 32 pieces")
    for level, tolerance in segments[0]:
        print(f"  {level:8} {tolerance:15} {np.mean([s[level, tolerance] for s in segments]):.3f}")
    print(f"Harmony, mean accuracy of {len(HARMONY_TEST)} test pieces")
    for name, value in zip(HARMONY_METRICS, np.mean(harmony, axis=0)):
        print(f"  {name:10} {value:.3f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
