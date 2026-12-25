"""Evaluates ``Musa.segment`` and ``Musa.harmony`` on the BPS-FH dataset.

    pip install -e .[datasets] mir_eval
    python scripts/evaluate_bps_fh.py path/to/BPS_FH_Dataset

Each piece of the dataset is a directory (1 to 32) with the MIDI file, the
notes and the annotations of the movement.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List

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


BASELINE_SEGMENTS = {"section": 4, "phrase": 14, "motif": 46}  # as in the paper


def intervals(beats):
    return np.array(list(zip(beats, beats[1:])), dtype=int).reshape(-1, 2)


def f1(reference, estimated, window, trim=False):
    if not len(reference) or not len(estimated):
        return 0.0
    return mir_eval.segment.detection(reference, estimated, window=window, trim=trim)[2]


def bar_length(piece: int) -> float:
    """In quarter notes, the unit of BPS-FH in every movement, also in the ones in x/8."""
    beats, unit = map(int, BPSFH.TIME_SIGS[str(piece)].split("/"))
    return beats * 4 / unit


def load_sonata(root: Path, piece: int) -> musicaiz.Musa:
    """The notes of the dataset, with one bar before the first complete one for the pickup.

    The MIDI files of the dataset are not used: they write a quarter note as one beat also in x/8
    movements, and most of them are one beat or more away from the bars and the annotations.
    """
    beats, unit = map(int, BPSFH.TIME_SIGS[str(piece)].split("/"))
    pickup = bar_length(piece)  # onsets are negative in the pickup bar
    track = TrackData()
    notes = pd.read_csv(root / str(piece) / "notes.csv", header=None)
    for onset, pitch, _, duration, *_ in notes.itertuples(index=False):
        start, end = round((onset + pickup) * RESOLUTION), round((onset + pickup + duration) * RESOLUTION)
        if end > start:
            track.notes.append(NoteEvent(start, end, int(pitch), 80))
    track.notes.sort(key=lambda n: (n.start, n.pitch))
    return musicaiz.Musa.from_score(ScoreData(RESOLUTION, [track], [(0, 120)], [(0, beats, unit)]))


def load_boundaries(root: Path, piece: int, name: str) -> List[int]:
    """Beats of ``load_sonata`` where the annotated segments start, without the first one."""
    unit = int(BPSFH.TIME_SIGS[str(piece)].split("/")[1])
    starts = BPSFH(str(root) + "/").parse_anns(name)[str(piece)].iloc[:, 0].to_numpy(dtype=float)
    # the first segment starts with the first note, but each movement counts from a different place
    first = pd.read_csv(root / str(piece) / "notes.csv", header=None)[0].min() + bar_length(piece)
    return sorted({int((start - starts[0] + first) * unit / 4 + 1e-6) for start in starts[1:]})


def evaluate_segments(root: Path, piece: int):
    """F1 of G-PELT and of segments of the same length, per level and measure.

    ``paper`` repeats the published evaluation, with the MIDI files of the dataset: the
    tolerance is doubled in x/4 movements, since it is in eighth notes and the
    boundaries are in quarter notes, the first two annotated segments are left out, and
    the end of the piece counts as a boundary. ``inner`` uses the notes of the dataset, the
    exact tolerance and every boundary but the start and the end of the piece.
    """
    beats, unit = map(int, BPSFH.TIME_SIGS[str(piece)].split("/"))

    def segments(musa, level, args):
        parts, length = BASELINE_SEGMENTS[level], musa.beats[-1].global_idx
        note_beats = [n.beat_idx for n in musa.notes]
        ends = [note_beats[min(i, len(note_beats) - 1)] for i in detect_boundaries(musa, args)]
        return {
            "G-PELT": list(dict.fromkeys(ends)), "equal parts": [int(i * length / parts) for i in range(parts + 1)],
        }

    midi, musa = musicaiz.load(root / str(piece) / f"{piece}.mid"), load_sonata(root, piece)
    length = musa.beats[-1].global_idx
    result = {}
    for (level, args), name in zip(SEGMENT_LEVELS.items(), ("high", "mid", "low")):
        annotated = BPSFH(str(root) + "/").parse_anns(name)[str(piece)].iloc[:, :2].to_numpy(dtype=float).astype(int)
        inner = intervals(sorted({0, *load_boundaries(root, piece, name), length}))
        published, exact = segments(midi, level, args), segments(musa, level, args)
        for method in exact:
            paper = intervals(published[method])[1 if method == "equal parts" else 0:]
            whole = intervals(sorted({0, *exact[method], length}))
            result[level, method] = [
                f1(annotated[2:], paper, 2 if unit == 4 else 1), f1(annotated[2:], paper, beats * 8 / unit),
                f1(inner, whole, 1, trim=True), f1(inner, whole, beats, trim=True),
            ]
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
    pickup = bar_length(piece)
    musa = load_sonata(root, piece)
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
        for frame in range(int((start + pickup) * RESOLUTION // FRAME), int((end + pickup) * RESOLUTION // FRAME)):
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
    print(f"  {'':20} {'paper 1 beat':>13} {'paper 1 bar':>13} {'inner 1 beat':>13} {'inner 1 bar':>13}")
    for level, method in segments[0]:
        means = np.mean([s[level, method] for s in segments], axis=0)
        print(f"  {level:8} {method:11}", *(f"{m:13.3f}" for m in means))
    print(f"Harmony, mean accuracy of {len(HARMONY_TEST)} test pieces")
    for name, value in zip(HARMONY_METRICS, np.mean(harmony, axis=0)):
        print(f"  {name:10} {value:.3f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
