"""Checks that the metrics of ``musicaiz.evaluate`` notice music that was spoiled on purpose.

    pip install -e . music21
    python scripts/validate_evaluation.py

Half of the chorales of Bach that music21 includes are compared with the other half,
as they are and with more and more changes. A metric is valid if its OA without changes is
close to its floor, never increases more than the noise with the change that it should
notice, and ends at least 0.1 below the floor.
"""

import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

import musicaiz
from musicaiz.evaluation import GROUPS

LEVELS = (0.0, 0.1, 0.3, 0.6)
NOISE = 0.02


def pitches(score, level, random):
    """Moves notes up to an octave."""
    for note in all_notes(score):
        if random.random_sample() < level:
            note.pitch = int(np.clip(note.pitch + random.randint(-12, 13), 21, 108))
            note.spelling = None


def rhythm(score, level, random):
    """Moves notes up to a beat and changes their length."""
    last = score.end - score.resolution // 4
    for note in all_notes(score):
        if random.random_sample() < level:
            start = note.start + int(random.randint(-4, 5)) * score.resolution // 4
            note.start = min(max(0, start), last)
            note.end = note.start + int(random.choice([1, 2, 3, 6, 8])) * score.resolution // 4


def silence(score, level, random):
    """Leaves some of the bars empty."""
    silent = [bar[:2] for bar in score.bars() if random.random_sample() < level]
    for track in score.tracks:
        kept = [n for n in track.notes if not any(n.start < b and n.end > a for a, b in silent)]
        track.notes = kept or track.notes[:1]


def thin(score, level, random):
    """Removes notes."""
    for track in score.tracks:
        track.notes = [n for n in track.notes if random.random_sample() >= level] or track.notes[:1]


def shuffle(score, level, random):
    """Changes the place of some of the bars."""
    bars = [bar[:2] for bar in score.bars()]
    # a pickup or a shorter last bar stay in their place
    usual = np.median([b - a for a, b in bars])
    moved = [i for i, (a, b) in enumerate(bars) if b - a == usual and random.random_sample() < level]
    target = dict(zip(moved, map(int, random.permutation(moved))))
    for note in all_notes(score):
        i = next(i for i, (a, b) in enumerate(bars) if a <= note.start < b)
        shift = bars[target.get(i, i)][0] - bars[i][0]
        note.start, note.end = note.start + shift, note.end + shift


# what each metric should notice
EXPECTED = {
    pitches: [
        "pitch_count", "pitch_class_histogram", "pitch_class_transitions", "pitch_range", "pitch_interval",
        "pitch_entropy_1", "pitch_entropy_4", "scale_consistency", "chord_degrees", "chord_transitions",
        "chords_per_bar",
    ],
    rhythm: ["ioi", "note_length_histogram", "note_length_transitions", "groove_similarity"],
    silence: ["empty_bars"],
    thin: ["note_count", "polyphony"],
    shuffle: ["motif_repetition"],
}


def all_notes(score):
    return [note for track in score.tracks for note in track.notes]


def spoil(file, change, level):
    score = musicaiz.load(file).to_score()
    seed = [LEVELS.index(level), *Path(file).name.encode()]
    change(score, level, np.random.RandomState(seed))
    for track in score.tracks:
        track.notes.sort(key=lambda n: n.start)
    return musicaiz.Musa.from_score(score)


@lru_cache
def chorales():
    import music21

    return sorted(str(p) for p in music21.corpus.getComposer("bach") if str(p).endswith(".mxl"))


def run(change, level):
    files = chorales()
    pieces = [spoil(f, change, level) for f in files[::2]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = musicaiz.evaluate(pieces, files[1::2], EXPECTED[change], workers=1)
    assert not report.errors, report.errors
    return report.to_dict()["results"]


def run_copies(level):
    """Replaces some of the pieces with the ones of the reference."""
    files = chorales()
    pieces = [b if i < level * len(files) // 2 else a for i, (a, b) in enumerate(zip(files[::2], files[1::2]))]
    return musicaiz.evaluate(pieces, files[1::2], "copied_notes", workers=1)["copied_notes"].generated


def main():
    with ProcessPoolExecutor() as pool:
        jobs = {(c, x): pool.submit(run, c, x) for c in EXPECTED for x in LEVELS}
        copies = [pool.submit(run_copies, x) for x in LEVELS]
        results = {key: job.result() for key, job in jobs.items()}
        copies = [c.result() for c in copies]
    print(f"{'metric':25} {'change':9} {'OA floor':>8}  OA with {', '.join(f'{x:.0%}' for x in LEVELS)} changed")
    valid = {}
    for group in GROUPS.values():
        for metric in group:
            for change, expected in EXPECTED.items():
                if metric in expected:
                    oas = [results[change, x][metric]["oa"] for x in LEVELS]
                    floor = results[change, 0.0][metric]["oa_floor"]
                    valid[metric] = (
                        oas[0] > floor - NOISE and oas[-1] < floor - 0.1
                        and all(a > b - NOISE for a, b in zip(oas, oas[1:]))
                    )
                    print(f"{metric:25} {change.__name__:9} {floor:8.3f} ", " ".join(f"{x:.3f}" for x in oas),
                          "" if valid[metric] else "  FAILS")
    valid["copied_notes"] = all(a < b for a, b in zip(copies, copies[1:]))
    print(f"{'copied_notes':25} {'copies':9} {'':8} ", " ".join(f"{x:.3f}" for x in copies),
          "" if valid["copied_notes"] else "  FAILS")
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as f:
            json.dump({f"{c.__name__} {x}": r for (c, x), r in results.items()}, f)
    sys.exit(not all(valid.values()))


if __name__ == "__main__":
    main()
