"""Compares with symusic the pedals, controls, pitch bends, lyrics and markers of any folder of MIDI files.

    pip install -e . symusic
    python scripts/check_events.py lakh maestro groove pop909 asap

Each file is compared with all its events of a kind together, with their ticks. All the files of the
documentation take less than a minute.
"""

import argparse
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import symusic

from musicaiz.io import read_midi

KINDS = ("controls", "pitch bends", "lyrics", "markers")


def events_musicaiz(file) -> list:
    score = read_midi(file)
    return [
        [c for t in score.tracks for c in t.controls],
        [b for t in score.tracks for b in t.pitch_bends],
        [w for t in score.tracks for w in t.lyrics] + score.lyrics,
        score.markers,
    ]


def events_symusic(file) -> list:
    score = symusic.Score(file)
    return [
        [(c.time, c.number, c.value) for t in score.tracks for c in t.controls],
        [(b.time, b.value) for t in score.tracks for b in t.pitch_bends],
        # musicaiz leaves out the ones without text
        [(w.time, w.text) for t in score.tracks for w in t.lyrics if w.text],
        [(m.time, m.text) for m in score.markers if m.text],
    ]


def compare(file):
    """For each kind, if symusic finds any and if they are the same. None if a library cannot read the file."""
    try:
        ours, theirs = events_musicaiz(file), events_symusic(str(file))
    except Exception:
        return None
    return [(bool(b or a), sorted(a) == sorted(b)) for a, b in zip(ours, theirs)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args()
    print("| Folder | Read by both | " + " | ".join(k.capitalize() for k in KINDS) + " |\n|" + "---|" * (len(KINDS) + 2))
    for folder in args.folders:
        files = sorted(f for f in folder.rglob("*") if f.suffix.lower() in (".mid", ".midi") and f.is_file())
        found, same = Counter(), Counter()
        with Pool() as pool:
            results = [r for r in pool.imap_unordered(compare, files, chunksize=16) if r is not None]
        for result in results:
            for kind, (any_event, equal) in zip(KINDS, result):
                found[kind] += any_event
                same[kind] += any_event and equal
        cells = [f"{same[kind]:,} of {found[kind]:,}" for kind in KINDS]
        print(f"| {folder.name} | {len(results):,} of {len(files):,} | " + " | ".join(cells) + " |", flush=True)


if __name__ == "__main__":
    main()
