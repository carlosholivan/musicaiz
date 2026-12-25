"""Sends pieces to symusic, muspy, pretty_midi and music21 and back, and compares the notes with the first ones.

    pip install -e .[interop]
    python scripts/check_converters.py path/to/lakh path/to/openscore/lieder --files 200

It takes ``--files`` files of each folder, at regular steps of the sorted list. A piece is equal if every note has the
same start and end in ticks, pitch, program and drum mark, however many times each note appears.
"""

import argparse
import platform
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np

import musicaiz

LIBRARIES = ("symusic", "muspy", "pretty_midi", "music21")
EXTENSIONS = {".mid", ".midi", ".musicxml", ".xml", ".mxl"}


def notes(score):
    programs = [(0 if i.is_drum else int(i.program), bool(i.is_drum)) for i in score.instruments]
    return Counter((n.start_ticks / score.resolution, n.end_ticks / score.resolution, n.pitch, *programs[n.instrument_idx])
                   for n in score.notes)


def check(path):
    warnings.simplefilter("ignore")
    try:
        score = musicaiz.load(path)
    except Exception:
        return {}
    first, result = notes(score), {}
    if not first:
        return {}
    for library in LIBRARIES:
        try:
            back = notes(getattr(musicaiz, f"from_{library}")(getattr(score, f"to_{library}")()))
            result[library] = sum((first & back).values()) / max(sum(first.values()), sum(back.values()))
        except Exception as error:
            result[library] = type(error).__name__
    return result


def choose(folder, count):
    files = sorted(str(p) for p in Path(folder).rglob("*") if p.suffix.lower() in EXTENSIONS and p.is_file())
    return files if len(files) <= count else [files[int(i)] for i in np.linspace(0, len(files) - 1, count)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+")
    parser.add_argument("--files", type=int, default=200, help="files of each folder")
    args = parser.parse_args()
    print(f"Python {platform.python_version()}, " + ", ".join(f"{x} {version(x)}" for x in ("musicaiz", *LIBRARIES)))
    print("\n| Folder | Pieces | " + " | ".join(LIBRARIES) + " |\n|---|---|" + "---|" * len(LIBRARIES))
    for folder in args.folders:
        with ProcessPoolExecutor() as executor:
            results = [r for r in executor.map(check, choose(folder, args.files), chunksize=4) if r]
        row, problems = [], defaultdict(Counter)
        for library in LIBRARIES:
            values = [r[library] for r in results]
            shares = [v for v in values if not isinstance(v, str)]
            problems[library].update(v for v in values if isinstance(v, str))
            row.append(f"{sum(v == 1 for v in shares)} ({np.mean(shares):.2%} of the notes)")
        print(f"| {Path(folder).name} | {len(results)} | " + " | ".join(row) + " |", flush=True)
        print("".join(f"  {k} fails: {dict(v)}\n" for k, v in problems.items() if v), end="")


if __name__ == "__main__":
    main()
