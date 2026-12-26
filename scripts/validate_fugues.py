"""Compares `fugue()` with the reference analysis of the 24 fugues of the Well-Tempered Clavier, book I.

The analysis is the one of Giraud, Groult, Leguy and Levé, and it is read from the drawings of their page:

    curl -o fugues.html https://www.algomus.fr/fugues/bach/index.html
    git clone https://github.com/humdrum-tools/bach-wtc-fugues
    pip install -e ".[xml]" music21
    python scripts/validate_fugues.py fugues.html bach-wtc-fugues

The fugues with an even BWV number were used to choose how the function works, and the other ones only to measure it.
It takes less than a minute.
"""

import argparse
import re
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import musicaiz
from musicaiz.io import NoteEvent, ScoreData, TrackData

sys.path.insert(0, str(Path(__file__).parent))
from train_voices import read  # noqa: E402

RESOLUTION = 480
# quarter notes between an entry of the reference and one of ours
TOLERANCE = 1.01


def reference(page: str, number: int, bar: float) -> list:
    """Start and length in quarter notes, and name, of each label of a drawing."""
    first = page.index(f'id="{number:02d}0"><svg')
    drawing = page[first:page.index("</svg>", first)]
    lines = [
        (float(x), n) for x, n in re.findall(r'stroke-width:2" x1="([\d.]+)"[^>]*/>(?:\s*<text[^>]*>(\d+)</text>)?', drawing)
    ]
    named = [(x, int(n)) for x, n in lines if n]
    # the time starts at 40, also when the first bar is not complete
    scale = bar * (named[-1][1] - named[0][1]) / (named[-1][0] - named[0][0])
    labels = re.findall(
        r'<rect fill="#\w+" height="18"[^>]*? width="([\d.]+)" x="([\d.]+)"[^>]*/>\s*<text[^>]*>([^<]*)</text>', drawing)
    return sorted(((float(x) - 40) * scale, float(width) * scale, name) for width, x, name in labels)


def hits(ours: list, theirs: list, tolerance: float) -> int:
    """How many of ours are in the reference, each one only once."""
    left, count = list(theirs), 0
    for x in ours:
        closest = min(left, key=lambda y: abs(x - y), default=np.inf)
        if abs(x - closest) <= tolerance:
            left.remove(closest)
            count += 1
    return count


def compare(job):
    file, page, number, separate = job
    beats, unit = map(int, re.search(r"\*M(\d+)/(\d+)", Path(file).read_text()).groups())
    bar = 4 * beats / unit
    labels = reference(page, number, bar)
    notes = read(file)
    tracks = [TrackData(notes=[
        NoteEvent(round(s * RESOLUTION), round(e * RESOLUTION), int(p), 80)
        for s, e, p, voice in notes if separate or voice == part
    ]) for part in ([0] if separate else np.unique(notes[:, 3]))]
    piece = musicaiz.Musa.from_score(ScoreData(
        resolution=RESOLUTION, tracks=tracks, tempos=[(0, 120.0)], time_signatures=[(0, beats, unit)]))
    fugue = piece.fugue()

    complete = [x for x, _, name in labels if re.fullmatch(r"S( var.*)?", name) and "frag" not in name]
    # the incomplete and inverted ones are neither right nor wrong
    other = [x for x, _, name in labels if name.startswith("S") and x not in complete]
    ours = [e.start_tick / RESOLUTION for e in fugue.entries]
    right = hits(ours, complete, TOLERANCE)
    ignored = max(hits(ours, complete + other, TOLERANCE) - right, 0)
    length = np.median([width for _, width, name in labels if name == "S"][:4])
    last = fugue.subject[-1]
    ends = [(t - fugue.subject[0].start_ticks) / RESOLUTION for t in (last.start_ticks, last.end_ticks)]
    against = [x for x, _, name in labels if re.fullmatch(r"CS1[ab]?( (var|inv).*)?", name)]
    found = [o.start_tick / RESOLUTION for o in fugue.countersubjects[0]] if fugue.countersubjects else []
    inverted = [x for x, _, name in labels if name.startswith("S-inv")]
    turned = [o.start_tick / RESOLUTION for o in fugue.transformed if o.form == "inverted"]
    return {
        "BWV": 845 + number, "right": right, "found": len(ours) - ignored, "reference": len(complete),
        "end": min(abs(e - length) for e in ends) <= 0.51,
        "cs right": hits(found, against, 0.75 * bar), "cs found": len(found), "cs reference": len(against),
        "inverted right": hits(turned, inverted, TOLERANCE), "inverted found": len(turned), "inverted reference": len(inverted),
        "voices": len(fugue.voices), "tonal": fugue.tonal_answer,
    }


def summary(name: str, rows: list):
    def total(key):
        return sum(r[key] for r in rows)

    print(f"| {name} | {total('right') / total('found'):.3f} | {total('right') / total('reference'):.3f} | "
          f"{total('end')} of {len(rows)} | {total('cs right') / total('cs found'):.3f} | "
          f"{total('cs right') / total('cs reference'):.3f} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("page", type=Path)
    parser.add_argument("fugues", type=Path)
    args = parser.parse_args()
    warnings.simplefilter("ignore")
    page = args.page.read_text(errors="replace")
    files = sorted((args.fugues / "kern").glob("wtc1f*.krn"))
    with Pool() as pool:
        results = {
            name: pool.map(compare, [(str(f), page, i + 1, separate) for i, f in enumerate(files)])
            for name, separate in (("voices of the score", False), ("one track", True))
        }
    for row in results["voices of the score"]:
        print(", ".join(f"{k} {int(v)}" for k, v in row.items()))
    print("\n| | Entries, precision | recall | End of the subject | Countersubject, precision | recall |")
    print("|---|---|---|---|---|---|")
    for name, rows in results.items():
        summary(f"12 new fugues, {name}", rows[1::2])
        summary(f"12 of the design, {name}", rows[::2])
        summary(f"All, {name}", rows)


if __name__ == "__main__":
    main()
