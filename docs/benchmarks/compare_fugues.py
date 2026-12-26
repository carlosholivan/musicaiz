"""Measures `fugue()` and the algorithm of Giraud, Groult, Leguy and Levé in the same 24 fugues of Bach.

Their page has two drawings of each fugue: the reference analysis and the one that their algorithm computed. Both
systems are compared here with that reference, with the rules of ``scripts/validate_fugues.py``. Their analyses are
only read to measure them: they have no license, so they are not in the repository.

    curl -o fugues.html https://www.algomus.fr/fugues/bach/index.html
    git clone https://github.com/humdrum-tools/bach-wtc-fugues
    pip install -e ".[xml]" music21
    python docs/benchmarks/compare_fugues.py fugues.html bach-wtc-fugues
"""

import argparse
import re
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from validate_fugues import TOLERANCE, compare, hits, reference  # noqa: E402

COUNTS = ("right", "found", "reference", "end", "cs right", "cs found", "cs reference")


def is_subject(name: str) -> bool:
    return re.fullmatch(r"S( var.*)?", name) is not None and "frag" not in name


def is_countersubject(name: str) -> bool:
    return re.fullmatch(r"CS1[ab]?( (var|inv).*)?", name) is not None


def computed(page: str, number: int, bar: float) -> dict:
    """The counts of ``validate_fugues.compare``, for the drawing with the analysis that their algorithm computed."""
    truth = reference(page, number, bar)
    # the drawings only differ in the last digit of their name
    theirs = reference(page.replace(f'id="{number:02d}1"><svg', f'id="{number:02d}0"><svg', 1)
                       .replace(f'id="{number:02d}0"><svg', "", 1), number, bar)
    complete = [x for x, _, name in truth if is_subject(name)]
    other = [x for x, _, name in truth if name.startswith("S") and not is_subject(name)]
    found = [(x, width) for x, width, name in theirs if is_subject(name)]
    starts = [x for x, _ in found]
    right = hits(starts, complete, TOLERANCE)
    ignored = max(hits(starts, complete + other, TOLERANCE) - right, 0)
    length = np.median([width for _, width, name in truth if name == "S"][:4])
    against = [x for x, _, name in truth if is_countersubject(name)]
    against_found = [x for x, _, name in theirs if is_countersubject(name)]
    return {
        "right": right, "found": len(found) - ignored, "reference": len(complete),
        "end": bool(found) and abs(np.median([width for _, width in found]) - length) <= 0.51,
        "cs right": hits(against_found, against, 0.75 * bar), "cs found": len(against_found),
        "cs reference": len(against),
    }


def summary(rows: list) -> str:
    total = {key: sum(row[key] for row in rows) for key in COUNTS}
    values = []
    for prefix in ("", "cs "):
        right = total[prefix + "right"]
        precision, recall = right / total[prefix + "found"], right / total[prefix + "reference"]
        values += [precision, recall, 2 * precision * recall / (precision + recall)]
    values.insert(3, f"{total['end']} of {len(rows)}")
    return " | ".join(v if isinstance(v, str) else f"{v:.3f}" for v in values)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("page", type=Path)
    parser.add_argument("fugues", type=Path)
    args = parser.parse_args()
    warnings.simplefilter("ignore")
    page = args.page.read_text(errors="replace")
    files = sorted((args.fugues / "kern").glob("wtc1f*.krn"))
    with Pool() as pool:
        ours = pool.map(compare, [(str(f), page, i + 1, False) for i, f in enumerate(files)])
    theirs = []
    for i, file in enumerate(files):
        beats, unit = map(int, re.search(r"\*M(\d+)/(\d+)", file.read_text()).groups())
        theirs.append(computed(page, i + 1, 4 * beats / unit))
    for i, (a, b) in enumerate(zip(ours, theirs)):
        print(f"BWV {846 + i}", *("/".join(str(int(r[k])) for k in COUNTS) for r in (a, b)))
    print("\n| | Entries: precision | recall | F1 | End of the subject | Countersubject: precision | recall | F1 |")
    print("|---|---|---|---|---|---|---|---|")
    for name, chosen in (("12 new for musicaiz", slice(1, None, 2)), ("12 of its design", slice(0, None, 2)),
                         ("all", slice(None))):
        print(f"| musicaiz, {name} | {summary(ours[chosen])} |")
        print(f"| Giraud et al., {name} | {summary(theirs[chosen])} |")


if __name__ == "__main__":
    main()
