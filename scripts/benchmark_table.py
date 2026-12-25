"""Scores the predictions of ``benchmarks/`` and writes the tables of the documentation.

    pip install -e .[datasets]
    python scripts/benchmark_table.py            # after adding a file
    python scripts/benchmark_table.py --check    # what the CI does

Nobody writes a result by hand: they are always calculated from the predictions.
"""

import argparse
import re
import sys
from pathlib import Path

from musicaiz import benchmarks

ROOT = Path(__file__).parent.parent
PAGE = ROOT / "docs" / "source" / "benchmarks.md"
COLUMNS = {
    "harmony": {"key": "Key", "degree": "Degree", "quality": "Quality", "inversion": "Inversion",
                "roman": "Roman numeral", "all": "Key and numeral"},
    "phrases": {"f1_beat": "F1, 1 beat", "f1_bar": "F1, 1 bar"},
    "motifs": {"f1_beat": "F1, 1 beat", "f1_bar": "F1, 1 bar"},
}
MAIN = {"harmony": "roman", "phrases": "f1_bar", "motifs": "f1_bar"}


def plain(text):
    """These texts come from pull requests, so nothing in them can be HTML, links or cells."""
    return re.sub(r"([\\`*_{}\[\]()#|!~])", r"\\\1", " ".join(str(text).split())).replace("<", "&lt;").replace(">", "&gt;")


def link(data):
    name, url = plain(data["system"]), data["url"]
    if url and not re.fullmatch(r"https://[\w./~%#?=&+-]+", url):
        raise ValueError(f"{url!r} is not a valid address.")
    return f"[{name}]({url})" if url else name


def tables(benchmark, files):
    rows = {task: [] for task in COLUMNS}
    for file in files:
        data = benchmarks.read(file)
        score = benchmark.score(data["predictions"])
        for task, values in score.values.items():
            cells = []
            for name in COLUMNS[task]:
                low, high = score.intervals[task][name]
                cell = f"{100 * values[name]:.1f}"
                cells.append(f"**{cell}** ({100 * low:.1f}-{100 * high:.1f})" if name == MAIN[task] else cell)
            seen = "yes" if data["trained_on_test"] else "no"
            rows[task].append((-values[MAIN[task]], [link(data), *cells, seen, plain(data["description"])]))
    result = {}
    for task, columns in COLUMNS.items():
        header = ["System", *columns.values(), "Saw the test pieces", "Notes"]
        lines = [header, ["---"] * len(header), *(cells for _, cells in sorted(rows[task]))]
        result[task] = "\n".join(f"| {' | '.join(line)} |" for line in lines)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="fail if the page is not up to date")
    parser.add_argument("--path", type=Path, help="BPS_FH_Dataset directory, to not download it")
    args = parser.parse_args()
    page = old = PAGE.read_text(encoding="utf-8")
    for name in benchmarks.BENCHMARKS:
        benchmark = benchmarks.load(name, args.path)
        for task, table in tables(benchmark, sorted((ROOT / "benchmarks" / name).glob("*.json"))).items():
            print(f"{name}, {task}\n{table}\n")
            start, end = f"<!-- {name} {task} -->\n", f"\n<!-- end {name} {task} -->"
            head, rest = page.split(start)
            page = head + start + "\n" + table + "\n" + end + rest.split(end)[1]
    if not args.check:
        PAGE.write_text(page, encoding="utf-8")
    elif page != old:
        sys.exit("The tables are not up to date. Run: python scripts/benchmark_table.py")


if __name__ == "__main__":
    main()
