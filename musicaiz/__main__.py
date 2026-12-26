"""The ``musicaiz`` command, that is also ``python -m musicaiz``."""

import argparse
import sys
import warnings
from pathlib import Path
from typing import List, Optional

from musicaiz.version import __version__


def main(arguments: Optional[List[str]] = None) -> int:
    from musicaiz.evaluation import PROTOCOLS, Report, compare, evaluate

    parser = argparse.ArgumentParser(prog="musicaiz", description="Symbolic music analysis and evaluation.")
    parser.add_argument("--version", action="version", version=f"musicaiz {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    one = commands.add_parser("evaluate", help="compare generated music with a reference set")
    one.add_argument("generated", type=Path, help="directory with the generated files")
    one.add_argument("reference", type=Path, help="directory with the reference files")
    one.add_argument("--metrics", nargs="+", default=["core"],
                     help="core, harmony, structure, all or names of metrics (default: core)")
    one.add_argument("--protocol", default=PROTOCOLS[-1], choices=PROTOCOLS)
    one.add_argument("--label", help="name of the model (default: the name of its directory)")
    one.add_argument("--workers", type=int, help="number of processes (default: one per CPU)")
    one.add_argument("--save", type=Path, metavar="FILE", help="write the results as JSON")
    one.add_argument("--latex", action="store_true", help="print a LaTeX table")

    several = commands.add_parser("compare", help="LaTeX table of several results of evaluate")
    several.add_argument("reports", type=Path, nargs="+", help="JSON files of evaluate --save")

    server = commands.add_parser("mcp", help="start an MCP server, so an assistant can work with scores")
    server.add_argument("--folder", type=Path, help="the only folder where it can read and write files (default: any)")

    options = parser.parse_args(arguments)
    try:
        if options.command == "mcp":
            from musicaiz.mcp import create_server

            create_server(options.folder).run()
            return 0
        if options.command == "compare":
            print(compare([Report.load(file) for file in options.reports]))
            return 0
        for directory in (options.generated, options.reference):
            if not directory.is_dir():
                raise ValueError(f"'{directory}' is not a directory.")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            report = evaluate(
                options.generated, options.reference, options.metrics, options.protocol,
                options.label or options.generated.resolve().name, options.workers,
            )
    except (ImportError, OSError, ValueError) as error:
        print(f"musicaiz: {error}", file=sys.stderr)
        return 2
    for message in dict.fromkeys(str(w.message) for w in caught):
        print(f"Warning: {message}", file=sys.stderr)
    for file, reason in report.errors.items():
        print(f"Not read: {file}: {reason}", file=sys.stderr)
    print(report.to_latex() if options.latex else report.summary())
    if options.save:
        report.save(options.save)
    return 0


if __name__ == "__main__":
    sys.exit(main())
