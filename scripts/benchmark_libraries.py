"""Speed, import time and installed size of musicaiz and of the libraries that read the same files.

    pip install -e . symusic pretty_midi muspy partitura music21 miditok
    python scripts/benchmark_libraries.py --midi path/to/maestro path/to/lakh --musicxml path/to/openscore/lieder

Each library runs alone in its own process, with one thread, and reads the same files, taken at regular steps of the
sorted list of each folder. The first pass is not counted, so the files are already in the memory of the system. The
libraries take turns, so that a slow moment of the machine does not fall on only one of them, and the result is the median
of all the passes. A file that a library cannot read counts for the time that it took to fail.
"""

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np


def musicaiz_notes():
    from musicaiz.io import read_notes
    return read_notes


def musicaiz_load():
    import musicaiz
    return musicaiz.load


def musicaiz_load_and_use():
    import musicaiz
    return lambda f: musicaiz.load(f).notes  # they are made here, with the bars and the beats


def musicaiz_remi():
    import musicaiz
    return lambda f: musicaiz.load(f).tokenize("remi")


def musicaiz_ids(name, **args):
    """The tokens as numbers, which is what miditok gives."""
    def make():
        import musicaiz
        vocabulary = {}
        return lambda f: [
            vocabulary.setdefault(token, len(vocabulary)) for token in musicaiz.load(f).tokenize(name, **args).split()
        ]
    return make


def musicaiz_key():
    import musicaiz
    return lambda f: musicaiz.load(f).key()


def musicaiz_segment():
    import musicaiz
    return lambda f: musicaiz.load(f).segment()


def symusic():
    from symusic import Score
    return Score


def symusic_numpy():
    from symusic import Score
    return lambda f: [t.notes.numpy() for t in Score(f).tracks]


def pretty_midi():
    from pretty_midi import PrettyMIDI
    return PrettyMIDI


def muspy_midi():
    import muspy
    return muspy.read_midi


def muspy_musicxml():
    import muspy
    return muspy.read_musicxml


def partitura_midi():
    import partitura
    return lambda f: partitura.load_performance_midi(f).note_array()


def partitura_musicxml():
    import partitura
    return lambda f: [p.note_array() for p in partitura.load_musicxml(f).parts]


def music21():
    from music21 import converter
    return lambda f: converter.parse(f, forceSource=True)


def miditok_ids(name, **config):
    def make():
        import miditok
        return getattr(miditok, name)(miditok.TokenizerConfig(**config))
    return make


TASKS = {
    "midi": {
        "musicaiz, read_notes (arrays)": musicaiz_notes, "musicaiz, load": musicaiz_load,
        "musicaiz, load and use its notes (bars, beats, names)": musicaiz_load_and_use,
        "symusic, Score": symusic, "symusic, Score and numpy arrays": symusic_numpy, "pretty_midi": pretty_midi,
        "muspy": muspy_midi, "partitura, performance": partitura_midi,
    },
    "remi": {
        "musicaiz, load and REMI (text)": musicaiz_remi, "musicaiz, load and REMI (numbers)": musicaiz_ids("remi"),
        "miditok, load and REMI (numbers)": miditok_ids("REMI"),
        "musicaiz, load and MMM (numbers)": musicaiz_ids("mmm", windowing=False),
        "miditok, load and MMM (numbers)": miditok_ids("MMM", base_tokenizer="MIDILike"),
        "musicaiz, load and CPWord (numbers)": musicaiz_ids("cpword"),
        "miditok, load and CPWord (numbers)": miditok_ids("CPWord"),
        "musicaiz, load and Octuple (numbers)": musicaiz_ids("octuple"),
        "miditok, load and Octuple (numbers)": miditok_ids("Octuple"),
        "musicaiz, load and Music Transformer (numbers)": musicaiz_ids("music_transformer"),
        "miditok, load and MIDILike (numbers)": miditok_ids("MIDILike"),
        "musicaiz, load and BEAT (numbers)": musicaiz_ids("beat"),
        "miditok, load and BEAT (numbers)": miditok_ids("BEAT"),
        "musicaiz, load and Anticipation (numbers)": musicaiz_ids("anticipation"),
        "musicaiz, load and Agogic (numbers)": musicaiz_ids("agogic"),
    },
    "analysis": {"musicaiz, load and key": musicaiz_key, "musicaiz, load and segment": musicaiz_segment},
    "musicxml": {
        "musicaiz, load": musicaiz_load, "partitura": partitura_musicxml, "muspy": muspy_musicxml, "music21": music21,
    },
}
LIBRARIES = ("musicaiz", "symusic", "pretty_midi", "muspy", "partitura", "music21", "miditok")
EXTENSIONS = {"midi": {".mid", ".midi"}, "musicxml": {".musicxml", ".mxl", ".xml"}}


def choose(folder, kind, count):
    files = sorted(str(p) for p in Path(folder).rglob("*") if p.suffix.lower() in EXTENSIONS[kind] and p.is_file())
    if len(files) <= count:
        return files
    return [files[int(i)] for i in np.linspace(0, len(files) - 1, count)]


def child(kind, name, files, runs):
    warnings.simplefilter("ignore")
    # the warnings of the libraries would be part of the time
    sys.stderr = open(os.devnull, "w")
    function = TASKS[kind][name]()
    times, failed = [], 0
    for run in range(runs + 1):
        start = time.perf_counter()
        failed = 0
        for file in files:
            try:
                function(file)
            except Exception:
                failed += 1
        times.append(time.perf_counter() - start)
    print(json.dumps({"times": times[1:], "failed": failed}))


def measure(kind, name, files, runs):
    environment = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    with tempfile.TemporaryDirectory() as folder:
        job = Path(folder) / "job.json"
        job.write_text(json.dumps([kind, name, files, runs]))
        done = subprocess.run([sys.executable, __file__, "--child", str(job)], env=environment, capture_output=True,
                              text=True, check=True)
    return json.loads(done.stdout.splitlines()[-1])


def import_time(library, runs):
    times = []
    for _ in range(runs + 1):
        start = time.perf_counter()
        subprocess.run([sys.executable, "-W", "ignore", "-c", f"import {library}"], check=True, capture_output=True)
        times.append(time.perf_counter() - start)
    return statistics.median(times[1:])


def installed_size(library):
    """Megabytes of the library and everything that it needs, in an empty folder."""
    with tempfile.TemporaryDirectory() as folder:
        source = str(Path(__file__).parent.parent) if library == "musicaiz" else f"{library}=={version(library)}"
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-compile", "--target", folder, source],
                       check=True, capture_output=True)
        return sum(f.stat().st_size for f in Path(folder).rglob("*") if f.is_file()) / 1e6


def processor():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--midi", nargs="*", default=[])
    parser.add_argument("--musicxml", nargs="*", default=[])
    parser.add_argument("--files", type=int, default=100, help="files of each folder")
    parser.add_argument("--rounds", type=int, default=3, help="turns of each library, each one in a new process")
    parser.add_argument("--runs", type=int, default=2, help="passes of each turn")
    parser.add_argument("--no-size", action="store_true", help="does not install every library in an empty folder")
    parser.add_argument("--child", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        return child(*json.loads(Path(args.child).read_text()))

    print(f"{processor()}, {os.cpu_count()} cores, {platform.system()} {platform.machine()}, "
          f"Python {platform.python_version()}, numpy {np.__version__}")
    print(f"{args.files} files of each folder, median of {args.rounds} rounds of {args.runs} runs\n")
    for kinds, folders in ((("midi", "remi", "analysis"), args.midi), (("musicxml",), args.musicxml)):
        for folder in folders:
            files = choose(folder, kinds[-1] if kinds[0] == "musicxml" else "midi", args.files)
            print(f"\n{Path(folder).name}: {len(files)} files, {sum(os.path.getsize(f) for f in files) / 1e6:.1f} MB\n")
            print("| | ms per file | Slowest and fastest run | Not read |\n|---|---|---|---|")
            tasks = [(kind, name) for kind in kinds for name in TASKS[kind]]
            times, failed = {name: [] for _, name in tasks}, {}
            for _ in range(args.rounds):
                for kind, name in tasks:
                    result = measure(kind, name, files, args.runs)
                    times[name] += [t / len(files) * 1000 for t in result["times"]]
                    failed[name] = result["failed"]
            for name, ms in times.items():
                print(f"| {name} | {statistics.median(ms):.2f} | {max(ms):.2f} - {min(ms):.2f} | {failed[name]} |", flush=True)

    if args.midi:
        from musicaiz import load_many

        print("\nload_many, notes as arrays\n\n| Folder | Files | Processes | Files per second |\n|---|---|---|---|")
        for folder in args.midi:
            files = choose(folder, "midi", 2000)
            speeds = []
            for _ in range(args.rounds):
                start = time.perf_counter()
                for _ in load_many(files):
                    pass
                speeds.append(len(files) / (time.perf_counter() - start))
            print(f"| {Path(folder).name} | {len(files)} | {os.cpu_count()} | {statistics.median(speeds):,.0f} |")

    print("\n| Library | Version | Import, seconds |" + ("" if args.no_size else " Installed, MB |"))
    print("|---|---|---|" + ("" if args.no_size else "---|"))
    for library in LIBRARIES:
        size = "" if args.no_size else f" {installed_size(library):,.0f} |"
        print(f"| {library} | {version(library)} | {import_time(library, 5):.2f} |{size}", flush=True)


if __name__ == "__main__":
    main()
