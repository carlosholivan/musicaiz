"""Compares the notes that musicaiz reads with the ones that other libraries read, in thousands of files.

    pip install -e . symusic pretty_midi partitura music21
    python scripts/check_formats.py midi lakh=path/to/lmd_full groove=path/to/groove
    python scripts/check_formats.py musicxml lieder=path/to/openscore/lieder music21=corpus --second 60

``music21=corpus`` are the MusicXML scores that come with music21. ``--limit`` takes files at regular steps of the sorted
list of each collection, and ``--second`` does the same only for music21 or pretty_midi. ``--save`` writes the result of
each file.

A file is equal if both libraries give the same notes, however many times each one appears. In MIDI, with the tick of
the start and of the end, the pitch, the velocity, the program and whether it is a drum. In MusicXML, with the start and
the length in quarter notes and the sounding pitch, without repeats, grace notes nor unpitched percussion.
"""

import argparse
import json
import platform
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np

EXTENSIONS = {"midi": {".mid", ".midi"}, "musicxml": {".musicxml", ".xml", ".mxl"}}
REFERENCES = {"midi": ("symusic", "pretty_midi"), "musicxml": ("partitura", "music21")}
STEP = 48  # the times of MusicXML are compared in this fraction of a quarter note, to absorb rounded tuplets
TOLERANCE = 1  # and this many steps


# ---------------------------------------------------------------- MIDI: start, end, pitch, velocity, program, drum
def midi_musicaiz(path):
    from musicaiz.io import read_score

    score = read_score(path)
    return [(n.start, n.end, n.pitch, n.velocity, 0 if t.is_drum else t.program, t.is_drum)
            for t in score.tracks for n in t.notes]


def midi_symusic(path):
    from symusic import Score

    return [(n.time, n.time + n.duration, n.pitch, n.velocity, 0 if t.is_drum else t.program, t.is_drum)
            for t in Score(path).tracks for n in t.notes]


def midi_pretty_midi(path):
    import pretty_midi

    midi = pretty_midi.PrettyMIDI(str(path))
    return [(midi.time_to_tick(n.start), midi.time_to_tick(n.end), n.pitch, n.velocity,
             0 if i.is_drum else i.program, i.is_drum) for i in midi.instruments for n in i.notes]


# ---------------------------------------------------------------- MusicXML: start, length, pitch
def musicxml_musicaiz(path):
    from musicaiz.io import read_score

    score = read_score(path)
    return [((n.start - score.pickup) / score.resolution, (n.end - n.start) / score.resolution, n.pitch)
            for t in score.tracks for n in t.notes if n.spelling]


def musicxml_partitura(path):
    import partitura
    from musicaiz.io.musicxml import load_tree
    from partitura.score import GraceNote

    # partitura reads the transposition of an instrument without its octaves, and the parts are in the order of the file
    octaves = [[int(t.findtext("octave-change") or 0) for t in part.iter("transpose")]
               for part in load_tree(path).findall("part")]
    notes = []
    for part, changes in zip(partitura.load_musicxml(str(path)).parts, octaves):
        quarter = part.quarter_map
        zero = quarter(part.first_point.t)
        written = sorted(part.iter_all(partitura.score.Transposition), key=lambda t: t.start.t)
        transposition = [(t.start.t, t.chromatic + 12 * o) for t, o in zip(written, changes)]
        for n in part.notes_tied:
            if not isinstance(n, GraceNote):
                shift = next((c for t, c in reversed(transposition) if t <= n.start.t), 0)
                start, end = quarter(n.start.t), quarter(n.start.t + n.duration_tied)
                notes.append((float(start - zero), float(end - start), n.midi_pitch + shift))
    return notes


def musicxml_music21(path):
    import music21

    score = music21.converter.parse(str(path), forceSource=True)
    if isinstance(score, music21.stream.Opus):
        raise ValueError("Several scores")
    notes = []
    for part in score.toSoundingPitch().parts:
        for n in part.stripTies().flatten().notes:
            if n.duration.isGrace or isinstance(n, music21.harmony.ChordSymbol):
                continue
            for pitch in getattr(n, "pitches", ()):
                notes.append((float(n.offset), float(n.quarterLength), pitch.midi))
    return notes


# ---------------------------------------------------------------- comparison
def common(kind, a, b, fields):
    """How many notes are in both lists."""
    if kind == "midi":
        return sum((Counter(tuple(n[i] for i in fields) for n in a)
                    & Counter(tuple(n[i] for i in fields) for n in b)).values())
    # the times may differ in a step, so the notes of each pitch are matched in order
    hits = 0
    for pitch in {n[2] for n in a} & {n[2] for n in b}:
        x, y = (sorted(tuple(round(n[i] * STEP) for i in fields if i != 2) for n in notes if n[2] == pitch)
                for notes in (a, b))
        i = j = 0
        while i < len(x) and j < len(y):
            if all(abs(p - q) <= TOLERANCE for p, q in zip(x[i], y[j])):
                hits, i, j = hits + 1, i + 1, j + 1
            elif x[i] < y[j]:
                i += 1
            else:
                j += 1
    return hits


def compare(kind, a, b):
    """Share of the notes that are equal in every field, in the start and pitch, and in everything except the start."""
    size = max(len(a), len(b))
    pitch = 2
    last = 6 if kind == "midi" else 3
    fields = {"all": range(last), "start and pitch": (0, pitch), "without the start": (1, pitch)}
    if kind == "midi":
        del fields["without the start"]
    return {name: common(kind, a, b, f) / size if size else 1.0 for name, f in fields.items()}


def check(job):
    kind, collection, path, references = job
    warnings.simplefilter("ignore")
    result = {"collection": collection, "file": Path(path).name, "errors": {}}
    notes = {}
    for name in ("musicaiz", *references):
        try:
            notes[name] = globals()[f"{kind}_{name}"](path)
        except Exception as error:
            result["errors"][name] = f"{type(error).__name__}: {error}"[:200]
    result["notes"] = {name: len(n) for name, n in notes.items()}
    first, second = REFERENCES[kind]
    for a, b in (("musicaiz", first), ("musicaiz", second), (first, second)):
        if a in notes and b in notes:
            result[f"{a}-{b}"] = compare(kind, notes[a], notes[b])
    return result


def find(kind, collection, folder, limit, second):
    if kind == "musicxml" and folder == "corpus":
        from music21 import corpus

        files = sorted(str(p) for p in corpus.getPaths())
    else:
        files = sorted(str(p) for p in Path(folder).rglob("*") if p.is_file())
    files = [f for f in files if Path(f).suffix.lower() in EXTENSIONS[kind]]
    if limit and len(files) > limit:
        files = [files[int(i)] for i in np.linspace(0, len(files) - 1, limit)]
    chosen = set(range(len(files)))
    if second and len(files) > second:
        chosen = {int(i) for i in np.linspace(0, len(files) - 1, second)}
    return [(kind, collection, f, REFERENCES[kind][:1 + (i in chosen)]) for i, f in enumerate(files)]


def report(kind, results):
    first, second = REFERENCES[kind]
    pairs = (("musicaiz", first), ("musicaiz", second), (first, second))
    print("Files where two libraries read the same notes, of the ones that both can read\n")
    collections = list(dict.fromkeys(r["collection"] for r in results))
    for field in ("all", "start and pitch"):
        print(f"\nEqual in: {field}\n")
        print("| Collection | Files | Read by musicaiz | " + " | ".join(" and ".join(p) for p in pairs)
              + " | Mean share of equal notes |")
        print("|---" * 7 + "|")
        for collection in [*collections, None]:
            rows = [r for r in results if collection in (None, r["collection"])]
            cells = []
            for a, b in pairs:
                both = [r[f"{a}-{b}"][field] for r in rows if f"{a}-{b}" in r]
                cells.append(f"{sum(e == 1 for e in both):,} of {len(both):,}" if both else "-")
            shares = [r[f"musicaiz-{first}"][field] for r in rows if f"musicaiz-{first}" in r]
            read = sum("musicaiz" not in r["errors"] for r in rows)
            print(f"| {collection or '**All**'} | {len(rows):,} | {read:,} | " + " | ".join(cells)
                  + f" | {np.mean(shares):.2%} |")
    # what is behind the differences
    different = [r for r in results if r.get(f"musicaiz-{first}", {"all": 1})["all"] < 1]
    print(f"\nDifferent from {first}: {len(different)}")
    if kind == "musicxml":
        shifted = [r for r in different if r[f"musicaiz-{first}"]["without the start"] == 1]
        print(f"  with the same notes, but part of them at another time: {len(shifted)}")
    agree = [r for r in different if f"{first}-{second}" in r and r[f"{first}-{second}"]["all"] == 1]
    print(f"  where {second} gives the same as {first}: {len(agree)}", [r["file"] for r in agree][:20])
    for name in ("musicaiz", first, second):
        reasons = Counter(r["errors"][name].split(":")[0] for r in results if name in r["errors"])
        print(f"Files that {name} cannot read: {sum(reasons.values())}", dict(reasons.most_common(5)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", choices=list(EXTENSIONS))
    parser.add_argument("collections", nargs="+", metavar="name=folder")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--second", type=int, default=0, help="files of each collection for the slower reference")
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    jobs = [job for c in args.collections for job in find(args.kind, *c.split("=", 1), args.limit, args.second)]
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(check, jobs, chunksize=4))
    libraries = {name: version(name) for name in ("musicaiz", *REFERENCES[args.kind])}
    print(", ".join(f"{k} {v}" for k, v in libraries.items()), f"Python {platform.python_version()}\n")
    report(args.kind, results)
    if args.save:
        args.save.write_text(json.dumps({"libraries": libraries, "files": results}, indent=1))


if __name__ == "__main__":
    main()
