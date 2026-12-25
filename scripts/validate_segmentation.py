"""Measures ``Musa.segment`` in music that it was not trained with: other composers, periods, instruments and styles.

    git clone https://github.com/johentsch/dilemmadata
    git clone https://github.com/Dsqvival/hierarchical-structure-analysis
    git clone https://github.com/ccarh/essen-folksong-collection
    pip install -e . mir_eval pandas
    python scripts/validate_segmentation.py --dlc dilemmadata --pop hierarchical-structure-analysis \\
        --essen essen-folksong-collection

- ``dlc``: the movements of the Distant Listening Corpus that ``compare_analysisgnn.py`` uses, without the ones that are
  also in BPS-FH. Phrases annotated in the score.
- ``pop``: the 909 songs of POP909, as a melody and block chords, with the phrases of Dai, Zhang and Dannenberg (2020).
  Two people annotated each song, so the second one shows how much two listeners agree.
- ``essen``: folk songs with a single voice of the Essen collection, with the phrases of the collection.

Nothing was adjusted with these pieces. The value of a piece is the F1 of the boundaries, without the start and the end.
*Equal parts* cuts every 2, 4, 8 or 16 bars, from the first downbeat or from the first note, and only the best of the
eight for each row is shown, so it knows more than musicaiz. The intervals are 95% bootstrap intervals over the pieces.
"""

import argparse
import json
import re
import warnings
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np

import musicaiz
from compare_analysisgnn import PREDICTIONS, SEEN, boundary_f1, notes_file, read_notes, to_musa
from musicaiz.io import NoteEvent, ScoreData, TrackData

RESOLUTION = 480
LEVELS = ("phrases", "motifs")
EQUAL_PARTS = (2, 4, 8, 16)
PERIODS = {
    "Baroque": ("bach_en_fr_suites", "bach_solo", "corelli", "couperin_clavecin", "couperin_concerts",
                "scarlatti_sonatas"),
    "Classical": ("beethoven_piano_sonatas", "cpe_bach_keyboard", "jc_bach_sonatas", "mozart_piano_sonatas",
                  "pleyel_quartets", "wf_bach_sonatas"),
    "Romantic and 20th century": (
        "bartok_bagatelles", "c_schumann_lieder", "chopin_mazurkas", "dvorak_silhouettes", "grieg_lyric_pieces",
        "liszt_pelerinage", "medtner_tales", "schumann_kinderszenen", "tchaikovsky_seasons"),
}
ENSEMBLES = {"corelli": "trio sonatas", "couperin_concerts": "chamber", "pleyel_quartets": "string quartet",
             "c_schumann_lieder": "voice and piano", "bach_solo": "solo strings and flute"}
REGIONS = {"asia/china": "China", "europa/deutschl": "Germany"}


def make_musa(tracks, beats, unit):
    data = [TrackData(notes=sorted(
        (NoteEvent(round(s * RESOLUTION), round(e * RESOLUTION), p) for s, e, p in notes if e > s),
        key=lambda n: (n.start, n.pitch))) for notes in tracks]
    return musicaiz.Musa.from_score(ScoreData(RESOLUTION, data, [(0, 120)], [(0, beats, unit)]))


# ---------------------------------------------------------------- the pieces: score, boundaries in quarters, bar, beat
def read_dlc(root, name):
    notes = read_notes(notes_file(root, name))
    musa, pickup = to_musa(notes)
    starts = notes.onset[notes.phraseend.fillna("").astype(str).str.contains("{", regex=False)]
    bar = float((notes.ts_beats * 4 / notes.ts_beat_type).mode()[0])
    return musa, sorted({float(t) + pickup for t in starts}), bar, 4 / int(notes.ts_beat_type[0]), None


def read_labels(path):
    """``i4A8B8`` are an introduction of 4 bars and two phrases of 8."""
    return np.cumsum([int(n) for n in re.findall(r"[A-Za-z](\d+)", path.read_text())])


def read_pop(root, name):
    folder = root / "POP909" / name
    melody, chords, position = [], [], 0.0
    for line in (folder / "melody.txt").read_text().splitlines():
        if line.strip():
            pitch, length = map(int, line.split())
            if pitch:
                melody.append((position / 4, (position + length) / 4, pitch))
            position += length
    position = 0.0
    for line in (folder / "finalized_chord.txt").read_text().splitlines():
        if line.strip():
            length = float(line.split()[-1])
            chords += [(position, position + length, 48 + int(p))
                       for p in re.search(r"\[(.*)\]", line)[1].split(",") if p.strip()]
            position += length
    first, second = (read_labels(folder / f"human_label{i}.txt") for i in (1, 2))
    if abs(first[-1] * 4 - position) > 4:  # songs that are not in 4/4, or with bars that were removed
        raise ValueError("The labels do not have the length of the song")
    return make_musa([melody, chords], 4, 4), list(first[:-1] * 4.0), 4.0, 1.0, list(second[:-1] * 4.0)


def read_essen(root, name):
    text = (root / name).read_text(encoding="latin-1")
    meters = set(re.findall(r"^\*M(\S+)", text, re.M))
    meter = re.fullmatch(r"(\d+)/(\d+)", meters.pop()) if len(meters) == 1 else None
    if meter is None:
        raise ValueError("Without a single time signature")
    beats, unit = int(meter[1]), int(meter[2])
    bar = Fraction(4 * beats, unit)
    notes, starts, position, first_bar, tied = [], [], Fraction(0), None, False
    for line in text.splitlines():
        if line.startswith("=") and first_bar is None and position:
            first_bar = position
        if not line or line[0] in "!*=.":
            continue
        if "{" in line:
            starts.append(position)
        number = re.search(r"\d+", line)
        if "q" in line.lower() or number is None:
            continue
        value = Fraction(8) if number[0] == "0" else Fraction(4, int(number[0]))
        length = value * (2 - Fraction(1, 2 ** line.count(".")))
        name_ = re.search(r"([a-gA-G])\1*", line)
        if name_ and "r" not in line:
            letter = name_[0]
            octave = 4 + len(letter) - 1 if letter[0].islower() else 4 - len(letter)
            pitch = 12 * (octave + 1) + {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}[letter[0].lower()]
            pitch += line.count("#") - line.count("-")
            if tied and notes:
                notes[-1][1] = position + length
            else:
                notes.append([position, position + length, pitch])
            tied = "[" in line or "_" in line
        position += length
    if not notes:
        raise ValueError("Without notes")
    pickup = bar - first_bar if first_bar is not None and first_bar < bar else Fraction(0)
    musa = make_musa([[(s + pickup, e + pickup, p) for s, e, p in notes]], beats, unit)
    return musa, [float(s + pickup) for s in starts], float(bar), 4 / unit, None


# ---------------------------------------------------------------- scores
def measure(job):
    corpus, root, name = job
    warnings.simplefilter("ignore")
    try:
        musa, annotated, bar, beat, second = globals()[f"read_{corpus}"](root, name)
    except (ValueError, IndexError) as error:
        return {"corpus": corpus, "name": name, "skipped": str(error)}
    first, last = (f(n.start_ticks for n in musa.notes) / musa.resolution for f in (min, max))

    def inner(times):
        return sorted({t for t in times if first + 1e-6 < t < last - 1e-6})

    annotated = inner(annotated)
    if not annotated:
        return {"corpus": corpus, "name": name, "skipped": "Only one phrase"}
    segments, gpelt = musa.segment(), musa.segment("gpelt")
    found = {}
    for level in LEVELS:
        found[level] = [s.start_tick / musa.resolution for s in getattr(segments, level)]
        found[f"G-PELT {level}"] = [s.start_tick / musa.resolution for s in getattr(gpelt, level)]
    for n in EQUAL_PARTS:
        found[f"every {n} bars"] = np.arange(0, last, n * bar)
        found[f"every {n} bars from the first note"] = np.arange(first, last, n * bar)
    if second is not None:
        found["second person"] = second
    return {
        "corpus": corpus, "name": name, "bars": len(musa.bars) / (len(annotated) + 1),
        "f1": {k: [boundary_f1(annotated, inner(map(float, v)), w) for w in (beat, bar)] for k, v in found.items()},
        "segments": {k: len(inner(map(float, v))) + 1 for k, v in found.items()}, "annotated": len(annotated) + 1,
    }


def groups(piece):
    """The rows of the table where a piece counts."""
    if piece["corpus"] == "dlc":
        folder = piece["folder"]
        yield "Distant Listening Corpus"
        yield "- " + next(p for p, names in PERIODS.items() if folder in names)
        yield "- Not only keyboard" if folder in ENSEMBLES else "- Keyboard"
    elif piece["corpus"] == "pop":
        yield "POP909, Chinese pop"
    else:
        yield "Essen, folk songs"
        region = REGIONS.get("/".join(piece["name"].split("/")[:2]), "Rest of Europe and other countries")
        yield f"- {region}"


def interval(values, repetitions=2000):
    random = np.random.default_rng(0)
    values = np.asarray(values)
    means = values[random.integers(0, len(values), (repetitions, len(values)))].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def report(pieces):
    rows = {}
    for piece in pieces:
        for group in groups(piece):
            rows.setdefault((piece["corpus"], group), []).append(piece)
    for w, window in enumerate(("1 beat", "1 bar")):
        print(f"\nF1 with a tolerance of {window}\n")
        print("| Music | Pieces | Bars per phrase | segment(), phrases | segment(), motifs | G-PELT, phrases "
              "| G-PELT, motifs | Equal parts, best | Second person |")
        print("|---" * 9 + "|")
        for (corpus, group), members in sorted(rows.items(), key=lambda x: x[0][0]):
            def mean(name):
                values = [p["f1"][name][w] for p in members]
                low, high = interval(values)
                return f"{np.mean(values):.3f} ({low:.3f}-{high:.3f})"

            equal = [name for name in members[0]["f1"] if name.startswith("every")]
            best = max(equal, key=lambda name: np.mean([p["f1"][name][w] for p in members]))
            print(f"| {group} | {len(members):,} | {np.median([p['bars'] for p in members]):.1f} | {mean('phrases')} "
                  f"| {mean('motifs')} | {mean('G-PELT phrases')} | {mean('G-PELT motifs')} "
                  f"| {mean(best)}, {best} "
                  f"| {mean('second person') if corpus == 'pop' else '-'} |")
    print("\nSegments per piece")
    for (corpus, group), members in rows.items():
        print(f"  {group}: annotated {np.mean([p['annotated'] for p in members]):.1f}, "
              + ", ".join(f"{k} {np.mean([p['segments'][k] for p in members]):.1f}" for k in LEVELS))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dlc", type=Path)
    parser.add_argument("--pop", type=Path)
    parser.add_argument("--essen", type=Path)
    parser.add_argument("--limit", type=int, default=0, help="pieces of each collection, at regular steps")
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    jobs = []
    if args.dlc:
        with np.load(PREDICTIONS) as data:
            names = [n for n in data.files if n != "qualities" and n not in SEEN]
        jobs.append([("dlc", args.dlc, n) for n in names])
    if args.pop:
        jobs.append([("pop", args.pop, p.name) for p in sorted((args.pop / "POP909").iterdir()) if p.name.isdigit()])
    if args.essen:
        files = sorted(p.relative_to(args.essen).as_posix() for p in args.essen.rglob("*.krn"))
        jobs.append([("essen", args.essen, f) for f in files])
    if args.limit:
        jobs = [[j[int(i)] for i in np.linspace(0, len(j) - 1, min(args.limit, len(j)))] for j in jobs]
    with ProcessPoolExecutor() as pool:
        pieces = list(pool.map(measure, [job for corpus in jobs for job in corpus], chunksize=8))
    for piece in pieces:
        if piece["corpus"] == "dlc":
            piece["folder"] = notes_file(args.dlc, piece["name"]).parent.name
    used = [p for p in pieces if "f1" in p]
    report(used)
    skipped = {}
    for p in pieces:
        if "skipped" in p:
            skipped.setdefault((p["corpus"], p["skipped"][:60]), []).append(p["name"])
    print("\nNot used:", {k: len(v) for k, v in skipped.items()})
    if args.save:
        args.save.write_text(json.dumps({"version": musicaiz.__version__, "pieces": pieces}, indent=1))


if __name__ == "__main__":
    main()
