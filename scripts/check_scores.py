"""Checks what musicaiz does with complete scores, with the ones that come with music21, and compares it with partitura.

    pip install -e . partitura music21 verovio
    python scripts/check_scores.py

- Humdrum: the notes that it reads, against partitura and against the Humdrum importer of verovio.
- MusicXML, MEI and Humdrum: what is still there after writing each score and reading it again.
- The names of the notes that ``spell`` gives, against the ones of the scores and against partitura.
- The parameters of a performance in a match file, against partitura. The performances are made up from the scores.
"""

import argparse
import contextlib
import io
import random
import tempfile
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

warnings.simplefilter("ignore")
UNITS = 3360


def corpus():
    import music21

    return Path(music21.__file__).parent / "corpus"


def notes_of(score, names=True):
    f = UNITS / score.resolution
    return Counter(
        (round(n.start * f), round(n.end * f), n.pitch, *(n.spelling or () if names else ()))
        for t in score.tracks for n in t.notes)


def contents(score):
    """Everything that a score has, with the ticks in the same unit."""
    f = UNITS / score.resolution

    def at(tick):
        return round(tick * f)
    tracks = score.tracks
    return {
        "notes": notes_of(score),
        "slurs": Counter((at(s.start_tick), at(s.end_tick), s.pitch, s.end_pitch) for t in tracks for s in t.slurs),
        "articulations": Counter((at(n.start), n.pitch, a) for t in tracks for n in t.notes for a in n.articulations),
        "ornaments": Counter((at(n.start), n.pitch, a) for t in tracks for n in t.notes for a in n.ornaments),
        "grace notes": Counter((at(g.tick), g.pitch) for t in tracks for g in t.grace_notes),
        "dynamics and hairpins": Counter((at(d.tick), d.kind, d.text) for t in tracks for d in t.directions if d.kind != "words"),
        "syllables": Counter((at(tick), text) for t in tracks for tick, text in t.lyrics),
        "bars": Counter((at(a), at(b), n, d) for a, b, n, d in score.bars()),
        "key signatures": Counter((at(tick), k) for tick, k, _ in score.key_signatures),
    }


def as_partitura(array):
    first = array["onset_quarter"].min()
    return Counter((round(float(o - first), 2), round(float(d), 2), int(p)) for o, d, p in zip(
        array["onset_quarter"], array["duration_quarter"], array["pitch"]) if d > 0)


def from_zero(score):
    notes = notes_of(score, False)
    first = min(notes)[0]
    return Counter({(round((a - first) / UNITS, 2), round((b - a) / UNITS, 2), p): 0 for a, b, p in notes}) + Counter(
        (round((a - first) / UNITS, 2), round((b - a) / UNITS, 2), p) for a, b, p in notes.elements())


def check_kern(path):
    """Notes of a Humdrum file, and how many are the same in the other libraries."""
    import partitura
    import verovio

    from musicaiz.io import read_score

    score = read_score(path)
    result = Counter(files=1, notes=sum(notes_of(score).values()))
    mine = from_zero(score)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            other = as_partitura(partitura.load_kern(str(path)).note_array())
        result += Counter({"partitura, files": 1, "partitura, of": sum(mine.values()),
                           "partitura, equal files": mine == other, "partitura, equal": sum((mine & other).values())})
    except Exception:
        result["partitura, errors"] += 1
    verovio.enableLog(verovio.LOG_OFF)
    tool = verovio.toolkit()
    if tool.loadFile(str(path)):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "x.mei"
            file.write_text(tool.getMEI(), encoding="utf-8", errors="replace")
            other = from_zero(read_score(file))
        result += Counter({"verovio, files": 1, "verovio, of": sum(mine.values()),
                           "verovio, equal files": mine == other, "verovio, equal": sum((mine & other).values())})
    return result


def check_writing(path):
    """What is kept after writing a score and reading it again."""
    from musicaiz.io import read_score
    from musicaiz.loaders import Musa

    before = read_score(path)
    result = Counter()
    if not any(t.notes for t in before.tracks):
        return result
    expected = contents(before)
    with tempfile.TemporaryDirectory() as folder:
        for extension in (".musicxml", ".mei", ".krn"):
            file = Path(folder) / f"x{extension}"
            Musa.from_score(before).save(file)
            found = contents(read_score(file))
            result[extension, "scores"] += 1
            for name, items in expected.items():
                result[extension, name, "all"] += sum(items.values())
                result[extension, name, "kept"] += sum((items & found[name]).values())
    return result


def check_names(path):
    from partitura.musicanalysis import estimate_spelling as partitura_spelling

    from musicaiz.features import estimate_spelling
    from musicaiz.io import read_score

    score = read_score(path)
    notes = sorted((n.start, n.pitch, n.spelling) for t in score.tracks if not t.is_drum for n in t.notes if n.spelling)
    if not 30 <= len(notes) <= 8000:
        return Counter()
    pitches = [n[1] for n in notes]
    table = np.array([(n[0], 1, n[1]) for n in notes], dtype=[("onset_beat", "f4"), ("duration_beat", "f4"), ("pitch", "i4")])
    other = partitura_spelling(table)
    return Counter({
        "pieces": 1, "notes": len(notes),
        "musicaiz": sum(a[:2] == n[2][:2] for a, n in zip(estimate_spelling(pitches), notes)),
        "partitura": sum((s, int(a)) == n[2][:2] for s, a, n in zip(other["step"].tolist(), other["alter"], notes)),
    })


def check_match(path):
    """The largest difference in each parameter of a performance that is made up."""
    import partitura
    from partitura.musicanalysis.performance_codec import encode_performance
    from partitura.performance import Performance, PerformedPart

    import musicaiz

    random_ = np.random.default_rng(0)
    part = partitura.score.merge_parts(partitura.load_musicxml(str(path), force_note_ids=True).parts)
    table = np.sort(part.note_array(), order="onset_beat")
    if (table["duration_beat"] <= 0).any():  # each library does something else with the grace notes
        return None
    moments = np.unique(table["onset_beat"].astype(float))
    clock = 1 + np.append(0, np.cumsum(np.diff(moments) * (0.5 + 0.1 * np.sin(np.arange(len(moments) - 1) / 9))))
    notes, alignment = [], []
    for i, n in enumerate(table):
        start = float(np.interp(n["onset_beat"], moments, clock) + random_.normal(0, 0.015))
        length = max(float(n["duration_beat"]) * 0.5 * random_.uniform(0.6, 1.1), 0.05)
        notes.append({"id": f"p{i}", "midi_pitch": int(n["pitch"]), "note_on": start, "note_off": start + length,
                      "track": 0, "channel": 1, "velocity": int(random_.integers(30, 100))})
        if i % 17 == 3:
            alignment += [{"label": "deletion", "score_id": str(n["id"])}, {"label": "insertion", "performance_id": f"p{i}"}]
        else:
            alignment.append({"label": "match", "score_id": str(n["id"]), "performance_id": f"p{i}"})
    with tempfile.TemporaryDirectory() as folder:
        file, again = Path(folder) / "x.match", Path(folder) / "y.match"
        partitura.save_match(
            alignment, Performance([PerformedPart(notes, id="P")]), partitura.score.Score([part]), str(file),
            assume_unfolded=True)
        matched = musicaiz.load_match(file)
        matched.save(again)
        mine = matched.expression()
        performance, alignment, score = partitura.load_match(str(file), create_score=True)
        other, ids = encode_performance(score, performance, alignment)
        same = len(partitura.load_match(str(again), create_score=True)[0].note_array()) == len(matched.performance.notes)
    places = {n["id"]: (float(n["onset_beat"]), int(n["pitch"])) for n in score.note_array()}
    order = sorted(range(len(ids)), key=lambda i: places[ids[i]])
    other = other[order]
    if len(other) != len(mine):
        return None
    # the last moment has no next one, so its tempo is a convention, which is another one in partitura
    inside = mine["onset_beat"] < mine["onset_beat"].max()
    # where the clock was corrected because a chord was played before the previous one, partitura takes another tempo
    apart = int((np.abs(mine["articulation"] - other["articulation_log"])[inside] > 1e-3).sum())
    return (len(mine), apart, same, *(
        float(np.abs(mine[a] - scale * other[b])[inside].max()) for a, b, scale in (
            ("beat_period", "beat_period", 1), ("velocity", "velocity", 127), ("timing", "timing", 1),
            ("articulation", "articulation_log", 1))))


def safely(job):
    function, path = job
    try:
        return function(path)
    except Exception as error:
        return f"{path.name}: {error!r}"[:200]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=150, help="Scores of each check.")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    choose = random.Random(0)
    base = corpus()
    kern = sorted(base.rglob("*.krn"))
    xml = sorted([*base.rglob("*.mxl"), *base.rglob("*.xml")])
    # half of the kern files are not masses of Palestrina, although most of the corpus is
    others = [f for f in kern if "palestrina" not in str(f)]
    kern = others + choose.sample([f for f in kern if "palestrina" in str(f)], max(args.limit // 2 - len(others), 0))
    by_folder = {}
    for file in choose.sample(xml, len(xml)):
        by_folder.setdefault(file.relative_to(base).parts[0], []).append(file)
    mixed = []  # one of each folder, again and again
    while len(mixed) < min(args.limit, len(xml)):
        mixed += [files.pop() for files in by_folder.values() if files]
    mixed = mixed[:args.limit]
    chorales = [f for f in xml if "/bach/" in f.as_posix()]
    match = choose.sample(chorales, min(args.limit // 3, len(chorales)))

    with ProcessPoolExecutor(args.workers) as pool:
        for title, function, files in (
            ("Humdrum files", check_kern, kern), ("Written and read again", check_writing, mixed),
            ("Names of the notes", check_names, mixed), ("Match files", check_match, match),
        ):
            print(f"\n{title}")
            results = list(pool.map(safely, [(function, f) for f in files]))
            for error in [r for r in results if isinstance(r, str)]:
                print("  error", error)
            results = [r for r in results if r is not None and not isinstance(r, str)]
            if function is check_match:
                table = np.array(results, dtype=float)
                print(f"  {len(table)} performances, {int(table[:, 0].sum())} notes. Read by partitura: {int(table[:, 2].sum())}")
                print("  largest difference: tempo {:.1e}, velocity {:.1e}, timing {:.1e}".format(*table[:, 3:6].max(0)))
                print(f"  articulation: it is different in {int(table[:, 1].sum())} notes")
                continue
            total = sum(results, Counter())
            if function is check_writing:
                for extension in (".musicxml", ".mei", ".krn"):
                    print(f"  {extension}, {total[extension, 'scores']} scores: " + ", ".join(
                        f"{key[1]} {total[extension, key[1], 'kept']}/{number}" for key, number in total.items()
                        if key[0] == extension and key[-1] == "all"))
            else:
                print("  " + ", ".join(f"{k} {v}" for k, v in total.items()))


if __name__ == "__main__":
    main()
