"""Makes the web page of a listening study.

    pip install -e . music21
    python listening_study/build.py study --system fakes=js-fakes/midi
    python listening_study/build.py study --reference real/ --system real=other_real/ --system mine=generated/

It writes ``study/index.html``, one file without anything external, that is what the participants open.
The rest of the folder is for the analysis: ``key.json`` says which system made each excerpt, so do not
publish it until the study ends.

Without ``--reference`` the reference is Bach, and the study has these systems to cover from good to bad music:
``bach``, two small models (``chords`` and ``voices``, the ones of examples/evaluate_your_model.ipynb) and
chorales damaged on purpose (``pitches``, ``rhythm`` and ``shuffle``). No chorale is used twice.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

import musicaiz
from musicaiz.io import NoteEvent, ScoreData, TrackData

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from validate_evaluation import pitches, rhythm, shuffle  # noqa: E402

RESOLUTION = 480
DAMAGE = {"pitches": (pitches, 0.1), "rhythm": (rhythm, 0.3), "shuffle": (shuffle, 1.0)}
PARTICIPANTS = 240  # different lists
FILES = {".mid", ".midi", ".musicxml", ".mxl", ".xml", ".abc"}


def excerpt(score, bars):
    """The first complete bars, without tempo nor dynamics, so only the notes change. None if it is too short."""
    lines = [b[:2] for b in score.bars()]
    usual = np.median([b - a for a, b in lines])
    first = next((i for i, (a, b) in enumerate(lines) if b - a == usual), 0)
    chosen = lines[first:first + bars]
    if len(chosen) < bars:
        return None
    start, end = chosen[0][0], chosen[-1][1]

    def tick(value):
        return round((min(max(value, start), end) - start) * RESOLUTION / score.resolution)

    tracks = []
    for t in score.tracks:
        notes = [NoteEvent(tick(n.start), tick(n.end), n.pitch) for n in t.notes if n.start < end and n.end > start]
        notes = [n for n in notes if n.end > n.start]
        if notes and not t.is_drum:
            tracks.append(TrackData(notes=notes))
    _, numerator, denominator = max((s for s in score.time_signatures if s[0] <= start), default=(0, 4, 4))
    # a file that starts with a long silence is not useful
    if not tracks or min(n.start for t in tracks for n in t.notes) >= 4 * RESOLUTION:
        return None
    return ScoreData(RESOLUTION, tracks, [(0, 90)], [(0, numerator, denominator)])


def read(paths, bars, how_many):
    result = []
    for path in paths:
        try:
            piece = excerpt(musicaiz.load(path).to_score(), bars)
        except Exception as error:  # one bad file does not stop the study
            print(f"{path}: {error}", file=sys.stderr)
            continue
        if piece is not None:
            result.append((Path(path).name, piece))
        if len(result) == how_many:
            break
    return result


def folder(path, random_state):
    files = sorted(str(p) for p in Path(path).rglob("*") if p.suffix.lower() in FILES)
    random_state.shuffle(files)
    return files


# ---------------------------------------------------------------- the study of Bach
def small_models(training, bars, how_many, rng):
    """Markov chains with a chord in each beat: of the four voices together, and of each one alone."""
    rows = []
    for _, score in training:
        beats = []
        for tick in range(0, score.end, RESOLUTION):
            beat = [next((n.pitch for n in t.notes if n.start <= tick < n.end), None) for t in score.tracks]
            if len(beat) == 4 and None not in beat:
                beats.append(tuple(beat))
        if len(beats) > 1:
            rows.append(beats)

    def learn(sequences):
        table = {}
        for s in sequences:
            for now, following in zip(s, s[1:]):
                table.setdefault(now, []).append(following)
        return table

    def generate(table, start):
        sequence = [start]
        while len(sequence) < 4 * bars:
            sequence.append(rng.choice(table.get(sequence[-1]) or sorted(table)))
        return sequence

    def score_of(beats):
        return ScoreData(RESOLUTION, [
            TrackData(notes=[NoteEvent(i * RESOLUTION, (i + 1) * RESOLUTION, p) for i, p in enumerate(voice)])
            for voice in zip(*beats)
        ], [(0, 90)], [(0, 4, 4)])

    chords = learn(rows)
    voices = [learn([[beat[v] for beat in piece] for piece in rows]) for v in range(4)]
    starts = [rng.choice(rows)[0] for _ in range(2 * how_many)]
    return {
        "chords": [(f"chords {i}", score_of(generate(chords, s))) for i, s in enumerate(starts[:how_many])],
        "voices": [
            (f"voices {i}", score_of(list(zip(*(generate(voices[v], s[v]) for v in range(4))))))
            for i, s in enumerate(starts[how_many:])
        ],
    }


def bach_study(bars, how_many, rng):
    import music21

    files = sorted(str(p) for p in music21.corpus.getComposer("bach") if str(p).endswith(".mxl"))
    rng.shuffle(files)
    pieces = [p for p in read(files, bars, None) if len(p[1].tracks) == 4 and p[1].time_signatures[0][1:] == (4, 4)]
    take = iter(pieces)

    def some(n):
        return [next(take) for _ in range(n)]

    systems = {"bach": some(how_many)}
    for i, (name, (change, level)) in enumerate(DAMAGE.items()):
        systems[name] = some(how_many)
        for j, (_, score) in enumerate(systems[name]):
            change(score, level, np.random.RandomState([i, j]))
            for t in score.tracks:
                t.notes.sort(key=lambda n: (n.start, n.pitch))
    practice = some(2)
    reference = some(100)
    systems.update(small_models(list(take), bars, how_many, rng))
    pitches(practice[1][1], 0.6, np.random.RandomState(0))
    return systems, reference, practice


# ---------------------------------------------------------------- who hears what
def playlists(ids, each, repeats, rng):
    """The excerpts of every participant. All the excerpts are heard the same number of times, and each
    participant hears the same number of each system, without two of the same system in a row if possible."""
    lists = []
    left = {name: [] for name in ids}
    for _ in range(PARTICIPANTS):
        for name, group in ids.items():
            # everybody has heard all of them, so they are dealt again in another order
            left[name] = left[name] or rng.sample(group, len(group))
        heard = {name: [left[name].pop() for _ in range(each)] for name in ids}
        order = []
        for _ in range(each):
            turn = sorted(heard)
            rng.shuffle(turn)
            if order and len(turn) > 1 and turn[0] == order[-1][0]:
                turn.append(turn.pop(0))
            order += [(name, heard[name].pop()) for name in turn]
        order = [i for _, i in order]
        # some of the first ones come back at the end, to know how consistent each participant is
        lists.append(order + rng.sample(order[:len(order) // 2], repeats))
    return lists


def to_page(score):
    """[start, length, pitch] in quarters."""
    return [
        [round(n.start / score.resolution, 4), round((n.end - n.start) / score.resolution, 4), n.pitch]
        for t in score.tracks for n in t.notes
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--system", action="append", default=[], metavar="NAME=FOLDER", help="the music of a model")
    parser.add_argument("--reference", metavar="FOLDER", help="real music that nobody hears. By default, Bach")
    parser.add_argument("--excerpts", type=int, default=32, help="of each system (default: 32)")
    parser.add_argument("--each", type=int, default=4, help="that a participant hears of each system (default: 4)")
    parser.add_argument("--repeats", type=int, default=3, help="that a participant hears twice (default: 3)")
    parser.add_argument("--bars", type=int, default=6, help="of each excerpt (default: 6)")
    parser.add_argument("--contact", default="", help="who answers questions, shown in the page")
    parser.add_argument("--endpoint", default="", help="https address that receives the answers by POST. Without it, "
                        "nothing is sent: the participant downloads a file and gives it to you")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.endpoint and not args.endpoint.startswith("https://"):
        parser.error("the endpoint must start with https://")
    if args.excerpts % args.each:
        parser.error("--excerpts must be a multiple of --each")
    rng = random.Random(args.seed)

    if args.reference:
        found = read(folder(args.reference, rng), args.bars, 102)
        systems, reference, practice = {}, found[:-2], found[-2:]
        if len(reference) < 20:
            parser.error("the reference needs at least 22 pieces")
        pitches(practice[1][1], 0.6, np.random.RandomState(0))
    else:
        systems, reference, practice = bach_study(args.bars, args.excerpts, rng)
    for item in args.system:
        name, _, path = item.partition("=")
        if not path or name in systems:
            parser.error(f"--system must be NAME=FOLDER, with a new name: {item}")
        systems[name] = read(folder(path, rng), args.bars, args.excerpts)
    if len(systems) < 2:
        parser.error("at least two systems are needed. One of them should be real music")
    for name, pieces in systems.items():
        if len(pieces) < args.excerpts:
            parser.error(f"{name} only has {len(pieces)} pieces of {args.bars} bars")

    out = args.out
    if out.exists() and any(out.iterdir()):
        parser.error(f"{out} is not empty")
    (out / "excerpts").mkdir(parents=True)
    (out / "reference").mkdir()
    # the names must not tell the system
    names = [f"x{i:03}" for i in range(sum(map(len, systems.values())))]
    rng.shuffle(names)
    ids, key, music = {}, {}, {}
    for system, pieces in systems.items():
        ids[system] = [names.pop() for _ in pieces]
        for i, (source, score) in zip(ids[system], pieces):
            key[i] = {"system": system, "source": source}
            music[i] = to_page(score)
            musicaiz.Musa.from_score(score).save(out / "excerpts" / f"{i}.mid")
    for i, (_, score) in enumerate(reference):
        musicaiz.Musa.from_score(score).save(out / "reference" / f"{i:03}.mid")
    for i, (_, score) in enumerate(practice):
        music[f"practice{i}"] = to_page(score)

    study = f"{args.out.name}-{args.seed}"
    data = {
        "study": study, "music": dict(sorted(music.items())), "lists": playlists(ids, args.each, args.repeats, rng),
        "practice": ["practice0", "practice1"], "contact": args.contact, "endpoint": args.endpoint,
    }
    page = (Path(__file__).parent / "page.html").read_text(encoding="utf-8")
    # "</" would close the script
    text = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    (out / "index.html").write_text(page.replace("/*DATA*/null", text), encoding="utf-8")
    settings = {k: v for k, v in vars(args).items() if k != "out"}
    (out / "key.json").write_text(json.dumps(
        {"study": study, "musicaiz": musicaiz.__version__, "settings": settings, "excerpts": dict(sorted(key.items()))},
        indent=1) + "\n", encoding="utf-8")
    quarters = np.mean([max(s + d for s, d, _ in music[i]) for i in key])
    trials = len(data["lists"][0])
    print(f"{len(key)} excerpts of {len(systems)} systems. Each participant hears {trials}, "
          f"about {trials * (quarters * 60 / 90 + 12) / 60:.0f} minutes. Open {out / 'index.html'}")


if __name__ == "__main__":
    main()
