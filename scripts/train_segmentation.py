"""Trains the model of ``Musa.segment`` and measures it with cross-validation.

    curl -L -o PDMX.tar.gz https://huggingface.co/datasets/openmusic/pdmx/resolve/main/PDMX.tar.gz
    git clone https://github.com/ccarh/essen-folksong-collection
    pip install -e .[datasets] mir_eval music21 scikit-learn torch
    python scripts/train_segmentation.py path/to/BPS_FH_Dataset PDMX.tar.gz --essen essen-folksong-collection [--write]

There are three collections, and all of them can be used commercially:

- The 32 movements of BPS-FH, with their sections, phrases and motifs. The network of the phrases also gets excerpts of them.
- The chorales of Bach that come with music21, where the phrases end at the fermatas. They train the motifs and the phrases.
- Songs with lyrics of PDMX, in the public domain. A phrase is a line of the lyrics: it starts with a capital letter after a
  punctuation mark. Each song is used twice, only the melody and all the voices. One of every five songs is not used to
  train, and it is measured. The songs whose title is in the Essen collection are left out, because it is a test
  (``validate_segmentation.py``) and it is only read for that.

``BIAS``, ``STRENGTH`` and the size of the network were chosen with those songs and with movements of the Distant Listening
Corpus that are not in the test: between values with the same F1, the ones that give the right number of phrases. With ``--write``
the models trained with every piece are saved in the library. It takes 9 minutes.

The protocol ``mz-1`` of ``evaluate`` uses the regressions of ``_boundary_weights.py``. If they change, keep the ones of
version 1.0 for it (``segment_mz1``).
"""

import argparse
import csv
import hashlib
import io
import json
import re
import tarfile
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import astuple, dataclass, field
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.linear_model import LogisticRegression

import musicaiz
from evaluate_bps_fh import load_boundaries, load_sonata
from musicaiz._nn import WEIGHTS
from musicaiz.features.boundaries import (
    MEAN_LOG_BARS, PHRASE_BARS, BeatGrid, BoundaryModel, best_boundaries, boundary_scores, feature_matrix, phrase_scores,
    piece_measures, regular_boundaries
)
from musicaiz.io import NoteEvent, ScoreData, TrackData

LEVELS = {"section": "high", "phrase": "mid", "motif": "low"}  # from the longest to the shortest
OUTPUT = Path(musicaiz.__file__).parent / "features" / "_boundary_weights.py"
FOLDS = 8
CHORALES = 200
RESOLUTION = 480
# The network of the phrases
HIDDEN, DROPOUT, EPOCHS, BATCH, RATE, DECAY = 32, 0.2, 8, 512, 3e-3, 1e-2
SHARES = {"sonatas": 1.0, "excerpts": 1.0, "chorales": 0.7, "melodies": 1.0, "songs": 1.0}  # weight of each collection
MEAN, DEVIATION = (0.3, 0.8, 3.6, 3.5, 2.8), (0.6, 0.5, 1.0, 1.0, 1.4)  # of piece_measures, approximately
BIAS, STRENGTH = 0.6, 0.5
EXCERPTS = 8  # of each movement
# Words that also have a capital letter inside a line
CAPITALS = set("""i i'm i'll i've i’m i’ll i’ve god lord jesus christ he him his thee thou thy thine king saviour savior father
son holy spirit o oh lamb zion jerusalem heaven my""".split())


@dataclass
class Piece:
    corpus: str
    name: str
    matrix: np.ndarray
    beats_per_bar: int
    boundaries: Dict[str, List[int]]
    measures: np.ndarray = field(default=None)
    first: int = 0  # beat of the first note

    @property
    def bars(self):
        return len(self.matrix) / self.beats_per_bar


def f1(found, reference, window):
    """F1 of the inner boundaries. Both lists are sorted, so a greedy match is the best one."""
    if not found or not reference:
        return 0.0
    i = j = hits = 0
    while i < len(found) and j < len(reference):
        distance = found[i] - reference[j]
        if abs(distance) <= window:
            hits, i, j = hits + 1, i + 1, j + 1
        elif distance < 0:
            i += 1
        else:
            j += 1
    return 2 * hits / (len(found) + len(reference))


def score(found, piece, level):
    """F1 with a tolerance of 1 beat and of 1 bar."""
    return [f1(found, piece.boundaries[level], window) for window in (1, piece.beats_per_bar)]


def make_piece(corpus, name, musa) -> Piece:
    grid = BeatGrid.from_musa(musa)
    first = int(grid.starts.min() + 1e-6)
    return Piece(corpus, name, feature_matrix(grid), grid.beats_per_bar, {}, piece_measures(grid), first)


def sonata(args):
    root, number = args
    piece = make_piece("sonatas", str(number), load_sonata(root, number))
    for level, name in LEVELS.items():
        piece.boundaries[level] = [b for b in load_boundaries(root, number, name) if 0 < b < len(piece.matrix)]
    return piece


def load_sonatas(root, pool):
    return list(pool.map(sonata, [(root, i) for i in range(1, 33)]))


def chorale(path):
    from music21 import converter, expressions, meter

    try:
        score21 = converter.parse(path)
    except Exception:
        return None
    signatures = {s.ratioString: s for s in score21.recurse().getElementsByClass(meter.TimeSignature)}
    if len(score21.parts) != 4 or len(signatures) != 1:
        return None
    signature, = signatures.values()
    bar = signature.barDuration.quarterLength
    first = score21.parts[0].getElementsByClass("Measure")[0]
    pickup = float(first.paddingLeft or max(0, bar - first.duration.quarterLength))
    track, ends = TrackData(), set()
    for i, part in enumerate(score21.parts):
        for note in part.flatten().stripTies().notes:
            start, end = float(note.offset) + pickup, float(note.offset + note.quarterLength) + pickup
            for pitch in note.pitches:
                track.notes.append(NoteEvent(round(start * RESOLUTION), round(end * RESOLUTION), pitch.midi))
            if i == 0 and any(isinstance(e, expressions.Fermata) for e in note.expressions):
                ends.add(int(end * signature.denominator / 4 + 1e-6))
    track.notes = sorted((n for n in track.notes if n.end > n.start), key=lambda n: (n.start, n.pitch))
    signatures = [(0, signature.numerator, signature.denominator)]
    piece = make_piece(
        "chorales", Path(path).stem, musicaiz.Musa.from_score(ScoreData(RESOLUTION, [track], [(0, 120)], signatures)))
    ends = sorted(b for b in ends if 0 < b < len(piece.matrix))
    if len(ends) < 2:
        return None
    piece.boundaries = {"motif": ends, "phrase": ends}
    return piece


def load_chorales(pool):
    from music21 import corpus

    paths = sorted(str(p) for p in corpus.getComposer("bach") if p.name.startswith("bwv") and p.suffix == ".mxl")
    paths = np.random.default_rng(0).permutation(paths)[:CHORALES]
    return [p for p in pool.map(chorale, paths, chunksize=4) if p]


def excerpts(args):
    """Parts of 16 to 90 bars of a movement, so the network does not think that a short piece cannot be a sonata."""
    root, number = args
    musa, random = load_sonata(root, number), np.random.default_rng(number)
    phrases = load_boundaries(root, number, LEVELS["phrase"])
    beats, pieces = [b.start_ticks for b in musa.beats], []
    for _ in range(EXCERPTS):
        size = int(np.exp(random.uniform(np.log(16), np.log(90))))
        start = int(random.integers(0, max(1, len(musa.bars) - size)))
        if random.random() < 0.6:  # most of them start with a phrase
            start = musa.beats[min(int(random.choice(phrases)), len(beats) - 1)].bar_idx
        bars = musa.bars[start:start + size]
        first, last = bars[0].start_ticks, bars[-1].end_ticks
        notes = [
            NoteEvent(n.start_ticks - first, min(n.end_ticks, last) - first, n.pitch, 80)
            for n in musa.notes if first <= n.start_ticks < last
        ]
        meter = {(b.time_sig.num, b.time_sig.denom) for b in bars}
        if len(meter) > 1 or len(notes) < 40:
            continue
        data = ScoreData(musa.resolution, [TrackData(notes=notes)], [(0, 120)], [(0, *meter.pop())])
        piece = make_piece("excerpts", str(number), musicaiz.Musa.from_score(data))
        inside = [int(b - beats.index(first)) for b in phrases]
        piece.boundaries["phrase"] = [b for b in inside if piece.first < b < len(piece.matrix)]
        if len(piece.boundaries["phrase"]) > 1:
            pieces.append(piece)
    return pieces


def is_validation(name: str) -> bool:
    return int(hashlib.md5(name.encode()).hexdigest(), 16) % 5 == 0


def simple(text: str) -> str:
    return re.sub(r"[^a-zäöüßé]", "", text.lower())


def read_songs(file, essen, pool):
    """The melody and all the voices of the songs of PDMX, with the lines of their lyrics as phrases."""
    titles = set()
    for path in essen.rglob("*.krn"):
        lines = path.read_text(encoding="latin-1").splitlines()
        titles |= {simple(line.split(":", 1)[1]) for line in lines if line.startswith("!!!OTL")}
    csv.field_size_limit(10 ** 9)

    def is_song(row):
        if row["subset:deduplicated"] != "True" or int(row["n_lyrics"] or 0) < 30 or int(row["n_tracks"]) > 6:
            return False
        if not 8 <= float(row["song_length.bars"] or 0) <= 130 or int(row["n_notes"]) < 30:
            return False
        names = {simple(t) for t in (row["title"], row["song_name"], row["title"].split(" - ")[0])}
        return not any(len(name) > 5 and name in titles for name in names)

    jobs, pieces, chosen = [], [], set()
    with tarfile.open(file, "r|gz") as tar:
        for member in tar:
            name = member.name.split("PDMX/", 1)[-1]
            if name == "PDMX.csv":
                table = csv.DictReader(io.StringIO(tar.extractfile(member).read().decode()))
                chosen = {row["path"][2:] for row in table if is_song(row)}
            elif name in chosen:
                jobs.append((name, tar.extractfile(member).read()))
            if len(jobs) == 2000:
                pieces += [p for found in pool.map(song, jobs, chunksize=50) for p in found]
                jobs = []
    return pieces + [p for found in pool.map(song, jobs, chunksize=50) for p in found]


def line_starts(lyrics):
    """Where the lines of the lyrics start, or None if it is not clear."""
    lyrics = [(tick, re.sub(r"^\W*\d+\W*", "", text).strip()) for tick, text in lyrics]
    lyrics = sorted(((tick, text) for tick, text in lyrics if re.search(r"\w", text)), key=lambda x: x[0])
    if len(lyrics) < 24 or len({tick for tick, _ in lyrics}) < 0.96 * len(lyrics):  # more than one voice
        return None
    starts, unclear = [lyrics[0][0]], 0
    for (before, last), (tick, text) in zip(lyrics, lyrics[1:]):
        word = text.lstrip("\"'“‘([-–— ")
        if tick == before or text.startswith("-") or not word or not word[0].isupper():
            continue
        if re.search(r"[,.;:!?—][\"'”’)]*$", last):
            starts.append(tick)
        elif word.lower().strip(",.;:!?") not in CAPITALS:
            unclear += 1
    return starts if len(starts) >= 4 and unclear <= 0.25 * len(starts) else None


def song(job) -> List[Piece]:
    name, text = job
    data = json.loads(text)
    resolution, tracks = data["resolution"], data["tracks"]
    meters = {(t["numerator"], t["denominator"]) for t in data["time_signatures"]}
    lines = sorted({b["time"] for b in data["barlines"]})
    if len(meters) != 1 or any(t["is_drum"] for t in tracks) or len(lines) < 9 or lines[0] != 0:
        return []
    beats, unit = meters.pop()
    bar = 4 * beats / unit * resolution
    pickup = bar - lines[1] if lines[1] < bar - 1 else 0
    place = (np.array(lines[1:]) - lines[1]) % bar
    if np.mean((place > 1) & (place < bar - 1)) > 0.15:  # some bars do not have the right length
        return []
    singer = next((i for i, t in enumerate(tracks) if t.get("lyrics")), None)
    lyrics = data["lyrics"] if singer is None else tracks[singer]["lyrics"]
    starts = line_starts([(x["time"], x["lyric"]) for x in lyrics])
    if starts is None:
        return []
    voices = [[(n["time"], n["time"] + n["duration"], n["pitch"]) for n in t["notes"] if not n["is_grace"]] for t in tracks]
    highest = {}
    for note in voices[singer or 0]:
        if note[0] not in highest or note[2] > highest[note[0]][2]:
            highest[note[0]] = note
    melody = [highest[tick] for tick in sorted(highest)]
    melody = [(s, min(e, after[0]), p) for (s, e, p), after in zip(melody, [*melody[1:], (10 ** 12,)])]
    starts = [tick for tick in starts if tick in highest]
    if len(melody) < 24 or len(starts) < 2 or not 1 <= np.median(np.diff(starts)) / bar <= 9:
        return []

    pieces = []
    for corpus, chosen in (("melodies", [melody]), ("songs", [v for v in voices if v])):
        if corpus == "songs" and sum(map(len, chosen)) < 1.6 * len(melody):
            continue
        scale = RESOLUTION / resolution
        made = [TrackData(notes=sorted(
            (NoteEvent(round((s + pickup) * scale), round((e + pickup) * scale), p) for s, e, p in v if e > s),
            key=lambda n: (n.start, n.pitch))) for v in chosen]
        piece = make_piece(corpus, name, musicaiz.Musa.from_score(ScoreData(RESOLUTION, made, [(0, 120)], [(0, beats, unit)])))
        places = [(tick + pickup) / resolution * unit / 4 for tick in starts]
        found = sorted({round(p) for p in places if abs(p - round(p)) < 1e-6})
        piece.boundaries["phrase"] = [b for b in found if piece.first < b < len(piece.matrix)]
        if len(piece.boundaries["phrase"]) > 1:
            pieces.append(piece)
    return pieces


def usual_lengths(pieces):
    """How often a phrase has the usual length of its piece, or its half or double, and how that length depends on the bars."""
    totals = {c: sum(p.corpus == c for p in pieces) for c in {p.corpus for p in pieces}}
    equal, double, others, chosen, shares = [], [], [], [], []
    for p in pieces:
        lengths = np.diff([p.first, *p.boundaries["phrase"]]) / p.beats_per_bar
        same = [np.sum(abs(lengths - n) < 1e-6) for n in PHRASE_BARS]
        near = [np.sum((abs(lengths - n / 2) < 1e-6) | (abs(lengths - n * 2) < 1e-6)) for n in PHRASE_BARS]
        if any(same):
            usual = PHRASE_BARS[int(np.argmax([a + 0.3 * b for a, b in zip(same, near)]))]
        else:
            usual = min(PHRASE_BARS, key=lambda n: abs(np.log(np.median(lengths) / n)))
        i, share = PHRASE_BARS.index(usual), 1 / totals[p.corpus]
        equal.append(share * same[i] / len(lengths))
        double.append(share * near[i] / len(lengths))
        rest = lengths[abs(lengths - usual) > 1e-6]
        others += [(np.log(x / usual) ** 2, share / len(lengths)) for x in rest]
        chosen.append((np.log(p.bars), np.log(usual)))
        shares.append(share)
    distance, weight = np.array(others).T
    (x, y), shares = np.array(chosen).T, np.array(shares)
    slope, intercept = np.linalg.lstsq(np.c_[x, np.ones(len(x))] * shares[:, None] ** 0.5, y * shares ** 0.5, rcond=None)[0]
    spread = np.sqrt((shares * (y - slope * x - intercept) ** 2).sum() / shares.sum())
    deviation = np.sqrt((distance * weight).sum() / weight.sum())
    return np.array([sum(equal) / shares.sum(), sum(double) / shares.sum(), deviation, slope, intercept, spread, STRENGTH])


def train_network(pieces) -> Dict[str, np.ndarray]:
    """The second half of the score of the phrases, with the parameters of regular_boundaries."""
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(0)
    totals = {c: sum(len(p.matrix) for p in pieces if p.corpus == c) for c in {p.corpus for p in pieces}}
    inputs, answers, weights = [], [], []
    for p in pieces:
        measures = np.tile((p.measures - np.array(MEAN)) / np.array(DEVIATION), (len(p.matrix), 1))
        answer = np.zeros(len(p.matrix))
        answer[p.boundaries["phrase"]] = 1
        inputs.append(np.c_[p.matrix / 2, measures][p.first + 1:])
        answers.append(answer[p.first + 1:])
        weights.append(np.full(len(answers[-1]), SHARES[p.corpus] / totals[p.corpus]))
    x, y, weights = (torch.from_numpy(np.concatenate(a).astype(np.float32)) for a in (inputs, answers, weights))
    weights /= weights.mean()
    model = nn.Sequential(
        nn.Linear(x.shape[1], HIDDEN), nn.ReLU(), nn.Dropout(DROPOUT),
        nn.Linear(HIDDEN, HIDDEN), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(HIDDEN, 1),
    )
    optimizer = torch.optim.AdamW(model.parameters(), RATE, weight_decay=DECAY)
    steps = EPOCHS * (len(x) // BATCH + 1)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 2 * RATE, total_steps=steps)
    for _ in range(EPOCHS):
        for batch in torch.randperm(len(x)).split(BATCH):
            loss = nn.functional.binary_cross_entropy_with_logits(model(x[batch])[:, 0], y[batch], reduction="none")
            optimizer.zero_grad()
            (loss * weights[batch]).mean().backward()
            optimizer.step()
            schedule.step()
    return {
        "mean": np.array(MEAN, np.float32), "deviation": np.array(DEVIATION, np.float32), "bias": np.float32(BIAS),
        "lengths": usual_lengths(pieces).astype(np.float32),
        **{name: value.numpy() for name, value in model.state_dict().items()},
    }


def weights_per_corpus(pieces, sizes):
    """Every corpus counts the same."""
    totals = {}
    for piece, size in zip(pieces, sizes):
        totals[piece.corpus] = totals.get(piece.corpus, 0) + size
    return np.array([1 / totals[p.corpus] for p in pieces])


def fit(pieces, level) -> BoundaryModel:
    # only the motifs are trained with pieces of very different lengths
    several = len({p.corpus for p in pieces}) > 1
    rows, targets = [], []
    for p in pieces:
        length = np.log(p.bars) - MEAN_LOG_BARS
        rows.append(np.c_[p.matrix, p.matrix * length, np.full(len(p.matrix), length)] if several else p.matrix)
        target = np.zeros(len(p.matrix))
        target[p.boundaries[level]] = 1
        targets.append(target)
    sizes = [len(r) for r in rows]
    if several:
        weights = np.repeat(weights_per_corpus(pieces, sizes), sizes)
    else:
        weights = np.repeat(np.array(sizes) ** -0.5, sizes)
    regression = LogisticRegression(C=0.03, max_iter=1000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)  # C has another name in the newest versions
        regression.fit(np.concatenate(rows), np.concatenate(targets), sample_weight=weights / weights.mean())
    coefficients, n = regression.coef_[0], pieces[0].matrix.shape[1]

    # the lengths of the segments
    logs = [np.log(np.diff([0, *p.boundaries[level], len(p.matrix)]) / p.beats_per_bar) for p in pieces]
    counts = [len(x) for x in logs]
    if several:
        weights = np.repeat(weights_per_corpus(pieces, np.ones(len(pieces))) / counts, counts)
        x = np.repeat([np.log(p.bars) for p in pieces], counts)
    else:
        weights, x = np.ones(sum(counts)), np.zeros(sum(counts))
    y, design = np.concatenate(logs), np.c_[x, np.ones(len(x))]
    slope, intercept = np.linalg.lstsq(design * weights[:, None] ** 0.5, y * weights ** 0.5, rcond=None)[0]
    residual = y - slope * x - intercept
    deviation = np.sqrt((weights * residual ** 2).sum() / weights.sum())
    return BoundaryModel(
        weights=coefficients[:n], length_weights=coefficients[n:2 * n] if several else np.zeros(n),
        length_bias=float(coefficients[-1]) if several else 0.0, bias=float(regression.intercept_[0]),
        slope=float(slope), intercept=float(intercept), deviation=max(float(deviation), 0.3), strength=1.0,
    )


def decode(piece, model, longer=()):
    scores = boundary_scores(piece.matrix, piece.bars, model)
    return best_boundaries(scores, piece.beats_per_bar, model, longer)


def train(args) -> BoundaryModel:
    """The offset and the strength of the lengths are chosen with an inner cross-validation."""
    pieces, level = args
    groups = [pieces[i::4] for i in range(4)]
    inner = [(fit([p for g in groups if g is not group for p in g], level), group) for group in groups]
    # most of the chorales are not needed to choose two numbers
    inner = [(m, [p for i, p in enumerate(g) if p.corpus == "sonatas" or i % 2]) for m, g in inner]
    corpora = {p.corpus for p in pieces}
    best = -1.0, 0.0, 0.0
    for offset in np.arange(0, 4.6, 0.75):
        for strength in (0, 0.5, 1, 2):
            results = {c: [] for c in corpora}
            for model, group in inner:
                shifted = BoundaryModel(**{**vars(model), "bias": model.bias + offset, "strength": strength})
                for p in group:
                    results[p.corpus].append(np.mean(score(decode(p, shifted), p, level)))
            best = max(best, (np.mean([np.mean(r) for r in results.values()]), offset, strength))
    model = fit(pieces, level)
    model.bias, model.strength = model.bias + best[1], float(best[2])
    return model


def decode_phrases(piece, model, network, longer=()):
    scores = phrase_scores(piece.matrix, piece.measures, model, network)
    return regular_boundaries(scores, piece.first, piece.beats_per_bar, network, [b for b in longer if b > piece.first])


def pieces_of(level, sonatas, chorales):
    return sonatas + chorales if level == "motif" else sonatas


def cross_validate(sonatas, chorales, parts, songs, pool):
    def split(pieces):
        order = np.random.default_rng(1).permutation(len(pieces))
        return [[pieces[i] for i in order[f::FOLDS]] for f in range(FOLDS)]

    folds = list(zip(split(sonatas), split(chorales)))
    jobs = []
    for f in range(FOLDS):
        rest = [folds[g] for g in range(FOLDS) if g != f]
        for level in LEVELS:
            jobs.append((pieces_of(level, [p for s, _ in rest for p in s], [p for _, c in rest for p in c]), level))
    models = iter(pool.map(train, jobs))
    # without the excerpts of the movements that are measured
    networks = pool.map(train_network, [
        [p for g in range(FOLDS) if g != f for p in folds[g][0] + folds[g][1]] + songs
        + [p for p in parts if p.name not in {s.name for s in folds[f][0]}] for f in range(FOLDS)
    ])
    results, counts = {}, {}
    for test, network in zip(folds, networks):
        trained = {level: next(models) for level in LEVELS}
        for piece in test[0] + test[1]:
            found = []
            for level in LEVELS:
                if level == "phrase":
                    found = decode_phrases(piece, trained[level], network, found)
                else:
                    found = decode(piece, trained[level], found)
                if level in piece.boundaries:
                    key = piece.corpus, level
                    results.setdefault(key, []).append(score(found, piece, level))
                    counts.setdefault(key, []).append((len(found) + 1, len(piece.boundaries[level]) + 1))
    print(f"F1 of the inner boundaries, with {FOLDS}-fold cross-validation")
    report(results, counts)


def report(results, counts):
    for key, values in results.items():
        one_beat, one_bar = np.mean(values, axis=0)
        n_found, annotated = np.mean(counts[key], axis=0)
        print(f"  {key[0]:9} {key[1]:8} 1 beat {one_beat:.3f}  1 bar {one_bar:.3f}  "
              f"segments {n_found:.1f}, annotated {annotated:.1f}")


def write(models):
    lines = ['"""Written by scripts/train_segmentation.py, do not edit."""', "",
             "from .boundaries import BoundaryModel", "", "MODELS = {"]
    for level, model in models.items():
        lines.append(f'    "{level}": BoundaryModel(')
        for name, value in zip(vars(model), astuple(model)):
            if np.ndim(value):
                lines.append(f"        {name}=[")
                numbers = [f"{v:.4g}" for v in value]
                lines += ["            " + ", ".join(numbers[i:i + 10]) + "," for i in range(0, len(numbers), 10)]
                lines.append("        ],")
            else:
                lines.append(f"        {name}={value:.4g},")
        lines.append("    ),")
    OUTPUT.write_text("\n".join(lines + ["}", ""]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bps_fh", type=Path)
    parser.add_argument("pdmx", type=Path)
    parser.add_argument("--essen", type=Path, required=True)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", module="music21")
    with ProcessPoolExecutor() as pool:
        sonatas, chorales = load_sonatas(args.bps_fh, pool), load_chorales(pool)
        parts = [p for found in pool.map(excerpts, [(args.bps_fh, i) for i in range(1, 33)]) for p in found]
        songs = read_songs(args.pdmx, args.essen, pool)
        kept, songs = ([p for p in songs if is_validation(p.name) == v] for v in (True, False))
        print(f"{len(sonatas)} sonatas, {len(chorales)} chorales, {len(songs)} songs or melodies, and {len(kept)} to measure")
        cross_validate(sonatas, chorales, parts, songs, pool)
        jobs = [(pieces_of(level, sonatas, chorales), level) for level in LEVELS]
        models = dict(zip(LEVELS, pool.map(train, jobs)))
    network = train_network(sonatas + chorales + parts + songs)
    results, counts = {}, {}
    for piece in kept:
        found = decode_phrases(piece, models["phrase"], network)
        results.setdefault((piece.corpus, "phrase"), []).append(score(found, piece, "phrase"))
        counts.setdefault((piece.corpus, "phrase"), []).append((len(found) + 1, len(piece.boundaries["phrase"]) + 1))
    report(results, counts)
    if args.write:
        write(models)
        np.savez_compressed(WEIGHTS / "phrases.npz", **network)


if __name__ == "__main__":
    main()
