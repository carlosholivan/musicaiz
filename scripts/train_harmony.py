"""Trains the model of ``Musa.harmony`` and measures it in pieces that it has not seen.

    git clone https://github.com/johentsch/dilemmadata
    git clone https://github.com/MarkGotham/When-in-Rome
    pip install -e . torch pandas mir_eval music21
    python scripts/train_harmony.py path/to/dilemmadata path/to/When-in-Rome [--write]

It is trained with the analyses of When in Rome, TAVERN, BPS-FH and the quartets op. 20 of Haydn, which dilemmadata has
in one format, and with the chorales of Bach. Their licenses allow any use. The annotations that forbid the commercial
use, which are ABC and the Distant Listening Corpus, are not used to train. The validation, which chooses the weights
of the Viterbi algorithm, uses some pieces of the Distant Listening Corpus that are not in its test.

With ``--noncommercial`` it also learns from ABC and from the pieces of the Distant Listening Corpus that are not in its
test. These weights are not in the package, see ``noncommercial_weights/README.md``. They have seen the even sonatas of
BPS-FH, which are in the Distant Listening Corpus too, so they can only be measured with ``compare_analysisgnn.py``.

The test is in ``compare_analysisgnn.py`` and ``evaluate_bps_fh.py``. Its pieces are not used here.
"""

import argparse
import hashlib
import re
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from compare_analysisgnn import PREDICTIONS, pitch_class, read_notes, same_names, simple_quality, to_musa

import musicaiz
from musicaiz._nn import WEIGHTS, load_weights
from musicaiz.harmony.analysis import QUALITIES
from musicaiz.harmony.learned import N_QUALITIES, harmony_features
from musicaiz.io import NoteEvent, ScoreData, TrackData

NONCOMMERCIAL = Path(__file__).parent.parent / "noncommercial_weights"
RESOLUTION, STEP = 480, 240  # a frame is half a quarter note
NAMES = list(QUALITIES)
TONIC, MODE, ROOT, QUALITY, INVERSION = range(5)
IGNORED = -100

STEPS, LENGTH, BATCH, CHANNELS, SIZE, DILATIONS, DROPOUT = 4000, 512, 10, 40, 7, (1, 2, 4, 8, 16, 32), 0.2
# chord, change, progression, modulation, distance and bonus, chosen in the validation
DECODER = (1.0, 0.6, 0.6, 9.6, 0.9, 0.5)
LEAST = 60  # frames of a chord in the training to be in the vocabulary


# Data. Each piece is its features and its labels [frame, 5], with -1 where there is no label

def fill(labels, start, end, label):
    """Writes a label in the frames whose center is between two moments, in quarter notes."""
    first, last = (int(np.ceil(2 * t - 0.5 - 1e-6)) for t in (start, end))
    labels[max(first, 0):last] = label


def row_label(row, minor):
    if not row.valid_chord_label or not all(isinstance(x, str) for x in (row.a_quality, row.a_root, row.a_localKey)):
        return None
    if simple_quality(row.a_quality) not in NAMES or row.a_inversion != row.a_inversion:
        return None
    inversion = int(row.a_inversion) if row.a_inversion <= 3 else 0
    root, quality, inversion = same_names(pitch_class(row.a_root), row.a_quality, inversion)
    return pitch_class(row.a_localKey), int(minor), root, NAMES.index(quality), inversion


def finish(musa, rows, starts, ends, minor):
    features, _ = harmony_features(musa)
    labels = np.full((len(features), 5), -1)
    for row, start, end, m in zip(rows.itertuples(), starts, ends, minor):
        label = row_label(row, m)
        if label is not None:
            fill(labels, start, end, label)
    return features, labels


def read_dlc(path):
    notes = read_notes(path)
    musa, pickup = to_musa(notes)
    rows = notes.groupby("onset").head(1)
    starts = rows.onset.to_numpy() + pickup
    end = max(n.end_ticks for n in musa.notes) / RESOLUTION
    return finish(musa, rows, starts, np.append(starts[1:], end), rows.localkey_is_minor.isin((True, "True")))


def load_joint(path):
    """A piece of the other corpora, where each row is a note that sounds in a moment, and its first row in each one."""
    table = pd.read_csv(path, sep="\t", low_memory=False)
    table = table[table.s_midi.notna()]
    onset = table.j_offset.to_numpy(float)
    onset = onset - onset.min()
    notes, sounding = [], {}
    columns = table.s_duration.astype(float), table.s_midi.astype(int), table.s_isOnset.astype(str) == "True"
    for start, length, pitch, is_onset, part in zip(onset, *columns, table.s_part_id.astype(str)):
        last = notes[sounding[pitch, part]] if (pitch, part) in sounding else None
        if last is not None and not is_onset and abs(last[1] - start) < 1e-3:
            last[1] = start + length
        elif last is not None and is_onset and abs(last[0] - start) < 1e-6:
            last[1] = max(last[1], start + length)
        else:
            sounding[pitch, part] = len(notes)
            notes.append([start, start + length, pitch])
    bars = table.s_measure.to_numpy()
    bar_starts = [0, *(np.flatnonzero(bars[1:] != bars[:-1]) + 1)]
    beats, unit = table.ts_beats.astype(int).to_numpy(), table.ts_beat_type.astype(int).to_numpy()
    first = beats[0] * 4 / unit[0]
    pickup = (first - onset[bar_starts[1]]) % first if len(bar_starts) > 1 and onset[bar_starts[1]] < first else 0
    signatures = [(0, int(beats[0]), int(unit[0]))]
    for i in bar_starts:
        if (beats[i], unit[i]) != signatures[-1][1:]:
            signatures.append((round((onset[i] + pickup) * RESOLUTION), int(beats[i]), int(unit[i])))
    musa = to_piece([(start + pickup, end + pickup, pitch) for start, end, pitch in notes], signatures)
    return musa, table.assign(onset=onset + pickup).groupby("onset").head(1)


def read_joint(path):
    musa, rows = load_joint(path)
    starts = rows.onset.to_numpy()
    end = max(n.end_ticks for n in musa.notes) / RESOLUTION
    return finish(musa, rows, starts, np.append(starts[1:], end), [str(k)[0].islower() for k in rows.a_localKey])


def to_piece(notes, signatures):
    events = [NoteEvent(round(a * RESOLUTION), round(b * RESOLUTION), int(p), 80) for a, b, p in notes]
    track = TrackData()
    track.notes = sorted((n for n in events if n.end > n.start), key=lambda n: (n.start, n.pitch))
    return musicaiz.Musa.from_score(ScoreData(RESOLUTION, [track], [(0, 120)], signatures))


def read_chorale(path):
    """An analysis of When in Rome, and the notes that music21 has for that chorale."""
    from music21 import converter, roman
    from music21.corpus.chorales import Iterator

    warnings.simplefilter("ignore")
    number = int(re.search(r"/(\d+)/analysis", str(path)).group(1))
    analysis = converter.parse(path, format="romantext")
    score = next(iter(Iterator(number, number, numberingSystem="riemenschneider", returnType="stream")))
    measures = list(score.parts[0].getElementsByClass("Measure"))
    signature = score.parts[0].recurse().getElementsByClass("TimeSignature")[0]
    bar, first = signature.barDuration.quarterLength, measures[0]
    pickup = float(first.paddingLeft or max(0, bar - first.duration.quarterLength))
    notes = [
        (float(n.offset) + pickup, float(n.offset + n.quarterLength) + pickup, p.midi)
        for part in score.parts for n in part.flatten().stripTies().notes for p in n.pitches
    ]
    musa = to_piece(notes, [(0, signature.numerator, signature.denominator)])
    features, _ = harmony_features(musa)
    labels = np.full((len(features), 5), -1)
    offsets = {m.number: float(m.offset) + pickup if m is not first else 0.0 for m in measures}
    chords = sorted((
        (offsets[m.number] + float(r.beat - 1) * float(signature.beatDuration.quarterLength), r)
        for m in analysis.parts[0].getElementsByClass("Measure") if m.number in offsets
        for r in m.getElementsByClass(roman.RomanNumeral)
    ), key=lambda c: c[0])
    inside, total = 0, 0
    for i, (start, r) in enumerate(chords):
        end = chords[i + 1][0] if i + 1 < len(chords) else len(labels) / 2
        name = r.commonName
        quality = "a6" if "augmented" in name.lower() and "sixth chord" in name else simple_quality(name)
        if quality not in NAMES:
            continue
        root, inversion = r.root().pitchClass, min(r.inversion(), 3)
        if quality == "a6":
            root, inversion = (r.key.tonic.pitchClass + 8) % 12, 0
        label = r.key.tonic.pitchClass, int(r.key.mode == "minor"), root, NAMES.index(quality), inversion
        fill(labels, start, end, label)
        for a, b, pitch in notes:
            sounding = min(b, end) - max(a, start)
            if sounding > 0:
                total += sounding
                inside += sounding * (pitch % 12 in {p.pitchClass for p in r.pitches})
    return (features, labels) if inside > 0.8 * total else None  # some analyses are of another version


def attempt(job):
    reader, path = job
    try:
        return reader(path)
    except Exception as error:
        print(f"{path}: {error!r}")


def read_corpora(dilemmadata, when_in_rome, pool, noncommercial=False):
    arrays = dilemmadata / "pitch_arrays"
    with np.load(PREDICTIONS) as data:
        test = set(data.files)
    # the sonatas of the test of BPS-FH, with the same movement in other corpora
    even = [f"bps-{i:02d}" for i in range(2, 33, 2)] + ["op-13-2-sie"]
    jobs = {"train": [], "validation": []}
    for part in ("training", "validation"):
        for path in sorted((arrays / "AN" / part).glob("*_joint.tsv")):
            if (noncommercial or "abc-" not in path.name) and not any(name in path.name for name in even):
                jobs["train" if part == "training" else part].append((read_joint, path))
    for path in sorted((arrays / "DLC").glob("*/*.tsv")):
        name = f"{path.parent.name}_{path.stem}"
        if name in test:
            continue
        if noncommercial:
            jobs["train"].append((read_dlc, path))
        elif sum(map(ord, "dlc/train/" + name)) % 9 == 0:
            jobs["validation"].append((read_dlc, path))
    for path in sorted((when_in_rome / "Corpus" / "Early_Choral").glob("Bach*/**/analysis.txt")):
        if int(re.search(r"/(\d+)/analysis", str(path)).group(1)) > 20:
            jobs["train"].append((read_chorale, path))
    result = {}
    for part, its_jobs in jobs.items():
        pieces = pool.map(attempt, its_jobs, chunksize=4)
        result[part] = [(job[1], *piece) for job, piece in zip(its_jobs, pieces) if piece is not None]
    return result


# What the Viterbi algorithm needs from the training pieces

def chords_of(labels, mode):
    """Position of the chord of each frame in a table of [interval, quality]. -1 in the frames of the other mode."""
    chords = ((labels[:, ROOT] - labels[:, TONIC]) % 12) * N_QUALITIES + labels[:, QUALITY]
    return np.where((labels[:, TONIC] >= 0) & (labels[:, MODE] == mode), chords, -1)


def vocabulary(pieces, mode):
    chords = np.concatenate([chords_of(labels, mode) for _, _, labels in pieces])
    return np.flatnonzero(np.bincount(chords[chords >= 0], minlength=12 * N_QUALITIES) >= LEAST)


def progressions(pieces, mode, chords):
    """Logarithm of the probability of each chord after another one of the same key."""
    position = {c: i for i, c in enumerate(chords)}
    counts = np.zeros((len(chords), len(chords)))
    for _, _, labels in pieces:
        found = chords_of(labels, mode)
        for i in np.flatnonzero((labels[1:] != labels[:-1]).any(1)):
            a, b = found[i], found[i + 1]
            if labels[i, TONIC] == labels[i + 1, TONIC] and a != b and a in position and b in position:
                counts[position[a], position[b]] += 1
    usual = counts.sum(0) + 2
    return np.log((counts + 20 * usual / usual.sum()) / (counts.sum(1, keepdims=True) + 20))


# Training

def targets(labels):
    tones = np.array([[*QUALITIES[q], 0][:4] for q in NAMES])
    result = np.full((len(labels), 4), IGNORED)
    known = labels[:, TONIC] >= 0
    tonic, mode, root, quality, inversion = labels[known].T
    result[known, 0] = root * N_QUALITIES + quality
    result[known, 1] = (root + tones[quality, inversion]) % 12
    result[known, 2] = tonic * 240 + mode * 120 + (root - tonic) % 12 * N_QUALITIES + quality
    changes = (labels[1:, :INVERSION] != labels[:-1, :INVERSION]).any(1)
    result[1:, 3] = np.where(known[1:] & known[:-1], changes, IGNORED)
    result[0, 3] = 0
    return result


def train(pieces):
    import torch
    from torch import nn

    class Block(nn.Module):
        def __init__(self, dilation):
            super().__init__()
            self.norm = nn.LayerNorm(CHANNELS)
            self.time = nn.Conv1d(CHANNELS, CHANNELS, SIZE, padding=dilation * (SIZE // 2), dilation=dilation,
                                  groups=CHANNELS)
            self.pitch = nn.Parameter(torch.randn(12, CHANNELS, CHANNELS) / (4 * CHANNELS) ** 0.5)
            self.bias = nn.Parameter(torch.zeros(CHANNELS))
            self.output = nn.Linear(CHANNELS, CHANNELS)
            self.dropout = nn.Dropout(DROPOUT)

        def forward(self, x):
            batch, frames = x.shape[:2]
            y = self.norm(x).permute(0, 2, 3, 1).reshape(batch * 12, CHANNELS, frames)
            y = self.time(y).reshape(batch, 12, CHANNELS, frames).permute(0, 3, 1, 2)
            # the pitch classes are mixed by their interval, so all the transpositions are the same
            matrix = self.pitch[(torch.arange(12)[:, None] - torch.arange(12)) % 12]
            matrix = matrix.permute(0, 2, 1, 3).reshape(12 * CHANNELS, 12 * CHANNELS)
            y = (y.reshape(batch, frames, -1) @ matrix).reshape(batch, frames, 12, CHANNELS)
            return x + self.dropout(self.output(torch.relu(y + self.bias)))

    class Network(nn.Module):
        def __init__(self, features):
            super().__init__()
            self.input = nn.Linear(features, CHANNELS)
            self.blocks = nn.ModuleList(Block(d) for d in DILATIONS)
            self.norm = nn.LayerNorm(CHANNELS)
            self.chord, self.bass = nn.Linear(CHANNELS, N_QUALITIES), nn.Linear(CHANNELS, 1)
            self.numeral, self.change = nn.Linear(CHANNELS, 240), nn.Linear(CHANNELS, 2)

        def forward(self, x):
            x = self.input(x)
            for block in self.blocks:
                x = block(x)
            x = self.norm(x)
            heads = self.chord(x), self.bass(x), self.numeral(x), self.change(x).mean(2, keepdim=True)
            return [h.flatten(2) for h in heads]

    random = np.random.default_rng(0)
    torch.manual_seed(0)
    answers = [targets(labels) for _, _, labels in pieces]
    weights = np.array([
        min(len(x), 4 * LENGTH) ** 0.5 * (0.5 if "tavern" in str(path) or "Early_Choral" in str(path) else 1)
        for path, x, _ in pieces
    ])

    def batch():
        x, y = np.zeros((BATCH, LENGTH, *pieces[0][1].shape[1:]), np.float32), np.full((BATCH, LENGTH, 4), IGNORED)
        for i, piece in enumerate(random.choice(len(pieces), BATCH, p=weights / weights.sum())):
            features = pieces[piece][1]
            first = random.integers(0, max(1, len(features) - LENGTH + 1))
            features = features[first:first + LENGTH].astype(np.float32)
            if random.random() < 0.2:
                features[:, :, 7:] = 0  # without the metre
            if random.random() < 0.5:  # without some notes and basses
                features[:, :, :4] *= random.random((len(features), 12, 1)) > random.uniform(0, 0.15)
                features[random.random(len(features)) < random.uniform(0, 0.15), :, 4] = 0
                if random.random() < 0.5:
                    features[:, :, 1] = 0
            x[i, :len(features)], y[i, :len(features)] = features, answers[piece][first:first + LENGTH]
        return torch.tensor(x), torch.tensor(y)

    model = Network(pieces[0][1].shape[2])
    optimizer = torch.optim.AdamW(model.parameters(), 3e-3, weight_decay=0.03)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-3, total_steps=STEPS, pct_start=0.1)
    average = {k: v.clone() for k, v in model.state_dict().items()}
    importance = 0.5, 0.7, 0.7, 0.5
    for step in range(STEPS):
        x, y = batch()
        loss = sum(
            w * nn.functional.cross_entropy(h.flatten(0, 1), y[..., i].flatten(), ignore_index=IGNORED,
                                            label_smoothing=0.02)
            for i, (w, h) in enumerate(zip(importance, model(x)))
        )
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        with torch.no_grad():
            for k, v in model.state_dict().items():
                average[k].lerp_(v, 0.005)
        if step % 200 == 199:
            print(f"step {step + 1}: {loss.item():.3f}", flush=True)
    return {k: v.numpy().astype(np.float16) for k, v in average.items()}


def write(weights, pieces, file):
    for mode, name in enumerate(("major", "minor")):
        chords = vocabulary(pieces, mode)
        weights[f"vocabulary.{name}"] = np.stack(divmod(chords, N_QUALITIES), axis=1).astype(np.int8)
        weights[f"progressions.{name}"] = progressions(pieces, mode, chords).astype(np.float16)
    np.savez_compressed(file, dilations=np.array(DILATIONS),
                        decoder=np.array(DECODER, np.float32), **weights)


# Validation

def measure(job):
    """Accuracy over time of the key, the chord and both, as in the test, given a piece and the name of the weights."""
    from musicaiz.harmony.learned import analyze_features

    (_, features, labels), weights = job
    known = labels[:, TONIC] >= 0
    if not known.any():
        return None
    found = np.zeros_like(labels)
    for first, last, *label in analyze_features(features.astype(np.float32), weights):
        found[first:last] = label
    equal = (found == labels)[known]
    chord = equal[:, ROOT:].all(1)
    return equal[:, :ROOT].all(1).mean(), chord.mean(), (chord & equal[:, :ROOT].all(1)).mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dilemmadata", type=Path)
    parser.add_argument("when_in_rome", type=Path)
    parser.add_argument("--write", action="store_true", help="train the model again and save it in the library")
    parser.add_argument("--noncommercial", action="store_true",
                        help="use also the analyses that are not for commercial use")
    args = parser.parse_args()
    with ProcessPoolExecutor() as pool:
        corpora = read_corpora(args.dilemmadata, args.when_in_rome, pool, args.noncommercial)
    print({k: len(v) for k, v in corpora.items()}, "pieces", flush=True)
    if args.write:
        if args.noncommercial:
            number = 1 + len(list(NONCOMMERCIAL.glob("harmony-*.npz")))
            file = NONCOMMERCIAL / f"harmony-{number}.npz"
            write(train(corpora["train"]), corpora["train"], file)
            print(f"To use them, write in DOWNLOADS of musicaiz/_nn.py the file {file.name} and its SHA-256:")
            print(hashlib.sha256(file.read_bytes()).hexdigest())
            return
        write(train(corpora["train"]), corpora["train"], WEIGHTS / "harmony.npz")
        load_weights.cache_clear()
    weights = "harmony-noncommercial" if args.noncommercial else "harmony"
    with ProcessPoolExecutor() as pool:
        for name, reader in (("Distant Listening Corpus", "DLC"), ("Other corpora", "AN")):
            pieces = [p for p in corpora["validation"] if reader in p[0].parts]
            if not pieces:  # they were used to train
                continue
            jobs = [(piece, weights) for piece in pieces]
            scores = np.mean([s for s in pool.map(measure, jobs) if s is not None], axis=0)
            key, chord, both = scores
            print(f"{name:25}{len(pieces):3} pieces   key {key:.3f}   chord {chord:.3f}   both {both:.3f}")


if __name__ == "__main__":
    main()
