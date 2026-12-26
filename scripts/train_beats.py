"""Trains the model of ``Musa.detect_beats`` and measures it in real performances that it has not seen.

    git clone https://github.com/OpenScore/Lieder
    git clone https://github.com/OpenScore/StringQuartets
    git clone https://github.com/johentsch/dilemmadata
    git clone https://github.com/fosfrancesco/asap-dataset
    pip install -e . torch pandas mir_eval
    python scripts/train_beats.py path/to/the/four/repositories [--write]

It is trained with scores that are performed at random in each step, with changes of tempo, notes that are not together,
rolled chords, ornaments and dynamics, and with the songs of POP909, which has the beats of its performances.

ASAP, which has real performances of piano with their beats, is not used to train. One of every four of its pieces chose
the weights of the search, and the others are the test. The training has no fugue of Bach and no first movement of
Beethoven, because they are in ASAP.
"""

import argparse
import csv
import json
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mir_eval
import numpy as np

import musicaiz
from musicaiz import load_dataset
from musicaiz._nn import WEIGHTS, load_weights
from musicaiz.io import read_notes
from musicaiz.rhythm.beats import END, FRAMES, PITCH, START, VELOCITY, beat_features, detect_beats

STEPS, FRAMES_PER_EXAMPLE, BATCH, CHANNELS, SIZE, LAYERS, DROPOUT = 5000, 2000, 16, 32, 5, 11, 0.1
# change of tempo, change of metre, downbeats and bias, chosen with the pieces of ASAP for the validation
DECODER = (10.0, 6.0, 0.5, 0.0)
QUARTER = 0.5  # seconds, in the scores


# Data. Each piece is its notes [note, 5], with the instrument at the end, its beats and its downbeats, in seconds

def score_beats(musa):
    def seconds(ticks):
        return ticks / musa.resolution * QUARTER

    notes = sorted((n for n in musa.notes if not n.is_drum), key=lambda n: n.start_ticks)
    if len(notes) < 100 or len(musa.bars) < 12:
        return None
    table = np.array([(seconds(n.start_ticks), seconds(n.end_ticks), n.pitch, 0, n.instrument_idx or 0) for n in notes])
    beats, downbeats = [], []
    for bar in musa.bars:
        start, end = seconds(bar.start_ticks), seconds(bar.end_ticks)
        numerator, denominator = bar.time_sig.num, bar.time_sig.denom
        compound = denominator >= 8 and numerator % 3 == 0  # its beats are dotted
        parts = numerator // 3 if compound else numerator
        length = 4 * numerator / denominator * QUARTER
        downbeats.append(start)
        beats += [start + length * i / parts for i in range(parts) if start + length * i / parts < end - 1e-4]
    return table, np.array(beats), np.array(downbeats)


def read_score(path):
    try:
        if path.suffix == ".tsv":
            from train_harmony import load_joint

            return score_beats(load_joint(path)[0])
        return score_beats(musicaiz.load(path))
    except Exception as error:
        print(f"{path}: {error!r}")


def read_pop(path):
    """A song of POP909, if the beats found in its audio and in its MIDI file agree."""
    notes = read_notes(path)
    audio, midi = np.loadtxt(path.parent / "beat_audio.txt"), np.loadtxt(path.parent / "beat_midi.txt")
    beats, downbeats = midi[:, 0], midi[midi[:, 2] == 1, 0]
    heard = audio[audio[:, 1] == 1, 0]
    heard = heard[(heard > beats[0]) & (heard < beats[-1])]
    if not len(heard) or len(downbeats) < 4:
        return None
    table = np.stack([notes[k] for k in ("start_sec", "end_sec", "pitch", "velocity")], axis=1).astype(float)
    table = table[np.argsort(table[:, START])]
    agree = np.mean(abs(downbeats - heard[:, None]).min(1) < 0.4 * np.median(np.diff(beats)))
    played = np.mean(abs(table[:, START] - beats[:, None]).min(1) < 0.05)
    return (table, beats, downbeats) if agree > 0.8 and played > 0.6 else None


def read_training(root, pool):
    scores = [p for name in ("Lieder", "StringQuartets") for p in sorted((root / name).rglob("*.mxl"))]
    scores += [
        p for p in sorted((root / "dilemmadata" / "pitch_arrays" / "AN" / "training").glob("*_joint.tsv"))
        if not any(name in p.name for name in ("abc-", "bps-", "wtc-", "wir-openscore"))
    ]
    songs = [p for p in load_dataset("pop909").files if int(p.stem) % 10]
    return [
        [piece for piece in pool.map(reader, files, chunksize=8) if piece is not None]
        for reader, files in ((read_score, scores), (read_pop, songs))
    ]


# Performances

def change_tempo(times, beats, seconds_per_beat, new_seconds_per_beat):
    """Where some moments go when the length of each beat changes."""
    new_beats = np.r_[0, np.cumsum(new_seconds_per_beat[:-1])]
    old = np.r_[beats, beats[-1] + 20 * seconds_per_beat[-1]]
    new = np.r_[new_beats, new_beats[-1] + 20 * new_seconds_per_beat[-1]]
    before = (times - beats[0]) * new_seconds_per_beat[0] / seconds_per_beat[0]
    return np.where(times < beats[0], before, np.interp(times, old, new))


def random_tempo(n, random):
    """Seconds of each beat, with random changes, phrases and ritardandos."""
    change, drift = random.choice([0.01, 0.03, 0.06, 0.1]), 0.0
    logarithm = np.zeros(n)
    for i in range(n):
        drift = 0.8 * drift + random.normal(0, change)
        logarithm[i] = drift + random.normal(0, 0.4 * change)
    phrase = 2 * random.choice([4, 8, 16])
    direction = -1 if random.random() < 0.2 else 1
    logarithm += direction * random.uniform(0, 0.12) * np.cos(2 * np.pi * np.arange(n) / phrase)
    for _ in range(random.poisson(n / 80)):
        end = random.integers(0, n) + 1
        size = min(end, 4)
        logarithm[end - size:end] += np.linspace(0, random.uniform(0.1, 0.7), 4)[-size:]
    return np.exp(random.uniform(np.log(0.28), np.log(1.4)) + logarithm)


def perform(notes, beats, downbeats, random):
    """A score as if somebody had played it."""
    period = np.diff(beats, append=2 * beats[-1] - beats[-2])
    tempo = period, random_tempo(len(beats), random)
    played = notes.copy()
    played[:, :2] = change_tempo(notes[:, :2], beats, *tempo)
    _, chord = np.unique(np.round(notes[:, START] * 200), return_inverse=True)

    precision = random.choice([0.004, 0.01, 0.02, 0.03])
    length = played[:, END] - played[:, START]
    played[:, START] += random.normal(0, precision / 2, chord.max() + 1)[chord]
    played[:, START] += random.normal(0, precision * 0.6, len(notes))
    legato = random.uniform(0.4, 1.2) if random.random() < 0.5 else random.uniform(1, 3)
    length *= legato * np.exp(random.normal(0, 0.15, len(notes)))
    if random.random() < 0.25:  # rolled chords
        played[:, START] += (played[:, PITCH] - 60) / 24 * random.uniform(0, 0.04)
    if random.random() < 0.5:  # the melody goes first
        highest = np.zeros(chord.max() + 1)
        np.maximum.at(highest, chord, played[:, PITCH])
        played[:, START] -= (played[:, PITCH] == highest[chord]) * random.uniform(0, 0.035)
    played[:, END] = played[:, START] + np.maximum(length, 0.03)

    def on(grid):
        return np.isin(np.round(notes[:, START] * FRAMES), np.round(grid * FRAMES))

    wave = np.sin(np.arange(len(notes)) / random.uniform(20, 200))
    velocity = random.uniform(40, 85) + random.uniform(0, 10) * on(downbeats) + random.uniform(0, 6) * on(beats)
    velocity += (played[:, PITCH] - 60) * random.uniform(0, 0.5) + random.uniform(0, 12) * wave
    played[:, VELOCITY] = velocity + random.normal(0, random.uniform(3, 12), len(notes))
    if random.random() < 0.3:  # ornaments
        ornamented = played[random.random(len(notes)) < random.uniform(0, 0.04)]
        for i in range(random.integers(1, 4)):
            ornament = ornamented.copy()
            ornament[:, START] -= random.uniform(0.04, 0.12) * (i + 1)
            ornament[:, END] = ornament[:, START] + 0.06
            ornament[:, PITCH] += random.choice([-2, -1, 1, 2], len(ornament))
            played = np.concatenate([played, ornament])
    return played, change_tempo(beats, beats, *tempo), change_tempo(downbeats, beats, *tempo)


def play_again(notes, beats, downbeats, random):
    """A real performance with another tempo and another strength."""
    period = np.diff(beats, append=2 * beats[-1] - beats[-2])
    change = random.normal(0, random.choice([0, 0.02, 0.04]), len(beats))
    new = period * random.uniform(0.75, 1.35) * np.exp(np.convolve(change, [0.3, 0.4, 0.3], "same"))
    played = notes.copy()
    played[:, :2] = change_tempo(notes[:, :2], beats, period, new)
    played[:, VELOCITY] = (notes[:, VELOCITY] - random.uniform(0, 30)) * random.uniform(0.7, 1.2)
    played[:, VELOCITY] += random.normal(0, 5, len(notes))
    return played, change_tempo(beats, beats, period, new), change_tempo(downbeats, beats, period, new)


def example(piece, random, is_score):
    """Features, answers and which frames count, for a random part of a performance."""
    notes, beats, downbeats = piece
    if is_score and notes.shape[1] > 4 and len(np.unique(notes[:, 4])) == 2 and random.random() < 0.5:  # only the piano of a song
        piano = notes[notes[:, 4] == notes[:, 4].max()]
        notes = piano if len(piano) > 60 else notes
    notes, beats, downbeats = (perform if is_score else play_again)(notes[:, :4], beats, downbeats, random)
    notes[:, VELOCITY] = np.clip(notes[:, VELOCITY], 10, 127)
    notes[:, PITCH] += random.integers(-5, 7)
    if random.random() < 0.3:
        notes = notes[random.random(len(notes)) > random.uniform(0, 0.12)]
    first = random.uniform(-1, max(0, beats[-1] - FRAMES_PER_EXAMPLE / FRAMES))
    notes[:, :2] -= first
    answers = np.zeros((FRAMES_PER_EXAMPLE, 2), np.float32)
    for column, times in enumerate((beats, downbeats)):
        frames = np.round((times - first) * FRAMES).astype(int)
        for shift, value in ((-1, 0.5), (1, 0.5), (0, 1.0)):
            inside = frames[(frames + shift >= 0) & (frames + shift < FRAMES_PER_EXAMPLE)] + shift
            answers[inside, column] = np.maximum(answers[inside, column], value)
    frame = np.arange(FRAMES_PER_EXAMPLE)
    counts = (frame > (beats[0] - first) * FRAMES - 5) & (frame < (beats[-1] - first) * FRAMES + 10)
    return beat_features(notes, FRAMES_PER_EXAMPLE), answers, counts.astype(np.float32)


def train(scores, songs):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, IterableDataset

    class Performances(IterableDataset):
        def __iter__(self):
            worker = torch.utils.data.get_worker_info()
            random = np.random.default_rng(worker.id if worker else 0)
            weights = np.array([min(len(beats), 400) ** 0.5 for _, beats, _ in scores])
            weights /= weights.sum()
            while True:
                if random.random() < 0.2:
                    yield example(songs[random.integers(len(songs))], random, is_score=random.random() < 0.4)
                else:
                    yield example(scores[random.choice(len(scores), p=weights)], random, is_score=True)

    class Block(nn.Module):
        def __init__(self, dilation):
            super().__init__()
            self.time = nn.Conv1d(CHANNELS, CHANNELS, SIZE, padding=dilation * (SIZE // 2), dilation=dilation)
            self.norm, self.output = nn.BatchNorm1d(CHANNELS), nn.Conv1d(CHANNELS, CHANNELS, 1)
            self.dropout = nn.Dropout1d(DROPOUT)

        def forward(self, x):
            return x + self.dropout(self.output(torch.relu(self.norm(self.time(x)))))

        def export(self):
            """The normalization is included in the convolution."""
            scale = self.norm.weight / torch.sqrt(self.norm.running_var + 1e-5)
            return {
                "time.weight": self.time.weight * scale[:, None, None],
                "time.bias": (self.time.bias - self.norm.running_mean) * scale + self.norm.bias,
                "output.weight": self.output.weight[..., 0], "output.bias": self.output.bias,
            }

    class Network(nn.Module):
        def __init__(self, features):
            super().__init__()
            self.input = nn.Conv1d(features, CHANNELS, SIZE, padding=SIZE // 2)
            self.blocks = nn.ModuleList(Block(2 ** i) for i in range(LAYERS))
            self.output = nn.Conv1d(CHANNELS, 2, 1)

        def forward(self, x):
            x = torch.relu(self.input(x.transpose(1, 2)))
            for block in self.blocks:
                x = block(x)
            return self.output(torch.relu(x)).transpose(1, 2)

    torch.manual_seed(0)
    batches = iter(DataLoader(Performances(), BATCH, num_workers=1))
    model = Network(beat_features(np.zeros((1, 4)), 1).shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), 4e-3, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 4e-3, total_steps=STEPS, pct_start=0.1)
    rare = torch.tensor([6.0, 15.0])  # most of the frames are not beats
    for step in range(STEPS):
        x, y, counts = next(batches)
        loss = nn.functional.binary_cross_entropy_with_logits(model(x), y, pos_weight=rare, reduction="none")
        loss = (loss * counts[..., None]).mean()
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        if step % 500 == 499:
            print(f"step {step + 1}: {loss.item():.3f}", flush=True)
    with torch.no_grad():
        weights = {
            "input.weight": model.input.weight, "input.bias": model.input.bias,
            "output.weight": model.output.weight[..., 0], "output.bias": model.output.bias,
            **{f"blocks.{i}.{k}": v for i, block in enumerate(model.blocks) for k, v in block.export().items()},
        }
    np.savez_compressed(
        WEIGHTS / "beats.npz", dilations=2 ** np.arange(LAYERS), decoder=np.array(DECODER, np.float32),
        **{k: v.detach().numpy().astype(np.float16) for k, v in weights.items()},
    )


# Test

def asap_performances(root, test, most):
    """Some performances of each piece, with their beats and downbeats."""
    with open(root / "asap_annotations.json") as file:
        annotations = json.load(file)
    with open(root / "metadata.csv", newline="") as file:
        titles = {row["midi_performance"]: (row["composer"], row["title"]) for row in csv.DictReader(file)}
    found = {}
    for name, a in annotations.items():
        title = titles[name]
        in_test = zlib.crc32(repr(title).encode()) % 4 != 0
        if a["score_and_performance_aligned"] and in_test == test and len(found.setdefault(title, [])) < most:
            found[title].append((root / name, a["performance_beats"], a["performance_downbeats"]))
    return [performance for title in sorted(found) for performance in found[title]]


def measure(performance):
    """F1 of the beats and the downbeats, with a tolerance of 70 ms."""
    path, beats, downbeats = performance
    found = detect_beats(musicaiz.load(path))
    result = []
    for reference, times in ((beats, found.times), (downbeats, found.downbeats)):
        reference = np.array(reference)
        times = times[(times > reference[0] - 1) & (times < reference[-1] + 1)]
        result.append(mir_eval.beat.f_measure(reference, times))
    return result


def same_harmony(name):
    """How much of the time a performance has the same key and chord as its score, before and after ``align``."""
    root, name = name
    with open(root / "asap_annotations.json") as file:
        annotation = json.load(file)[name]
    beats, score_beats = annotation["performance_beats"], annotation["midi_score_beats"]
    if len(beats) != len(score_beats):
        return None
    times = np.arange(beats[0], beats[-1], 0.1)

    def chords(musa, seconds):
        labels = musa.harmony()
        place = np.searchsorted([c.start_sec for c in labels], np.asarray(seconds) + 1e-6, side="right") - 1
        return [(labels[i].key, labels[i].root, labels[i].quality) for i in np.maximum(place, 0)]

    warnings.simplefilter("ignore")
    reference = chords(musicaiz.load((root / name).parent / "midi_score.mid"), np.interp(times, beats, score_beats))
    performance = musicaiz.load(root / name)
    return [
        np.mean([a == b for a, b in zip(reference, chords(musa, times))]) for musa in (performance, performance.align())
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("corpora", type=Path, help="folder with the repositories")
    parser.add_argument("--write", action="store_true", help="train the model again and save it in the library")
    parser.add_argument("--validation", action="store_true", help="measure only the pieces that chose the weights")
    args = parser.parse_args()
    if args.write:
        with ProcessPoolExecutor() as pool:
            scores, songs = read_training(args.corpora, pool)
        print(f"{len(scores)} scores and {len(songs)} songs", flush=True)
        train(scores, songs)
        load_weights.cache_clear()
    test = not args.validation
    asap = asap_performances(args.corpora / "asap-dataset", test, most=4 if test else 2)
    songs = [p for p in load_dataset("pop909").files if not int(p.stem) % 10]
    with ProcessPoolExecutor() as pool:
        pop = [(path, *piece[1:]) for path, piece in zip(songs, pool.map(read_pop, songs)) if piece is not None]
        for name, performances in (("ASAP", asap), ("POP909", pop)):
            beats, downbeats = np.nanmean(list(pool.map(measure, performances, chunksize=2)), axis=0)
            print(f"{name:8}{len(performances):4} performances   beats {beats:.3f}   downbeats {downbeats:.3f}")
        root = args.corpora / "asap-dataset"
        some = [(root, str(path.relative_to(root))) for path, *_ in asap[::5]]
        found = [r for r in pool.map(same_harmony, some) if r is not None]
        before, after = np.mean(found, axis=0)
        print(f"Same key and chord as the score, {len(found)} performances: {before:.3f}, and {after:.3f} with align()")


if __name__ == "__main__":
    main()
