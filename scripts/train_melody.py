"""Trains the model of ``Musa.melody`` and measures it in songs that it has not seen.

    pip install -e . torch
    git clone https://github.com/OpenScore/Lieder
    python scripts/train_melody.py path/to/Lieder [--write]

It uses POP909, which is downloaded the first time and where the melody has its own track, and the songs for voice and
piano of the OpenScore Lieder Corpus, where the melody is the voice. One of every ten songs of POP909 and the songs of
Wolf, Robert Schumann and the Schwanengesang of Schubert are only for the test.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from musicaiz import load_dataset
from musicaiz._nn import WEIGHTS, load_weights
from musicaiz.features.melody import (
    PITCH, START, VELOCITY, choose_melody, melody_features, melody_order, melody_probabilities, onset_index
)
from musicaiz.io import read_score

VOICES = ("voice", "sing", "sopran", "tenor", "bariton", "vocal", "mezzo", "gesang", "chant", "stimme")
TEST_LIEDER = ("Wolf", "Schumann,_Robert", "Schwanengesang")
NEAR = 1.5  # seconds. Further from the melody there is only accompaniment
STEPS, LENGTH, CHANNELS, SIZE, DILATIONS = 4000, 512, 40, 7, (1, 2, 4, 8, 16, 32)


def read(path):
    """Start, end, pitch, velocity, if it is melody, and if the melody is near, for each note. In the order of the model."""
    score = read_score(path)
    seconds, notes = score.tempo_map.to_sec, []
    for i, track in enumerate(score.tracks):
        name = track.name.lower()
        melody = name == "melody" if path.suffix == ".mid" else i == 0 and any(v in name for v in VOICES)
        notes += [(n.start, n.end, n.pitch, n.velocity, melody) for n in track.notes]
    notes = np.array(notes, dtype=float).reshape(-1, 5)
    melody = notes[notes[:, 4] == 1]
    # songs without melody, or with several voices in its part
    if len(melody) < 20 or np.mean(np.diff(np.sort(melody[:, START])) == 0) > 0.05 or len(melody) > 0.6 * len(notes):
        return None
    notes[:, 0], notes[:, 1] = seconds(notes[:, 0]), seconds(notes[:, 1])
    notes = notes[melody_order(notes)]
    # the piano often doubles the voice. An equal note is the same note
    kept, seen = [], {}
    for note, onset in zip(notes, onset_index(notes[:, START])):
        same = seen.get((onset, note[PITCH]))
        if same is None:
            seen[onset, note[PITCH]] = note
            kept.append(note)
        else:
            same[4] = max(same[4], note[4])
    notes = np.array(kept)
    melody = notes[notes[:, 4] == 1, START]
    return np.c_[notes, abs(notes[:, START, None] - melody).min(1) < NEAR]


def train(pop, lieder):
    import torch
    from torch import nn

    class Network(nn.Module):
        def __init__(self, features):
            super().__init__()
            self.input = nn.Linear(features, CHANNELS)
            self.convolutions = nn.ModuleList(
                nn.Conv1d(CHANNELS, CHANNELS, SIZE, padding=d * (SIZE // 2), dilation=d) for d in DILATIONS
            )
            self.norms = nn.ModuleList(nn.LayerNorm(CHANNELS) for _ in DILATIONS)
            self.output = nn.Linear(CHANNELS, 2)
            self.dropout = nn.Dropout(0.15)

        def forward(self, x):
            x = torch.relu(self.input(x))
            for convolution, norm in zip(self.convolutions, self.norms):
                x = x + self.dropout(torch.relu(convolution(norm(x).transpose(1, 2)).transpose(1, 2)))
            return self.output(x)

    random = np.random.default_rng(0)
    torch.manual_seed(0)

    def example(notes):
        """A piece of a song with another tempo, key and dynamics."""
        first = random.integers(0, max(1, len(notes) - LENGTH - 100))
        notes = notes[first:first + LENGTH + 100].copy()
        if random.random() < 0.2:  # only the melody and the bass, as in music for two voices
            lowest = np.r_[np.diff(onset_index(notes[:, START])) > 0, True]
            notes = notes[lowest | (notes[:, 4] == 1)]
        notes[:, :2] *= random.uniform(0.6, 1.6)
        notes[:, PITCH] += random.integers(-6, 7)
        if random.random() < 0.4:
            notes[:, VELOCITY] = 80
        x, y = melody_features(notes[:, :4])[:LENGTH], notes[:LENGTH, 4:]
        padding = LENGTH - len(x)
        return np.pad(x, ((0, padding), (0, 0))), np.pad(y, ((0, padding), (0, 0))), np.arange(LENGTH) < len(x)

    model = Network(melody_features(pop[0][:, :4]).shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), 3e-3, weight_decay=0.03)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-3, total_steps=STEPS)
    for step in range(STEPS):
        songs = [pop if random.random() < 0.6 else lieder for _ in range(16)]
        batch = [example(corpus[random.integers(len(corpus))]) for corpus in songs]
        x, y, valid = (torch.tensor(np.array(v), dtype=torch.float32) for v in zip(*batch))
        losses = nn.functional.binary_cross_entropy_with_logits(model(x), y, reduction="none")
        # where there is only accompaniment, we do not know which note would be the melody
        counts = torch.stack([valid * y[..., 1], valid], dim=2)
        loss = (losses * counts).sum() / valid.sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 500 == 499:
            print(f"step {step + 1}: {loss.item():.3f}", flush=True)
    weights = {k: v.numpy().astype(np.float16) for k, v in model.state_dict().items()}
    np.savez_compressed(WEIGHTS / "melody.npz", dilations=np.array(DILATIONS), **weights)


def measure(notes):
    """F1 and accuracy of the model and of the skyline, which is the highest note of each onset."""
    melody, table = notes[:, 4] == 1, notes[:, :4]
    skyline = np.r_[True, np.diff(onset_index(notes[:, START])) > 0]
    model = choose_melody(table, *melody_probabilities(table))
    return [
        (2 * (found & melody).sum() / (found.sum() + melody.sum()), (found == melody).mean())
        for found in (model, skyline)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("lieder", type=Path, help="folder of the repository of OpenScore")
    parser.add_argument("--write", action="store_true", help="train the model again and save it in the library")
    args = parser.parse_args()
    songs = load_dataset("pop909").files
    lieder = sorted((args.lieder / "scores").rglob("*.mxl"))
    splits = {
        "pop": [s for s in songs if int(s.stem) % 10], "lieder": [], "POP909": [s for s in songs if not int(s.stem) % 10],
        "Lieder": [],
    }
    for path in lieder:
        splits["Lieder" if any(t in str(path) for t in TEST_LIEDER) else "lieder"].append(path)
    with ProcessPoolExecutor() as pool:
        data = {k: [n for n in pool.map(read, v, chunksize=8) if n is not None] for k, v in splits.items()}
    if args.write:
        train(data["pop"], data["lieder"])
        load_weights.cache_clear()
    for name in ("POP909", "Lieder"):
        model, skyline = np.mean([measure(n) for n in data[name]], axis=0)
        print(f"{name:7}{len(data[name]):4} songs   model F1 {model[0]:.3f}, accuracy {model[1]:.3f}   "
              f"skyline F1 {skyline[0]:.3f}, accuracy {skyline[1]:.3f}")


if __name__ == "__main__":
    main()
