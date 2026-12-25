"""Trains the model of ``Musa.voices`` and measures it in pieces of other corpora.

    pip install -e . music21 torch
    git clone https://github.com/humdrum-tools/bach-wtc-fugues
    git clone https://github.com/humdrum-tools/inventions
    git clone https://github.com/musedata/humdrum-haydn-quartets
    python scripts/train_voices.py . [--write]

It is trained with the parts of the chorales of Bach, the quartets of Mozart and Beethoven, and the madrigals of
Monteverdi that come with music21. The test is on fugues, inventions, sinfonias and quartets of Haydn, which are the
pieces of Karystinaios et al. (2023), and the measure is also theirs: the F1 of the links between consecutive notes.
"""

import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from musicaiz._nn import WEIGHTS, load_weights
from musicaiz.features.voices import START, VoiceState, onset_groups, voice_labels

TRAINING = ("/bach/", "/mozart/k1", "/mozart/k4", "/mozart/k8", "/beethoven/", "/monteverdi/")
CANDIDATES = 8  # voices per note that are used in the training
STEPS, HIDDEN = 4000, 24


def read(path):
    """Start, end, pitch and part of each note, in quarter notes."""
    from music21 import converter

    warnings.simplefilter("ignore")
    notes = set()
    try:
        parts = converter.parse(path).parts
    except Exception:
        return None
    for i, part in enumerate(parts):
        for note in part.flatten().stripTies().notes:
            if note.quarterLength > 0:
                start = float(note.offset)
                notes |= {(start, start + float(note.quarterLength), pitch.midi, i) for pitch in note.pitches}
    notes = np.array(sorted(notes, key=lambda n: (n[0], n[2])))
    return notes if len(notes) > 20 else None


def examples(notes):
    """The features of each decision when the previous ones are right, and the right answer."""
    parts = notes[:, 3].astype(int)
    # the notes of a chord in the same part are different voices
    voice_of = {}
    truth = np.empty(len(notes), dtype=object)
    for first, last in onset_groups(notes):
        used = {}
        for i in reversed(range(first, last)):
            used[parts[i]] = used.get(parts[i], -1) + 1
            truth[i] = (parts[i], used[parts[i]])
    state, result = VoiceState(), []
    for first, last in onset_groups(notes):
        group = notes[first:last, :3]
        voices, sounding = state.candidates(group[:, START].max())
        links, alone = state.features(group, voices, sounding)
        position = {v: k for k, v in enumerate(voices)}
        for i in range(first, last):
            answer = position.get(voice_of.get(truth[i]), -1)
            nearest = np.argsort(links[i - first, :, 0], kind="stable")[:CANDIDATES]
            if answer >= 0 and answer not in nearest:
                continue
            padded = np.full((CANDIDATES, links.shape[2]), np.nan, np.float32)
            padded[:len(nearest)] = links[i - first, nearest]
            result.append((padded, alone[i - first].astype(np.float32),
                           list(nearest).index(answer) if answer >= 0 else CANDIDATES))
        for i in range(first, last):
            voice = voice_of.setdefault(truth[i], len(state.last))
            state.add(voice, notes[i, :3])
    return result


def train(pieces, pool):
    import torch
    from torch import nn

    random = np.random.default_rng(0)
    versions = []
    for notes in pieces:
        versions.append(notes[:4000])
        parts = np.unique(notes[:, 3])
        for size in (2, 3):  # fewer voices, as in the inventions
            if len(parts) > size:
                versions.append(notes[np.isin(notes[:, 3], random.choice(parts, size, replace=False))][:400])
    data = [e for piece in pool.map(examples, versions, chunksize=8) for e in piece]
    links, alone, answers = (torch.tensor(np.array(x)) for x in zip(*data))
    missing = torch.isnan(links[:, :, 0])
    links = torch.nan_to_num(links)
    print(f"{len(answers)} notes of {len(pieces)} pieces")

    torch.manual_seed(0)
    torch.set_num_threads(1)  # faster with such small layers
    link = nn.Sequential(nn.Linear(links.shape[2], HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
                         nn.Linear(HIDDEN, 1))
    new = nn.Sequential(nn.Linear(alone.shape[1], HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 1))
    optimizer = torch.optim.AdamW([*link.parameters(), *new.parameters()], 5e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 5e-3, total_steps=STEPS)
    for _ in range(STEPS):
        i = torch.randint(len(answers), (2048,))
        scores = torch.cat([link(links[i])[..., 0].masked_fill(missing[i], -1e9), new(alone[i])], dim=1)
        loss = nn.functional.cross_entropy(scores, answers[i])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    weights = {}
    for name, network in (("link", link), ("new", new)):
        for i, layer in enumerate(m for m in network if isinstance(m, nn.Linear)):
            weights[f"{name}{i}.weight"] = layer.weight.detach().numpy().astype(np.float16)
            weights[f"{name}{i}.bias"] = layer.bias.detach().numpy().astype(np.float16)
    np.savez_compressed(WEIGHTS / "voices.npz", **weights)


def chain(notes, voices):
    """Links between consecutive notes of a voice. The notes of a chord are linked with all the next ones."""
    links = set()
    for voice in np.unique(voices):
        members = np.flatnonzero(voices == voice)
        groups = [members[a:b] for a, b in onset_groups(notes[members])]
        links |= {(i, j) for a, b in zip(groups, groups[1:]) for i in a for j in b}
    return links


def f1(notes):
    reference, found = chain(notes, notes[:, 3]), chain(notes, voice_labels(notes[:, :3]))
    return 2 * len(reference & found) / (len(reference) + len(found))


def test_files(root):
    fugues, inventions = root / "bach-wtc-fugues" / "kern", root / "inventions" / "kern"
    return {
        "Inventions": sorted(inventions.glob("inven*.krn")), "Sinfonias": sorted(inventions.glob("sinfo*.krn")),
        "Fugues, book I": sorted(fugues.glob("wtc1*.krn")), "Fugues, book II": sorted(fugues.glob("wtc2*.krn")),
        "Haydn quartets": sorted((root / "humdrum-haydn-quartets" / "kern").glob("*.krn")),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("corpora", type=Path, help="folder with the three repositories")
    parser.add_argument("--write", action="store_true", help="train the model again and save it in the library")
    args = parser.parse_args()
    with ProcessPoolExecutor() as pool:
        if args.write:
            from music21 import corpus

            paths = [str(p) for p in corpus.getCorePaths()]
            paths = [p for p in paths if any(t in p for t in TRAINING) and p.endswith((".mxl", ".xml"))
                     and "bwv846" not in p]  # a fugue of the test
            train([n for n in pool.map(read, paths, chunksize=4) if n is not None], pool)
            load_weights.cache_clear()
    with ProcessPoolExecutor() as pool:  # new processes, to read the new weights
        for name, files in test_files(args.corpora).items():
            pieces = [n for n in pool.map(read, files, chunksize=2) if n is not None]
            print(f"{name:16}{len(pieces):4} pieces   F1 {np.mean(list(pool.map(f1, pieces))):.3f}")


if __name__ == "__main__":
    main()
