"""Checks the numbers of the "anticipation" tokens with a model that the authors of the paper published.

    curl -LO https://huggingface.co/stanford-crfm/music-small-800k/resolve/main/pytorch_model.bin
    python scripts/check_anticipation.py pytorch_model.bin lakh maestro

It prints the loss of the model, in nats per note, with our numbers and with the same ones after changing one thing.
If the format was other, the model would not find ours the most likely. It only needs numpy, and takes about 2 minutes in an idle machine.
"""

import argparse
import pickle
import random
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np

from musicaiz.tokenizers import AnticipationTokenizer, AnticipationTokenizerArguments
from musicaiz.tokenizers.anticipation import DURATION_ID, MAX_DURATION, MAX_TIME, NOTE_ID, REST_ID

LAYERS, HEADS, SIZE = 12, 12, 768  # of the small model
NOTES = 120
TYPES = {"FloatStorage": np.float32, "BoolStorage": np.bool_, "ByteStorage": np.uint8}


def read_weights(file) -> dict:
    """The arrays of a file of PyTorch, without PyTorch and without running anything of the file."""
    with zipfile.ZipFile(file) as archive:
        class Unpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if name == "_rebuild_tensor_v2":
                    return lambda storage, start, shape, *_: storage[start:start + int(np.prod(shape))].reshape(shape)
                if (module, name) == ("collections", "OrderedDict"):
                    return OrderedDict
                if module == "torch" and name in TYPES:
                    return TYPES[name]
                raise pickle.UnpicklingError(f"{module}.{name} is not expected.")

            def persistent_load(self, pid):
                return np.frombuffer(archive.read(f"pytorch_model/data/{pid[2]}"), dtype=pid[1])

        weights = Unpickler(archive.open("pytorch_model/data.pkl")).load()
    return {name.replace("transformer.", ""): value for name, value in weights.items() if value is not None}


def loss(w: dict, ids: np.ndarray) -> float:
    """The loss of GPT-2 for each note."""
    def norm(x, name):
        x = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-5)
        return x * w[name + ".weight"] + w[name + ".bias"]

    def dense(x, name):
        return x @ w[name + ".weight"] + w[name + ".bias"]

    n = len(ids)
    future = np.triu(np.ones((n, n), dtype=bool), 1)
    x = w["wte.weight"][ids] + w["wpe.weight"][:n]
    for layer in range(LAYERS):
        name = f"h.{layer}."
        qkv = dense(norm(x, name + "ln_1"), name + "attn.c_attn")
        q, k, v = (a.reshape(n, HEADS, -1).transpose(1, 0, 2) for a in np.split(qkv, 3, axis=-1))
        scores = q @ k.transpose(0, 2, 1) / np.sqrt(SIZE / HEADS) / (layer + 1)
        scores[:, future] = -1e9
        scores = np.exp(scores - scores.max(-1, keepdims=True))
        heads = (scores / scores.sum(-1, keepdims=True)) @ v
        x = x + dense(heads.transpose(1, 0, 2).reshape(n, SIZE), name + "attn.c_proj")
        y = dense(norm(x, name + "ln_2"), name + "mlp.c_fc")
        y = 0.5 * y * (1 + np.tanh(np.sqrt(2 / np.pi) * (y + 0.044715 * y ** 3)))
        x = x + dense(y, name + "mlp.c_proj")
    # the first 4 numbers start the piece
    logits = norm(x, "ln_f")[3:-1] @ w["wte.weight"].T
    logits -= logits.max(-1, keepdims=True)
    likelihood = logits[np.arange(n - 4), ids[4:]] - np.log(np.exp(logits).sum(-1))
    return -3 * float(likelihood.mean())


def changed(ids: np.ndarray, change: str) -> np.ndarray:
    ids = ids.copy()
    time, duration, note = ids[4::3], ids[5::3], ids[6::3]
    instrument, pitch = np.divmod(note - NOTE_ID, 128)
    if change == "times x 2":
        time[:] = np.minimum(2 * time, MAX_TIME - 1)
    elif change == "durations x 2":
        duration[:] = np.minimum(2 * (duration - DURATION_ID), MAX_DURATION - 1) + DURATION_ID
    elif change == "other instruments":
        note[:] = (note - NOTE_ID + 13 * 128) % (REST_ID - NOTE_ID) + NOTE_ID
    elif change == "pitch before instrument":
        note[:] = NOTE_ID + 128 * pitch + np.minimum(instrument, 127)
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("weights", type=Path)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--files", type=int, default=6, help="files of each folder")
    args = parser.parse_args()
    weights = read_weights(args.weights)
    changes = ["musicaiz", "times x 2", "durations x 2", "other instruments", "pitch before instrument"]
    print("| Folder | " + " | ".join(changes) + " |\n" + "|---" * (len(changes) + 1) + "|")
    for folder in args.folders:
        files = sorted(f for f in folder.rglob("*") if f.suffix.lower() in (".mid", ".midi") and f.is_file())
        random.Random(0).shuffle(files)
        rows = []
        for file in files:
            try:
                tokens = AnticipationTokenizer(file, AnticipationTokenizerArguments()).tokenize_file()
            except ValueError:  # it is damaged
                continue
            ids = AnticipationTokenizer.to_ids(tokens)
            if ids and len(ids[0]) >= 4 + 3 * NOTES:
                ids = np.array(ids[0][:4 + 3 * NOTES])
                rows.append([loss(weights, changed(ids, change)) for change in changes])
            if len(rows) == args.files:
                break
        print(f"| {folder.name} | " + " | ".join(f"{x:.2f}" for x in np.mean(rows, axis=0)) + " |", flush=True)


if __name__ == "__main__":
    main()
