"""Local keys and Roman numerals with a small trained network, only with numpy.

It has two parts:

1. A convolutional network reads two frames per quarter note and gives the probability of each key, chord
   and bass note. It learns several related tasks at the same time, as in:

   Micchi, G., Gotham, M., & Giraud, M. (2020). Not all roads lead to Rome: Pitch representation and model
   architecture for automatic harmonic analysis. Transactions of the ISMIR, 3(1), 42-54.
   https://doi.org/10.5334/tismir.45

   Nápoles López, N., Gotham, M., & Fujinaga, I. (2021). AugmentedNet: A Roman numeral analysis network with
   synthetic training examples and additional tonal tasks. ISMIR, 404-411.

   Its layers do the same in the 12 transpositions, because the filters go around the circle of pitch classes.
   So it has few weights, and it does not need to see each piece in every key.

2. The Viterbi algorithm chooses the best sequence of keys and chords, with the progressions of the training
   pieces and a cost for changing the key, as in the rules of :mod:`musicaiz.harmony.analysis`.

The weights are written by ``scripts/train_harmony.py``. There are others, more accurate, that learned also from analyses
that cannot be used commercially. They are not in the package, see ``noncommercial_weights/README.md``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Tuple

import numpy as np

from musicaiz._nn import depthwise_conv1d, layer_norm, load_weights, log_softmax, relu

if TYPE_CHECKING:
    from musicaiz.harmony.analysis import ChordLabel
    from musicaiz.loaders import Musa

LOW = 55  # the notes under this pitch have their own channel
N_QUALITIES = 10
# States of the Viterbi algorithm: 0-11 are the major keys and 12-23 the minor ones
_MODES = ("major", "minor")


def harmony_features(musa: Musa) -> Tuple[np.ndarray, int]:
    """What sounds in each frame [frame, pitch class, channel], and the ticks of a frame, which is half a quarter note."""
    step = musa.resolution // 2 or 1
    notes = [n for n in musa.notes if not n.is_drum]
    n_frames = -(-max(n.end_ticks for n in notes) // step)
    x = np.zeros((n_frames, 12, 10), np.float32)
    lowest, highest = np.full(n_frames, 128), np.full(n_frames, -1)
    for note in notes:
        start, end, pitch_class = note.start_ticks, note.end_ticks, note.pitch % 12
        for f in range(start // step, (end - 1) // step + 1):
            sounding = (min(end, (f + 1) * step) - max(start, f * step)) / step
            x[f, pitch_class, 0] += sounding
            if note.pitch < LOW:
                x[f, pitch_class, 1] += sounding
            if sounding * 3 >= 1 or end - start <= step:
                lowest[f], highest[f] = min(lowest[f], note.pitch), max(highest[f], note.pitch)
        x[start // step, pitch_class, 2] += 1
    x[:, :, 3] = np.log1p(x[:, :, 0])
    x[:, :, :3] = np.minimum(x[:, :, :3], 1)
    frames = np.flatnonzero(highest >= 0)
    x[frames, lowest[frames] % 12, 4] = 1
    x[frames, highest[frames] % 12, 5] = 1
    x[:, :, 6] = np.minimum(x[:, :, 0].sum(1, keepdims=True) / 4, 2)
    # the metre: beats, bars and the middle of the bars
    for beat in musa.beats:
        if beat.start_ticks % step == 0 and beat.start_ticks // step < n_frames:
            x[beat.start_ticks // step, :, 7] = 1
    for bar in musa.bars:
        first, last = bar.start_ticks // step, bar.end_ticks // step
        if first < n_frames:
            x[first, :, 8] = 1
            if (first + last) % 2 == 0 and (first + last) // 2 < n_frames:
                x[(first + last) // 2, :, 9] = 1
    return x, step


def _circular(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Mixes the pitch classes of [frame, pitch class, input] with weights [interval, input, output]."""
    _, inputs, outputs = weight.shape
    interval = (np.arange(12)[:, None] - np.arange(12)[None]) % 12  # [from, to]
    matrix = weight[interval].transpose(0, 2, 1, 3).reshape(12 * inputs, 12 * outputs)
    return (x.reshape(len(x), -1) @ matrix).reshape(len(x), 12, outputs)


def harmony_network(x: np.ndarray, weights: str = "harmony") -> Dict[str, np.ndarray]:
    """Logarithm of the probabilities of each frame."""
    w = load_weights(weights)
    h = x @ w["input.weight"].T + w["input.bias"]
    for i, dilation in enumerate(w["dilations"]):
        name = f"blocks.{i}."
        y = layer_norm(h, w[name + "norm.weight"], w[name + "norm.bias"])
        y = depthwise_conv1d(y, w[name + "time.weight"], w[name + "time.bias"], int(dilation))
        y = relu(_circular(y, w[name + "pitch"]) + w[name + "bias"])
        h = h + y @ w[name + "output.weight"].T + w[name + "output.bias"]
    h = layer_norm(h, w["norm.weight"], w["norm.bias"])

    def head(name: str) -> np.ndarray:
        return h @ w[name + ".weight"].T + w[name + ".bias"]

    frames = len(x)
    return {
        # [frame, tonic, mode, interval from the tonic, quality]
        "numeral": log_softmax(head("numeral").reshape(frames, -1)).reshape(frames, 12, 2, 12, N_QUALITIES),
        "chord": log_softmax(head("chord").reshape(frames, -1)).reshape(frames, 12, N_QUALITIES),  # [.., root, quality]
        "bass": log_softmax(head("bass")[..., 0]),
        "change": log_softmax(head("change").mean(1)),  # [.., stays or changes]
    }


def _key_costs(modulation: float, distance: float) -> np.ndarray:
    """Cost of each change of key, larger when their signatures are more different."""
    tonics, modes = np.tile(np.arange(12), 2), np.repeat([0, 1], 12)
    relative = (tonics + 3 * modes) % 12
    fifths = abs(((relative[:, None] - relative) * 7 + 6) % 12 - 6)
    parallel = tonics[:, None] == tonics
    costs = modulation + distance * np.where(parallel, np.minimum(fifths, 1), fifths)
    np.fill_diagonal(costs, np.inf)
    return costs


def _best_path(output: Dict[str, np.ndarray], weights: str = "harmony") -> List[Tuple[int, int, int]]:
    """Mode, tonic and position in the vocabulary of the mode for each frame."""
    w = load_weights(weights)
    settings = dict(zip(("chord", "change", "progression", "modulation", "distance", "bonus"), w["decoder"]))
    n_frames = len(output["change"])
    tonics = np.arange(12)[:, None]
    emissions, moves = [], []
    for mode, name in enumerate(_MODES):
        interval, quality = w[f"vocabulary.{name}"].T
        emissions.append(
            output["numeral"][:, :, mode, interval, quality]
            + settings["chord"] * output["chord"][:, (tonics + interval) % 12, quality]
        )
        moves.append(np.ascontiguousarray(settings["progression"] * w[f"progressions.{name}"].T + settings["bonus"]))
    stays, changes = settings["change"] * output["change"].T
    key_costs = _key_costs(settings["modulation"], settings["distance"])

    scores, pointers = [e[0] for e in emissions], []
    for f in range(1, n_frames):
        best_chord = [s.argmax(1) for s in scores]
        arriving = np.concatenate([s.max(1) for s in scores])[:, None] - key_costs
        from_key, arriving = arriving.argmax(0), arriving.max(0)
        new_scores, pointer = [], []
        for mode in (0, 1):
            s = scores[mode]
            options = s[:, None] + moves[mode]  # [tonic, chord, previous chord]
            previous = options.argmax(2)
            changed = np.take_along_axis(options, previous[..., None], 2)[..., 0] + changes[f]
            key_change = np.broadcast_to(arriving[12 * mode:12 * mode + 12, None] + changes[f], s.shape)
            options = np.stack([s + stays[f], changed, key_change])
            new_scores.append(options.max(0) + emissions[mode][f])
            pointer.append((options.argmax(0).astype(np.int8), previous.astype(np.int16)))
        pointers.append((pointer, from_key, best_chord))
        scores = new_scores

    mode = int(scores[1].max() > scores[0].max())
    tonic, chord = (int(i) for i in np.unravel_index(scores[mode].argmax(), scores[mode].shape))
    path = [(mode, tonic, chord)]
    for pointer, from_key, best_chord in reversed(pointers):
        kind, previous = pointer[mode]
        if kind[tonic, chord] == 1:
            chord = int(previous[tonic, chord])
        elif kind[tonic, chord] == 2:
            mode, tonic = divmod(int(from_key[12 * mode + tonic]), 12)
            chord = int(best_chord[mode][tonic])
        path.append((mode, tonic, chord))
    path.reverse()
    return path


_DEGREES = {
    "major": ("I", "bII", "ii", "bIII", "iii", "IV", "#IV", "V", "bVI", "vi", "bVII", "vii"),
    "minor": ("i", "bII", "ii", "III", "#iii", "iv", "#iv", "V", "VI", "#vi", "VII", "#vii"),
}


def _degree_name(mode: str, interval: int, quality: str) -> str:
    """The numeral of the chords that are not in the vocabulary of the rules."""
    from musicaiz.harmony.analysis import _VOCABULARY

    for name, semitones, its_quality, _, _ in _VOCABULARY[mode]:
        if (semitones, its_quality) == (interval, quality):
            return name
    degrees = _DEGREES[mode]
    if quality == "D7":
        return f"V7/{degrees[(interval + 5) % 12]}"
    if quality in ("d", "d7", "h7") and (interval, mode) != (2, "major"):
        name = {"d": "viio", "d7": "viio7", "h7": "viiø7"}[quality]
        return name if interval == 11 else f"{name}/{degrees[(interval + 1) % 12]}"
    if quality == "a6":
        return "Ger6" if interval == 8 else f"Ger6/{degrees[(interval + 4) % 12]}"
    degree = degrees[interval]
    accidental = degree[0] if degree[0] in "b#" else ""
    letters = degree[len(accidental):]
    letters = letters.upper() if quality in ("M", "a", "M7") else letters.lower()
    return accidental + letters + {"d": "o", "a": "+", "M7": "7", "m7": "7", "h7": "ø7", "d7": "o7"}.get(quality, "")


def analyze_features(features: np.ndarray, weights: str = "harmony") -> List[Tuple[int, ...]]:
    """First and last frame of each chord, with its tonic, mode, root, quality and inversion as numbers."""
    from musicaiz.harmony.analysis import QUALITIES

    output, w = harmony_network(features, weights), load_weights(weights)
    path, tones = _best_path(output, weights), list(QUALITIES.values())
    starts = [0, *(f for f in range(1, len(path)) if path[f] != path[f - 1]), len(path)]
    chords = []
    for first, last in zip(starts, starts[1:]):
        mode, tonic, chord = path[first]
        interval, quality = (int(i) for i in w[f"vocabulary.{_MODES[mode]}"][chord])
        root = (tonic + interval) % 12
        bass = output["bass"][first:last].sum(0)
        inversion = int(np.argmax([bass[(root + tone) % 12] for tone in tones[quality]]))
        chords.append((first, last, tonic, mode, root, quality, inversion))
    return chords


def learned_harmony(musa: Musa, weights: str = "harmony") -> List[ChordLabel]:
    """The chords of a piece with the trained network. See :func:`~musicaiz.harmony.analyze_harmony`."""
    from musicaiz.harmony.analysis import QUALITIES, make_labels

    if all(n.is_drum for n in musa.notes):
        return []
    features, step = harmony_features(musa)
    names = list(QUALITIES)
    return make_labels(musa, [
        (first * step, last * step, _MODES[mode], tonic,
         _degree_name(_MODES[mode], (root - tonic) % 12, names[quality]), names[quality], root, inversion)
        for first, last, tonic, mode, root, quality, inversion in analyze_features(features, weights)
    ])
