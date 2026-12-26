"""The few operations of the trained models, only with numpy.

The weights are in ``musicaiz/weights``. The scripts ``scripts/train_*.py`` write them. The ones that cannot be used
commercially, and the ones of other authors, are not in the package. They are downloaded the first time that somebody
asks for them.
"""

import hashlib
import logging
import os
import urllib.request
from functools import lru_cache
from pathlib import Path
from typing import Dict

import numpy as np

logger = logging.getLogger(__name__)

WEIGHTS = Path(__file__).parent / "weights"
_REPOSITORY = "https://raw.githubusercontent.com/carlosholivan/musicaiz/main/"
_TRANSKUN = "https://huggingface.co/TuesdayCrowd/transkun-onnx/resolve/b44598166715a50d863973a8ecbbdbbb392f08d6/"
_YOURMT3 = "https://huggingface.co/ONLY4DarkKnight/YourMT3-plus-onnx/resolve/7f0d7c26a90ce1bcff74d3938f84db570a74abab/"
_CHANG = "They are of Sungkyun Chang and others, under the Apache License 2.0."
_MIT = "They are of Yujia Yan, under the MIT license."
# Name of the weights, with their address, their SHA-256 and what the user has to know of their license
DOWNLOADS = {
    "harmony-noncommercial": (
        _REPOSITORY + "noncommercial_weights/harmony-1.npz",
        "a6b6554e7ca0841a63b5d78af32380286db7f8052b66e08cc5fc29c17df5d677",
        "Their license is CC BY-NC-SA 4.0: they cannot be used commercially.",
    ),
    "basic-pitch": (
        _REPOSITORY + "third_party_weights/basic-pitch-1.npz",
        "3b922db9d0d225d199afc2f59e7280141c33fc37d13edfafa96a49b09d72918f",
        "They are of Spotify, under the Apache License 2.0.",
    ),
    "transkun": (
        _TRANSKUN + "transkun.onnx", "6d6960ecbce5c3d51051ebc1ebdeec4d3018ea6cfd360fb1ae96359aa7a075a3", _MIT,
    ),
    "transkun-heads": (
        _TRANSKUN + "transkun-heads.onnx", "f609f53fbb4df0a2165f941aff1d5a1c1063ba40aaa699365448dca5d9f3544d", _MIT,
    ),
    "transkun-mel": (
        _TRANSKUN + "freq2mels.f32", "449f2a5269cde41f6705cfde7157240ce7c8930f20b50909d57e633395bbf0f4", _MIT,
    ),
    "transkun-windows": (
        _TRANSKUN + "windows.f32", "b059ebf1e5550a8186b120ddf3f068dd9075e72338051bcd0349c1f436ddb14f", _MIT,
    ),
    "yourmt3-encoder": (
        _YOURMT3 + "encoder.onnx", "c1bd9de8bb59e6320b6eaec51ae730ac22636024efd17c6329670bb82cddb307", _CHANG,
    ),
    "yourmt3-decoder": (
        _YOURMT3 + "decoder_step.onnx", "cf03a33ffaaa54402b712df8637b2de0d03fb82600628edf958e1ae8ee5cb3f6", _CHANG,
    ),
}


def download(name: str) -> Path:
    """The file of some weights that are not in the package. It is only downloaded once."""
    from musicaiz.datasets.hub import cache_dir

    url, sha256, license_note = DOWNLOADS[name]
    file = cache_dir().parent / "weights" / f"{name}-{sha256[:8]}{Path(url).suffix}"
    if file.exists():
        return file
    logger.warning("Downloading the weights %s. %s", name, license_note)
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "musicaiz"}), timeout=60) as response:
        contents = response.read()
    if hashlib.sha256(contents).hexdigest() != sha256:
        raise ValueError(f"The file of the weights {name} is not the expected one. Try again.")
    file.parent.mkdir(parents=True, exist_ok=True)
    # it only gets its name when it is complete, because other processes can be looking for it
    partial = file.with_suffix(f".{os.getpid()}.partial")
    partial.write_bytes(contents)
    os.replace(partial, file)
    return file


@lru_cache(maxsize=None)
def load_weights(name: str) -> Dict[str, np.ndarray]:
    with np.load(download(name) if name in DOWNLOADS else WEIGHTS / f"{name}.npz") as data:
        return {k: data[k].astype(np.float32) if data[k].dtype == np.float16 else data[k] for k in data.files}


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def log_softmax(x: np.ndarray) -> np.ndarray:
    """Over the last axis."""
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    centered = x - x.mean(-1, keepdims=True)
    return centered / np.sqrt((centered ** 2).mean(-1, keepdims=True) + 1e-5) * weight + bias


def _taps(length: int, size: int, dilation: int):
    """Slices of output and input for each position of a centered filter."""
    for i in range(size):
        shift = (i - size // 2) * dilation
        if abs(shift) < length:
            yield i, slice(max(0, -shift), length - max(0, shift)), slice(max(0, shift), length + min(0, shift))


def conv1d(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, dilation: int = 1) -> np.ndarray:
    """Convolution over the first axis of [time, input] with weights [output, input, size]. It keeps the length."""
    y = np.zeros((len(x), weight.shape[0]), np.float32)
    for i, to, origin in _taps(len(x), weight.shape[2], dilation):
        y[to] += x[origin] @ weight[:, :, i].T
    return y + bias


def depthwise_conv1d(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, dilation: int = 1) -> np.ndarray:
    """The same, but each channel, which is the last axis, has its own filter [channel, 1, size]."""
    y = np.zeros_like(x)
    for i, to, origin in _taps(len(x), weight.shape[2], dilation):
        y[to] += x[origin] * weight[:, 0, i]
    return y + bias


def assignment(cost: np.ndarray) -> np.ndarray:
    """The column of each row with the lowest total cost, without repeating columns. Needs rows <= columns.

    Kuhn, H. W. (1955). The Hungarian method for the assignment problem. This is the version with potentials.
    """
    rows, columns = cost.shape
    row_potential, column_potential = np.zeros(rows + 1), np.zeros(columns + 1)
    match = np.zeros(columns + 1, dtype=int)  # row of each column, from 1. Column 0 is auxiliary
    for row in range(1, rows + 1):
        match[0], column = row, 0
        slack, way = np.full(columns + 1, np.inf), np.zeros(columns + 1, dtype=int)
        used = np.zeros(columns + 1, dtype=bool)
        while match[column]:
            used[column] = True
            current = match[column]
            reduced = cost[current - 1] - row_potential[current] - column_potential[1:]
            better = ~used[1:] & (reduced < slack[1:])
            slack[1:][better], way[1:][better] = reduced[better], column
            free = np.where(used, np.inf, slack)
            column = int(free.argmin())
            delta = free[column]
            row_potential[match[used]] += delta
            column_potential[used] -= delta
            slack[~used] -= delta
        while column:
            match[column] = match[way[column]]
            column = way[column]
    result = np.zeros(rows, dtype=int)
    for column in range(1, columns + 1):
        if match[column]:
            result[match[column] - 1] = column - 1
    return result
