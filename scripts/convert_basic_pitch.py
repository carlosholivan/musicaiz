"""Writes the weights of Basic Pitch (Spotify, Apache 2.0) as musicaiz reads them.

    pip install onnx
    pip download --no-deps basic-pitch==0.4.0 && unzip basic_pitch-0.4.0-py2.py3-none-any.whl
    python scripts/convert_basic_pitch.py basic_pitch/saved_models/icassp_2022/nmp.onnx basic-pitch-1.npz

The numbers are the same. Only the format changes. ``check_transcription.py`` compares the results of both.
"""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

# The layers, by the shape of their weights [output, input, time, frequency], which is different in each one
LAYERS = {
    (8, 8, 3, 39): "contour_1", (1, 8, 5, 5): "contour_2", (32, 1, 7, 7): "note_1", (1, 32, 7, 3): "note_2",
    (32, 8, 5, 5): "onset_1", (1, 33, 3, 3): "onset_2",
}


def convert(file: Path) -> dict:
    graph = onnx.load(str(file)).graph
    constants = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    weights, filters = {}, []
    for node in graph.node:
        if node.op_type != "Conv":
            continue
        kernel, bias = constants[node.input[1]], constants[node.input[2]]
        if kernel.shape in LAYERS:
            weights[LAYERS[kernel.shape] + ".weight"] = kernel
            weights[LAYERS[kernel.shape] + ".bias"] = bias
        elif node.input[1] not in filters:
            filters.append(node.input[1])
    # the constant-Q transform: the two parts of the filters of an octave, and the one that halves the sample rate
    octave = [name for name in filters if constants[name].shape == (36, 1, 1, 256)]
    negated = {node.input[0] for node in graph.node if node.op_type == "Neg"}
    for name in octave:
        output = next(node.output[0] for node in graph.node if node.op_type == "Conv" and node.input[1] == name)
        # the sign is lost with the magnitude, so it is not important which one is negated
        weights["cqt.imaginary" if output in negated else "cqt.real"] = constants[name][:, 0, 0]
    weights["cqt.lowpass"] = next(constants[n] for n in filters if constants[n].shape == (1, 1, 1, 256)).ravel()
    weights["cqt.scale"] = next(v for v in constants.values() if v.shape == (309, 1, 1)).ravel()
    scale, offset = (next(v for k, v in constants.items() if k.endswith(end)) for end in ("NormV3", "NormV31"))
    weights["normalization"] = np.concatenate([scale, offset])
    return weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("onnx", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    np.savez_compressed(options.output, **convert(options.onnx))
