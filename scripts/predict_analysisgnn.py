"""Writes the predictions of AnalysisGNN for ``compare_analysisgnn.py``.

They are already in benchmarks/dlc/analysisgnn.npz, so this is only needed to repeat them. AnalysisGNN needs its own
environment. These are the versions that worked together:

    pip install torch==2.8.0 pytorch-lightning==2.6.6 torch-geometric==2.8.1 "pandas<3" \\
        GitPython partitura music21 flexohr
    pip install torch-scatter torch-sparse torch-cluster pyg-lib -f https://data.pyg.org/whl/torch-2.8.0+cpu.html
    pip install git+https://github.com/manoskary/graphmuse
    git clone https://github.com/manoskary/analysisgnn       # commit fd95446
    git clone https://github.com/johentsch/dilemmadata       # commit 5dde764

The checkpoint is the artifact melkisedeath/AnalysisGNN/model-uvj2ddun:v1 of Weights & Biases.

    PYTHONPATH=analysisgnn python scripts/predict_analysisgnn.py dilemmadata model.ckpt output.npz
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from analysisgnn.models.analysis import ContinualAnalysisGNN
from analysisgnn.models.pitch_spelling import KeySignatureEncoder, PitchEncoder
from analysisgnn.utils.chord_representations import resolve_task_vocabulary
from analysisgnn.utils.dcl_tsv_utils import create_graph_from_df, create_spec_file, load_labeled_pitch_array

# the names of the pieces, which are the test_pieces of analysisgnn/data/datasets/dlc.py
PIECES = Path(__file__).parent.parent / "benchmarks" / "dlc" / "analysisgnn.npz"
TASKS = ("localkey", "root", "quality", "inversion", "phrase")


def pitch_class(name: str) -> int:
    if name == "None":
        return -1
    natural = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[name[0].upper()]
    return (natural + name.count("#") - name.count("-")) % 12


def notes_file(root: Path, name: str) -> Path:
    folders = [f for f in (root / "pitch_arrays" / "DLC").iterdir() if f.is_dir() and name.startswith(f.name + "_")]
    folder = max(folders, key=lambda f: len(f.name))
    return folder / f"{name[len(folder.name) + 1:]}.tsv"


def predict(model, path, spec, converters, encoders):
    """The class of each note in each task, with the data pipeline of AnalysisGNN."""
    graph = create_graph_from_df(
        str(path), spec_file=spec, converters=converters, pitch_encoder=encoders[0],
        key_signature_encoder=encoders[1], do_labels=True, verbose=False,
    )
    notes = load_labeled_pitch_array(
        spec_file=spec, pitch_array_tsv=str(path), converters=converters, dropna_subset=["tpc"]
    )
    size = len(notes)
    assert size == graph["note"].x.size(0)
    graph["note"].batch = torch.zeros(size, dtype=torch.long)
    for name in ("staff", "voice"):
        graph["note"][name] = torch.tensor(notes[name].astype(int).to_numpy())
    with torch.no_grad():
        x = model._align_runtime_x_dict_feature_dims(dict(model._maybe_encode_x_dict(graph, graph.x_dict)))
        found = model._predict_note_probs_once(
            data=graph, batch_size=size, conditioning=None, overrides=None, x_dict_override=x
        )
        mode, bundle = model._resolve_aggregation_runtime(aggregation_spec=None)
        found = model._aggregate_note_probs(
            note_prob_dict=found, data=graph, batch_size=size, aggregation_mode=mode, aggregation_bundle=bundle
        )
    return {task: (found[task].argmax(-1).numpy(), found[task].shape[-1]) for task in TASKS}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dilemmadata", type=Path)
    parser.add_argument("checkpoint")
    parser.add_argument("output")
    parser.add_argument("--limit", type=int, help="only the first pieces, to try it")
    args = parser.parse_args()
    model = ContinualAnalysisGNN.load_from_checkpoint(
        args.checkpoint, map_location="cpu", strict=False, weights_only=True
    ).eval()
    spec, converters = create_spec_file(
        str(args.dilemmadata / "processing" / "DLC" / "dlc_pitch_array_specs.csv"), object="string", int64="Int64"
    )
    encoders = PitchEncoder(), KeySignatureEncoder()
    with np.load(PIECES) as data:
        names = [n for n in data.files if n != "qualities"][:args.limit]
    result = {}
    for name in names:
        found = predict(model, notes_file(args.dilemmadata, name), spec, converters, encoders)
        # keys and roots as pitch classes, and the index of the other classes
        rows = []
        for task in TASKS:
            classes, size = found[task]
            if task in ("localkey", "root"):
                classes = np.array([pitch_class(c) for c in resolve_task_vocabulary(task, size)])[classes]
            rows.append(classes)
        result[name] = np.stack(rows).astype(np.int8)
        result["qualities"] = np.array(resolve_task_vocabulary("quality", found["quality"][1]))
        print(name, flush=True)
    np.savez_compressed(args.output, **result)


if __name__ == "__main__":
    main()
