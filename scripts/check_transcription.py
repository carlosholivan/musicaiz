"""Measures transcribe(), and what the analysis loses when it starts from a recording and not from a score.

    pip install mir_eval onnxruntime
    git clone https://github.com/fosfrancesco/asap-dataset
    python scripts/check_transcription.py --asap asap-dataset --maestro maestro-v2.0.0 --piano
    python scripts/check_transcription.py --urmp URMP

MAESTRO (https://magenta.tensorflow.org/datasets/maestro) has recordings of piano, and ASAP the scores and the beats of
some of them. Only the recordings of the test split of MAESTRO are used, because both models learned from the rest, and
only the ones that are in the folder. URMP (https://labsites.rochester.edu/air/projects/URMP.html) has small groups of
instruments, and neither model learned from it. The results of the documentation are with the recordings of
``benchmarks/transcription/maestro.txt``.

With ``--onnx`` it compares the notes with the ones of the original network of Basic Pitch, given its file ``nmp.onnx``.
That also needs the packages basic-pitch==0.4.0 (without its dependencies), onnxruntime, librosa, resampy, scipy and
pretty_midi.
"""

import argparse
import csv
import json
import time
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mir_eval
import numpy as np

import musicaiz
from musicaiz.audio import basic_pitch, read_audio, transcribe
from musicaiz.audio.reader import resample
from musicaiz.io import NoteEvent, ScoreData, TrackData


def table(musa, end):
    """The start, the end and the frequency of the notes that start before a second."""
    notes = np.array([(n.start_sec, max(n.end_sec, n.start_sec + 0.01), n.pitch) for n in musa.notes if n.start_sec < end])
    return notes.reshape(-1, 3)


def note_f1(reference, found, end):
    a, b = table(reference, end), table(found, end)
    return mir_eval.transcription.precision_recall_f1_overlap(
        a[:, :2], mir_eval.util.midi_to_hz(a[:, 2]), b[:, :2], mir_eval.util.midi_to_hz(b[:, 2]), offset_ratio=None,
    )[:3]


def chords(musa, seconds):
    """The key, root and quality in each moment."""
    labels = musa.harmony()
    if not labels:
        return [None] * len(seconds)
    place = np.searchsorted([c.start_sec for c in labels], np.asarray(seconds) + 1e-6, side="right") - 1
    return [(labels[i].key, labels[i].root, labels[i].quality) for i in np.maximum(place, 0)]


def compare_harmony(reference, found):
    """How much of the time the chord and the key are the same, only the chord, and only the key."""
    pairs = [(a, b) for a, b in zip(reference, found)]
    return (
        np.mean([a == b for a, b in pairs]), np.mean([b is not None and a[1:] == b[1:] for a, b in pairs]),
        np.mean([b is not None and a[0] == b[0] for a, b in pairs]),
    )


def cut(audio, first, last):
    samples, sample_rate = audio
    return samples[round(first * sample_rate):round(last * sample_rate)], sample_rate


def until(musa, end):
    """The same performance, only with the notes that start before a second."""
    track = TrackData(notes=[
        NoteEvent(
            round(n.start_sec * 960), max(round(min(n.end_sec, end) * 960), round(n.start_sec * 960) + 1),
            n.pitch, n.velocity,
        )
        for n in musa.notes if n.start_sec < end
    ])
    return musicaiz.Musa.from_score(ScoreData(resolution=480, tempos=[(0, 120)], tracks=[track]))


def show(results):
    for name, rows in results.items():
        print(f"{name:42}" + "".join(f"{x:8.3f}" for x in np.mean(rows, axis=0)) + f"   {len(rows)} pieces", flush=True)


def measure_piano(asap, maestro, seconds, models):
    annotations = json.loads((asap / "asap_annotations.json").read_text())
    with open(maestro / "maestro-v2.0.0.csv", newline="", encoding="utf8") as file:
        test = {row["audio_filename"] for row in csv.DictReader(file) if row["split"] == "test"}
    with open(asap / "metadata.csv", newline="") as file:
        rows = list(csv.DictReader(file))
    results, elapsed, total = defaultdict(list), defaultdict(float), 0
    for row in rows:
        name = row["maestro_audio_performance"].replace("{maestro}/", "")
        note = annotations[row["midi_performance"]]
        beats, score_beats = note["performance_beats"], note.get("midi_score_beats", [])
        if name not in test or not (maestro / name).exists() or len(beats) != len(score_beats) or not beats:
            continue
        performance = musicaiz.load(asap / row["midi_performance"])
        end = min(seconds, max(n.end_sec for n in performance.notes) + 1)
        performance = until(performance, end)
        start = max(float(row["start"] or 0) - 0.5, 0)  # ASAP leaves half a second before a piece that it cuts
        audio = cut(read_audio(maestro / name), start, start + end)
        total += end
        times = np.arange(beats[0], min(beats[-1], end), 0.1)
        reference = chords(musicaiz.load(asap / row["midi_score"]), np.interp(times, beats, score_beats))
        real_beats = np.array([b for b in beats if b < end])
        versions = {"the MIDI file of the performance": performance}
        for model in models:
            begin = time.perf_counter()
            versions[model] = transcribe(audio, model, align=False)
            elapsed[model] += time.perf_counter() - begin
            results["Notes: precision, recall, F1. " + model].append(note_f1(performance, versions[model], end))
        for version, musa in versions.items():
            aligned = musa.align()
            found = musa.detect_beats().times
            found = found[(found > beats[0] - 1) & (found < real_beats[-1] + 1)]
            same = compare_harmony(reference, chords(aligned, times))
            results["Harmony and beats. " + version].append([*same, mir_eval.beat.f_measure(real_beats, found)])
        last = (f"{name[-14:]}: " + " ".join(f"{x:.2f}" for x in rows[-1]) for name, rows in results.items())
        print(row["midi_performance"], *last, flush=True)
    show(results)
    print({model: f"{seconds / total:.3f} seconds for each second of music" for model, seconds in elapsed.items()})


def measure_group(folder):
    warnings.simplefilter("ignore")
    notes = []
    files = list(folder.glob("Notes_*.txt"))
    for file in files:
        for start, frequency, length in np.loadtxt(file, ndmin=2):
            pitch = round(69 + 12 * np.log2(frequency / 440))
            notes.append(NoteEvent(round(start * 960), round((start + max(length, 0.01)) * 960), pitch))
    track = TrackData(notes=sorted(notes, key=lambda n: (n.start, n.pitch)))
    real = musicaiz.Musa.from_score(ScoreData(resolution=480, tempos=[(0, 120)], tracks=[track]))
    found = transcribe(next(folder.glob("AuMix_*.wav")), align=False)
    times = np.arange(min(n.start_sec for n in real.notes), max(n.end_sec for n in real.notes), 0.1)
    same = compare_harmony(chords(real.align(), times), chords(found.align(), times))
    return len(files), [*note_f1(real, found, np.inf), *same]


def measure_groups(urmp):
    results = defaultdict(list)
    with ProcessPoolExecutor() as pool:
        for size, row in pool.map(measure_group, sorted(urmp.glob("[0-9]*"))):
            results["All the groups"].append(row)
            results[f"{size} instruments"].append(row)
    print("Precision, recall and F1 of the notes. Then, same chord and key, chord, and key, as with the real notes")
    show(dict(sorted(results.items())))


def compare_with_original(onnx, files):
    import onnxruntime
    from basic_pitch import note_creation

    session = onnxruntime.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
    for file in files:
        samples, sample_rate = read_audio(file)
        audio = resample(samples.mean(1, keepdims=True), sample_rate, basic_pitch.SAMPLE_RATE)[:, 0]
        ours = basic_pitch.note_probabilities(audio)
        padded = np.concatenate([np.zeros(basic_pitch.OVERLAP * basic_pitch.HOP // 2, np.float32), audio])
        parts = []
        for start in range(0, len(padded), basic_pitch.WINDOW - basic_pitch.OVERLAP * basic_pitch.HOP):
            window = padded[start:start + basic_pitch.WINDOW]
            window = np.pad(window, (0, basic_pitch.WINDOW - len(window)))[None, :, None]
            names = ["StatefulPartitionedCall:1", "StatefulPartitionedCall:2"]
            parts.append([y[0, 15:-15] for y in session.run(names, {"serving_default_input_2:0": window})])
        theirs = [np.concatenate(y)[:len(ours[0])] for y in zip(*parts)]
        found = basic_pitch.find_notes(*ours, 0.5, 0.3, 11)
        expected = note_creation.output_to_notes_polyphonic(*(y.copy() for y in theirs), 0.5, 0.3, 11, True, None, None)
        same = len({n[:3] for n in found} & {tuple(map(int, n[:3])) for n in expected})
        difference = max(abs(a - b).max() for a, b in zip(ours, theirs))
        print(f"{file.name[-40:]:40} {same} of {len(expected)} notes are the same, and we have {len(found)}. "
              f"Largest difference of probability: {difference:.1e}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--asap", type=Path)
    parser.add_argument("--maestro", type=Path)
    parser.add_argument("--piano", action="store_true", help="measure also the model of the piano")
    parser.add_argument("--seconds", type=float, default=120, help="how much of each recording of MAESTRO is used")
    parser.add_argument("--urmp", type=Path)
    parser.add_argument("--onnx", type=Path, help="nmp.onnx, to compare with the original")
    parser.add_argument("--files", type=Path, nargs="*", default=[], help="recordings for --onnx")
    options = parser.parse_args()
    warnings.simplefilter("ignore")
    if options.onnx:
        compare_with_original(options.onnx, options.files)
    if options.asap and options.maestro:
        models = ["basic-pitch", "piano"] if options.piano else ["basic-pitch"]
        measure_piano(options.asap, options.maestro, options.seconds, models)
    if options.urmp:
        measure_groups(options.urmp)


if __name__ == "__main__":
    main()
