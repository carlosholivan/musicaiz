"""Checks that the versions in C and in Python give the same notes and tokens in any folder of MIDI files.

    python scripts/check_fast.py /data/lakh /data/maestro --damaged

With ``--damaged`` every file is also read after cutting it and after changing some of its bytes.
"""

import argparse
import random
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from musicaiz import Musa, _fast
from musicaiz import tokenizers as mt
from musicaiz.io import midi

TOKENIZERS = [
    mt.REMITokenizerArguments(),
    mt.REMITokenizerArguments(velocity=True, sub_beat="THIRTY_SECOND"),
    mt.REMITokenizerArguments(quantize=False, sub_beat="SIXTY_FOUR", prev_tokens="GENRE=ROCK"),
    mt.REMITokenizerArguments(num_programs=[0, 25, 33], velocity=True),
    mt.CPWordTokenizerArguments(),
    mt.CPWordTokenizerArguments(velocity=True, quantize=False, chord=True, rest=True, sub_beat="THIRTY_SECOND"),
    mt.OctupleTokenizerArguments(),
    mt.OctupleTokenizerArguments(quantize=True, sub_beat="SIXTEENTH", num_programs=[0], prev_tokens="GENRE=ROCK"),
    mt.MMMTokenizerArguments(track_density=True),
    mt.MMMTokenizerArguments(windowing=False, velocity=True, quantize=True, time_unit="SIXTEENTH", prev_tokens="GENRE=ROCK"),
    mt.MMMTokenizerArguments(shuffle_tracks=True, hop_length=4, time_sig=False, tempo=False, num_programs=[0, 25, 33]),
    mt.MusicTransformerTokenizerArguments(),
    mt.MusicTransformerTokenizerArguments(velocity=False, quantize=True, num_programs=[0, 25, 33]),
    mt.AnticipationTokenizerArguments(),
    mt.AnticipationTokenizerArguments(quantize=True, num_programs=[0], prev_tokens="GENRE=ROCK"),
    mt.BeatTokenizerArguments(),
    mt.BeatTokenizerArguments(quantize=True, num_programs=[0, 25, 33]),
    mt.AgogicTokenizerArguments(),
    mt.AgogicTokenizerArguments(quantize=True, num_programs=[0, 25, 33]),
]


def attempt(function, *args):
    try:
        return function(*args)
    except ValueError as error:
        return str(error)


def same_score(a, b) -> bool:
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    a_notes, b_notes = a.note_array(), b.note_array()
    return a == b and a.end == b.end and a_notes.tobytes() == b_notes.tobytes()


def same_notes(data: bytes) -> bool:
    fast, slow = attempt(midi.parse_midi, data), attempt(midi._parse_midi, data)
    if not same_score(fast, slow):
        return False
    rows = attempt(_fast.parse_midi, data, True)
    if isinstance(rows, str) or isinstance(slow, str):
        return rows == slow
    return np.frombuffer(rows, dtype=midi.NOTE_DTYPE).tobytes() == slow.note_array().tobytes()


def tokens(file: Path, args: mt.TokenizerArguments, fast: bool, musa=None) -> str:
    random.seed(0)  # for shuffle_tracks
    tokenizer = mt.TOKENIZERS[type(args)](musa or file, args)
    if not fast:
        tokenizer.midi_object.notes  # from here on, only Python is used
    return tokenizer.tokenize_file()


def check(job) -> str:
    file, damaged, with_tokens = job
    data = file.read_bytes()
    if not same_notes(data):
        return f"different notes: {file}"
    if damaged:
        rng = random.Random(file.name)
        for _ in range(4):
            if not same_notes(data[:rng.randrange(len(data) + 1)]):
                return f"different notes when it is cut: {file}"
            changed = bytearray(data)
            for _ in range(rng.choice([1, 5, 50])):
                changed[rng.randrange(14, len(data))] = rng.randrange(256)
            if not same_notes(bytes(changed)):
                return f"different notes when it is changed: {file}"
    if with_tokens:
        for args in TOKENIZERS:
            fast, slow = attempt(tokens, file, args, True), attempt(tokens, file, args, False)
            if fast != slow:
                return f"different tokens with {args}: {file}"
        try:
            musa = Musa(file)
        except ValueError:
            return "same"
        if attempt(tokens, file, TOKENIZERS[0], True, musa) != attempt(tokens, file, TOKENIZERS[0], True):
            return f"different tokens from a Musa object: {file}"
    return "same"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--files", type=int, help="at most this number of files of each folder")
    parser.add_argument("--damaged", action="store_true")
    parser.add_argument("--no-tokens", action="store_true", help="only the notes, which is much faster")
    parser.add_argument("--processes", type=int)
    args = parser.parse_args()
    for folder in args.folders:
        files = sorted(f for f in folder.rglob("*") if f.suffix.lower() in (".mid", ".midi") and f.is_file())
        if args.files:
            files = random.Random(0).sample(files, min(args.files, len(files)))
        with Pool(args.processes) as pool:
            jobs = [(f, args.damaged, not args.no_tokens) for f in files]
            results = Counter(pool.imap_unordered(check, jobs, chunksize=4))
        print(f"{folder}: {results.pop('same', 0)} of {len(files)} files are the same")
        for problem in results:
            print("  " + problem)


if __name__ == "__main__":
    main()
