"""Trains tokenizers with musicaiz, with the BPE of Hugging Face and with miditok, and compares them.

    pip install -e . "miditok==3.1.1" "tokenizers<1"
    python scripts/check_training.py /data/maestro /data/lakh --files 1000

The merges have to be the same as the ones of Hugging Face, which receives the same tokens, and the pieces that were not
used to train have to be the same after encoding and decoding them. Then it says how much shorter they are, and the time.
"""

import argparse
import random
import statistics
import time
import warnings
from pathlib import Path

import numpy as np

import musicaiz
from musicaiz.tokenizers import trained

CONFIGURATIONS = [
    ("remi", {}), ("remi", {"velocity": True}), ("mmm", {"windowing": False}), ("music_transformer", {}), ("beat", {}),
    ("agogic", {}),
]
FIRST = 0x4E00  # each token is a character for Hugging Face


def words(text, marks):
    """The words of the training, as Hugging Face needs them."""
    symbols, following, _ = trained._split_words(text, marks)
    word = []
    for symbol, after in zip(symbols, following):
        if symbol >= 0:
            word.append(chr(FIRST + symbol))
        if after < 0 and word:
            yield "".join(word)
            word = []


def hugging_face(text, marks, vocab_size, min_count):
    from tokenizers import Tokenizer, models, trainers

    model = Tokenizer(models.BPE())
    alphabet = [chr(FIRST + i) for i in range(len(marks))]
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=min_count, initial_alphabet=alphabet, show_progress=False)
    model.train_from_iterator(words(text, marks), trainer)
    return model


def check(files, held_out, name, args, vocab_size, with_hugging_face):
    seen = {}

    def spy(text, marks, *rest):
        start = time.perf_counter()
        merges = learn(text, marks, *rest)
        seen.update(text=text, marks=marks, rest=rest, seconds=time.perf_counter() - start)
        return merges

    learn, trained._learn_merges = trained._learn_merges, spy
    start = time.perf_counter()
    try:
        tokenizer = musicaiz.train_tokenizer(files, name, vocab_size, **args)
    finally:
        trained._learn_merges = learn
    total = time.perf_counter() - start
    same, ratios, ids = 0, [], []
    for file in held_out:
        tokens = musicaiz.load(file).tokenize(name, **args).split()
        ids.append(tokenizer.encode(file))
        # MMM writes the tempo with decimals, and the vocabulary has it without them
        a, b = ([t for t in x if not t.startswith("TEMPO=")] for x in (tokens, tokenizer.decode(ids[-1]).split()))
        same += a == b
        ratios.append(len(tokens) / max(len(ids[-1]), 1))
    line = (f"  {name} {args or ''}: {len(tokenizer)} tokens, {len(seen['text']) / 1e6:.1f} M tokens of music, "
            f"{total:.1f} s ({seen['seconds']:.1f} s of BPE), {same} of {len(held_out)} pieces come back the same, "
            f"{statistics.median(ratios):.2f} times shorter")
    if with_hugging_face:
        start = time.perf_counter()
        model = hugging_face(seen["text"], seen["marks"], *seen["rest"])
        seconds = time.perf_counter() - start
        vocabulary = model.get_vocab()
        mine = {"".join(chr(FIRST + tokenizer._known[t]) for t in token.split(" ")): i for token, i in tokenizer.vocabulary.items()}
        equal = 0
        for file, numbers in zip(held_out, ids):
            text = np.array([
                tokenizer._known.get(t, -2) for t in trained._tokens(file, tokenizer.args, tokenizer._tokenizer)
            ], np.int32)
            text[text == -2] = [tokenizer._nearest(t) for t in np.array(
                trained._tokens(file, tokenizer.args, tokenizer._tokenizer))[text == -2]]
            theirs = [i for word in words(text, tokenizer._marks) for i in model.encode(word).ids]
            equal += theirs == numbers
        line += (f". Hugging Face: {'the same' if vocabulary == mine else 'ANOTHER'} vocabulary, "
                 f"{equal} of {len(held_out)} pieces with the same numbers, {seconds:.1f} s")
    print(line, flush=True)


def miditok_training(files, vocab_size):
    import miditok

    tokenizer = miditok.REMI(miditok.TokenizerConfig())
    start = time.perf_counter()
    tokenizer.train(vocab_size=vocab_size, files_paths=files)
    print(f"  miditok, REMI: {tokenizer.vocab_size} tokens, {time.perf_counter() - start:.1f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--files", type=int, default=1000, help="the files to train with")
    parser.add_argument("--held-out", type=int, default=100, help="the files to encode")
    parser.add_argument("--vocab-size", type=int, default=10_000)
    parser.add_argument("--only", nargs="+", help="only these tokenizers")
    parser.add_argument("--no-hugging-face", action="store_true")
    parser.add_argument("--miditok", action="store_true", help="also the time of miditok with the same files")
    options = parser.parse_args()
    warnings.simplefilter("ignore")
    for folder in options.folders:
        files = musicaiz.batch.find_files(folder)
        random.Random(0).shuffle(files)
        readable = [f for f, _ in musicaiz.load_many(files[:options.files + options.held_out])]
        files, held_out = readable[:options.files], readable[options.files:]
        held_out = held_out or files[:options.held_out]
        print(f"{folder}: {len(files)} files to train, {len(held_out)} to encode", flush=True)
        for name, args in CONFIGURATIONS:
            if options.only is None or name in options.only:
                check(files, held_out, name, args, options.vocab_size, not options.no_hugging_face)
        if options.miditok:
            miditok_training(files, options.vocab_size)


if __name__ == "__main__":
    main()
