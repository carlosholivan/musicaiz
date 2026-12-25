import argparse
import logging
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, Union

from musicaiz.batch import find_files, load_many
from musicaiz.tokenizers import (
    MMMTokenizer,
    MMMTokenizerArguments,
    TOKENIZERS,
    TokenizerArguments,
)

logger = logging.getLogger("musicaiz")


def tokenize_path(
    dataset_path: Union[str, Path],
    dest_path: Union[str, Path],
    metadata: Optional[Dict],
    output_file: str,
    args: TokenizerArguments,
    workers: Optional[int] = None,
) -> Dict[Path, str]:
    """
    Tokenizes many files in parallel and writes one file per line in
    ``dest_path/output_file.txt``.

    Returns
    -------

    errors: Dict[Path, str]
        The files that could not be tokenized and the reason. They are also logged.
    """
    dataset_path = Path(dataset_path)
    if metadata is not None:
        names = {Path(dataset_path, name): data for name, data in metadata.items()}
        files = list(names)
    else:
        names = {}
        files = find_files(dataset_path)
    prev_tokens = {file: _conditioning_tokens(data) for file, data in names.items()}

    batch = load_many(
        files, partial(_tokenize_file, args=args, prev_tokens=prev_tokens), workers=workers
    )
    with open(Path(dest_path, output_file + ".txt"), "w") as text_file:
        for _, tokens in batch:
            text_file.write(tokens + "\n")
    for file, error in batch.errors.items():
        logger.warning("%s was not tokenized. %s", file, error)
    return batch.errors


def _conditioning_tokens(data: Dict) -> str:
    tokens = ""
    if "composer" in data:
        tokens = f"COMPOSER={data['composer']} "
    if "period" in data:
        tokens += f"PERIOD={data['period']} "
    if "genre" in data:
        tokens += f"GENRE={data['genre']}"
    return tokens


def _tokenize_file(file: Path, args: TokenizerArguments, prev_tokens: Dict[Path, str]) -> str:
    if type(args) not in TOKENIZERS:
        raise ValueError("Non valid tokenizer args object.")
    args.prev_tokens = prev_tokens.get(file, "")
    return TOKENIZERS[type(args)](file, args).tokenize_file()


def tokenize_dataset_command(dataset, argv: Optional[List[str]] = None):
    """Command line to tokenize a dataset with MMM, in windows of bars."""
    defaults = MMMTokenizerArguments()
    parser = argparse.ArgumentParser(description=f"Tokenizes {type(dataset).__name__} with the MMM encoding.")
    parser.add_argument("dataset_path", help="directory of the dataset")
    parser.add_argument("output_path", help="directory where the tokens and the vocabulary are written")
    parser.add_argument("--output-file", default="token-sequences", help="name of the files, without extension")
    parser.add_argument("--split", default="all", choices=["all", "train", "validation", "test"])
    parser.add_argument("--time-unit", default="HUNDRED_TWENTY_EIGHT", help="length of a TIME_DELTA unit")
    parser.add_argument("--window-size", type=int, default=32, help="bars of each sequence")
    parser.add_argument("--hop-length", type=int, default=16, help="bars between sequences")
    parser.add_argument("--programs", type=int, nargs="+", default=defaults.num_programs, help="only these programs")
    parser.add_argument("--shuffle-tracks", action="store_true")
    parser.add_argument("--no-velocity", action="store_true")
    options = parser.parse_args(argv)

    dataset.tokenize(
        dataset_path=options.dataset_path,
        output_path=options.output_path,
        output_file=options.output_file,
        args=MMMTokenizerArguments(
            time_unit=options.time_unit,
            window_size=options.window_size,
            hop_length=options.hop_length,
            num_programs=options.programs,
            shuffle_tracks=options.shuffle_tracks,
            velocity=not options.no_velocity,
        ),
        tokenize_split=options.split,
    )
    vocabulary = MMMTokenizer.get_vocabulary(options.output_path)
    print(f"{len(vocabulary)} tokens in the vocabulary, written in {options.output_path}")
