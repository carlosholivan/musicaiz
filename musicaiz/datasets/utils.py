import logging
from functools import partial
from pathlib import Path
from typing import Dict, Optional, Union

from musicaiz.batch import find_files, load_many
from musicaiz.tokenizers import (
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
