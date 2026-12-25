"""
Batch processing
================

Loads and processes any number of files in parallel, with bounded memory.

.. autosummary::
    :toctree: generated/

    load_many
    find_files
"""

from __future__ import annotations

import os
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple, Union

from musicaiz.io import EXTENSIONS, read_notes

PathLike = Union[str, Path]


def find_files(source: Union[PathLike, Iterable[PathLike]]) -> List[Path]:
    """Every readable music file of a directory and its subdirectories, sorted.

    A single file or a list of files is also valid.
    """
    if isinstance(source, (str, Path)):
        source = Path(source)
        if source.is_dir():
            return sorted(
                p for p in source.rglob("*") if p.suffix.lower() in EXTENSIONS and p.is_file()
            )
        if not source.exists():
            raise FileNotFoundError(f"No such file or directory: '{source}'")
        return [source]
    return [Path(p) for p in source]


def _run_chunk(func: Callable, files: List[Path]) -> List[Tuple[Path, Any, Optional[str]]]:
    results = []
    for file in files:
        try:
            results.append((file, func(file), None))
        except Exception as error:  # one damaged file must not stop the batch
            results.append((file, None, f"{type(error).__name__}: {error}"))
    return results


_worker_func: Optional[Callable] = None


def _init_worker(func: Callable) -> None:
    global _worker_func
    _worker_func = func


def _run_in_worker(files: List[Path]):
    return _run_chunk(_worker_func, files)


class load_many:
    """
    Loads many files at once, using several processes.

    Iterating over it yields ``(path, result)`` pairs in order. The files that
    cannot be processed are skipped and reported in ``errors``.

    Parameters
    ----------

    source: Union[str, Path, Iterable]
        A directory (searched recursively) or a list of files.

    func: Optional[Callable]
        What to do with each file, given its path. It runs in the worker
        processes, so it must be defined at module level. By default each file
        is read as a numpy array of notes (see :func:`~musicaiz.io.read_notes`).
        Use ``musicaiz.load`` to get complete ``Musa`` objects.

    workers: Optional[int]
        Number of processes. By default, one per CPU. With 1 no process is created.

    chunksize: int
        How many files are sent to a worker at once.

    Examples
    --------

    >>> batch = musicaiz.load_many("midis/", workers=8)
    >>> for path, notes in batch:
    >>>     print(path, len(notes))
    >>> batch.errors  # {path: reason}
    """

    def __init__(
        self,
        source: Union[PathLike, Iterable[PathLike]],
        func: Callable[[Path], Any] = read_notes,
        workers: Optional[int] = None,
        chunksize: int = 16,
    ):
        self.files = find_files(source)
        self.func = func
        self.workers = workers or os.cpu_count() or 1
        self.chunksize = max(1, chunksize)
        self.errors: Dict[Path, str] = {}

    def __len__(self) -> int:
        return len(self.files)

    def __iter__(self) -> Iterator[Tuple[Path, Any]]:
        self.errors = {}
        for file, result, error in self._results():
            if error is None:
                yield file, result
            else:
                self.errors[file] = error

    def _results(self):
        files = iter(self.files)
        chunks = iter(lambda: list(islice(files, self.chunksize)), [])
        if self.workers == 1 or len(self.files) <= self.chunksize:
            for chunk in chunks:
                for file in chunk:
                    yield from _run_chunk(self.func, [file])
            return
        # the function travels once per worker, not once per chunk
        with ProcessPoolExecutor(
            self.workers, initializer=_init_worker, initargs=(self.func,)
        ) as pool:
            # only a few chunks are in flight, so memory does not grow with
            # the dataset when the results are consumed slowly
            pending = deque(
                pool.submit(_run_in_worker, chunk) for chunk in islice(chunks, 4 * self.workers)
            )
            while pending:
                yield from pending.popleft().result()
                for chunk in islice(chunks, 1):
                    pending.append(pool.submit(_run_in_worker, chunk))
