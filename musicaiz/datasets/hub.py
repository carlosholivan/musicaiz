"""Known datasets of symbolic music in one line.

>>> maestro = musicaiz.load_dataset("maestro")
>>> for path, notes in maestro.load("train"):
...     print(path.name, len(notes))

The files are downloaded once, from the place where their authors published them.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import tarfile
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import IO, Any, Callable, Dict, Iterator, List, Optional, Tuple, Union

from musicaiz.batch import find_files, load_many
from musicaiz.io import NoteEvent, ScoreData, TrackData, read_notes, write_midi

logger = logging.getLogger("musicaiz")

SPLITS = ("train", "validation", "test")
_BLOCK = 1 << 20


@dataclass(frozen=True)
class DatasetInfo:
    """Where a dataset comes from and what its authors ask for."""
    name: str
    description: str
    url: str
    size_mb: int  # of the download
    license: str
    citation: str
    homepage: str
    # which files of the archive are kept, without the first folder. By default, all
    keep: Optional[str] = None
    # which of them are the pieces. By default, all the ones that musicaiz reads
    pieces: Optional[str] = None
    sha256: Optional[str] = None
    prepare: Optional[Callable[[Path], None]] = field(default=None, repr=False)
    # split of each piece, by its path inside the dataset
    split: Optional[Callable[[Path, List[str]], Dict[str, str]]] = field(default=None, repr=False)


class MusicDataset:
    """
    The files of a dataset. :func:`load_dataset` creates it.

    ``len(dataset)`` is the number of pieces, and iterating over it gives their paths.
    """

    def __init__(self, info: DatasetInfo, path: Union[str, Path]):
        self.info = info
        self.path = Path(path)
        pattern = re.compile(info.pieces) if info.pieces else None
        self.files: List[Path] = [
            f for f in find_files(self.path) if pattern is None or pattern.fullmatch(self._relative(f))
        ]
        if not self.files:
            raise FileNotFoundError(f"There are no files of {info.name} in '{self.path}'.")

    def _relative(self, file: Path) -> str:
        return file.relative_to(self.path).as_posix()

    @property
    def name(self) -> str:
        return self.info.name

    @property
    def license(self) -> str:
        return self.info.license

    @property
    def citation(self) -> str:
        """The paper to cite when you use the dataset."""
        return self.info.citation

    def split(self, name: str) -> List[Path]:
        """The files of ``"train"``, ``"validation"`` or ``"test"``, as its authors or later papers divided them."""
        if name not in SPLITS:
            raise ValueError(f"'{name}' is not a split. Use one of: {', '.join(SPLITS)}")
        if self.info.split is None:
            raise ValueError(f"{self.name} has no official splits. Divide `dataset.files` as you need.")
        names = [self._relative(f) for f in self.files]
        splits = self.info.split(self.path, names)
        return [f for f, relative in zip(self.files, names) if splits.get(relative) == name]

    def load(
        self,
        split: Optional[str] = None,
        func: Callable[[Path], Any] = read_notes,
        workers: Optional[int] = None,
        chunksize: int = 16,
    ) -> load_many:
        """
        Reads the pieces in parallel. See :class:`~musicaiz.load_many`.

        Parameters
        ----------

        split: Optional[str]
            ``"train"``, ``"validation"`` or ``"test"``. By default, every piece.

        func, workers, chunksize
            As in :class:`~musicaiz.load_many`.
        """
        return load_many(self.files if split is None else self.split(split), func, workers, chunksize)

    def __len__(self) -> int:
        return len(self.files)

    def __iter__(self) -> Iterator[Path]:
        return iter(self.files)

    def __repr__(self) -> str:
        return f"<MusicDataset {self.name}: {len(self)} pieces in '{self.path}'>"


# ---- splits and formats of each dataset ----

def _split_from_csv(filename: str, column: str = "midi_filename"):
    def read(root: Path, names: List[str]) -> Dict[str, str]:
        with open(root / filename, newline="", encoding="utf-8") as file:
            return {row[column]: row["split"] for row in csv.DictReader(file)}
    return read


def _split_from_folder(root: Path, names: List[str]) -> Dict[str, str]:
    return {name: name.split("/")[0] for name in names}


def _split_lakh(root: Path, names: List[str]) -> Dict[str, str]:
    """By the first digit of the MD5 of the file, so the same song file is never in two splits."""
    special = {"e": "validation", "f": "test"}
    return {name: special.get(PurePosixPath(name).name[0], "train") for name in names}


def _prepare_jsb(root: Path) -> None:
    """Writes a MIDI file with 4 voices for each chorale of the JSON file."""
    source = root / "jsb-chorales-16th.json"
    with open(source, encoding="utf-8") as file:
        chorales = json.load(file)
    step = 120
    for split, folder in (("train", "train"), ("valid", "validation"), ("test", "test")):
        (root / folder).mkdir(exist_ok=True)
        for index, frames in enumerate(chorales[split]):
            score = ScoreData(resolution=4 * step, tempos=[(0, 100.0)], time_signatures=[(0, 4, 4)])
            for voice, name in enumerate(("Soprano", "Alto", "Tenor", "Bass")):
                track = TrackData(name=name)
                pitches = [int(frame[voice]) if voice < len(frame) else -1 for frame in frames] + [-1]
                start = 0
                for i in range(1, len(pitches)):
                    if pitches[i] != pitches[start]:
                        if pitches[start] >= 0:
                            track.notes.append(NoteEvent(start * step, i * step, pitches[start], 80))
                        start = i
                score.tracks.append(track)
            write_midi(score, root / folder / f"{index:03d}.mid")
    source.unlink()


_GITHUB = "https://codeload.github.com/{}/zip/{}"
_LAKH = "http://hog.ee.columbia.edu/craffel/lmd/{}.tar.gz"
_ARIA = "https://huggingface.co/datasets/loubb/aria-midi/resolve/main/aria-midi-v1-{}-ext.tar.gz"
_MAGENTA = "https://storage.googleapis.com/magentadata/datasets/{}"


_LAKH_INFO = dict(
    license="CC BY 4.0",
    homepage="https://colinraffel.com/projects/lmd/",
    citation="Raffel, C. (2016). Learning-based methods for comparing sequences, with applications to audio-to-MIDI "
             "alignment and matching. PhD thesis, Columbia University.",
)
_ARIA_INFO = dict(
    license="CC BY-NC-SA 4.0",
    homepage="https://huggingface.co/datasets/loubb/aria-midi",
    citation="Bradshaw, L., & Colton, S. (2025). Aria-MIDI: A dataset of piano MIDI files for symbolic music modeling. "
             "ICLR. https://arxiv.org/abs/2504.15071",
)

DATASETS: Dict[str, DatasetInfo] = {info.name: info for info in (
    DatasetInfo(
        "maestro", "1,276 piano performances of a competition, played on a Disklavier (version 3)",
        _MAGENTA.format("maestro/v3.0.0/maestro-v3.0.0-midi.zip"), 58, "CC BY-NC-SA 4.0",
        "Hawthorne, C., Stasyuk, A., Roberts, A., Simon, I., Huang, C. Z. A., Dieleman, S., Elsen, E., Engel, J., & "
        "Eck, D. (2019). Enabling factorized piano music modeling and generation with the MAESTRO dataset. ICLR. "
        "https://arxiv.org/abs/1810.12247",
        "https://magenta.tensorflow.org/datasets/maestro",
        sha256="70470ee253295c8d2c71e6d9d4a815189e35c89624b76d22fce5a019d5dde12c",
        split=_split_from_csv("maestro-v3.0.0.csv"),
    ),
    DatasetInfo(
        "pop909", "909 Chinese pop songs in piano arrangements, with tracks for melody, bridge and piano, and with "
                  "beats, chords and keys",
        _GITHUB.format("music-x-lab/POP909-Dataset", "d83e6edba6872a704f5d3b8b32f5cb540088dae6"), 50, "MIT",
        "Wang, Z., Chen, K., Jiang, J., Zhang, Y., Xu, M., Dai, S., Bin, G., & Xia, G. (2020). POP909: A pop-song "
        "dataset for music arrangement generation. ISMIR. https://arxiv.org/abs/2008.07142",
        "https://github.com/music-x-lab/POP909-Dataset",
        keep=r"LICENSE|POP909/.*\.(mid|txt|xlsx)", pieces=r"POP909/(\d+)/\1\.mid",
    ),
    DatasetInfo(
        "lakh", "178,561 different MIDI files of all styles, collected from the internet (LMD-full)",
        _LAKH.format("lmd_full"), 1686, **_LAKH_INFO, split=_split_lakh,
        sha256="6fcfe2ac49ca08f3f214cec86ab138d4fc4dabcd7f27f491a838dae6db45a12b",
    ),
    DatasetInfo(
        "lakh-matched", "45,129 different files of Lakh that were matched to songs of the Million Song Dataset. There are "
                        "116,189, because a file is repeated in each song that it matches",
        _LAKH.format("lmd_matched"), 1342, **_LAKH_INFO,
        sha256="621ff830aed771f469e5bfa13dc12a33c6ed69090adeda63d0b5c47783af0191",
    ),
    DatasetInfo(
        "lakh-clean", "17,128 files of Lakh whose name says the artist and the title",
        _LAKH.format("clean_midi"), 223, **_LAKH_INFO,
        sha256="de1bb64cbc0cf35545a05b5c3e786aa6890cfa144edffc4b827ff41bf8c33dc5",
    ),
    DatasetInfo(
        "aria", "371,053 piano performances transcribed from audio, without duplicates (the deduped subset)",
        _ARIA.format("deduped"), 2012, **_ARIA_INFO,
    ),
    DatasetInfo(
        "aria-unique", "32,522 piano performances of Aria-MIDI, one for each piece with an exact identifier",
        _ARIA.format("unique"), 254, **_ARIA_INFO,
    ),
    DatasetInfo(
        "asap", "1,066 piano performances aligned with 236 scores, with beats, metres and keys. The scores in MIDI "
                "and MusicXML are in the same folders",
        _GITHUB.format("CPJKU/asap-dataset", "4097b45757bed854818cf87e77b92323ebf90615"), 365, "CC BY-NC-SA 4.0",
        "Foscarin, F., McLeod, A., Rigaux, P., Jacquemard, F., & Sakai, M. (2020). ASAP: A dataset of aligned scores "
        "and performances for piano transcription. ISMIR. And Peter, S. D., et al. (2023). Automatic note-level "
        "score-to-performance alignments in the ASAP dataset. TISMIR, 6(1). https://doi.org/10.5334/tismir.149",
        "https://github.com/CPJKU/asap-dataset",
        keep=r"[^/]*\.(md|csv|json)|.*(\.mid|\.musicxml|_annotations\.txt)", pieces=r"(?!.*/midi_score\.mid$).*\.mid",
    ),
    DatasetInfo(
        "jsb", "382 chorales of Bach with 4 voices, in sixteenth notes. Repeated notes are joined",
        _GITHUB.format("czhuang/JSB-Chorales-dataset", "9a7f733ddb4ed91f48da64ac7f0f621c34aadd4d"), 1, "not stated",
        "Boulanger-Lewandowski, N., Bengio, Y., & Vincent, P. (2012). Modeling temporal dependencies in "
        "high-dimensional sequences: Application to polyphonic music generation and transcription. ICML. "
        "https://arxiv.org/abs/1206.6392. And Huang, C. Z. A., et al. (2017). Counterpoint by convolution. ISMIR.",
        "https://github.com/czhuang/JSB-Chorales-dataset",
        keep=r"jsb-chorales-16th\.json", prepare=_prepare_jsb, split=_split_from_folder,
    ),
    DatasetInfo(
        "nottingham", "1,034 folk tunes with chords",
        _GITHUB.format("jukedeck/nottingham-dataset", "0992bb6cd864f6d4b90d6663e08c0ef53ffaa08f"), 2, "GPL-3.0",
        "The Nottingham Music Database, by Eric Foxley, cleaned by Jukedeck. "
        "https://github.com/jukedeck/nottingham-dataset",
        "https://github.com/jukedeck/nottingham-dataset",
        keep=r"LICENSE\.md|MIDI/[^/]*\.mid",
    ),
    DatasetInfo(
        "groove", "13.6 hours of drums played by professionals, with the tempo and the style (Groove MIDI Dataset)",
        _MAGENTA.format("groove/groove-v1.0.0-midionly.zip"), 3, "CC BY 4.0",
        "Gillick, J., Roberts, A., Engel, J., Eck, D., & Bamman, D. (2019). Learning to groove with inverse sequence "
        "transformations. ICML. https://arxiv.org/abs/1905.06118",
        "https://magenta.tensorflow.org/datasets/groove",
        sha256="651cbc524ffb891be1a3e46d89dc82a1cecb09a57c748c7b45b844c4841dcc1e",
        split=_split_from_csv("info.csv"),
    ),
)}


# ---- download ----

def cache_dir() -> Path:
    """Where the datasets are kept. The variable ``MUSICAIZ_CACHE`` changes it."""
    root = os.environ.get("MUSICAIZ_CACHE") or Path(os.environ.get("XDG_CACHE_HOME") or "~/.cache") / "musicaiz"
    return Path(root).expanduser() / "datasets"


def _download(info: DatasetInfo, file: Path) -> None:
    """Downloads to ``file``. If a previous download was cut, it continues."""
    done = file.stat().st_size if file.exists() else 0
    request = urllib.request.Request(info.url, headers={"User-Agent": "musicaiz"})
    if done:
        request.add_header("Range", f"bytes={done}-")
    try:
        response = urllib.request.urlopen(request, timeout=60)
    except urllib.error.HTTPError as error:
        if error.code == 416:  # nothing left to download
            return
        raise
    with response:
        if response.status != 206:
            done = 0
        length = response.headers.get("Content-Length")
        total = done + int(length) if length else None
        with open(file, "ab" if done else "wb") as output:
            while True:
                block = response.read(_BLOCK)
                if not block:
                    break
                output.write(block)
                done += len(block)
                if sys.stderr.isatty():
                    print(f"\r{info.name}: {done >> 20} of {(total or info.size_mb << 20) >> 20} MB",
                          end="", file=sys.stderr)
    if sys.stderr.isatty():
        print(file=sys.stderr)
    if total is not None and done < total:
        raise ConnectionError(f"The download of {info.name} was cut. Run it again to continue.")


def _check(info: DatasetInfo, file: Path) -> None:
    if info.sha256 is None:
        return
    digest = hashlib.sha256()
    with open(file, "rb") as archive:
        for block in iter(lambda: archive.read(_BLOCK), b""):
            digest.update(block)
    if digest.hexdigest() != info.sha256:
        file.unlink()
        raise ValueError(f"The file of {info.name} is not the expected one, so it was deleted. Try again.")


def _members(archive: Path) -> Iterator[Tuple[str, IO[bytes]]]:
    """Name and contents of each regular file of a zip or tar file."""
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as file:
            for member in file.infolist():
                if not member.is_dir():
                    with file.open(member) as contents:
                        yield member.filename, contents
    else:
        with tarfile.open(archive, "r|*") as file:
            for item in file:
                contents = file.extractfile(item) if item.isfile() else None
                if contents is not None:
                    yield item.name, contents


def _extract(info: DatasetInfo, archive: Path, directory: Path) -> None:
    """Without the first folder, and only the files that are needed."""
    keep = re.compile(info.keep) if info.keep else None
    for name, contents in _members(archive):
        parts = PurePosixPath(name).parts[1:]
        # an archive must not write out of its folder
        if not parts or ".." in parts or any("\\" in p or ":" in p for p in parts):
            continue
        if keep is not None and not keep.fullmatch("/".join(parts)):
            continue
        target = directory.joinpath(*parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "wb") as output:
            shutil.copyfileobj(contents, output)


def _fetch(info: DatasetInfo) -> Path:
    directory = cache_dir() / info.name
    if directory.is_dir():
        return directory
    cache_dir().mkdir(parents=True, exist_ok=True)
    archive = cache_dir() / f"{info.name}.download"
    logger.info("Downloading %s (%d MB) from %s. License: %s", info.name, info.size_mb, info.url, info.license)
    _download(info, archive)
    _check(info, archive)
    # the folder only gets its name when it is complete
    partial = cache_dir() / f"{info.name}-{os.getpid()}.partial"
    try:
        _extract(info, archive, partial)
        if info.prepare is not None:
            info.prepare(partial)
        try:
            partial.rename(directory)
        except OSError:  # another process was faster
            if not directory.is_dir():
                raise
    finally:
        shutil.rmtree(partial, ignore_errors=True)
    archive.unlink()
    return directory


def load_dataset(name: str, path: Optional[Union[str, Path]] = None) -> MusicDataset:
    """
    Gets a known dataset, ready to be read in parallel. The first time it is downloaded.

    Parameters
    ----------

    name: str
        One of :data:`~musicaiz.datasets.DATASETS`: ``maestro``, ``pop909``, ``lakh``, ``lakh-matched``,
        ``lakh-clean``, ``aria``, ``aria-unique``, ``asap``, ``jsb``, ``nottingham`` or ``groove``.

    path: Optional[Union[str, Path]]
        The folder of the dataset, if you already have it. Then nothing is downloaded.

    Examples
    --------

    >>> pop = musicaiz.load_dataset("pop909")
    >>> len(pop)
    909
    >>> for path, notes in pop.load():
    ...     print(path.name, notes["pitch"].mean())
    >>> pop.license, pop.citation
    """
    info = DATASETS.get(name.lower())
    if info is None:
        raise ValueError(f"'{name}' is not a known dataset. Use one of: {', '.join(DATASETS)}")
    if path is not None and not Path(path).is_dir():
        raise FileNotFoundError(f"No such directory: '{path}'")
    return MusicDataset(info, path if path is not None else _fetch(info))
