from __future__ import annotations

import dataclasses
import heapq
import json
import logging
import re
from array import array
from bisect import bisect_left
from functools import partial
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Type, Union

import numpy as np

from musicaiz.batch import load_many
from musicaiz.loaders import Musa

from .agogic import AgogicTokenizer, AgogicTokenizerArguments
from .beat import BeatTokenizer, BeatTokenizerArguments
from .encoder import EncodeBase, TokenizerArguments, _fast
from .mmm import MMMTokenizer, MMMTokenizerArguments
from .music_transformer import MusicTransformerTokenizer, MusicTransformerTokenizerArguments
from .remi import REMITokenizer, REMITokenizerArguments

logger = logging.getLogger("musicaiz")

SPECIAL_TOKENS = ("PAD", "BOS", "EOS", "MASK", "UNK")

# the other ones have groups of tokens of a fixed size, or the numbers of a published model
_TRAINABLE: Dict[str, Tuple[Type[TokenizerArguments], Type[EncodeBase]]] = {
    "remi": (REMITokenizerArguments, REMITokenizer),
    "mmm": (MMMTokenizerArguments, MMMTokenizer),
    "music_transformer": (MusicTransformerTokenizerArguments, MusicTransformerTokenizer),
    "beat": (BeatTokenizerArguments, BeatTokenizer),
    "agogic": (AgogicTokenizerArguments, AgogicTokenizer),
}

# What each token does to the words that byte pair encoding sees. The learned tokens never cross two of them
_INSIDE, _STARTS, _ALONE = 0, 1, 2
_MARKS = {"BAR": _STARTS, "BAR_START": _STARTS, "TRACK_START": _STARTS, "PIECE_START": _ALONE}

# These tokens are complete in the vocabulary, even if the music of the training does not have all of them
_COMPLETE = {
    **dict.fromkeys(("PITCH", "NOTE_ON", "NOTE_OFF", "PIT", "INST"), 128),
    **dict.fromkeys(("PROG", "INS"), 129),  # with the drums
}
_TIME_SIGNATURES = [f"{num}/{denom}" for denom in (2, 4, 8, 16) for num in range(1, 17)]
_MAX_FILLED = 256  # one very long silence must not fill the vocabulary

_NUMBER = re.compile(r"-?\d+(\.\d+)?")
_FORMAT = "musicaiz-tokenizer-1"


# ---- byte pair encoding. The same algorithm is in _fast.c ----

def _split_words(text: np.ndarray, marks: bytes) -> Tuple[List[int], List[int], List[int]]:
    """The tokens, and the next and the previous one of each one in its word, or -1."""
    symbols, n = text.tolist(), len(text)
    following, previous = [-1] * n, [-1] * n
    for i in range(1, n):
        a, b = symbols[i - 1], symbols[i]
        if a >= 0 and b >= 0 and marks[b] == _INSIDE and marks[a] != _ALONE:
            following[i - 1], previous[i] = i, i - 1
    return symbols, following, previous


def _learn_merges(text: np.ndarray, marks: bytes, vocab_size: int, min_count: int) -> np.ndarray:
    """
    Joins the most frequent pair of tokens again and again, until there are ``vocab_size`` of them.

    ``text`` has the pieces separated by -1. The result has the two tokens of each merge and the one that they make.
    """
    if _fast is not None:
        merges = _fast.learn_merges(text.astype(np.int32).tobytes(), marks, vocab_size, min_count)
        return np.frombuffer(merges, np.int32).reshape(-1, 3)
    symbols, following, previous = _split_words(text, marks)
    places: Dict[Tuple[int, int], set] = {}
    for i, j in enumerate(following):
        if j >= 0:
            places.setdefault((symbols[i], symbols[j]), set()).add(i)
    contents = [(token,) for token in range(len(marks))]
    names = {content: token for token, content in enumerate(contents)}
    # the most frequent pair goes first, and then the one with the lowest tokens
    heap = [(-len(found), pair) for pair, found in places.items() if len(found) >= min_count]
    heapq.heapify(heap)
    merges: Dict[Tuple[int, int], int] = {}
    while heap and len(contents) < vocab_size:
        count, pair = heapq.heappop(heap)
        found = places[pair]
        if len(found) != -count:
            # if it has more places now, it is also in another place of the heap
            if min_count <= len(found) < -count:
                heapq.heappush(heap, (-len(found), pair))
            continue
        # the token can already exist: (a b) c is the same as a (b c)
        content = contents[pair[0]] + contents[pair[1]]
        new = names.setdefault(content, len(contents))
        if new == len(contents):
            contents.append(content)
        merges.setdefault(pair, new)
        touched = {}
        for i in sorted(found):
            j = following[i]
            # from left to right: a a a is (a a) a
            if symbols[i] != pair[0] or j < 0 or symbols[j] != pair[1]:
                continue
            before, after = previous[i], following[j]
            found.discard(i)
            if before >= 0:
                places[symbols[before], pair[0]].discard(before)
            if after >= 0:
                places[pair[1], symbols[after]].discard(j)
                previous[after] = i
            symbols[i], symbols[j], following[i] = new, -1, after
            for a, b in ((before, i), (i, after)):
                if a >= 0 and b >= 0:
                    changed = symbols[a], symbols[b]
                    places.setdefault(changed, set()).add(a)
                    touched[changed] = None
        for changed in touched:
            if len(places[changed]) >= min_count:
                heapq.heappush(heap, (-len(places[changed]), changed))
    return np.array([(*pair, new) for pair, new in merges.items()], np.int32).reshape(-1, 3)


def _apply_merges(text: np.ndarray, marks: bytes, ranks: Dict[Tuple[int, int], Tuple[int, int]]) -> List[int]:
    """Does the merges of a text in the order in which they were learned, and then from left to right."""
    symbols, following, previous = _split_words(text, marks)
    heap = []

    def push(i):
        if i >= 0 and following[i] >= 0:
            merge = ranks.get((symbols[i], symbols[following[i]]))
            if merge is not None:
                heapq.heappush(heap, (merge[0], i))

    for i in range(len(symbols)):
        push(i)
    while heap:
        rank, i = heapq.heappop(heap)
        j = following[i]
        if symbols[i] < 0 or j < 0:
            continue
        merge = ranks.get((symbols[i], symbols[j]))
        if merge is None or merge[0] != rank:
            continue  # one of its tokens is in another merge
        symbols[i], symbols[j], following[i] = merge[1], -1, following[j]
        if following[i] >= 0:
            previous[following[i]] = i
        push(previous[i])
        push(i)
    return [s for s in symbols if s >= 0]


# ---- the vocabulary before the training ----

def _parse(token: str) -> Tuple[str, Optional[float]]:
    """The key and the number of a token, such as PITCH and 60. The number is None if it does not have one."""
    key, _, value = token.partition("=")
    return key, float(value) if _NUMBER.fullmatch(value) else None


def _bars_without_number(tokens: List[str]) -> List[str]:
    """
    REMI numbers its bars, so each one is another token. Here there is one BAR token for each new bar, also for
    the empty ones, which REMI does not write. :func:`_bars_with_number` does the opposite.
    """
    changed, last = [], -1
    for token in tokens:
        if token.startswith("BAR="):
            bar = int(token[4:])
            if bar <= last:
                raise ValueError(f"The bars are not in order: {bar} is after {last}. Encode the pieces one by one.")
            changed += ["BAR"] * (bar - last)
            last = bar
        else:
            changed.append(token)
    return changed


def _bars_with_number(tokens: List[str]) -> List[str]:
    changed, bar = [], -1
    for token in tokens:
        if token != "BAR":
            changed.append(token)
            continue
        if changed and changed[-1] == f"BAR={bar}":
            changed.pop()  # it was empty
        bar += 1
        changed.append(f"BAR={bar}")
    return changed


def _first_vocabulary(found: Iterable[str]) -> List[str]:
    """The tokens of the music, in order, and the ones that other music can have."""
    numbers: Dict[str, set] = {}
    others = set()
    for token in found:
        key, number = _parse(token)
        if number is None:
            others.add(token)
            if key == "TIME_SIG":
                others.update(f"TIME_SIG={value}" for value in _TIME_SIGNATURES)
        else:
            # MMM writes the tempos with all their decimals
            numbers.setdefault(key, set()).add(round(number) if key == "TEMPO" else number)
    vocabulary = sorted(others)
    for key, values in sorted(numbers.items()):
        if key in _COMPLETE:
            values.update(range(_COMPLETE[key]))
        elif key != "TEMPO":
            values.update(range(min(1, int(min(values))), min(int(max(values)), _MAX_FILLED) + 1))
        vocabulary += [f"{key}={int(v) if v == int(v) else v}" for v in sorted(values)]
    return vocabulary


def _tokens(file: Union[Musa, str, Path], args: TokenizerArguments, tokenizer: Type[EncodeBase]) -> List[str]:
    tokens = tokenizer(file, args).tokenize_file().split()
    return _bars_without_number(tokens) if tokenizer is REMITokenizer else tokens


def _count_tokens(file: Path, args: TokenizerArguments, tokenizer: Type[EncodeBase]) -> Tuple[List[str], bytes]:
    """The different tokens of a file, and the index of each token in them."""
    indices: Dict[str, int] = {}
    text = array("i", [indices.setdefault(token, len(indices)) for token in _tokens(file, args, tokenizer)])
    return list(indices), text.tobytes()


# ---- the tokenizer ----

class TrainedTokenizer:
    """
    A tokenizer whose vocabulary was learned from music with byte pair encoding (BPE). :func:`train_tokenizer`
    creates it, and :meth:`load` reads it from a file.

    The tokens that go together many times, such as a pitch and its duration, a chord, or a whole bar, become only
    one. The sequences are shorter, so a model sees more music at once.

    Attributes
    ----------

    args: TokenizerArguments
        The ones of the tokenizer that was trained.

    vocabulary: Dict[str, int]
        The number of each token. The learned ones are the tokens that they are made of, separated by spaces. The
        first five are ``PAD``, ``BOS``, ``EOS``, ``MASK`` and ``UNK``. Only ``UNK`` is used by :meth:`encode`.

    Examples
    --------

    >>> tokenizer = musicaiz.train_tokenizer("midis/", "remi", vocab_size=10_000)
    >>> ids = tokenizer.encode("song.mid")
    >>> tokenizer.to_musa(ids).save("same_song.mid")
    >>> tokenizer.save("tokenizer.json")
    """

    def __init__(
        self,
        args: TokenizerArguments,
        tokens: Iterable[str],
        merges: Union[np.ndarray, List[Tuple[int, int, int]]] = (),
        special_tokens: Iterable[str] = (),
    ):
        self.args = args
        self._name, self._tokenizer = _trainable(args)
        self._first = list(tokens)
        self._special_tokens = (*SPECIAL_TOKENS, *special_tokens)
        self._merges = np.array(merges, np.int32).reshape(-1, 3)
        if self._first[:len(self._special_tokens)] != list(self._special_tokens) or len(set(self._first)) != len(self._first):
            raise ValueError("The tokens are not valid.")
        self._marks = _marks(self._first, len(self._special_tokens))
        self._contents = [(token,) for token in self._first]
        for a, b, new in self._merges.tolist():
            if not (0 <= a < len(self._contents) and 0 <= b < len(self._contents) and 0 <= new <= len(self._contents)):
                raise ValueError("The merges are not valid.")
            if new == len(self._contents):
                self._contents.append(self._contents[a] + self._contents[b])
        self.vocabulary: Dict[str, int] = {" ".join(content): i for i, content in enumerate(self._contents)}
        self._known = {token: i for i, token in enumerate(self._first)}
        self._numbers: Dict[str, Tuple[List[float], List[int]]] = {}
        for i, token in enumerate(self._first):
            key, number = _parse(token)
            if number is not None:
                values, ids = self._numbers.setdefault(key, ([], []))
                values.append(number)
                ids.append(i)
        self._prepared = None

    def __getstate__(self) -> Dict[str, Any]:
        return {**self.__dict__, "_prepared": None}  # what C prepares cannot go to another process

    def __len__(self) -> int:
        """The size of the vocabulary."""
        return len(self._contents)

    def __repr__(self) -> str:
        return f"<TrainedTokenizer {self._name}: {len(self)} tokens>"

    def encode(self, music: Union[Musa, str, Path]) -> List[int]:
        """The numbers of a piece or of a file."""
        return self.encode_tokens(_tokens(music, self.args, self._tokenizer))

    def encode_tokens(self, tokens: Union[str, List[str]]) -> List[int]:
        """
        The numbers of the tokens that ``score.tokenize`` gives with the same arguments.

        A token with a number that is not in the vocabulary, such as a very long duration, becomes the nearest one.
        Any other one becomes ``UNK``.
        """
        if isinstance(tokens, str):
            tokens = tokens.split()
        if self._tokenizer is REMITokenizer:
            tokens = _bars_without_number(tokens)
        known = self._known
        text = np.array([known[t] if t in known else self._nearest(t) for t in tokens], np.int32)
        if _fast is None:
            if self._prepared is None:
                self._prepared = {(a, b): (rank, new) for rank, (a, b, new) in enumerate(self._merges.tolist())}
            return _apply_merges(text, self._marks, self._prepared)
        if self._prepared is None:
            self._prepared = _fast.prepare_merges(self._merges.tobytes())
        return np.frombuffer(_fast.apply_merges(text.tobytes(), self._marks, self._prepared), np.int32).tolist()

    def _nearest(self, token: str) -> int:
        key, number = _parse(token)
        if number is None or key not in self._numbers:
            return self._known["UNK"]
        values, ids = self._numbers[key]
        i = bisect_left(values, number)
        if i == len(values) or (i and number - values[i - 1] <= values[i] - number):
            i -= 1
        return ids[i]

    def decode(self, ids: Iterable[int]) -> str:
        """The tokens of a sequence of numbers, without the special ones."""
        n_special, tokens = len(self._special_tokens), []
        for i in map(int, ids):
            if not 0 <= i < len(self._contents):
                raise ValueError(f"{i} is not in the vocabulary, which has {len(self)} tokens.")
            if i >= n_special:
                tokens.extend(self._contents[i])
        return " ".join(_bars_with_number(tokens) if self._tokenizer is REMITokenizer else tokens)

    def to_musa(self, ids: Iterable[int], **args) -> Musa:
        """
        The music of a sequence of numbers.

        ``args`` are the ones of ``tokens_to_musa`` of the tokenizer, such as ``resolution``. The time unit is already
        the one of the training.
        """
        for name in ("sub_beat", "time_unit"):
            if hasattr(self.args, name):
                args.setdefault(name, getattr(self.args, name))
        return self._tokenizer.tokens_to_musa(self.decode(ids), **args)

    def save(self, path: Union[str, Path]) -> Path:
        """Writes the tokenizer in a JSON file."""
        path = Path(path)
        path.write_text(json.dumps({
            "format": _FORMAT,
            "tokenizer": self._name,
            "args": dataclasses.asdict(self.args),
            "special_tokens": self._special_tokens[len(SPECIAL_TOKENS):],
            "tokens": self._first,
            "merges": self._merges.tolist(),
        }), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Union[str, Path]) -> TrainedTokenizer:
        """Reads a tokenizer that :meth:`save` wrote."""
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            valid = data["format"] == _FORMAT
        except (ValueError, KeyError, TypeError):
            valid = False
        if not valid:
            raise ValueError(f"'{path}' is not a tokenizer of musicaiz.")
        return cls(_arguments(data["tokenizer"], data["args"]), data["tokens"], data["merges"], data["special_tokens"])


def _marks(tokens: List[str], n_special: int) -> bytes:
    return bytes(_ALONE if i < n_special else _MARKS.get(token, _INSIDE) for i, token in enumerate(tokens))


def _trainable(args: TokenizerArguments) -> Tuple[str, Type[EncodeBase]]:
    for name, (arguments, tokenizer) in _TRAINABLE.items():
        if type(args) is arguments:
            return name, tokenizer
    raise ValueError(f"{type(args).__name__} cannot be trained. Use one of: {', '.join(_TRAINABLE)}")


def _arguments(name: str, args: Dict[str, Any]) -> TokenizerArguments:
    if name.lower() not in _TRAINABLE:
        raise ValueError(f"The tokenizer '{name}' cannot be trained. Use one of: {', '.join(_TRAINABLE)}")
    return _TRAINABLE[name.lower()][0](**args)


def train_tokenizer(
    source: Union[str, Path, Iterable[Union[str, Path]]],
    tokenizer: Union[str, TokenizerArguments] = "remi",
    vocab_size: int = 10_000,
    min_frequency: int = 2,
    special_tokens: Iterable[str] = (),
    workers: Optional[int] = None,
    **args,
) -> TrainedTokenizer:
    """
    Learns the vocabulary of a tokenizer from music, with byte pair encoding (BPE).

    The two tokens that are together most times become a new one, and this is repeated until the vocabulary has the size
    that you want. With ``remi``, ``mmm`` and ``beat`` a learned token is never in two bars. The same files always give
    the same tokenizer.

    Parameters
    ----------

    source: Union[str, Path, Iterable]
        A directory, a list of files, or a dataset of :func:`~musicaiz.load_dataset`. Use only the music of your
        training split. The files that cannot be read are skipped, with a warning.

    tokenizer: Union[str, TokenizerArguments]
        ``remi``, ``mmm``, ``music_transformer``, ``beat`` or ``agogic``. The tokens of ``cpword`` and ``octuple`` are
        in groups that a model reads at once, and ``anticipation`` has the numbers of its published models.

    vocab_size: int
        How many tokens to have, with the ones of the tokenizer. There can be fewer if there is little music.

    min_frequency: int
        How many times two tokens have to be together to make a new one.

    special_tokens: Iterable[str]
        Other tokens to have in the vocabulary, such as ``GENRE=ROCK``, to use them with your model. They are never
        part of a learned one, and :meth:`TrainedTokenizer.decode` leaves them out.

    workers: Optional[int]
        Number of processes to read the files. By default, one per CPU.

    args
        The arguments of the tokenizer, such as ``velocity=True``.

    Examples
    --------

    >>> maestro = musicaiz.load_dataset("maestro")
    >>> tokenizer = musicaiz.train_tokenizer(maestro.split("train"), "remi", vocab_size=10_000, velocity=True)
    >>> tokenizer.encode("song.mid")
    """
    if isinstance(tokenizer, str):
        tokenizer = _arguments(tokenizer, args)
    elif args:
        raise TypeError("Give the arguments of the tokenizer in its object, or by name with its name, but not both.")
    kind = _trainable(tokenizer)[1]
    if min_frequency < 1:
        raise ValueError("min_frequency must be at least 1.")
    special_tokens = tuple(special_tokens)
    if any(len(token.split()) != 1 for token in special_tokens) or len({*SPECIAL_TOKENS, *special_tokens}) != (
        len(SPECIAL_TOKENS) + len(special_tokens)
    ):
        raise ValueError("The special tokens must be different, and without spaces.")

    batch = load_many(source, partial(_count_tokens, args=tokenizer, tokenizer=kind), workers=workers)
    raw: Dict[str, int] = {}  # the tokens as they are in the music
    texts = []
    for _, (found, text) in batch:
        places = np.array([raw.setdefault(token, len(raw)) for token in found] + [-1], np.int32)
        texts += [places[np.frombuffer(text, np.int32)], places[-1:]]
    for file, error in batch.errors.items():
        logger.warning("%s was not used to train. %s", file, error)
    if not raw:
        raise ValueError("There is no music to train with.")

    first = [*SPECIAL_TOKENS, *special_tokens]
    first += [token for token in _first_vocabulary(raw) if token not in first]
    if vocab_size < len(first):
        raise ValueError(f"vocab_size must be at least {len(first)}, the tokens that there are before the training.")
    untrained = TrainedTokenizer(tokenizer, first, special_tokens=special_tokens)
    # a -1 at the end, so the separators of the pieces stay the same
    ids = np.array([untrained._known.get(t, -1) for t in raw] + [-1], np.int32)
    for i, token in enumerate(raw):
        if ids[i] < 0:
            ids[i] = untrained._nearest(token)
    text = ids[np.concatenate(texts)]
    texts.clear()
    return TrainedTokenizer(
        tokenizer, first, _learn_merges(text, untrained._marks, vocab_size, min_frequency), special_tokens)
