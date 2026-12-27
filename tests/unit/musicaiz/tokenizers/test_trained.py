"""Tokenizers trained with byte pair encoding."""

import pickle
from pathlib import Path

import numpy as np
import pytest

import musicaiz as mz
from musicaiz.tokenizers import REMITokenizerArguments, TrainedTokenizer, trained

FIXTURES = Path(__file__).parents[3] / "fixtures"
CHORALES = FIXTURES / "datasets" / "jsbchorales" / "train"
SONG = FIXTURES / "midis" / "midi_data.mid"
CONFIGURATIONS = [
    ("remi", {}), ("remi", {"velocity": True, "sub_beat": "THIRTY_SECOND"}), ("mmm", {"windowing": False}), ("mmm", {}),
    ("music_transformer", {}), ("beat", {}), ("agogic", {}),
]


@pytest.fixture(params=["c", "python"])
def version(request, monkeypatch):
    if request.param == "python":
        monkeypatch.setattr(trained, "_fast", None)
    elif trained._fast is None:
        pytest.skip("without the extension in C")


def learn(texts, n_tokens, vocab_size=100, min_count=2, marks=None):
    text = [token for text in texts for token in [*text, -1]]
    merges = trained._learn_merges(np.array(text, np.int32), marks or bytes(n_tokens), vocab_size, min_count)
    return merges.tolist()


def test_merges(version):
    # 0 1 is 3 times, and then 2 3 is 2 times
    assert learn([[0, 1, 2, 0, 1, 2, 0, 1]], 3) == [[0, 1, 3], [2, 3, 4]]
    assert learn([[0, 1, 2, 0, 1, 2, 0, 1]], 3, vocab_size=4) == [[0, 1, 3]]
    assert learn([[0, 1, 2, 0, 1, 2, 0, 1]], 3, min_count=3) == [[0, 1, 3]]
    # with the same frequency, the lowest tokens go first
    assert learn([[2, 1, 0, 1], [2, 1, 0, 1]], 3)[0] == [0, 1, 3]
    assert learn([], 3) == []


def test_repeated_tokens(version):
    # a a a a a is (a a) (a a) a
    assert learn([[0] * 5], 1) == [[0, 0, 1]]
    assert learn([[0] * 8], 1) == [[0, 0, 1], [1, 1, 2]]


def test_words(version):
    # 1 starts a word, and 2 is always alone
    text = [[2, 1, 0, 1, 0, 2, 1, 0]]
    assert learn(text, 3, marks=bytes([0, trained._STARTS, trained._ALONE])) == [[1, 0, 3]]


def test_a_token_is_never_twice(version):
    rng = np.random.RandomState(0)
    merges = learn(rng.randint(0, 3, (40, 50)).tolist(), 3, vocab_size=100)
    contents = [(0,), (1,), (2,)]
    for a, b, new in merges:
        assert new <= len(contents)
        if new == len(contents):
            contents.append(contents[a] + contents[b])
        assert contents[new] == contents[a] + contents[b]
    assert len(contents) == len(set(contents)) == 100


@pytest.mark.skipif(trained._fast is None, reason="without the extension in C")
@pytest.mark.parametrize("n_tokens", [2, 5, 40, 3000])  # 3000 did not fit in the first table of contents
def test_c_and_python_are_the_same(n_tokens, monkeypatch):
    rng = np.random.RandomState(n_tokens)
    marks = bytes(rng.choice([0, 0, 0, 0, 1, 2], n_tokens).tolist())
    text = (rng.randint(-1, n_tokens, 6000) * (rng.rand(6000) < .7)).astype(np.int32)
    fast = trained._learn_merges(text, marks, n_tokens + 300, 2)
    ids = trained._fast.apply_merges(text.tobytes(), marks, trained._fast.prepare_merges(fast.tobytes()))
    monkeypatch.setattr(trained, "_fast", None)
    assert len(fast) and fast.tolist() == trained._learn_merges(text, marks, n_tokens + 300, 2).tolist()
    ranks = {(a, b): (rank, new) for rank, (a, b, new) in enumerate(fast.tolist())}
    assert np.frombuffer(ids, np.int32).tolist() == trained._apply_merges(text, marks, ranks)


@pytest.mark.skipif(trained._fast is None, reason="without the extension in C")
def test_c_checks_its_arguments():
    text = np.array([0, 5], np.int32).tobytes()
    merges = trained._fast.prepare_merges(b"")
    for bad in (text, b"\0", np.array([-2], np.int32).tobytes()):
        with pytest.raises(ValueError):
            trained._fast.learn_merges(bad, bytes(2), 10, 1)
        with pytest.raises(ValueError):
            trained._fast.apply_merges(bad, bytes(2), merges)


def test_the_same_as_hugging_face():
    tokenizers = pytest.importorskip("tokenizers", exc_type=ImportError)
    rng = np.random.RandomState(1)
    texts = [[int(n) for n in rng.geometric(.25, 60) if n <= 12] for _ in range(80)]
    merges = learn([[n - 1 for n in text] for text in texts], 12, vocab_size=150)
    model = tokenizers.Tokenizer(tokenizers.models.BPE())
    model.train_from_iterator(
        ["".join(chr(96 + n) for n in text) for text in texts],
        tokenizers.trainers.BpeTrainer(
            vocab_size=150, min_frequency=2, initial_alphabet=[chr(97 + i) for i in range(12)], show_progress=False))
    contents = [chr(97 + i) for i in range(12)]
    for a, b, new in merges:
        if new == len(contents):
            contents.append(contents[a] + contents[b])
    assert model.get_vocab() == {content: i for i, content in enumerate(contents)}


@pytest.mark.parametrize("name,args", CONFIGURATIONS)
def test_encode_and_decode(version, name, args, tmp_path):
    tokenizer = mz.train_tokenizer(CHORALES, name, vocab_size=1200, workers=1, **args)
    first = len(tokenizer._first)
    assert first < len(tokenizer) <= 1200 and len(tokenizer.vocabulary) == len(tokenizer)
    for file in sorted(CHORALES.glob("*.mid")):
        score = mz.load(file)
        tokens = score.tokenize(name, **args).split()
        ids = score.tokenize(tokenizer)
        assert ids == tokenizer.encode(file) == tokenizer.encode_tokens(tokens)
        assert len(ids) < .8 * len(tokens) and max(ids) >= first
        assert [t for t in tokenizer.decode(ids).split() if t[:6] != "TEMPO="] == [t for t in tokens if t[:6] != "TEMPO="]
    loaded = TrainedTokenizer.load(tokenizer.save(tmp_path / "tokenizer.json"))
    assert loaded.args == tokenizer.args and loaded.vocabulary == tokenizer.vocabulary
    assert loaded.encode(file) == ids == pickle.loads(pickle.dumps(tokenizer)).encode(file)


@pytest.mark.parametrize("args", [{}, {"sub_beat": "THIRTY_SECOND"}])
def test_to_musa(args):
    tokenizer = mz.train_tokenizer([SONG], "remi", 1000, **args)
    score = mz.load(SONG)
    back = tokenizer.to_musa(np.array(score.tokenize(tokenizer)))
    direct = mz.tokenizers.REMITokenizer.tokens_to_musa(score.tokenize("remi", **args), **args)
    assert [(n.pitch, n.start_ticks, n.end_ticks) for n in back.notes] == [
        (n.pitch, n.start_ticks, n.end_ticks) for n in direct.notes] and back.notes


def test_learned_tokens_stay_in_their_bar():
    tokenizer = mz.train_tokenizer(CHORALES, "remi", 1200)
    learned = list(tokenizer.vocabulary)[len(tokenizer._first):]
    assert any(token.startswith("BAR ") for token in learned) and not any(" BAR" in token for token in learned)
    windows = mz.train_tokenizer(CHORALES, "mmm", 1200)
    assert not any("PIECE_START" in token.split() and token != "PIECE_START" for token in windows.vocabulary)


def test_empty_bars():
    tokenizer = mz.train_tokenizer(CHORALES, "remi", 1000)
    tokens = "BAR=2 TIME_SIG=4/4 SUB_BEAT=0 PITCH=60 DUR=4 BAR=500 TIME_SIG=4/4 SUB_BEAT=0 PITCH=60 DUR=4"
    assert tokenizer.decode(tokenizer.encode_tokens(tokens)) == tokens
    with pytest.raises(ValueError, match="one by one"):
        tokenizer.encode_tokens("BAR=1 BAR=0")


def test_music_that_was_not_in_the_training():
    tokenizer = mz.train_tokenizer(CHORALES, "remi", 1000)
    # every pitch and instrument is there, and the durations go to the nearest one
    longest = max(int(t[4:]) for t in tokenizer._first if t.startswith("DUR="))
    tokens = f"BAR=0 TIME_SIG=7/8 SUB_BEAT=0 INST=127 PITCH=0 DUR=1 PITCH=127 DUR={longest + 9}"
    assert tokenizer.decode(tokenizer.encode_tokens(tokens)) == tokens.replace(str(longest + 9), str(longest))
    unknown = tokenizer.encode_tokens("GENRE=ROCK")
    assert unknown == [tokenizer.vocabulary["UNK"]] and tokenizer.decode(unknown) == ""


def test_special_tokens(tmp_path):
    tokenizer = mz.train_tokenizer(CHORALES, "remi", 1000, special_tokens=["GENRE=ROCK"])
    assert list(tokenizer.vocabulary)[:6] == ["PAD", "BOS", "EOS", "MASK", "UNK", "GENRE=ROCK"]
    ids = tokenizer.encode(SONG)
    assert tokenizer.decode([1, 5, *ids, 2, 0]) == tokenizer.decode(ids)
    assert TrainedTokenizer.load(tokenizer.save(tmp_path / "t.json")).vocabulary == tokenizer.vocabulary


def test_processes_and_damaged_files(tmp_path, caplog):
    damaged = tmp_path / "damaged.mid"
    damaged.write_bytes(b"nothing")
    files = 6 * sorted(CHORALES.glob("*.mid"))
    alone = mz.train_tokenizer(files, "remi", 800, workers=1)
    several = mz.train_tokenizer([damaged, *files], REMITokenizerArguments(), 800, workers=2)
    assert alone.vocabulary == several.vocabulary and "damaged.mid" in caplog.text


def test_errors(tmp_path):
    for name in ("octuple", "cpword", "anticipation", "other"):
        with pytest.raises(ValueError, match="remi, mmm"):
            mz.train_tokenizer(CHORALES, name)
    with pytest.raises(ValueError, match="at least"):
        mz.train_tokenizer(CHORALES, "remi", vocab_size=10)
    with pytest.raises(ValueError, match="no music"):
        mz.train_tokenizer(tmp_path)
    with pytest.raises(ValueError, match="min_frequency"):
        mz.train_tokenizer(CHORALES, min_frequency=0)
    with pytest.raises(ValueError, match="special tokens"):
        mz.train_tokenizer(CHORALES, special_tokens=["PAD"])
    with pytest.raises(TypeError):
        mz.train_tokenizer(CHORALES, REMITokenizerArguments(), velocity=True)
    tokenizer = mz.train_tokenizer(CHORALES, "remi", 800)
    with pytest.raises(TypeError):
        mz.load(SONG).tokenize(tokenizer, velocity=True)
    with pytest.raises(ValueError, match="not in the vocabulary"):
        tokenizer.decode([800])
    (tmp_path / "other.json").write_text("[]")
    with pytest.raises(ValueError, match="not a tokenizer"):
        TrainedTokenizer.load(tmp_path / "other.json")
