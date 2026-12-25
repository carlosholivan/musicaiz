import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("prettytable")

from musicaiz.loaders import Musa
from musicaiz.models.transformer_composers import generate
from musicaiz.models.transformer_composers.dataset import build_torch_loaders, get_vocabulary
from musicaiz.models.transformer_composers.train import initialize_model, save_configs
from musicaiz.models.transformer_composers.transformers.gpt import GPT2
from musicaiz.tokenizers import MMMTokenizer


@pytest.fixture
def dataset(fixture_dir, tmp_path):
    musa = Musa(fixture_dir / "tokenizers" / "mmm_tokens.mid")
    tokens = musa.tokenize("mmm", windowing=False)
    (tmp_path / "token-sequences.txt").write_text(tokens * 10)
    MMMTokenizer.get_vocabulary(tmp_path)
    return tmp_path


def test_build_torch_loaders_saves_the_splits(dataset):
    train, val = build_torch_loaders(dataset, 80, 2, train_split=0.8, save=True, dest_path=dataset / "split")
    assert (len(train.dataset), len(val.dataset)) == (8, 2)
    got = build_torch_loaders(dataset / "split", 80, 2, is_splitted=True)
    assert [len(loader.dataset) for loader in got] == [8, 2]
    assert torch.equal(got[0].dataset[0], train.dataset[0])
    with pytest.raises(ValueError):
        build_torch_loaders(dataset, 80, 2, save=True)


def test_sample_sequence_stops_at_pad(dataset, monkeypatch):
    vocabulary = get_vocabulary(dataset)
    path = dataset / "gpt_test"
    path.mkdir()
    configs = save_configs("gpt", len(vocabulary), path)
    model = initialize_model("gpt", configs, "cpu")
    torch.save({"model_state_dict": model.state_dict()}, path / "gpt.pth")

    options = dict(dataset_path=dataset, checkpoint_path=dataset, dataset_name="test")
    tokens = generate.sample_sequence(**options, seq_len=5).split()
    assert tokens[0] == "PIECE_START" and len(tokens) <= 6

    # a model that writes one bar with a note and then PAD
    bar = "TRACK_START INST=30 BAR_START TIME_DELTA=8 NOTE_ON=69 TIME_DELTA=8 NOTE_OFF=69 BAR_END TRACK_END PAD"

    class Model(torch.nn.Module):
        def forward(self, x):
            logits = torch.full((*x.shape, len(vocabulary)), -1e9)
            logits[:, -1, vocabulary[bar.split()[x.shape[1] - 1]]] = 0
            return logits

        def load_state_dict(self, state):
            pass

    monkeypatch.setattr(generate, "initialize_model", lambda *args: Model())
    file = dataset / "generated.mid"
    got = generate.sample_sequence(
        **options, seq_len=100, save_midi=True, file_path=str(file), time_unit="THIRTY_SECOND"
    )
    assert got == "PIECE_START " + bar[:-len(" PAD")]
    # 8 thirty-seconds are a quarter
    (note,) = Musa(file).notes
    assert (note.pitch, note.start_sec, note.end_sec) == (69, 0.5, 1)


def test_gpt_learns_from_the_order_of_the_tokens():
    # the next token depends on the previous two, so the average of the past is not enough
    torch.manual_seed(0)
    model = GPT2(vocab_size=5, embedding_dim=32, n_decoders=2, sequence_len=16, n_heads=4, device="cpu")
    sequence = torch.randint(0, 5, (64, 16))
    for i in range(2, 16):
        sequence[:, i] = (sequence[:, i - 1] + 2 * sequence[:, i - 2]) % 5
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(300):
        logits = model(sequence[:, :-1])
        loss = torch.nn.functional.cross_entropy(logits[:, 1:].reshape(-1, 5), sequence[:, 2:].reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert model.embedding.token_emb.weight.grad.abs().sum() > 0
    assert loss.item() < 0.3  # it is 1.6 by chance


def test_gpt_does_not_see_the_next_tokens():
    model = GPT2(vocab_size=5, embedding_dim=16, n_decoders=2, sequence_len=8, n_heads=2, device="cpu").eval()
    tokens = torch.tensor([[1, 2, 3, 4, 0, 1]])
    changed = tokens.clone()
    changed[0, 4:] = 2
    assert torch.allclose(model(tokens)[:, :4], model(changed)[:, :4])
    assert not torch.allclose(model(tokens)[:, 4:], model(changed)[:, 4:])
