import numpy as np
import logging
import torch
import torch.nn.functional as F
from pathlib import Path
from tqdm import trange
import json
from typing import Union, Optional
import argparse

from musicaiz.models.transformer_composers.dataset import get_vocabulary
from musicaiz.models.transformer_composers.train import initialize_model
from musicaiz.models.transformer_composers.configs import GPTConfigs
from musicaiz.tokenizers.mmm import MMMTokenizer


def indices_to_text(indices, vocabulary):
    tokens = list(vocabulary)
    return " ".join([tokens[index] for index in indices])


def top_k_logits(logits, k):
    if k == 0:
        return logits
    values, _ = torch.topk(logits, k)
    min_values = values[:, -1]
    return torch.where(logits < min_values, torch.ones_like(logits, dtype=logits.dtype) * -1e10, logits)


def sample_sequence(
    dataset_path: Union[Path, str],
    checkpoint_path: Union[Path, str] = Path("results"),
    model_name: str = "gpt",
    dataset_name: str = "maestro",
    start_token: Optional[int] = None, #vocabulary.index("PIECE_START")
    batch_size: int = 1,
    context: str = "PIECE_START",
    temperature: float = 1.0,
    top_k: int = 0,
    device: str = 'cpu',
    sample: bool = True,
    seq_len: int = 512,
    save_midi: bool = False,
    file_path: str = "",
    time_unit: str = "HUNDRED_TWENTY_EIGHT",
) -> str:

    """
    This function generates a sequence from a pretrained model. The condition to generate the sequence is
    to store the pretrained model as `model_name.pth` in the directory `modelname_datasetname`.
    The dataset path must be provided to look at the `vocabulary.txt` file that allows to convert the token
    indexes to the token names.
    Another thing to consider is that, when saving the midi file the `time_unit` must be the same of the ones that
    the training dataset so the midi will be generated with the correct timing information.

    Parameters
    ----------

    dataset_path: Union[Path, str]

    checkpoint_path: Union[Path, str] = Path("results")

    model_name: str = "gpt"

    dataset_name: str = "maestro"

    start_token: Optional[int] = None

    batch_size: int = 1

    context: str = "PIECE_START"

    temperature: float = 1.0

    top_k: int = 0

    device: str = 'cpu'

    sample: bool = True

    seq_len: int = 512

    save_midi: bool = False

    file_path: str = ""

    time_unit: str = "HUNDRED_TWENTY_EIGHT"
        The time unit of the `TIME_DELTA` tokens of the dataset, to write the midi file.

    Returns
    -------

    token_seq: str
        The generated token sequence. It ends before the first `PAD`, if there is one.
        With a `batch_size` greater than 1, it is the first sequence.
    """
    vocabulary = get_vocabulary(dataset_path)
    pad = vocabulary["PAD"]
    # Get configs file
    model_path = Path(checkpoint_path, model_name + "_" + dataset_name)
    configs_file = Path(model_path, model_name + "_configs.json")
    with open(configs_file) as file:
        configs = json.load(file)

    model = initialize_model(model_name, configs, device)
    model.to(device)
    model.load_state_dict(
        torch.load(
            Path(model_path, model_name + ".pth"),
            map_location=device
    )["model_state_dict"]),
    
    model.eval()

    if start_token is None:
        assert context, 'You must give the start_token or the context'
        context = [vocabulary[c] for c in context.split()]
        context = torch.tensor(context, device=device, dtype=torch.long).unsqueeze(0).repeat(batch_size, 1)
    else:
        context = torch.full((batch_size, 1), start_token, device=device, dtype=torch.long)

    prev = context
    output = context
    with torch.no_grad():
        for i in trange(seq_len): #trange(configs["model_configs"]["SEQ_LEN"]):
            logits = model(output)
            logits = logits[:, -1, :] / temperature
            logits = top_k_logits(logits, k=top_k)
            log_probs = F.softmax(logits, dim=-1)
            if sample:
                prev = torch.multinomial(log_probs, num_samples=1)
            else:
                _, prev = torch.topk(log_probs, k=1, dim=-1)
            output = torch.cat((output, prev), dim=1)
            # a PAD is the end of a sequence
            if (output == pad).any(dim=1).all():
                break

    indices = output.tolist()[0]
    if pad in indices:
        indices = indices[:indices.index(pad)]
    logging.info(f"Generated token seq indexes: {indices}")

    token_seq = indices_to_text(indices, vocabulary)
    logging.info(f"Generated token seq is: {token_seq}")

    if save_midi:
        MMMTokenizer.tokens_to_musa(token_seq, time_unit=time_unit).save(file_path)
        logging.info(f"Saved midi file to: {file_path}")

    return token_seq

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset_path",
        type=str,
        help="",
        required=True,
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        help="",
        required=True,
    )
    parser.add_argument(
        "--sequence_length",
        type=int,
        help="",
        required=False,
        default=GPTConfigs.SEQ_LEN,
    )
    parser.add_argument(
        "--save_midi",
        type=lambda value: value.lower() in ("true", "1", "yes"),
        help="True or False",
        required=False,
        default=False,
    )
    parser.add_argument(
        "--time_unit",
        type=str,
        help="The time unit that the dataset was tokenized with",
        required=False,
        default="HUNDRED_TWENTY_EIGHT",
    )
    parser.add_argument(
        "--file_path",
        type=str,
        help="",
        required=False,
        default="",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    sample_sequence(
        dataset_path=args.dataset_path,
        dataset_name=args.dataset_name,
        seq_len=args.sequence_length,
        save_midi=args.save_midi,
        file_path=args.file_path,
        time_unit=args.time_unit,
    )
