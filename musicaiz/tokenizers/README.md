# Tokenizers

From a score to the tokens of a language model, and back.

## Use

````python
tokens = musicaiz.load("song.mid").tokenize("remi")
````

| Name | Tokenizer |
|---|---|
| `"remi"` | REMI and REMI+, for one or several instruments |
| `"mmm"` | Multi-Track Music Machine, with windows of bars |
| `"cpword"` | Compound words |
| `"octuple"` | OctupleMIDI, of MusicBERT |
| `"music_transformer"` | events in time, with velocities |
| `"anticipation"` | Anticipatory Music Transformer, with the numbers of its published models |
| `"beat"` | BEAT, the beats of every instrument in uniform steps |
| `"agogic"` | Agogic, with the time of the performance |

Also any tokenizer of miditok, configured or trained: `score.tokenize(tokenizer)`. Each one has its arguments:

````python
from musicaiz.tokenizers import MMMTokenizer, MMMTokenizerArguments

args = MMMTokenizerArguments(time_unit="SIXTEENTH", window_size=4, hop_length=1, tempo=True)
tokens = MMMTokenizer("song.mid", args).tokenize_file()
MMMTokenizer.tokens_to_musa(tokens, time_unit="SIXTEENTH", time_sig="4/4", resolution=96)
````

## Train one

`train_tokenizer` learns a vocabulary from your music with byte pair encoding: the tokens that go together many times, such as a pitch and its duration, a chord or a whole
bar, become only one. The sequences are shorter, so a model sees more music at once. It needs nothing else, only numpy:

````python
maestro = musicaiz.load_dataset("maestro")
tokenizer = musicaiz.train_tokenizer(maestro.split("train"), "remi", vocab_size=10_000, velocity=True)

ids = tokenizer.encode("song.mid")          # a list of numbers. Also score.tokenize(tokenizer)
tokenizer.to_musa(ids).save("same.mid")     # and tokenizer.decode(ids) gives the tokens
tokenizer.save("tokenizer.json")            # and TrainedTokenizer.load("tokenizer.json")
````

It works with `"remi"`, `"mmm"`, `"music_transformer"`, `"beat"` and `"agogic"`. The [guide](https://carlosholivan.github.io/musicaiz/guide/tokenize.html#train-a-tokenizer) says
what is in the vocabulary, and how much shorter the sequences are.

## How it works

They are written in C, and there is a version in Python that gives the same tokens in 2,959 files. REMI, MMM, CPWord, BEAT and the ones of the Music
Transformer are 10 to 33 times faster than with miditok, and Octuple 2 to 5 times. The training is also in C and in Python, and learns
the same vocabulary as the BPE of Hugging Face, which is the one of miditok. See the [guide](https://carlosholivan.github.io/musicaiz/guide/tokenize.html) and
[which models use each one](https://carlosholivan.github.io/musicaiz/recent_models.html).

## Cite

| If you use | Please cite |
|---|---|
| `tokenize("remi")` | Huang, Y. S., & Yang, Y. H. (2020). Pop music transformer: Beat-based modeling and generation of expressive pop piano compositions. *ACM Multimedia*, 1180-1188. With several instruments, also Zeng, M., et al. (2021). [MusicBERT: Symbolic music understanding with large-scale pre-training](https://arxiv.org/abs/2106.05630), and for REMI+, von Rütte, D., Biggio, L., Kilcher, Y., & Hofmann, T. (2023). [FIGARO: Controllable music generation using learned and expert features](https://arxiv.org/abs/2201.10936). *ICLR*. |
| `tokenize("mmm")` | Ens, J., & Pasquier, P. (2020). [MMM: Exploring conditional multi-track music generation with the transformer](https://arxiv.org/abs/2008.06048). *arXiv:2008.06048*. |
| `tokenize("cpword")` | Hsiao, W. Y., Liu, J. Y., Yeh, Y. C., & Yang, Y. H. (2021). [Compound word transformer: Learning to compose full-song music over dynamic directed hypergraphs](https://arxiv.org/abs/2101.02402). *AAAI*, 35(1), 178-186. |
| `tokenize("octuple")` | Zeng, M., Tan, X., Wang, R., Ju, Z., Qin, T., & Liu, T. Y. (2021). [MusicBERT: Symbolic music understanding with large-scale pre-training](https://arxiv.org/abs/2106.05630). *Findings of ACL-IJCNLP*. |
| `tokenize("music_transformer")` | Huang, C. Z. A., et al. (2019). [Music Transformer: Generating music with long-term structure](https://arxiv.org/abs/1809.04281). *ICLR*. And Oore, S., Simon, I., Dieleman, S., Eck, D., & Simonyan, K. (2020). [This time with feeling: Learning expressive musical performance](https://arxiv.org/abs/1808.03715). *Neural Computing and Applications*, 32(4), 955-967. |
| `tokenize("anticipation")` | Thickstun, J., Hall, D., Donahue, C., & Liang, P. (2024). [Anticipatory Music Transformer](https://arxiv.org/abs/2306.08620). *Transactions on Machine Learning Research*. |
| `tokenize("beat")` | Qian, L., et al. (2026). [BEAT: Tokenizing and generating symbolic music by uniform temporal steps](https://arxiv.org/abs/2604.19532). *ICML*. |
| `tokenize("agogic")` | Chen, J., et al. (2026). [Agogic: Performance-timed music tokens for LLM-native text-to-symbolic-music generation](https://arxiv.org/abs/2608.03999). *arXiv:2608.03999*. |
| `train_tokenizer()` | Fradet, N., Gutowski, N., Chhel, F., & Briot, J.-P. (2023). [Byte pair encoding for symbolic music](https://arxiv.org/abs/2301.11975). *EMNLP*, and the paper of the tokenizer that you train. |

Back to the [main page](https://github.com/carlosholivan/musicaiz/blob/main/README.md). All the papers are in [CITING.md](https://github.com/carlosholivan/musicaiz/blob/main/CITING.md), and how to repeat each number in [scripts](https://github.com/carlosholivan/musicaiz/blob/main/scripts/README.md).
