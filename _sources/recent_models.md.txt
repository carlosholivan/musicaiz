# Recent tokenizers and models

What has been published lately for symbolic music, and what you can use from musicaiz. It was reviewed in December 2026. The licenses are the
ones that each page of Hugging Face says, and they are of the weights: read them before using a model.

## Tokenizers

| Tokenizer | Year | How it writes the music | In musicaiz |
|---|---|---|---|
| [BEAT](https://arxiv.org/abs/2604.19532) | 2026, ICML | the piano roll of each beat, as patterns of silence, onset and sustain | `tokenize("beat")` |
| [Agogic (PMT)](https://arxiv.org/abs/2608.03999) | 2026 | notes in steps of 10 ms, without a grid of beats, for language models | `tokenize("agogic")` |
| [Anticipatory Music Transformer](https://arxiv.org/abs/2306.08620) | 2024, TMLR | notes in steps of 10 ms. The ones that you fix can be written before their time, to fill in the rest | `tokenize("anticipation")` |
| [PerTok](https://arxiv.org/abs/2410.02060) | 2024 | the grid and the small deviations from it, in different tokens | with [MidiTok](guide/tokenize.rst) |
| [MuseTok](https://arxiv.org/abs/2510.16273) | 2025 | codes that a network learns for each bar | no, it needs its network |
| [MusicXML tokens](https://arxiv.org/abs/2610.34247) | 2026 | the notation of the score, and not only its notes | no |

MidiTok also has its own `BEAT`. The two are not equal: it mixes the instruments in each beat, and musicaiz in each bar, as the algorithm for
several instruments of the paper.

## Models with published weights

| Model | Year | What it does | License | Its tokens in musicaiz |
|---|---|---|---|---|
| Anticipatory Music Transformer, [medium](https://huggingface.co/stanford-crfm/music-medium-800k) and [large](https://huggingface.co/stanford-crfm/music-large-800k) | 2024 | continues and fills in pieces with several instruments | Apache 2.0 | `AnticipationTokenizer.to_ids` |
| [MIDI-LLM](https://huggingface.co/slseanwu/MIDI-LLM_Llama-3.2-1B) | 2025 | music from a text, with Llama 3.2. It uses [the vocabulary of the previous one](https://arxiv.org/abs/2511.03942), after the words | Llama 3.2 | the same notes. The numbers start after the ones of the words |
| [Aria](https://huggingface.co/loubb/aria-medium-base) | 2025 | [continues piano performances](https://arxiv.org/abs/2506.23869), and compares pieces | Apache 2.0 | no, it has its own ones |
| [Moonbeam](https://huggingface.co/guozixunnicolas/moonbeam-midi-foundation-model) | 2025 | [classifies and generates](https://arxiv.org/abs/2505.15559), with absolute and relative attributes | Apache 2.0 | no |
| [NotaGen](https://huggingface.co/ElectricAlexis/NotaGen) | 2025 | [classical scores](https://arxiv.org/abs/2502.18008) from a period, a composer and some instruments | MIT | no, it writes its own form of ABC notation |

Others without weights checked here: [MIDI-GPT](https://arxiv.org/abs/2501.17011) and [MIDI-RWKV](https://arxiv.org/abs/2506.13001), which fill in
bars and tracks.

musicaiz writes and reads the tokens, and [evaluates](guide/evaluate.rst) what a model generates, but does not run these models.
