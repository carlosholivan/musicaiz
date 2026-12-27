# The modules of musicaiz

Each page says how to use the module, how it works, how it was measured and which papers to cite:

| Module | What it is for |
|---|---|
| [features](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/features/README.md) | sections, phrases, motifs, fugues, voices, melody, difficulty, tonal tension |
| [harmony](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/harmony/README.md) | keys, Roman numerals, cadences, chords and scales |
| [rhythm](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/rhythm/README.md) | beats and bars of a performance, time signatures, quantization |
| [audio](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/audio/README.md) | the notes of a recording, from a file or a direct link, with each instrument in its track |
| [io](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/io/README.md) | MIDI, MusicXML, MEI, Humdrum, ABC and WAV files, and many files at once |
| [performance.py](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/performance.py) | performances matched with their scores: tempo, dynamics, timing and articulation of each note |
| [tokenizers](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/tokenizers/README.md) | the 8 tokenizers, how to train them, and the ones of miditok |
| [converters](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/converters/README.md) | symusic, muspy, pretty_midi, music21, miditok, JSON and protobuf |
| [datasets](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/datasets/README.md) | MAESTRO, Lakh, POP909 and 8 more |
| [plotters](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/plotters/README.md) | pianorolls and scores |
| [mcp](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/mcp/README.md) | a server, so an assistant can analyze and correct scores, and transcribe recordings |
| [evaluation.py](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/evaluation.py) | generated music against real music, see [the 20 metrics](https://carlosholivan.github.io/musicaiz/metrics.html) |
| [benchmarks.py](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/benchmarks.py) | the same pieces and formulas to compare systems, see [the table](https://carlosholivan.github.io/musicaiz/benchmarks.html) |
| [loaders.py](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/loaders.py), [structure](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/structure/README.md) | the `Musa` object, with its notes, bars and instruments |
| [algorithms](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/algorithms/README.md) | key profiles, chord prediction, harmonic transposition |
| [models](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/models/README.md) | PyTorch models to generate music |

## How the networks work

`harmony()`, `voices()`, `melody()` and `detect_beats()` are new in version 0.5.0, and the network of the phrases of `segment()` in version 1.0. All of them follow the same plan:

1. **A small network gives probabilities.** It is trained with PyTorch in `scripts/train_*.py`, and its weights are a file of
   less than 300 KB inside the package. The library runs it with numpy, so PyTorch is not needed to use it.
2. **A search finds the best answer for the whole piece.** The network looks at each moment and can contradict itself. The
   search takes its probabilities and adds what we know of music, such as that the key does not change in each beat.
3. **It is measured in pieces that were not used to train it.** The constants of the searches of `harmony()` and
   `detect_beats()` were chosen with a third group of pieces, which is neither the training nor the test.

| Function | Network | Weights | It learned from | Search |
|---|---|---|---|---|
| `harmony()` | 6 convolutional layers, the same for the 12 transpositions | 139,000 | 475 pieces with Roman numerals written by experts | Viterbi over keys and chords |
| `voices()` | two small dense networks | 1,400 | 495 chorales, quartets and madrigals, where each part is a voice | best assignment of notes to voices |
| `melody()` | 6 convolutional layers over the sequence of notes | 69,000 | 817 pop songs and 1,185 songs for voice and piano | one note at a time |
| `segment()`, phrases | a small dense network and a logistic regression | 4,200 | 32 sonatas, 177 chorales and 2,000 songs | dynamic programming over the length of the phrases |
| `detect_beats()` | 11 convolutional layers over time | 75,000 | about 1,700 scores and 371 pop songs | dynamic programming over tempo and metre |

No network that writes music or text takes part, and nothing is sent to the internet. The same piece always gives the same
result.

`fugue()`, `motifs()` and `difficulty()`, which are new in version 0.7.0, have no network.

### Train them again

Each script says at the top which repositories it needs. Without `--write` it only measures:

````
python scripts/train_harmony.py path/to/dilemmadata path/to/When-in-Rome --write
python scripts/train_voices.py path/to/the/corpora --write
python scripts/train_melody.py path/to/Lieder --write
python scripts/train_beats.py path/to/the/corpora --write
python scripts/train_segmentation.py path/to/BPS_FH_Dataset PDMX.tar.gz --essen path/to/essen --write
````

The papers of each method and of the music that trained it are in [Citing](https://github.com/carlosholivan/musicaiz/blob/main/CITING.md).

Back to the [main page](https://github.com/carlosholivan/musicaiz/blob/main/README.md).
