<img src="https://raw.githubusercontent.com/carlosholivan/musicaiz/main/docs/images/logo_rectangle.png" alt="musicaiz" width="480">

![musicaiz loads a sonata, finds its form and harmony, exports the score and reads a dataset](https://raw.githubusercontent.com/carlosholivan/musicaiz/main/docs/images/musicaiz.gif)

[Watch it with sound](https://github.com/carlosholivan/musicaiz/blob/main/docs/images/musicaiz.mp4)

# MUSICAIZ

A Python library for symbolic music generation, analysis and visualization.

[![CI](https://github.com/carlosholivan/musicaiz/actions/workflows/ci.yml/badge.svg)](https://github.com/carlosholivan/musicaiz/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/musicaiz)](https://pypi.org/project/musicaiz/)
[![Python](https://img.shields.io/pypi/pyversions/musicaiz)](https://pypi.org/project/musicaiz/)
[![arXiv](https://img.shields.io/badge/arXiv-2209.07974-b31b1b.svg)](https://arxiv.org/abs/2209.07974)
[![SoftwareX](https://img.shields.io/badge/SoftwareX-2023-blueviolet)](https://www.sciencedirect.com/science/article/pii/S2352711023000614)
[![License](https://img.shields.io/badge/license-AGPL--3.0-blue)](https://github.com/carlosholivan/musicaiz/blob/main/LICENSE.md)

[Documentation](https://carlosholivan.github.io/musicaiz) · [Features](#features) · [Install](#install) · [How to use it](#how-to-use-it) · [Accuracy](#accuracy) · [Citing](#citing)

## Features

| Feature | What it does | Checked with |
|---|---|---|
| **Load** | MIDI, MusicXML (`.musicxml`, `.xml`, `.mxl`) and ABC with one function | same notes as pretty_midi in 44 of 44 MIDI files, and as partitura in 36 of 40 MusicXML scores |
| **Save** | MIDI, MusicXML, ABC and the sound in WAV | the files are read back in the tests |
| **Scale** | thousands of files in parallel, damaged ones are reported | 430 to 1,080 files per second with 4 processes, reading the notes |
| **Segment** | sections, phrases and motifs, with nothing to adjust in each piece | 32 annotated Beethoven movements and 177 Bach chorales, see [Accuracy](#accuracy) |
| **Analyze** | key, local keys, Roman numerals and cadences | 16 annotated Beethoven movements, see [Accuracy](#accuracy) |
| **Plot** | pianoroll and score in HTML, PNG and SVG, with segments and chords | drawn in the tests |
| **Tokenize** | REMI, MMM, CPWord, Octuple and Music Transformer, or any tokenizer of miditok | unit tests |
| **Connect** | from and to symusic, muspy, pretty_midi, music21 and miditok | same notes after going and coming back in 130 of 130 scores with each of the first four |
| **Evaluate** | generated music against a reference, with a table for the paper | 20 metrics that notice chorales spoiled on purpose, see the [guide](https://carlosholivan.github.io/musicaiz/guide/evaluate.html) |
| **Install** | only numpy is required | the CI also runs without any optional package |

## Install

````
pip install musicaiz
````

It needs Python 3.9 or later. Install the extras you need, for instance `pip install "musicaiz[score,plots]"`:

| Extra | What it adds |
|---|---|
| `score` | scores in HTML, PNG and SVG (verovio, resvg) |
| `plots` | pianoroll images, other plots and graphs (matplotlib, plotly) |
| `abc` | ABC files (symusic) |
| `interop` | the libraries that musicaiz converts from and to |
| `analysis` | statistics of the `eval` module (scipy) |
| `datasets` | annotations of the BPS-FH dataset |
| `protobuf` | protobuf converters |
| `models` | PyTorch models |
| `all` | everything except the models |

## How to use it

````python
import musicaiz

score = musicaiz.load("sonata.mid")  # any format
score.notes, score.bars, score.instruments

score.key()                    # "F_MINOR"
score.tokenize("remi")         # also "mmm", "cpword", "octuple" and "music_transformer"
score.save("sonata.musicxml")  # or .mxl, .mid, .abc, and .wav to listen to it
````

### Sections, phrases and motifs

````python
segments = score.segment()
for phrase in segments.phrases:  # also .sections and .motifs
    print(phrase.label, phrase.start_bar, phrase.end_bar, phrase.start_sec)

score.segment(method="gpelt")    # the method of the paper
````

Since version 0.3.0, the default is a small trained model over silences, metre, changes of texture, repeated
passages and the novelty of G-PELT. It has the same parameters for every piece and uses the bars and beats of the file. `gpelt` is the method of
[Symbolic Music Structure Analysis with Graph Representations and Changepoint Detection Methods](https://doi.org/10.1016/j.neucom.2025.132208)
([preprint](https://arxiv.org/abs/2303.13881)), with its parameters, and only uses the timing of the notes.

### Harmonic analysis

Local keys and Roman numerals, without neural networks:

````python
for chord in score.harmony():
    print(chord.bar, chord.key, chord.numeral)  # 0 F minor i, 3 F minor V65...

score.cadences()  # the one that closes each phrase
````

How it works:

1. Every beat is split in two, and each half keeps the pitch classes that sound and the lowest note.
2. Each half is compared with the notes of 10 chord types on the 12 roots: triads, sevenths and augmented sixths.
   Notes outside the chord and missing chord notes lower the score, and the root in the bass raises it.
3. A table of functional harmony says which chords usually follow each other in a key (ii goes to V, V7/V goes to V),
   how common each one is, and how far apart two keys are.
4. The Viterbi algorithm finds the best sequence of keys and chords for the whole piece. Changing the chord, above all
   on a weak beat, and changing the key have a cost, so short ornaments do not become chords.

The algorithm is our own and has not been published in a paper. Finding the key and the chord together with a hidden
Markov model comes from [Raphael and Stoddard (2004)](https://muse.jhu.edu/article/172092), and the fixed notes of each
chord type from [Uehara (2024)](https://arxiv.org/abs/2403.04135), who learns the rest with a neural network. We wrote
the table by hand and adjusted the 9 weights with 16 movements of BPS-FH. The other 16 give the results in
[Accuracy](#accuracy).

### Pianorolls and scores

The extension of the file is the format. The segments and the chords are included unless you pass
`segments=False` or `harmony=False`:

````python
score.plot("pianoroll.html")                             # interactive, works without connection
score.plot("pianoroll.png", bars=(1, 48))                # or .svg, .pdf
score.plot("score.html", view="score")
score.plot("score.png", view="score", bars=(1, 48))      # or .svg

# The same annotations in a file for MuseScore, Sibelius...
score.save("annotated.musicxml", segments=True, harmony=True)
````

Sections (S), phrases (P), motifs (m) and chords found by musicaiz in the MIDI file of Beethoven's Piano Sonata No. 12.
It is an example that comes out well, and its sections and phrases were used to train the model. For pieces that the
model has not seen, look at [Accuracy](#accuracy):

![Score of the first movement of the Piano Sonata No. 12 with its segments and chords](https://raw.githubusercontent.com/carlosholivan/musicaiz/main/docs/images/score_segmented.png)

![Pianoroll of the same movement with its segments and chords](https://raw.githubusercontent.com/carlosholivan/musicaiz/main/docs/images/pianoroll_segmented.png)

### With other libraries

Since version 0.4.0, pieces of symusic, muspy, pretty_midi and music21 can be loaded without writing any file,
and sent back:

````python
score = musicaiz.load(symusic_score)          # or a muspy, pretty_midi or music21 object
score = musicaiz.from_symusic(symusic_score)  # the same, when you know what it is
score.to_symusic()                            # also to_muspy, to_pretty_midi and to_music21

# Your own tokenizer of miditok, configured or trained. MusicXML files work too
tokens = musicaiz.load("sonata.musicxml").tokenize(tokenizer)
score = musicaiz.from_miditok(tokens, tokenizer)
````

They keep the notes, the instruments, the tempos and the time and key signatures. Pedals, control changes, pitch bends,
lyrics, annotations and grace notes are lost, and a `LossyConversionWarning` tells which ones the piece had. Pickup bars
are completed with silence, and the repeats of a music21 score are not unfolded.

### Many files at once

````python
# Notes as numpy arrays, with one process per CPU
batch = musicaiz.load_many("path/to/dataset")
for path, notes in batch:
    print(path, notes["pitch"].mean())
print(batch.errors)

# Or run any function on each file
for path, score in musicaiz.load_many("path/to/dataset", func=musicaiz.load):
    ...
````

### Evaluate generated music

Since version 0.4.0, compare the music of your model with real music:

````python
report = musicaiz.evaluate("generated/", "reference/", label="My model")
print(report.summary())      # each metric with its confidence interval, and the result of real music
print(report.to_latex())     # the table for the paper
report.save("my_model.json")
````

Or `musicaiz evaluate generated/ reference/` in the terminal. It measures pitch, rhythm, harmony, repetition and how much
the model copies. The formulas belong to a protocol, `mz-1`, so the results of different papers can be compared. This
[notebook](https://github.com/carlosholivan/musicaiz/blob/main/examples/evaluate_your_model.ipynb) evaluates
three small models.

## Accuracy

Measured on [BPS-FH](https://github.com/Tsung-Ping/functional-harmony) (first movements of the 32 Beethoven piano
sonatas) with `python scripts/evaluate_bps_fh.py path/to/BPS_FH_Dataset`. The pieces are built from the note lists of the
dataset.

**Segments**, F1 of the boundaries. The start and the end of the piece are not counted, since any method finds them.
*Equal parts* divides each movement in segments of the same length. The model is measured with 8-fold cross-validation,
so always in movements that it was not trained with (`python scripts/train_segmentation.py path/to/BPS_FH_Dataset`):

| Level | Model, 1 beat | G-PELT, 1 beat | Equal parts, 1 beat | Model, 1 bar | G-PELT, 1 bar | Equal parts, 1 bar |
|---|---|---|---|---|---|---|
| Phrases | **.310** | .123 | .028 | **.388** | .228 | .088 |
| Motifs | **.447** | .275 | .162 | **.569** | .437 | .370 |
| Sections | **.199** | .000 | .021 | **.199** | .010 | .046 |

The sections are still missed more often than found, and the model gives about twice as many sections and phrases as the
annotators. In 177 chorales of Bach, whose phrases of about 2 bars are compared with the motifs, the model gets .907 and
.938, also with cross-validation, and finds 6.6 segments per chorale where there are 6.4.

This is not the evaluation protocol of the G-PELT paper, so these numbers cannot be compared with the published ones.

**Harmony**, accuracy over time in the 16 movements that were not used to adjust its weights:

| Key | Root | Triad | Quality | Inversion | All at once |
|---|---|---|---|---|---|
| 81.9% | 80.0% | 78.9% | 76.1% | 73.0% | 53.5% |

The segmentation model was trained with these sonatas and chorales, and the parameters of G-PELT and the harmony were
adjusted with these sonatas. Expect worse results in other styles, and in MIDI files that are not aligned with the bars.

**Compare your system.** Since version 0.4.0, `musicaiz.benchmarks` gives anybody the same pieces, folds and
formulas, and there is a [public table](https://carlosholivan.github.io/musicaiz/benchmarks.html) with the results. It
matches the levels and the ends of the pieces a bit differently, so its numbers are not the ones above:

````python
benchmark = musicaiz.benchmarks.load("bps-fh")
predictions = benchmark.predict(lambda piece: {"harmony": piece.chords_from(piece.musa.harmony())})
print(benchmark.score(predictions))
````

This [notebook](https://github.com/carlosholivan/musicaiz/blob/main/examples/benchmark_your_system.ipynb)
writes a small system and measures it.

### Compared with a neural network

[AnalysisGNN](https://github.com/manoskary/analysisgnn) (Karystinaios et al., 2025) is a graph neural network that analyzes
harmony and form. Both were measured in 245 movements of the
[Distant Listening Corpus](https://doi.org/10.1038/s41597-025-04976-z), from Corelli to Bartók. Neither was trained with
them, but AnalysisGNN was trained with other pieces of the same collections. To repeat it, run
`python scripts/compare_analysisgnn.py path/to/dilemmadata`:

| | musicaiz | AnalysisGNN |
|---|---|---|
| Harmony, all at once (key without mode) | 42.6% | **54.2%** |
| Phrases, F1 at 1 bar | .464 | .391 |
| Time per sonata, 4 CPU cores | **0.18 s** | 1.1 s |
| Installed size | **59 MB** | 7.4 GB |

**AnalysisGNN is more accurate in harmony**: the difference is between 8.5 and 14.0 points (95% confidence interval,
resampling the collections). In phrases the interval includes zero, so neither is better. In 13 sonatas of BPS-FH that
were not used to adjust musicaiz, the harmony is 54.6% and 50.3%, also without a clear winner, although AnalysisGNN may
have been trained with 11 of them. Use AnalysisGNN if you need the best harmony and have scores with the spelling of the
notes. Use musicaiz if you have MIDI files, many pieces or no PyTorch. The times are the median of 18 sonatas, and the
size of AnalysisGNN includes the GPU libraries of PyTorch.

## Modules

| Module | Contents |
|---|---|
| [loaders](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/loaders.py) | the `Musa` object: notes, beats, bars and instruments of a piece |
| [io](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/io/), [batch](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/batch.py) | readers and writers of each format, many files in parallel |
| [structure](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/structure/), [rhythm](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/rhythm/) | notes, bars, instruments, time signatures, quantization |
| [harmony](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/harmony/) | intervals, chords, keys and harmonic analysis |
| [features](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/features/) | segmentation, graphs, self-similarity, pitch and rhythm features |
| [algorithms](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/algorithms/) | key profiles, chord prediction, harmonic transposition |
| [plotters](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/plotters/) | pianorolls and scores |
| [tokenizers](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/tokenizers/) | REMI, MMM and CPWord, from and to tokens |
| [converters](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/converters/) | JSON, protobuf, symusic, muspy, pretty_midi, music21 and miditok |
| [datasets](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/datasets/) | BPS-FH, JSB Chorales, Lakh and MAESTRO |
| [evaluation](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/evaluation.py) | generated music against a reference |
| [benchmarks](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/benchmarks.py) | pieces, folds and scores to compare systems |
| [eval](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/eval.py) | first version of the evaluation |
| [models](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/models/) | PyTorch models to generate music |

Some examples:

````python
from musicaiz.harmony import Chord, Tonality

Chord("Cm7b5").get_notes(inversion=0)
Tonality.E_MINOR.scale_notes("NATURAL")
Tonality.get_chord_from_degree(tonality="E_MINOR", degree="V", scale="NATURAL", chord_type="triad")
````

````python
from musicaiz.tokenizers import MMMTokenizer, MMMTokenizerArguments

args = MMMTokenizerArguments(time_unit="SIXTEENTH", window_size=4, hop_length=1, tempo=True)
tokens = MMMTokenizer("song.mid", args).tokenize_file()
MMMTokenizer.tokens_to_musa(tokens, time_unit="SIXTEENTH", time_sig="4/4", resolution=96)
````

## License

This project is licensed under the terms of the [AGPL v3 license](https://github.com/carlosholivan/musicaiz/blob/main/LICENSE.md).

## Develop

````
pip install -e .[tests]
pytest
````

### Linting

flake8 and black

### Typing

Use mypy package to check variables types:

`mypy musicaiz`

## Citing

If you use musicaiz in your research, please cite the library **and the papers of the methods you use**.

The library:

````bibtex
@article{HernandezOlivan2023musicaiz,
    title = {Musicaiz: A python library for symbolic music generation, analysis and visualization},
    author = {Carlos Hernandez-Olivan and Jose R. Beltran},
    journal = {SoftwareX},
    volume = {22},
    pages = {101365},
    year = {2023},
    doi = {10.1016/j.softx.2023.101365}
}
````

The sections, phrases and motifs of `segment()`. The default model uses the novelty of this paper as one of its signals:

````bibtex
@article{HernandezOlivan2026structure,
    title = {Symbolic music structure analysis with graph representations and changepoint detection methods},
    author = {Carlos Hernandez-Olivan and Jose R. Beltran},
    journal = {Neurocomputing},
    volume = {666},
    pages = {132208},
    year = {2026},
    doi = {10.1016/j.neucom.2025.132208}
}
````

musicaiz implements or builds on the work of these authors:

| If you use | Please cite |
|---|---|
| `segment()`, default model | Foote, J. (2000). Automatic audio segmentation using a measure of audio novelty. *IEEE ICME*, 1, 452-455. Serrà, J., Müller, M., Grosche, P., & Arcos, J. L. (2014). [Unsupervised music structure annotation by time series structure features and segment similarity](https://petergrosche.github.io/publication/serra-2014-unsupervised). *IEEE Transactions on Multimedia*, 16(5), 1229-1240. Our signals of texture and repetition are inspired by them. |
| `segment("gpelt")` | Killick, R., Fearnhead, P., & Eckley, I. A. (2012). [Optimal detection of changepoints with a linear computational cost](https://arxiv.org/abs/1101.1438). *Journal of the American Statistical Association*, 107(500), 1590-1598. |
| `segment()`, `musa_to_graph` | Jeong, D., Kwon, T., Kim, Y., & Nam, J. (2019). [Graph neural network for music score data and modeling expressive piano performance](https://proceedings.mlr.press/v97/jeong19a.html). *ICML*, 3060-3070. |
| `harmony()` | Raphael, C., & Stoddard, J. (2004). [Functional harmonic analysis using probabilistic models](https://muse.jhu.edu/article/172092). *Computer Music Journal*, 28(3), 45-52. And Uehara, Y. (2024). [Unsupervised learning of harmonic analysis based on neural HSMM with code quality templates](https://arxiv.org/abs/2403.04135). *arXiv:2403.04135*. Our algorithm takes ideas from both, it does not reproduce them. |
| The comparison with AnalysisGNN | Karystinaios, E., Hentschel, J., Neuwirth, M., & Widmer, G. (2025). [AnalysisGNN: A unified music analysis model with graph neural networks](https://arxiv.org/abs/2509.06654). *CMMR*. And Hentschel, J., Rammos, Y., Neuwirth, M., & Rohrmeier, M. (2025). [A corpus and a modular infrastructure for the empirical study of (an)notated music](https://doi.org/10.1038/s41597-025-04976-z). *Scientific Data*, 12, 685. |
| `key()`, method `k-k` (default) | Krumhansl, C. L., & Kessler, E. J. (1982). Tracing the dynamic changes in perceived tonal organization in a spatial representation of musical keys. *Psychological Review*, 89(4), 334-368. |
| `key()`, method `temperley` | Temperley, D. (1999). What's key for key? The Krumhansl-Schmuckler key-finding algorithm reconsidered. *Music Perception*, 17(1), 65-100. |
| `key()`, method `a-s` | Albrecht, J., & Shanahan, D. (2013). The use of large corpora to train a new type of key-finding algorithm: An improved treatment of the minor mode. *Music Perception*, 31(1), 59-67. |
| `tokenize("remi")` | Huang, Y. S., & Yang, Y. H. (2020). Pop music transformer: Beat-based modeling and generation of expressive pop piano compositions. *ACM Multimedia*, 1180-1188. With several instruments, also Zeng, M., et al. (2021). [MusicBERT: Symbolic music understanding with large-scale pre-training](https://arxiv.org/abs/2106.05630), and for REMI+, von Rütte, D., Biggio, L., Kilcher, Y., & Hofmann, T. (2023). [FIGARO: Controllable music generation using learned and expert features](https://arxiv.org/abs/2201.10936). *ICLR*. |
| `tokenize("mmm")` | Ens, J., & Pasquier, P. (2020). [MMM: Exploring conditional multi-track music generation with the transformer](https://arxiv.org/abs/2008.06048). *arXiv:2008.06048*. |
| `tokenize("cpword")` | Hsiao, W. Y., Liu, J. Y., Yeh, Y. C., & Yang, Y. H. (2021). [Compound word transformer: Learning to compose full-song music over dynamic directed hypergraphs](https://arxiv.org/abs/2101.02402). *AAAI*, 35(1), 178-186. |
| `tokenize("octuple")` | Zeng, M., Tan, X., Wang, R., Ju, Z., Qin, T., & Liu, T. Y. (2021). [MusicBERT: Symbolic music understanding with large-scale pre-training](https://arxiv.org/abs/2106.05630). *Findings of ACL-IJCNLP*. |
| `tokenize("music_transformer")` | Huang, C. Z. A., et al. (2019). [Music Transformer: Generating music with long-term structure](https://arxiv.org/abs/1809.04281). *ICLR*. And Oore, S., Simon, I., Dieleman, S., Eck, D., & Simonyan, K. (2020). [This time with feeling: Learning expressive musical performance](https://arxiv.org/abs/1808.03715). *Neural Computing and Applications*, 32(4), 955-967. |
| `evaluate`, metrics of each piece | Wu, S. L., & Yang, Y. H. (2020). [The Jazz Transformer on the front line: Exploring the shortcomings of AI-composed music through quantitative measures](https://arxiv.org/abs/2008.01307). *ISMIR* (entropies and groove similarity). And Dong, H. W., Chen, K., McAuley, J., & Berg-Kirkpatrick, T. (2020). [MusPy: A toolkit for symbolic music generation](https://arxiv.org/abs/2008.01951). *ISMIR* (polyphony and scale consistency). |
| `evaluate`, `eval` | Yang, L. C., & Lerch, A. (2020). [On the evaluation of generative models in music](https://doi.org/10.1007/s00521-018-3849-7). *Neural Computing and Applications*, 32(9), 4773-4784. |
| `compute_ssm(ssm_type="louie")` | Louie, W. [MusicPlot: Interactive self-similarity matrix for music structure visualization](https://wlouie1.github.io/MusicPlot/musicplot_paper.pdf). |
| Rhythm features | Roig, C., Tardón, L. J., Barbancho, I., & Barbancho, A. M. (2014). [Automatic melody composition based on a probabilistic model of music style and harmonic rules](https://doi.org/10.1016/j.knosys.2014.08.018). *Knowledge-Based Systems*, 71, 419-434. |
| `get_syncopations`, `syncopation_per_bar` | Longuet-Higgins, H. C., & Lee, C. S. (1984). [The rhythmic interpretation of monophonic music](https://online.ucpress.edu/mp/article-abstract/1/4/424/46430). *Music Perception*, 1(4), 424-441. |
| The chorales used to train `segment()` | Cuthbert, M. S., & Ariza, C. (2010). [music21: A toolkit for computer-aided musicology and symbolic music data](https://dspace.mit.edu/handle/1721.1/84963). *ISMIR*. |
| The BPS-FH dataset | Chen, T. P., & Su, L. (2018). [Functional harmony recognition of symbolic music data with multi-task recurrent neural networks](https://ismir2018.ismir.net/doc/pdfs/178_Paper.pdf). *ISMIR*, 90-97. |

If you use other datasets, cite the papers listed in [datasets](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/datasets/__init__.py).

## Contributing

Musicaiz software can be extended in different ways, see some example in [TODOs](https://github.com/carlosholivan/musicaiz/blob/main/TODOs.md). If you want to contribute, please follow the guidelines in [Develop](#develop)
