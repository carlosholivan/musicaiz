<img src="https://raw.githubusercontent.com/carlosholivan/musicaiz/main/docs/images/logo_rectangle.png" alt="musicaiz" width="480">

# MUSICAIZ

A Python library to analyze, compare and prepare symbolic music: scores and MIDI files.

[![CI](https://github.com/carlosholivan/musicaiz/actions/workflows/ci.yml/badge.svg)](https://github.com/carlosholivan/musicaiz/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/musicaiz)](https://pypi.org/project/musicaiz/)
[![Python](https://img.shields.io/pypi/pyversions/musicaiz)](https://pypi.org/project/musicaiz/)
[![arXiv](https://img.shields.io/badge/arXiv-2209.07974-b31b1b.svg)](https://arxiv.org/abs/2209.07974)
[![SoftwareX](https://img.shields.io/badge/SoftwareX-2023-blueviolet)](https://www.sciencedirect.com/science/article/pii/S2352711023000614)
[![License](https://img.shields.io/badge/license-AGPL--3.0-blue)](https://github.com/carlosholivan/musicaiz/blob/main/LICENSE.md)

![musicaiz analyzes a sonata, a fugue and a minuet, says how difficult a piece is, and reads and compares datasets](https://raw.githubusercontent.com/carlosholivan/musicaiz/main/docs/images/musicaiz.gif)

[Watch it with sound](https://github.com/carlosholivan/musicaiz/blob/main/docs/images/musicaiz.mp4)

[Documentation](https://carlosholivan.github.io/musicaiz/) · [Install](#install) · [Start](#start) · [What it does](#what-it-does) · [Evaluate your model](#evaluate-generated-music) · [How good it is](#how-good-it-is) · [Other libraries](#other-libraries) · [Reproduce](#reproduce-the-numbers) · [License](#license) · [Citing](#citing)

## Install

````
pip install musicaiz
````

It needs Python 3.9 or later, and only numpy. To draw scores and pianorolls, use `pip install "musicaiz[score,plots]"`. The other extras are in
[Install](https://carlosholivan.github.io/musicaiz/install.html).

## Start

````python
import musicaiz

score = musicaiz.load("sonata.mid")  # or .musicxml, .mxl, .abc

score.segment().phrases              # also .sections and .motifs
score.harmony()                      # local keys and Roman numerals
score.melody()
score.difficulty().score             # from 0 to 100

score.plot("score.html", view="score")
score.save("sonata.musicxml")
tokens = score.tokenize("remi")
````

![Score of a minuet in G with its segments and chords](https://raw.githubusercontent.com/carlosholivan/musicaiz/main/docs/images/guide/minuet_score.png)

Nobody wrote the sections (S), phrases (P), motifs (m) and chords of this score: musicaiz found them. It is an example that comes out
well. [How good it is](#how-good-it-is) has the results in music that it had not seen.

## What it does

Each module has its own page, with how to use it, how it works, how it was measured, where it fails and what to cite:

| You want | Use | Module |
|---|---|---|
| Sections, phrases and motifs | `score.segment()` | [features](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/features/README.md#sections-phrases-and-motifs) |
| The motifs that come back, also varied or inverted | `score.motifs()` | [features](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/features/README.md#motifs-that-come-back) |
| Subject, answers, countersubjects and strettos of a fugue | `score.fugue()` | [features](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/features/README.md#fugues) |
| Voices and main melody | `score.voices()`, `score.melody()` | [features](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/features/README.md#voices-and-melody) |
| How difficult each instrument is, and why | `score.difficulty()` | [features](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/features/README.md#difficulty) |
| Keys, Roman numerals and cadences. Chords and scales | `score.harmony()`, `score.key()` | [harmony](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/harmony/README.md) |
| The real beats and bars of a recorded MIDI file, and the expression of the performer | `score.align()`, `load_match()` | [rhythm](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/rhythm/README.md) |
| The notes of a recording, from a file or a direct link, with each instrument in its track | `transcribe("song.mp3", model="multi")` | [audio](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/audio/README.md) |
| Read and write MIDI, MusicXML, MEI, Humdrum and ABC, with slurs, articulations and dynamics, and thousands of files at once | `load`, `save`, `load_many` | [io](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/io/README.md) |
| Tokens for a model: REMI, MMM, Octuple, BEAT and 4 more. Train a vocabulary with your music | `score.tokenize("remi")`, `train_tokenizer("midis/")` | [tokenizers](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/tokenizers/README.md) |
| MAESTRO, Lakh, POP909 and 8 datasets more, in one line | `load_dataset("maestro")` | [datasets](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/datasets/README.md) |
| Pianorolls and scores, in HTML and images | `score.plot("score.html")` | [plotters](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/plotters/README.md) |
| symusic, muspy, pretty_midi, music21 and miditok | `score.to_symusic()` | [converters](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/converters/README.md) |
| To compare generated music with real music | `evaluate("generated/", "reference/")` | [the 20 metrics](https://github.com/carlosholivan/musicaiz/blob/main/docs/source/metrics.md) |
| An assistant, such as Claude, that analyzes and corrects your scores, and writes the notes of recordings | `musicaiz mcp` | [mcp](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/mcp/README.md) |
| To compare your system with others | `benchmarks.load("bps-fh")` | [benchmarks](https://carlosholivan.github.io/musicaiz/benchmarks.html) |

[All the modules](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/README.md), and [how the networks work](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/README.md#how-the-networks-work). For example, the subject (blue) and the
countersubjects (orange and green) of a fugue of Bach, with `score.plot("fugue.png", fugue=True, segments=False, harmony=False)`:

![Bach, fugue in C minor, BWV 847](https://raw.githubusercontent.com/carlosholivan/musicaiz/main/docs/images/guide/fugue_bwv847.png)

## Evaluate generated music

````python
report = musicaiz.evaluate("generated/", "reference/", metrics="all", label="My model")
print(report.summary())      # each metric with its confidence interval, and the result of real music
print(report.to_latex())     # the table for the paper
````

It has 20 metrics: 8 of pitch, 7 of rhythm and texture, 4 of harmony and structure, and the notes that are copied. To know what each one is
worth, we damaged real pieces in nine ways:

![OA that each metric loses with each kind of damage, in chorales and in pop songs](https://raw.githubusercontent.com/carlosholivan/musicaiz/main/docs/images/metrics_sensitivity.png)

No metric notices everything, so look at the whole table. They say if two sets are alike, not if the music is good. With
[5,166 pairs of harmonies rated by people](https://github.com/carlosholivan/musicaiz/blob/main/docs/source/listeners.md), the best metric chose the one that
they preferred 56% of the times, and chance is 50%. **[The 20 metrics](https://github.com/carlosholivan/musicaiz/blob/main/docs/source/metrics.md)** has the formula of each one, what it notices and its correlations with the others.

## How good it is

Every result is in music that the model was not trained with. Each link has the complete tables:

| Function | Result | Where it fails |
|---|---|---|
| [Phrases](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/features/README.md#segments-in-other-music) | F1 of .73 in folk songs, .48 in classical music and in pop, and .46 in romantic music | in Baroque music, .38, it is only a little better than equal parts, .34 |
| [Harmony](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/harmony/README.md#accuracy) | key 84.8%, root 81.5%, everything at once 55.7%, in sonatas of Beethoven | the inversions, and files whose bars are not right |
| [Melody](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/features/README.md#accuracy-of-voices-and-melody) | F1 of .79 in songs | it was not measured in music for instruments |
| [Voices](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/features/README.md#accuracy-of-voices-and-melody) | F1 of .96 in fugues and .84 in quartets of Haydn | a graph neural network gets .97 and .87 |
| [Fugues](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/features/README.md#accuracy-of-fugue) | 86% of the entries that it gives are right, and it finds 83% | the end of the subject is right in 9 of 12 fugues |
| [Motifs](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/features/README.md#accuracy-of-motifs) | F1 of .53 to find each motif, in sonatas of Beethoven | to find all its repetitions: .36 |
| [Difficulty](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/features/README.md#accuracy-of-difficulty) | the right level of 3 in 83.5% of the piano pieces | the level of the other instruments has not been validated |
| [Beats of a performance](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/rhythm/README.md#accuracy) | F1 of .90 in pop piano | .63 in classical piano, with many mistakes |
| [Notes of a recording](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/audio/README.md#accuracy), with models of other authors | F1 of .99 in piano, and the harmony is as good as with the real notes | .67 in groups of instruments, and the rhythm of the score has to be corrected |
| [Files](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/io/README.md#accuracy) | 7,405 of 7,420 MIDI files and 2,547 MusicXML scores read. 99.5% and 98.8% of the notes are the same as in other libraries | chord symbols and figured bass are not read |

## Other libraries

musicaiz analyzes and evaluates music. [Partitura](https://github.com/CPJKU/partitura) also has complete scores and expressive performance, and reads more formats of
alignments, and [MidiTok](https://github.com/Natooz/MidiTok) has more tokenizers and more ways to train them. musicaiz [converts from and to](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/converters/README.md) most of them.

| Time per file, one thread | musicaiz | [symusic](https://github.com/Yikai-Liao/symusic) | MidiTok | [MusPy](https://github.com/salu133445/muspy) | Partitura |
|---|---|---|---|---|---|
| Read a MIDI file of MAESTRO | **0.36 ms**, 37 ms with bars and beats | 0.46 ms | | 90 ms | 156 ms |
| Read it and get its REMI tokens | **2.0 ms** | | 26 ms | | |
| Read a MusicXML song | 20 ms | | | **13 ms** | 126 ms |

**[The complete comparison](https://github.com/carlosholivan/musicaiz/blob/main/docs/source/comparison.md)** has the functions, speed, size and license of each library, and which one to use for each thing. In harmony there is also a
[comparison with a neural network](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/harmony/README.md#compared-with-a-neural-network), AnalysisGNN.

**[musicaiz, research systems and commercial tools](https://github.com/carlosholivan/musicaiz/blob/main/docs/benchmarks/README.md)** compares the accuracy in each task, with drawings.

## Reproduce the numbers

**[The scripts](https://github.com/carlosholivan/musicaiz/blob/main/scripts/README.md)** has the command of each number, its data, how long it takes, the hardware, the versions and the number of runs.
[Reproduce the numbers](https://github.com/carlosholivan/musicaiz/blob/main/docs/source/reproduce.md) also says where each dataset is and how to install the same environment.

## License

[AGPL v3](https://github.com/carlosholivan/musicaiz/blob/main/LICENSE.md) (only version 3). You can use it for free, also in a company and to earn money. It does not cover the music,
tokens and analyses that you get. If you distribute a program that includes musicaiz, the complete program has the same license, with its source code. If you offer a
service on the internet with a changed version, its users must be able to get the source code of that version. **[What the license asks for in each case](https://github.com/carlosholivan/musicaiz/blob/main/docs/source/license.md)** explains it with examples.

## Citing

If you use musicaiz in your research, please cite the library **and the papers of the methods you use**. They are all in
**[CITING.md](https://github.com/carlosholivan/musicaiz/blob/main/CITING.md)**, one by one for each function, tokenizer and dataset.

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

If you use `segment()`, please cite also
[Symbolic music structure analysis with graph representations and changepoint detection methods](https://doi.org/10.1016/j.neucom.2025.132208)
(Neurocomputing, 2026).

## Develop

````
pip install -e .[tests]
pytest
flake8
````

There are ideas in [TODOs](https://github.com/carlosholivan/musicaiz/blob/main/TODOs.md). If you find an error, [open an issue](https://github.com/carlosholivan/musicaiz/issues).
