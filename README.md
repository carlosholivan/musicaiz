![plot](https://github.com/carlosholivan/musicaiz/blob/main/docs/images/logo_rectangle.png?raw=true)

# MUSICAIZ

A Python library for symbolic music generation, analysis and visualization.

Published in SoftwareX 2023.

<!-- SHIELDS -->
<!-- markdownlint-disable -->
<table>
  <colgroup>
    <col style="width: 10%;"/>
    <col style="width: 90%;"/>
  </colgroup>
  <tbody>
    <tr>
      <th>CI</th>
      <td>
        <img alt="build" src="https://github.com/carlosholivan/musicaiz/actions/workflows/ci.yml/badge.svg"/>
        <a href="https://readthedocs.org/musicaiz/">
        <img alt="docs" src="https://readthedocs.org/projects/musicaiz/badge/?version=latest"/>
        </a>
      </td>
    </tr>
    <tr>
      <th>Paper</th>
      <td>
        <a href="https://arxiv.org/abs/2209.07974">
        <img alt= "arXiv" src="https://img.shields.io/badge/arXiv-2209.07974-00ff00.svg"/>
        </a>
        <a href="https://www.sciencedirect.com/science/article/pii/S2352711023000614">
        <img alt= "journal" src="https://img.shields.io/static/v1?label=SoftwareX&message=article&color=blueviolet"/>
        </a>
      </td>
    </tr>
    <tr>
      <th>PyPI</th>
      <td>
        <a href="https://pypi.org/project/musicaiz/">
          <img alt="PyPI - Package Version" src="https://img.shields.io/pypi/v/musicaiz"/>
        </a>
        <a href="https://pypi.org/project/musicaiz">
          <img alt="PyPI - Supported Python Versions" src="https://img.shields.io/pypi/pyversions/musicaiz?logo=python&amp;logoColor=white"/>
        </a>
        <a href="https://pypi.org/project/musicaiz">
          <img alt="PyPI - Wheel" src="https://img.shields.io/pypi/wheel/musicaiz"/>
        </a>
        <a href="hhttps://pypistats.org/packages/musicaiz">
          <img alt="Downloads" src="https://img.shields.io/pypi/dm/musicaiz"/>
        </a>
      </td>
    </tr>
    <tr>
      <th>Activity</th>
      <td>
        <img alt="Maintenance" src="https://img.shields.io/maintenance/yes/2022"/>
      </td>
    </tr>
    <tr>
      <th>QA</th>
      <td>
        <a href="https://codecov.io/gh/carlosholivan/musicaiz">
          <img alt="codecov" src="https://codecov.io/gh/carlosholivan/musicaiz/branch/main/graph/badge.svg?token=RGSRMMF8PF"/>
        </a>
        <a href="https://api.codiga.io/project/34718/status/svg">
          <img alt="Code Quality" src="https://api.codiga.io/project/34718/status/svg"/>
        </a>
        <a href="https://api.codiga.io/project/34718/score/svg">
          <img alt="Code Score" src="https://api.codiga.io/project/34718/score/svg"/>
        </a>
        <a href="https://github.com/pre-commit/pre-commit">
          <img alt="pre-commit" src="https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&amp;logoColor=white"/>
        </a>
      </td>
    </tr>
    <tr>
      <th>Code</th>
      <td>
        <a href="https://github.com/carlosholivan/musicaiz/blob/master/LICENSE">
          <img alt="License" src="https://img.shields.io/github/license/carlosholivan/musicaiz"/>
        </a>
        <img alt="GitHub top language" src="https://img.shields.io/github/languages/top/carlosholivan/musicaiz"/>
        <a href="https://github.com/psf/black">
          <img alt="Code Style: Black" src="https://img.shields.io/badge/code%20style-black-black"/>
        </a>
      </td>
    </tr>
  </tbody>
</table>


[See the docs](https://carlosholivan.github.io/musicaiz)

## Install

The latest version, from this repository:

````
pip install git+https://github.com/carlosholivan/musicaiz
````

The latest release, from PyPI: `pip install musicaiz`. Everything described here comes with version 0.2.0.

Only numpy is required, in Python 3.9 or later. Install the extras you need, for instance `pip install "musicaiz[score,plots]"`:

| Extra | What it adds |
|---|---|
| `score` | scores in HTML (verovio) |
| `plots` | matplotlib and plotly plots, graphs |
| `abc` | ABC files (symusic) |
| `analysis` | statistics of the `eval` module (scipy) |
| `datasets` | annotations of the BPS-FH dataset |
| `protobuf` | protobuf converters |
| `models` | PyTorch models |
| `all` | everything except the models |

## Quick start

````python
import musicaiz

# MIDI, MusicXML (.musicxml, .xml, .mxl) and ABC files are loaded in the same way
score = musicaiz.load("sonata.mid")
score.notes, score.bars, score.instruments

score.key()                   # "F_MINOR"
score.tokenize("remi")        # also "mmm" and "cpword"
score.save("sonata.musicxml") # or .mxl, .mid
````

### Sections, phrases and motifs

The G-PELT method of [Symbolic Music Structure Analysis with Graph Representations and Changepoint Detection Methods](https://arxiv.org/abs/2303.13881):

````python
segments = score.segment()
for phrase in segments.phrases:  # also .sections and .motifs
    print(phrase.label, phrase.start_bar, phrase.end_bar, phrase.start_sec)
````

### Harmonic analysis

Local keys and Roman numerals, without neural networks nor training data. The chords and the keys are decoded
together with a semi-Markov approach inspired by [Uehara (2024)](https://arxiv.org/abs/2403.04135):

````python
for chord in score.harmony():
    print(chord.bar, chord.key, chord.numeral)  # 0 F minor i, 3 F minor V65...
````

### Pianorolls and scores

````python
# HTML pages that work without connection, with the segments and the harmony
score.plot("pianoroll.html")
score.plot("score.html", view="score")

# The same annotations in a file for MuseScore, Finale, Sibelius...
score.save("annotated.musicxml", segments=True, harmony=True)
````

### Many files at once

````python
# Notes as numpy arrays, with one process per CPU. Damaged files do not stop it
batch = musicaiz.load_many("path/to/dataset")
for path, notes in batch:
    print(path, notes["pitch"].mean())
print(batch.errors)

# Or run any function on each file
for path, score in musicaiz.load_many("path/to/dataset", func=musicaiz.load):
    ...
````

## Accuracy

Measured on [BPS-FH](https://github.com/Tsung-Ping/functional-harmony) (first movements of the 32 Beethoven piano sonatas)
with `python scripts/evaluate_bps_fh.py path/to/BPS_FH_Dataset`.

Boundary detection, F1. The published evaluation measures the tolerance in eighth notes, while the boundaries of
the x/4 movements are in quarter notes, so there it accepts twice the distance. The last columns use the exact one:

| Level | 1 beat (paper) | 1 bar (paper) | 1 beat | 1 bar |
|---|---|---|---|---|
| Sections | .241 | .336 | .230 | .300 |
| Phrases | .214 | .322 | .177 | .288 |
| Motifs | .372 | .547 | .293 | .457 |

Harmony, accuracy over time in the 16 movements that were not used to adjust the weights:

| Key | Root | Triad | Quality | Inversion | All at once |
|---|---|---|---|---|---|
| 81.2% | 78.0% | 76.8% | 73.7% | 71.0% | 50.7% |

Both methods were adjusted with these sonatas. Expect worse results in other styles, and too many motifs in very short pieces.

## Modules

- [Structure](musicaiz/structure/)<br/>
&nbsp;&nbsp;&nbsp;&nbsp;contains the structure elements in music (instruments, bars and notes).

````python
# Define a Note object
from musicaiz.structure import Note

    note = Note(
      pitch=12,
      start=0.0,
      end=1.0,
      velocity=75,
      bpm=120,
      resolution=96
    )
````

- [Harmony](musicaiz/harmony/)<br/>
&nbsp;&nbsp;&nbsp;&nbsp;contains the harmonic elements in music (intervals, chords and keys).

````python
from musicaiz.harmony import Chord, Tonality

    # Initialize a chord by its notation
    chord_name = "Cm7b5"
    chord = Chord(chord_name)
    # get the notes in the chord
    chord.get_notes(inversion=0)

    # Initialize Tonality
    tonality = Tonality.E_MINOR
    # get different scales
    tonality.natural
    tonality.harmonic
    tonality.melodic
    # get the notes in a scale
    tonality.scale_notes("NATURAL")
    # get a chord from a scale degree
    Tonality.get_chord_from_degree(
      tonality="E_MINOR",
      degree="V",
      scale="NATURAL",
      chord_type="triad",
    )
````

- [Rhythm](musicaiz/rhythm/)<br/>
&nbsp;&nbsp;&nbsp;&nbsp;contains rhythmic or timing elements in music (quantization).
- [Features](musicaiz/features/)<br/>
&nbsp;&nbsp;&nbsp;&nbsp;contains classic features to analyze symbolic music data (pitch class histograms...).
- [Algorithms](musicaiz/algorithms/)<br/>
&nbsp;&nbsp;&nbsp;&nbsp;contains algorithms for chord prediction, key prediction, harmonic transposition...
- [Plotters](musicaiz/plotters/)<br/>
&nbsp;&nbsp;&nbsp;&nbsp;contains different ways of plotting music (pinorolls or scores).

````python
from musicaiz.plotters import Pianoroll, PianorollHTML

    # Matplotlib
    musa_obj = Musa(midi_sample)
    plot = Pianoroll(musa_obj)
    plot.plot_instruments(
        program=[48, 45],
        bar_start=0,
        bar_end=4,
        print_measure_data=True,
        show_bar_labels=False,
        show_grid=False,
        show=True,
    )

    # Pyplot HTML
    musa_obj = Musa(midi_sample)
    plot = PianorollHTML(musa_obj)
    plot.plot_instruments(
        program=[48, 45],
        bar_start=0,
        bar_end=4,
        show_grid=False,
        show=False
    )
````

- [IO](musicaiz/io/) and [Batch](musicaiz/batch.py)<br/>
&nbsp;&nbsp;&nbsp;&nbsp;contain the readers and writers of each format, and the parallel processing of many files.
- [Tokenizers](musicaiz/tokenizers/)<br/>
&nbsp;&nbsp;&nbsp;&nbsp;contains different encodings to prepare symbolic music data to train a sequence model.

````python
from musicaiz.tokenizers import MMMTokenizer, MMMTokenizerArguments

    # Tokenize file
    midi = "my_midifile.mid"
    args = MMMTokenizerArguments(
      windowing=True,
      time_unit="SIXTEENTH",
      num_programs=None,
      shuffle_tracks=True,
      track_density=False,
      window_size=4,
      hop_length=1,
      time_sig=False,
      velocity=False,
      quantize=False,
      tempo=True,
    )
    # save configs
    MMMTokenizerArguments.save(args, "./")
    tokenizer = MMMTokenizer(midi, args)
    got = tokenizer.tokenize_file()

    # get tokens analysis
    my_tokens = "PIECE_START TRACK_START ..."
    MMMTokenizer.get_tokens_analytics(my_tokens)

    # Convert tokens to Musa objects
    MMMTokenizer.tokens_to_musa(
      tokens=my_tokens,
      absolute_timing=True,
      time_unit="SIXTEENTH",
      time_sig="4/4",
      resolution=96
    )

    # get vocabulary
    MMMTokenizer.get_vocabulary(
      dataset_path="apth/to/dataset/tokens",
    )
````

- [Converters](musicaiz/converters/)<br/>
&nbsp;&nbsp;&nbsp;&nbsp;contains converters to other formats (JSON,...).

````python
from musicaiz.loaders import Musa
from musicaiz.converters import musa_to_proto, proto_to_musa

  # Convert a musicaiz objects in protobufs
  midi = Musa(midi_sample, structure="bars")
  protobuf = musa_to_proto(midi)

  # Convert a protobuf to musicaiz objects
  musa = proto_to_musa(protobuf)
    
````

- [Datasets](musicaiz/datasets/)<br/>
&nbsp;&nbsp;&nbsp;&nbsp;contains helper methods to work with MIR open-source datasets.

````python
from musicaiz.tokenizers import MMMTokenizer, MMMTokenizerArguments
from musicaiz.datasets import JSBChorales

    # Tokenize a dataset in musicaiz
    output_path = "path/to/store/tokens"

    args = MMMTokenizerArguments(
        prev_tokens="",
        windowing=True,
        time_unit="HUNDRED_TWENTY_EIGHT",
        num_programs=None,
        shuffle_tracks=True,
        track_density=False,
        window_size=32,
        hop_length=16,
        time_sig=True,
        velocity=True,
    )
    dataset = JSBChorales()
    dataset.tokenize(
        dataset_path="path/to/JSB Chorales/midifiles",
        output_path=output_path,
        output_file="token-sequences",
        args=args,
        tokenize_split="all"
    )
    vocab = MMMTokenizer.get_vocabulary(
        dataset_path=output_path
    )
````

- [Models](musicaiz/models/)<br/>
&nbsp;&nbsp;&nbsp;&nbsp;contains ML models to generate symbolic music.

## License

This project is licensed under the terms of the [AGPL v3 license](LICENSE.md).


## Develop

````
pip install -e .[tests]
pytest
````

### Linting

flake8 and black

### Typing

Use mypy package to check variables tpyes:

`mypy musicaiz`

## Examples

See docs.

## Citing

If you use this software for your research, please cite:

````
@article{HERNANDEZOLIVAN2023101365,
    title = {Musicaiz: A python library for symbolic music generation, analysis and visualization},
    journal = {SoftwareX},
    volume = {22},
    pages = {101365},
    year = {2023},
    issn = {2352-7110},
    doi = {https://doi.org/10.1016/j.softx.2023.101365},
    url = {https://www.sciencedirect.com/science/article/pii/S2352711023000614},
    author = {Carlos Hernandez-Olivan and Jose R. Beltran},
}
````

## Contributing

Musicaiz software can be extended in different ways, see some example in [TODOs](TODOs.md). If you want to contribute, please follow the guidelines in [Develop](##Develop)
