# Reproduce the numbers

```{include} ../../scripts/README.md
:start-after: "## Scripts"
:end-before: "Back to the"
```

## The data

None of these collections comes with musicaiz. Look at their licenses before you use them.

| Name | Where | Version used |
|---|---|---|
| BPS-FH | [Tsung-Ping/functional-harmony](https://github.com/Tsung-Ping/functional-harmony) | commit 8351e9e |
| Chorales of Bach | included in music21 | music21 10.5.3 |
| Distant Listening Corpus | [johentsch/dilemmadata](https://github.com/johentsch/dilemmadata) | commit 5dde764, the pieces listed in `benchmarks/dlc/analysisgnn.npz` |
| When in Rome, only to train | [MarkGotham/When-in-Rome](https://github.com/MarkGotham/When-in-Rome) | commit 1c61fe4 |
| Scores with their level, PDMX | [Hugging Face](https://huggingface.co/datasets/openmusic/pdmx), a copy of [Zenodo](https://zenodo.org/records/13763756) | SHA-256 19b2b476... |
| Motifs of Beethoven, BPS-Motif | [Wiilly07/Beethoven_motif](https://github.com/Wiilly07/Beethoven_motif) | commit bd40b77 |
| Analysis of the fugues of Bach | [algomus.fr](https://www.algomus.fr/fugues/bach/index.html), the page itself | 2026-12-26 |
| Fugues of Bach | [humdrum-tools/bach-wtc-fugues](https://github.com/humdrum-tools/bach-wtc-fugues) | commit 5095752 |
| Inventions and sinfonias of Bach | [humdrum-tools/inventions](https://github.com/humdrum-tools/inventions) | commit 93183f6 |
| Quartets of Haydn | [musedata/humdrum-haydn-quartets](https://github.com/musedata/humdrum-haydn-quartets) | commit 3047e99 |
| POP909, songs | [music-x-lab/POP909-Dataset](https://github.com/music-x-lab/POP909-Dataset) | commit d83e6ed |
| POP909, phrases | [Dsqvival/hierarchical-structure-analysis](https://github.com/Dsqvival/hierarchical-structure-analysis) | commit 3a8d0d0 |
| Essen | [ccarh/essen-folksong-collection](https://github.com/ccarh/essen-folksong-collection), not for commercial use | commit 2d0ca75 |
| Lakh | [lmd_full.tar.gz](https://colinraffel.com/projects/lmd/) | SHA-256 6fcfe2ac49ca08f3f214cec86ab138d4fc4dabcd7f27f491a838dae6db45a12b |
| MAESTRO | [Magenta](https://magenta.tensorflow.org/datasets/maestro), only the MIDI files | v3.0.0 |
| MAESTRO, sound | [Magenta](https://magenta.tensorflow.org/datasets/maestro). Only the 21 recordings of the test of [this list](https://github.com/carlosholivan/musicaiz/blob/main/benchmarks/transcription/maestro.txt) | v2.0.0 |
| URMP | [University of Rochester](https://labsites.rochester.edu/air/projects/URMP.html), only `AuMix` and `Notes` | copy of [Hugging Face](https://huggingface.co/datasets/Eredis02/URMP) |
| Groove | [Magenta](https://magenta.tensorflow.org/datasets/groove), only the MIDI files | v1.0.0 |
| ASAP | [fosfrancesco/asap-dataset](https://github.com/fosfrancesco/asap-dataset) | commit afc815c |
| Lieder | [OpenScore/Lieder](https://github.com/OpenScore/Lieder) | commit 38c5db5 |
| Quartets | [OpenScore/StringQuartets](https://github.com/OpenScore/StringQuartets) | commit 2614b0b |

Lakh has about 178,000 files, so only one of every 64 was used: the ones whose first 8 hexadecimal digits are a multiple of 64.

```python
from pathlib import Path

chosen = [f for f in Path("lmd_full").rglob("*.mid") if int(f.stem[:8], 16) % 64 == 0]    # 2,783 files
```

## The machine and the versions

```console
$ git clone https://github.com/carlosholivan/musicaiz && cd musicaiz
$ python3.13 -m venv env && . env/bin/activate
$ pip install -e ".[all]" mir_eval==0.8.2 pandas==3.1.2 scikit-learn==1.10.0 numpy==2.5.5 symusic==0.6.0 pretty_midi==0.2.11.post0 \
    muspy==0.5.0 partitura==1.9.1 music21==10.5.3 miditok==3.1.1
```

The machine was a virtual one with 4 cores of an Intel Xeon processor and 15 GB of memory, with Linux and without GPU. The scripts of
accuracy use one process for each core, so with more cores they finish sooner.

## Why your numbers can be different

- **Accuracy, metrics and formats** have no random part that changes: the splits, the damages and the bootstrap have a fixed seed.
  With the same data and versions you get the same numbers.
- **Speed** depends on the machine and on what else it is doing. Compare the libraries with each other, and not with the
  numbers that you read elsewhere. musicaiz is only that fast with its extension in C, see [Install](install.rst).
- **A new version of musicaiz** can change the results of the analysis. Every report of `evaluate` keeps the version, and the
  [benchmarks](benchmarks.md) are calculated again with each change of the code.

If you get something else, [open an issue](https://github.com/carlosholivan/musicaiz/issues) with the output of the script and
the versions that you used.
