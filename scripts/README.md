# Reproduce the numbers

Every number of the documentation comes from a script of this folder.

## Scripts

| Number | Script and arguments | Data | Time |
|---|---|---|---|
| Files, MIDI | `check_formats.py midi lakh=... maestro=... groove=... pop909=... asap=...` | Lakh (1 of 64), MAESTRO, Groove, POP909, ASAP | 2.5 min |
| Files, MusicXML | `check_formats.py musicxml asap=... lieder=... quartets=... music21=corpus --second 60` | ASAP, OpenScore, music21 | 10 min |
| Repeats and grace notes | `check_repeats.py lieder asap --limit 0` | OpenScore Lieder, ASAP | 1.5 min |
| Humdrum, MEI, slurs, articulations, names of the notes and match files | `check_scores.py` | music21 | 1 min |
| Pedals, controls and lyrics | `check_events.py lakh maestro groove pop909 asap` | the same MIDI files | 1 min |
| Tokens of the Anticipatory Music Transformer | `check_anticipation.py pytorch_model.bin lakh maestro` | Lakh, MAESTRO and the [small model](https://huggingface.co/stanford-crfm/music-small-800k) | 2 min |
| Trained tokenizers | `check_training.py maestro lakh --files 100 --vocab-size 3000`, and `maestro --files 962` and `lakh --files 2000`, both with `--no-hugging-face --miditok` | MAESTRO, Lakh (`lakh-clean`) | 3 min, and 7 min |
| Conversions | `check_converters.py lakh maestro lieder` | 200 files of each one | 3 min |
| Segments: G-PELT and equal parts. Harmony | `evaluate_bps_fh.py BPS_FH_Dataset` | BPS-FH | 40 s |
| Segments: model, sonatas and chorales | `train_segmentation.py BPS_FH_Dataset PDMX.tar.gz --essen essen-folksong-collection` | BPS-FH, music21, PDMX | 9 min |
| Segments in other music | `validate_segmentation.py --dlc ... --pop ... --essen ...` | DLC, POP909, Essen | 3 min |
| Comparison with AnalysisGNN | `compare_analysisgnn.py dilemmadata` | DLC | 2 min |
| Voices | `train_voices.py corpora` | fugues, inventions and quartets of Haydn in Humdrum | 3 min |
| Fugues | `validate_fugues.py fugues.html bach-wtc-fugues` | fugues in Humdrum, and the analysis of Algomus | 10 s |
| Fugues, compared with Giraud et al. | `../docs/benchmarks/compare_fugues.py fugues.html bach-wtc-fugues` | the same | 6 s |
| Motifs | `validate_motifs.py Beethoven_motif` | [BPS-Motif](https://github.com/Wiilly07/Beethoven_motif) | 25 s |
| Strange notes of the MCP server | `validate_strange_notes.py` | music21 | 1 min |
| Difficulty | `train_difficulty.py PDMX.tar.gz` | [PDMX](https://zenodo.org/records/15571083) | 45 s |
| Melody | `train_melody.py Lieder` | POP909, OpenScore Lieder | 2 min |
| Beats, and harmony after `align()` | `train_beats.py corpora` | ASAP, POP909 | 5 min |
| Notes and analysis of recordings | `check_transcription.py --asap asap-dataset --maestro maestro-v2.0.0 --piano` and `--urmp URMP` | ASAP, MAESTRO (sound), URMP | 25 min, and 2 min |
| Each instrument of recordings | `check_transcription.py --urmp URMP --slakh slakh/test --multi` | URMP, Slakh | 15 min |
| What each metric notices, chorales | `describe_metrics.py --save chorales.json` | music21 | 1.5 min |
| What each metric notices, pop | `describe_metrics.py POP909/*/???.mid --save pop909.json` | POP909 | 5 min |
| Metrics and listeners, Bach Doodle | `validate_listeners.py doodle bach-doodle.jsonl-*.gz` | 8 parts of the [Bach Doodle Dataset](https://magenta.tensorflow.org/datasets/bach-doodle): 0, 24, 48, 72, 96, 120, 144 and 168 | 1.5 min |
| Metrics and listeners, chorales | `validate_listeners.py chorales js-fakes` | [JS Fake Chorales](https://github.com/omarperacha/js-fakes), music21 | 10 s |
| Speed and size | `benchmark_libraries.py --midi maestro lakh --musicxml lieder --files 50` | MAESTRO, Lakh, Lieder | 15 min |
| [Table of benchmarks](https://carlosholivan.github.io/musicaiz/benchmarks.html) | `benchmark_table.py` | BPS-FH, downloaded by the script | 5 s |

- **Hardware**: a virtual machine with 4 cores of an Intel Xeon and 15 GB of memory, without GPU, with Linux. The times are of this machine.
- **Versions**: Python 3.13.18, numpy 2.5.5, symusic 0.6.0, pretty_midi 0.2.11.post0, muspy 0.5.0, partitura 1.9.1, music21 10.5.3, miditok 3.1.1,
  scikit-learn 1.10.0 and musicaiz 0.5.0. The numbers of `fugue()`, `motifs()` and `difficulty()` are of version 0.7.0.
- **Runs**: accuracy, files and metrics are run once, because everything random has a fixed seed and gives the same result again. Speed is the median of
  6 runs, in 3 turns of each library, after one of each turn that is not counted.
- **Configuration**: the default parameters of every function. The model of the first table of [segments](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/features/README.md#segments) is the exception: it is
  trained again for each fold, without the pieces that it is measured with. *Equal parts* knows the best length for each dataset.

[Reproduce the numbers](https://carlosholivan.github.io/musicaiz/reproduce.html) also says where each dataset is, which version was used and how to
install the same environment. The time and the size of AnalysisGNN were measured with its own installation, with
`predict_analysisgnn.py`.

Back to the [main page](https://github.com/carlosholivan/musicaiz/blob/main/README.md).
