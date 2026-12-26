# musicaiz and other libraries

There are very good libraries for symbolic music, and most of them do something better than musicaiz. This page helps you to choose.
You do not have to pick only one: [musicaiz converts from and to them](guide/libraries.rst).

## Which one should I use?

| If you need | Use |
|---|---|
| the notes, or the REMI tokens, of many MIDI files as fast as possible | musicaiz |
| to write MIDI files, or read their pedals, controls and pitch bends, as fast as possible | symusic |
| to train a tokenizer (BPE, Unigram, WordPiece), other tokenizers, or attribute controls | MidiTok |
| the whole score: grace notes, articulations, repeats, voices, spelling, MEI or Humdrum files | Partitura |
| performances aligned with their scores | Partitura |
| to download datasets ready for PyTorch or TensorFlow | MusPy (`musicaiz.load_dataset` downloads others and gives scores) |
| Roman numerals, or sections, phrases and motifs | musicaiz |
| a recorded MIDI file with bars, to analyze it as a score | musicaiz |
| to compare generated music with real music, with confidence intervals | musicaiz |
| to draw the form and the harmony over the score | musicaiz |

## Functions

Checked in the installed packages: musicaiz (main branch after 0.4.1), Partitura 1.9.1, symusic 0.6.0, MusPy 0.5.0 and MidiTok 3.1.1.
Tell us if something is missing.

| | musicaiz | Partitura | symusic | MusPy | MidiTok |
|---|---|---|---|---|---|
| Read MIDI | yes | yes | yes | yes | yes, with symusic |
| Read MusicXML | yes | yes | no | yes | no |
| Read other formats | ABC (with symusic) | MEI, Humdrum, Match, MuseScore and others | ABC | ABC, MuseScore | ABC (with symusic) |
| Write | MIDI, MusicXML, ABC, WAV | MIDI, MusicXML, MEI, Match, WAV | MIDI, ABC, WAV | MIDI, MusicXML, WAV, JSON, YAML | MIDI, ABC (with symusic) |
| Grace notes, articulations, slurs | no | yes | no | no | no |
| Unfold the repeats | no | yes | no | yes | no |
| Notes as numpy arrays | yes | yes | yes | yes | no |
| Synthesis | simple waves | simple waves and soundfonts | soundfonts | soundfonts | no |
| Key | yes, also local keys | yes, one per piece | no | no | no |
| Roman numerals and cadences | yes | no | no | no | no |
| Sections, phrases and motifs | yes | no | no | no | no |
| Separate the voices | yes | yes | no | no | no |
| Main melody | yes | no | no | no | no |
| Beats of a performance | yes, with the bars, and writes it as a score | yes, and the tempo | no | no | no |
| Spelling, tension, expressive performance | no | yes | no | no | no |
| Tokenizers | 5 | through MidiTok | no | 4 representations | 10 |
| Train a tokenizer | no | no | no | no | yes |
| Metrics of a piece | 20 | no | no | 14 | no |
| Compare two sets of pieces | OA, KLD, intervals and copies | no | no | no | no |
| Draw | pianoroll and score, HTML and images | score, through MuseScore or LilyPond | no | pianoroll and score, images | no |
| Many files in parallel | yes | no | no | yes, in its datasets | yes, to tokenize |
| License | AGPL-3.0 | Apache 2.0 | MIT | MIT | MIT |
| Python | 3.9 or later | 3.10 or later | 3.9 or later | 3.6 or later | 3.10 or later |

## Speed

Milliseconds per file with one thread, median of 6 runs over the same 50 files of each collection, taking turns. All of them could read all the
files. The machine and the versions are in [Reproduce the numbers](reproduce.md).

| Reading a MIDI file | MAESTRO, long piano performances | Lakh, songs with several instruments |
|---|---|---|
| **musicaiz**, `read_notes`: numpy arrays | **0.27** | **0.17** |
| **musicaiz**, `load` | **0.28** | **0.13** |
| symusic, `Score` | 0.45 | 0.22 |
| symusic, `Score` and numpy arrays | 0.51 | 0.28 |
| musicaiz, `load` and use its notes: also bars, beats and names | 34.2 | 16.7 |
| pretty_midi | 80.9 | 32.6 |
| MusPy | 86.9 | 33.5 |
| Partitura, `load_performance_midi` | 147.6 | 70.5 |

| Reading a MusicXML file | OpenScore Lieder |
|---|---|
| **MusPy** | **13.1** |
| musicaiz, `load` | 20.3 |
| Partitura | 126.5 |
| music21 | 180.4 |

| Reading a MIDI file and something else | MAESTRO | Lakh |
|---|---|---|
| **musicaiz**, REMI as text | **0.75** | **0.42** |
| **musicaiz**, REMI as numbers | **1.90** | **1.28** |
| MidiTok, REMI, which gives numbers | 24.9 | 18.1 |
| musicaiz, key | 36.2 | 17.5 |
| musicaiz, sections, phrases and motifs | 135.4 | 43.6 |

- **To read the notes, musicaiz is 1.3 to 1.7 times faster than symusic**, and 1.6 to 1.9 times to get them in numpy arrays. Both do it in C or C++.
- **They do not read the same.** symusic also keeps the pedals, the controls, the pitch bends and the lyrics, and musicaiz does not.
- **`load` makes the notes, bars and beats the first time that you use them.** They are objects of Python, and that is most of the time:
  34 and 17 ms. If you only need the numbers of the notes, use `read_notes`.
- **REMI tokens are 13 to 14 times faster than with MidiTok**, comparing the lists of numbers. The two REMI are not the same: MidiTok has more
  options, and can train a vocabulary over them. The other tokenizers of musicaiz (MMM, CPWord, Octuple and Music Transformer) are not this fast.
  Neither is REMI when the piece has already been used or changed, or is not a MIDI file.
- `load_many` of musicaiz reads 3,628 files of MAESTRO and 5,765 of Lakh per second with 4 processes.
- All of this needs the extension in C, which comes with the packages of PyPI. [Without it](install.rst) the results are the same,
  in the times that musicaiz had before: 10 and 6 ms to read the notes.
- The other libraries do more in some tasks. Partitura keeps many more details of the score, and MusPy also unfolds the repeats.

The version in C and the one in Python give the same notes in the 7,420 files of [Files](validation.md), also after cutting them or changing some of
their bytes, and the same REMI tokens with four configurations. `scripts/check_fast.py` checks it.

| Library | Version | Import | Installed, with what it needs |
|---|---|---|---|
| musicaiz | main branch | **0.02 s** | **55 MB** |
| symusic | 0.6.0 | 0.07 s | 59 MB |
| pretty_midi | 0.2.11.post0 | 0.10 s | 60 MB |
| music21 | 10.5.3 | 0.26 s | 225 MB |
| MidiTok | 3.1.1 | 0.27 s | 89 MB |
| MusPy | 0.5.0 | 1.28 s | 347 MB |
| Partitura | 1.9.1 | 1.53 s | 183 MB |
