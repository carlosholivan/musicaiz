# musicaiz and other libraries

There are very good libraries for symbolic music, and most of them do something better than musicaiz. This page helps you to choose.
You do not have to pick only one: [musicaiz converts from and to them](guide/libraries.rst).

## Which one should I use?

| If you need | Use |
|---|---|
| to read or write MIDI files as fast as possible | symusic |
| to train a tokenizer (BPE, Unigram, WordPiece), or attribute controls | MidiTok |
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

Milliseconds per file with one thread, median of 5 runs over the same 50 files of each collection. All of them could read all the files. The
machine and the versions are in [Reproduce the numbers](reproduce.md).

| Reading a MIDI file | MAESTRO, long piano performances | Lakh, songs with several instruments |
|---|---|---|
| **symusic**, `Score` | **0.46** | **0.22** |
| symusic, `Score` and numpy arrays | 0.51 | 0.28 |
| musicaiz, `read_notes`: numpy arrays | 10.3 | 6.0 |
| musicaiz, `load`: also bars, beats and names of the notes | 58.7 | 30.6 |
| pretty_midi | 78.4 | 32.6 |
| MusPy | 83.0 | 32.3 |
| Partitura, `load_performance_midi` | 136.2 | 67.9 |

| Reading a MusicXML file | OpenScore Lieder |
|---|---|
| **MusPy** | **11.9** |
| musicaiz, `load` | 23.2 |
| Partitura | 123.3 |
| music21 | 156.0 |

| Reading a MIDI file and something else | MAESTRO | Lakh |
|---|---|---|
| **MidiTok**, REMI | **23.9** | **17.9** |
| musicaiz, REMI | 205.1 | 91.0 |
| musicaiz, key | 57.1 | 32.3 |
| musicaiz, sections, phrases and motifs | 156.2 | 57.5 |

- **symusic is more than 20 times faster** than musicaiz with MIDI files. It is written in C++. musicaiz is written in Python and only needs numpy.
- **MidiTok is 5 to 9 times faster** to get REMI tokens, and it uses symusic to read.
- The libraries do not do the same work. Partitura keeps many more details of the score, MusPy also unfolds the repeats, and `load` of musicaiz places each
  note in its bar and its beat.
- `load_many` of musicaiz reads 379 files of MAESTRO and 638 of Lakh per second with 4 processes.

| Library | Version | Import | Installed, with what it needs |
|---|---|---|---|
| musicaiz | main branch | **0.02 s** | **54 MB** |
| symusic | 0.6.0 | 0.08 s | 59 MB |
| pretty_midi | 0.2.11.post0 | 0.09 s | 60 MB |
| music21 | 10.5.3 | 0.25 s | 225 MB |
| MidiTok | 3.1.1 | 0.28 s | 89 MB |
| MusPy | 0.5.0 | 1.23 s | 347 MB |
| Partitura | 1.9.1 | 1.41 s | 183 MB |
