# musicaiz and other libraries

There are very good libraries for symbolic music, and most of them do something better than musicaiz. This page helps you to choose.
You do not have to pick only one: [musicaiz converts from and to them](guide/libraries.rst).

## Which one should I use?

| If you need | Use |
|---|---|
| the notes, or the tokens, of many MIDI files as fast as possible | musicaiz |
| to write MIDI files as fast as possible | symusic |
| to train a tokenizer with BPE as fast as possible, or without more packages | musicaiz |
| to train a tokenizer with Unigram or WordPiece, other tokenizers, or attribute controls | MidiTok |
| the whole score: articulations, slurs, dynamics, MEI or Humdrum files | musicaiz or Partitura. musicaiz writes Humdrum too, and Partitura reads MuseScore files |
| the expression of performances that are aligned with their scores | musicaiz or Partitura. Partitura reads more formats of alignments |
| to download datasets ready for PyTorch or TensorFlow | MusPy (`musicaiz.load_dataset` downloads others and gives scores) |
| Roman numerals, or sections, phrases and motifs | musicaiz |
| a recorded MIDI file with bars, to analyze it as a score | musicaiz |
| to compare generated music with real music, with confidence intervals | musicaiz |
| to draw the form and the harmony over the score | musicaiz |

## Functions

Checked in the installed packages: musicaiz 1.1.0, Partitura 1.9.1, symusic 0.6.0, MusPy 0.5.0 and MidiTok 3.1.1.
Tell us if something is missing.

| | musicaiz | Partitura | symusic | MusPy | MidiTok |
|---|---|---|---|---|---|
| Read MIDI | yes | yes | yes | yes | yes, with symusic |
| Read MusicXML | yes | yes | no | yes | no |
| Read other formats | MEI, Humdrum, Match, ABC (with symusic) | MEI, Humdrum, Match, MuseScore and others | ABC | ABC, MuseScore | ABC (with symusic) |
| Write | MIDI, MusicXML, MEI, Humdrum, Match, ABC, WAV | MIDI, MusicXML, MEI, Match, WAV | MIDI, ABC, WAV | MIDI, MusicXML, WAV, JSON, YAML | MIDI, ABC (with symusic) |
| Pedals, controls and pitch bends | yes | yes | yes | no | yes |
| Grace notes | yes | yes | no | no | no |
| Articulations, slurs, dynamics | yes | yes | no | no | no |
| Unfold the repeats | yes | yes | no | yes | no |
| Notes as numpy arrays | yes | yes | yes | yes | no |
| Synthesis | simple waves and soundfonts | simple waves and soundfonts | soundfonts | soundfonts | no |
| Key | yes, also local keys | yes, one per piece | no | no | no |
| Roman numerals and cadences | yes | no | no | no | no |
| Sections, phrases and motifs | yes | no | no | no | no |
| Separate the voices | yes | yes | no | no | no |
| Difficulty of each instrument | yes | no | no | no | no |
| Motifs that come back | yes | no | no | no | no |
| Subject and countersubjects of a fugue | yes | no | no | no | no |
| Main melody | yes | no | no | no | no |
| Beats of a performance | yes, with the bars, and writes it as a score | yes, and the tempo | no | no | no |
| Spelling, tension, expressive performance | yes | yes | no | no | no |
| Tokenizers | 8 | through MidiTok | no | 4 representations | 10 |
| Train a tokenizer | BPE | no | no | no | BPE, Unigram, WordPiece |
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
| **musicaiz**, `load` | **0.36** | **0.17** |
| **musicaiz**, `read_notes`: only the notes, in numpy arrays | **0.28** | **0.18** |
| symusic, `Score` | 0.46 | 0.22 |
| symusic, `Score` and numpy arrays | 0.51 | 0.29 |
| musicaiz, `load` and use its notes: also bars, beats and names | 36.5 | 18.4 |
| pretty_midi | 80.7 | 33.0 |
| MusPy | 90.4 | 34.7 |
| Partitura, `load_performance_midi` | 155.6 | 73.2 |

The first four are so short that they are the median of 54 runs (`--rounds 9 --runs 6`).

| Reading a MusicXML file | OpenScore Lieder |
|---|---|
| **MusPy** | **13.1** |
| musicaiz, `load` | 20.3 |
| Partitura | 126.5 |
| music21 | 180.4 |

| Reading a MIDI file and writing its tokens, as numbers | MAESTRO, musicaiz | MidiTok | Lakh, musicaiz | MidiTok |
|---|---|---|---|---|
| REMI | **1.99** | 25.5 | **1.34** | 18.7 |
| MMM | **2.55** | 38.1 | **1.76** | 28.5 |
| CPWord | **6.70** | 87.7 | **3.37** | 60.4 |
| Octuple | **4.24** | 9.37 | **2.85** | 15.7 |
| Music Transformer, which is `MIDILike` in MidiTok | **3.50** | 36.9 | **1.49** | 26.2 |
| BEAT | **2.87** | 62.9 | **2.49** | 82.1 |
| Anticipatory Music Transformer | 3.54 | | 1.60 | |
| Agogic | 2.64 | | 2.01 | |

| Reading a MIDI file and analyzing it, with musicaiz | MAESTRO | Lakh |
|---|---|---|
| key | 39.5 | 18.7 |
| sections, phrases and motifs | 139.3 | 45.3 |

- **To read a file, musicaiz is 1.3 times faster than symusic**, and 1.6 to 1.8 times to get only the notes in numpy arrays. Both do it in C or C++.
- **They read the same things**: notes, tempos, signatures, pedals, controls, pitch bends, lyrics and markers.
  [Files](validation.md) compares what they find.
- **`load` makes the notes, bars and beats the first time that you use them.** They are objects of Python, and that is most of the time:
  37 and 18 ms. If you only need the numbers of the notes, use `read_notes`.
- **The tokens are faster than with MidiTok**: Octuple 2 to 5 times, and the others 10 to 33 times. They are the same methods but not the same tokens,
  since each library has its own options. The numbers of MidiTok are the ones of a vocabulary, which it can also train. As text, without
  making the numbers, REMI takes 0.84 and 0.47 ms.
- **To train a vocabulary of 10,000 tokens** for REMI with velocities, musicaiz takes 9 s with the 962 files of MAESTRO, and MidiTok 73 s.
  With 2,000 files of Lakh it takes 14 s, and MidiTok 141 s. musicaiz reads the files with 4 processes and MidiTok with one, and their first tokens are not the
  same. With the same tokens, musicaiz learns exactly the same vocabulary as the BPE of Hugging Face, which is the one that MidiTok uses:
  it was the same in 12 of 12 trainings. `scripts/check_training.py` checks it.
- The tokenizers are not this fast when the piece has already been used or changed, or is not a MIDI file.
- `load_many` of musicaiz reads 4,166 files of MAESTRO and 5,910 of Lakh per second with 4 processes.
- All of this needs the extension in C, which comes with the packages of PyPI. [Without it](install.rst) the results are the same,
  in the times that musicaiz had before: 10 and 6 ms to read the notes.
- The times of MusicXML were measured before version 1.1.0, which reads more things of each score and takes about 10% longer.

The version in C and the one in Python give the same notes in the 7,420 files of [Files](validation.md), also after cutting them or changing some of
their bytes. They give the same tokens in 2,959 files (700 of Lakh, 200 of MAESTRO, Groove and POP909) with 19 configurations of the 8
tokenizers. `scripts/check_fast.py` checks it.

| Library | Version | Import | Installed, with what it needs |
|---|---|---|---|
| musicaiz | 0.5.0 | **0.02 s** | **55 MB** |
| symusic | 0.6.0 | 0.08 s | 59 MB |
| pretty_midi | 0.2.11.post0 | 0.10 s | 60 MB |
| music21 | 10.5.3 | 0.27 s | 225 MB |
| MidiTok | 3.1.1 | 0.29 s | 89 MB |
| MusPy | 0.5.0 | 1.37 s | 347 MB |
| Partitura | 1.9.1 | 1.55 s | 183 MB |
