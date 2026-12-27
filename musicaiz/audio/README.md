# Recordings

From a sound to a score that the rest of musicaiz can analyze.

## Use

````python
import musicaiz

score = musicaiz.transcribe("recording.wav")                  # any instrument with pitch
score = musicaiz.transcribe("recording.wav", model="piano")   # a piano alone: much better
score = musicaiz.transcribe("song.mp3", model="multi")        # a group or a song, with a track for each instrument

score.harmony()
score.save("recording.musicxml")
````

Instead of a file, it can be the direct link to one, that starts with `https://` (new in version 1.1.1). The first one only needs numpy. MP3, FLAC and OGG files need `pip install "musicaiz[audio]"`, and the other two models
`pip install "musicaiz[piano]"` or `"musicaiz[multi]"`, which bring onnxruntime and not PyTorch. It is new in version 0.8.0.

The models are of other authors, and they are the ones that find the notes: [Basic Pitch](https://github.com/spotify/basic-pitch)
of Spotify, [Transkun](https://github.com/Yujia-Yan/Transkun) for the piano, and [YourMT3+](https://github.com/mimbres/YourMT3) for several instruments.
They are downloaded the first time, 0.1 MB, 59 MB and 190 MB, and the recording never leaves your computer.

[Analyze a recording](https://carlosholivan.github.io/musicaiz/guide/recordings.html) is the guide, with the rest of the options.

## How it works

### `transcribe()`

1. **The sound** is read and changed to the samples per second of the model.
2. **A network gives the notes.**
   - *Basic Pitch* ([Bittner et al., 2022](https://arxiv.org/abs/2203.09893)) looks at a constant-Q transform with its harmonics on top of each other.
     It gives the probability that each pitch sounds and starts in each moment, with only 17,000 weights. A search joins them in notes.
     Here it runs with numpy.
   - *Transkun* ([Yan and Duan, 2024](https://arxiv.org/abs/2404.09466)) is a transformer that gives a score to every possible note, with its start and its end.
     Dynamic programming chooses the best ones. It also finds the pedals and the strength.
   - *YourMT3+* ([Chang et al., 2024](https://arxiv.org/abs/2407.04822)) is a transformer that reads 2 seconds each time and writes tokens, as a language
     model: the time, the instrument, if the note starts or ends, and the pitch. It writes 13 lists at once, one for each family of instruments.
     We join the notes that go on from one segment to the next.
3. **[`align()`](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/rhythm/README.md#detect_beats-and-align)** finds the beats and the bars from the notes, and writes each note in its place.
4. **The key signature** is the one of `key()`, so the black keys have the names of a score.

None of the networks was trained by us. Our versions give the same notes as the originals: 8,750 of 8,751 in five pieces of URMP and two of
MAESTRO with Basic Pitch, and all the 1,299 of a minute of piano with Transkun. With YourMT3+ they are almost the same: in four recordings, 3,717 of the
3,794 notes of the original (98%) have the same pitch and instrument and start less than 50 ms away. Most of the others are in a song with 11 instruments.

## Accuracy

### Notes of a recording

Precision, recall and F1 of the notes. A note is right if its pitch is the same and its start is less than 50 ms away:

| Recordings | Model | Precision | Recall | F1 |
|---|---|---|---|---|
| Piano, 25 performances of the test of MAESTRO | `piano` | .999 | .978 | **.988** |
| The same | `basic-pitch` | .783 | .720 | .739 |
| 44 groups of 2 to 5 instruments (URMP) | `basic-pitch` | .666 | .688 | .668 |
| - only the 11 duets | `basic-pitch` | .742 | .788 | .752 |
| - only the 7 quintets | `basic-pitch` | .502 | .590 | .538 |

Neither of these models learned from these recordings, but both learned from others of MAESTRO, with the same kind of piano and room. In your own
recordings of a piano, with a telephone for example, the result can be worse.

### Analysis of a recording

How much of the time the harmony is the same as in the score, for the same 25 performances. The first row starts from the real notes, that the piano
recorded while it was played, so it is the best that a transcription can do:

| The notes come from | Chord and key | Chord | Key | F1 of the beats |
|---|---|---|---|---|
| the piano itself | .657 | .727 | .862 | .672 |
| the sound, `piano` | .657 | .727 | .863 | .686 |
| the sound, `basic-pitch` | .560 | .626 | .840 | .604 |

- **With the model of the piano, starting from the sound loses nothing**: the analysis is as good as with the notes that the piano recorded.
  What is left to win is in finding the beats and the bars.
- **With `basic-pitch`, the key resists and the chords get worse**, 10 points.

In the 44 groups of URMP there are no beats to compare with the score, so we compare the harmony with the one of the real notes: the chord and the key are the
same 75.9% of the time, the chord 80.2% and the key 93.7%.

These numbers compare musicaiz with itself. How much its harmony is right with a perfect score is in
[harmony](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/harmony/README.md#accuracy).

The first 120 seconds of each performance are used. They come from 21 recordings of 7 composers, that we chose before measuring:
[the list](https://github.com/carlosholivan/musicaiz/blob/main/benchmarks/transcription/maestro.txt). `python scripts/check_transcription.py` repeats everything.

### Several instruments

`multi` learned from some songs of Slakh and some groups of URMP, so it is measured only with the ones that its authors kept to test it: 26 songs
([the list](https://github.com/carlosholivan/musicaiz/blob/main/benchmarks/transcription/slakh.txt), the first 60 seconds), and 9 groups of 2 to 5 instruments.

| F1 of the notes | `basic-pitch` | `multi` | `multi`, and the instrument has to be right |
|---|---|---|---|
| 26 songs of Slakh, without the drums | .416 | **.793** | .784 the family |
| - the drums, in the 22 that have them | not written | **.861** | |
| 9 groups of URMP | .613 | **.781** | .771 the family, .683 the instrument |

The families are the ones of General MIDI, as strings or brass. And how much of the time the harmony is the same as with the real MIDI file and its bars, in the songs
of Slakh:

| The notes come from | Chord and key | Chord | Key | F1 of the beats |
|---|---|---|---|---|
| the MIDI file, without its bars | .733 | .846 | .851 | .679 |
| the sound, `multi` | **.614** | .717 | .798 | .660 |
| the sound, `basic-pitch` | .523 | .676 | .739 | .540 |

In the 9 groups of URMP the harmony does not improve in a clear way: the chord and the key are the same as with the real notes 74.6% of the time with `multi` and 73.8% with
`basic-pitch`.

### Where it fails

- **The written rhythm needs to be corrected by hand.** The notes start a little before or after the beat, and in some places the score has short notes
  and ties that nobody would write. It is useful to analyze, not to print.
- **`basic-pitch` adds notes that are harmonics**, mostly an octave above.
- **Only `multi` says who plays each note, and only `multi` writes the drums.** With the others, all the notes are in one instrument.
- **`multi` confuses similar instruments**, as a viola with a violin, and sometimes it adds one that nobody plays, with a few notes. Two violins are in
  the same track. All the notes have the same strength, because it does not say it.
- **Real songs are harder than the ones of the table.** Slakh is made with synthesizers. With the real recordings of RWC Pop, YourMT3+ gets an F1 of
  .361 for the notes, and .191 with the instrument, in the measures of [other authors](https://arxiv.org/abs/2607.08168). We have not measured singers.
- **`piano` is only for a piano alone.** With other instruments it writes them as if they were a piano.

### Speed

A minute of sound takes 3 seconds with `basic-pitch`, 28 seconds with `piano` and between 12 and 38 with `multi`, depending on how many notes there are, in a machine
with 4 cores and without GPU. `multi` needs 2 GB of memory.

## License of the models

| Model | License of its weights | It learned from |
|---|---|---|
| Basic Pitch | [Apache 2.0](https://github.com/carlosholivan/musicaiz/blob/main/third_party_weights/README.md), Copyright 2022 Spotify AB | GuitarSet, iKala, MAESTRO, MedleyDB and Slakh |
| Transkun | [MIT](https://github.com/Yujia-Yan/Transkun), Copyright 2021 Yujia Yan | MAESTRO |
| YourMT3+ | [Apache 2.0](https://huggingface.co/mimbres/YourMT3), of Sungkyun Chang and others | MAESTRO, Slakh, MusicNet, URMP, GuitarSet, MIR-ST500, ENST-Drums, E-GMD, CMedia and IDMT-SMT-Bass |

The three licenses allow the commercial use of the weights. But MAESTRO is [CC BY-NC-SA 4.0](https://magenta.tensorflow.org/datasets/maestro), which does not allow the commercial use
of the recordings, and some of the others of YourMT3+ are only for research. Whether that reaches a model that learned from them is not clear, so if you have a product, ask a lawyer. That is why these
weights are not in the package, where every model learned only from music that can be used commercially.

The network of YourMT3+ comes from [a copy in ONNX format](https://huggingface.co/ONLY4DarkKnight/YourMT3-plus-onnx) that its authors did not make. musicaiz checks that it is always
the same file. The code that reads its tokens is ours.

[MuScriptor](https://arxiv.org/abs/2607.08168) (2026) is better with real pop songs, but its weights are CC BY-NC 4.0, and it needs PyTorch and
an account of Hugging Face. You can load the MIDI file that it writes, or the one of any other model, with `musicaiz.load("output.mid")`.

## Cite

| If you use | Please cite |
|---|---|
| `transcribe()` | Bittner, R. M., Bosch, J. J., Rubinstein, D., Meseguer-Brocal, G., & Ewert, S. (2022). [A lightweight instrument-agnostic model for polyphonic note transcription and multipitch estimation](https://arxiv.org/abs/2203.09893). *ICASSP*. |
| `transcribe(model="piano")` | Yan, Y., & Duan, Z. (2024). [Scoring time intervals using non-hierarchical transformer for automatic piano transcription](https://arxiv.org/abs/2404.09466). *ISMIR*. And Yan, Y., Cwitkowitz, F., & Duan, Z. (2021). [Skipping the frame-level: Event-based piano transcription with neural semi-CRFs](https://openreview.net/forum?id=DGA8XbJ8FVd). *NeurIPS*. |
| `transcribe(model="multi")` | Chang, S., Benetos, E., Kirchhoff, H., & Dixon, S. (2024). [YourMT3+: Multi-instrument music transcription with enhanced transformer architectures and cross-dataset stem augmentation](https://arxiv.org/abs/2407.04822). *MLSP*. |
| The bars, which are on by default | the papers of [`align()`](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/rhythm/README.md#cite) |

Back to the [main page](https://github.com/carlosholivan/musicaiz/blob/main/README.md). All the papers are in [CITING.md](https://github.com/carlosholivan/musicaiz/blob/main/CITING.md), and how to repeat each number in [scripts](https://github.com/carlosholivan/musicaiz/blob/main/scripts/README.md).
