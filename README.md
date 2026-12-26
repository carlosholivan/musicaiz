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

[Documentation](https://carlosholivan.github.io/musicaiz) · [Features](#features) · [Install](#install) · [How to use it](#how-to-use-it) · [How it works](#how-the-new-functions-work) · [Evaluate your model](#evaluate-generated-music) · [Accuracy](#accuracy) · [Other libraries](#compared-with-other-libraries) · [Reproduce](#reproduce-the-numbers) · [License](#license) · [Citing](#citing)

## Features

| Feature | What it does | Checked with |
|---|---|---|
| **Load** | MIDI, MusicXML (`.musicxml`, `.xml`, `.mxl`) and ABC with one function | 7,420 MIDI files and 2,547 MusicXML scores of nine collections, against two other libraries each. See [Files](#files) |
| **Save** | MIDI, MusicXML, ABC and the sound in WAV | the files are read back in the tests |
| **Scale** | thousands of files in parallel, damaged ones are reported | 3,600 to 5,700 files per second with 4 processes, reading the notes. See [Speed](#compared-with-other-libraries) |
| **Segment** | sections, phrases and motifs, with nothing to adjust in each piece | 32 Beethoven movements, 177 Bach chorales and, without adjusting anything, 8,582 other pieces. See where it works and where it does not in [Segments in other music](#segments-in-other-music) |
| **Analyze** | key, local keys, Roman numerals and cadences | 16 Beethoven movements and 245 from Corelli to Bartók, see [Accuracy](#accuracy) |
| **Voices and melody** | the notes of each voice, and the ones of the main melody | fugues, quartets and songs that the models have not seen, see [Accuracy](#accuracy) |
| **Fugues** | subject, real or tonal answers, countersubjects, inversions, strettos and episodes | the 24 fugues of the Well-Tempered Clavier, book I, against the analysis of musicologists. See [Accuracy](#accuracy) |
| **Motifs** | the motifs of a piece, and each time that they come back: transposed, varied or inverted | 32 movements of Beethoven with 4,944 occurrences annotated by musicians. See [Accuracy](#accuracy) |
| **Difficulty** | how difficult each instrument is to play, from 0 to 100, and what makes it difficult | 5,909 pieces for piano of other composers than the ones of the training. See [Accuracy](#accuracy) |
| **Performances** | the real beats and bars of a recorded MIDI file, and its notes in their place | 431 piano performances and 33 pop songs, see [Accuracy](#accuracy) |
| **Datasets** | MAESTRO, Lakh, POP909 and 8 more, downloaded and read in one line | MAESTRO, POP909, ASAP, Groove, JSB Chorales and Nottingham were downloaded and read without errors. Also Lakh, where 8 files of 1,500 are damaged |
| **Plot** | pianoroll and score in HTML, PNG and SVG, with segments and chords | drawn in the tests |
| **Tokenize** | REMI, MMM, CPWord, Octuple, Music Transformer, Anticipatory Music Transformer, BEAT and Agogic, or any tokenizer of miditok | the versions in C and in Python give the same tokens in 2,959 files, and the ones of the Anticipatory Music Transformer were checked with its published model |
| **Connect** | from and to symusic, muspy, pretty_midi, music21 and miditok | same notes after going and coming back in 599 pieces: all with symusic and pretty_midi, 598 with muspy and 590 with music21 |
| **Evaluate** | generated music against a reference, with a table for the paper | 20 metrics, each one measured with nine kinds of errors. See [Evaluate generated music](#evaluate-generated-music) |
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
score.tokenize("remi")         # or "mmm", "cpword", "octuple", "music_transformer", "anticipation", "beat", "agogic"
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

Local keys, Roman numerals and cadences:

````python
for chord in score.harmony():
    print(chord.bar, chord.key, chord.numeral)  # 0 F minor i, 3 F minor V65...

score.cadences()                # the one that closes each phrase
score.harmony("noncommercial")  # more accurate, but its weights cannot be used commercially
score.harmony("rules")          # the method of the versions before, without any training
````

A small neural network, written with numpy, gives the probability of each key, chord and bass note, and the Viterbi
algorithm finds the best sequence for the whole piece. The network learns several related tasks at once, as in
[Micchi et al. (2020)](https://doi.org/10.5334/tismir.45) and
[AugmentedNet (Nápoles López et al., 2021)](https://zenodo.org/records/5624533), and its layers treat
the 12 transpositions in the same way, so it has only 140,000 weights. It was trained only with analyses whose license
allows any use. `noncommercial` also learned from others that forbid the commercial use, and it is downloaded the first time.
[How it works](#harmony) explains it step by step.

### Voices and melody

````python
soprano, alto, *others = score.voices()  # from the highest one, with one note at a time in each
score.melody()                           # the notes that you would sing
````

They do not look at the tracks, so they work when all the notes are in the same one. The voices are chains of links
between notes, as in [Karystinaios et al. (2023)](https://arxiv.org/abs/2304.14848), and the melody comes from a
convolutional network, as in [Simonetta et al. (2019)](https://arxiv.org/abs/1906.10547). See [how it works](#voices).

### Fugues

````python
fugue = musicaiz.load("fugue.mid").fugue()

fugue.subject                       # its notes
for entry in fugue.entries:         # the subject and its answers
    print(entry.form, entry.start_bar + 1, entry.voice, entry.interval)

fugue.countersubjects, fugue.transformed, fugue.strettos, fugue.episodes, fugue.tonal_answer
score.plot("fugue.png", fugue=True, segments=False, harmony=False)
````

![Bach, fugue in C minor, BWV 847](https://raw.githubusercontent.com/carlosholivan/musicaiz/main/docs/images/guide/fugue_bwv847.png)

The subject is what the voices repeat when they enter, as in
[Giraud et al. (2015)](https://doi.org/10.1162/COMJ_a_00300). If the end that it finds is not the one that you hear, give the
number of notes: `score.fugue(subject_notes=12)`. See [how it works](#fugue).

### Motifs that come back

`segment()` says where each motif starts and ends. `motifs()` says which ones are the same:

````python
for motif in score.motifs():        # the first one explains more of the piece
    print(motif.name, len(motif), "times")
    for place in motif.occurrences:
        print(place.form, place.start_bar + 1, place.interval)  # same, transposed or varied
    motif.inverted                  # the ones that are upside down

score.plot("motifs.png", motifs=2, segments=False, harmony=False)
````

![The two first motifs of the minuet in G](https://raw.githubusercontent.com/carlosholivan/musicaiz/main/docs/images/guide/motifs_minuet.png)

A motif is a melody that explains many notes of the piece with a few, which is the idea of
[Meredith et al. (2002)](https://doi.org/10.1076/jnmr.31.4.321.14162). See [how it works](#motifs).

### Difficulty

````python
difficulty = score.difficulty()
difficulty.score, difficulty.level       # (25.0, "beginner"), of the hardest instrument

for part in difficulty.parts:            # each instrument
    print(part.name, part.score, part.level, part.causes)
````

`causes` says how many points come from the speed, the movement, the chords, the two hands, the rhythm, the keys and the range. They
add up to the score. That each thing adds its part and can be read is the idea of
[Ramoneda et al. (2024)](https://arxiv.org/abs/2408.00473). See [how it works](#difficulty-1).

### Recorded performances

The bars of a MIDI file that somebody played are usually wrong. `align` finds the real ones and puts each note in its
place, so the segments and the harmony work as with a score:

````python
score = musicaiz.load("recording.mid").align()
score.save("recording.musicxml")

musicaiz.load("recording.mid").detect_beats().times  # only the beats, in seconds
````

The beats come from a temporal convolutional network, as in
[Davies and Böck (2019)](https://doi.org/10.23919/EUSIPCO.2019.8902578), on the notes instead of the audio, as in
[Liu et al. (2022)](https://zenodo.org/records/7316682). See [how it works](#detect_beats-and-align).

### Known datasets

````python
maestro = musicaiz.load_dataset("maestro")  # downloads it the first time
for path, score in musicaiz.load_many(maestro.split("test"), func=musicaiz.load):
    ...
print(maestro.license, maestro.citation)
````

Also `lakh`, `pop909`, `aria`, `asap`, `groove`, `jsb`, `nottingham` and
[others](https://carlosholivan.github.io/musicaiz/datasets.html). Each one keeps its own license.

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

They keep the notes, the instruments, the tempos and the time and key signatures, and with symusic, pretty_midi and muspy also
the pedals, control changes, pitch bends, lyrics and markers. Annotations and grace notes are lost, and with music21 also the others. A
`LossyConversionWarning` tells which ones the piece had. Pickup bars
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

## How the new functions work

These functions are new in version 0.5.0. Before it, `harmony()` only had rules. This section says what each one does with the
notes, what it learned from and what we chose ourselves. All of them follow the same plan:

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
| `detect_beats()` | 11 convolutional layers over time | 75,000 | about 1,700 scores and 371 pop songs | dynamic programming over tempo and metre |

No network that writes music or text takes part, and nothing is sent to the internet. The same piece always gives the same
result.

### `harmony()`

1. **The piece is cut in frames of an eighth note.** For each frame and each of the 12 pitch classes there are 10 numbers: how
   long it sounds, if it sounds in the low register, if a note starts, if it is the lowest or the highest note, how full the
   texture is, and where the beats, the bars and the middle of the bars are.
2. **The network looks at the circle of 12 pitch classes.** Its filters use the interval between two classes and not
   their names, so a piece in C major and the same one in F# major get the same analysis, without learning
   from copies in all the keys. The layers look further and further away, up to 189 frames at each side.
3. **It answers four questions at once**: the chord, the bass note, the complete Roman numeral with its key, and if the chord
   changes here. Learning related tasks together is the idea of [Micchi et al. (2020)](https://doi.org/10.5334/tismir.45)
   and [AugmentedNet](https://zenodo.org/records/5624533). To learn, it was also given pieces without the metre or without some notes,
   so that it can read worse files.
4. **The Viterbi algorithm chooses the whole sequence of keys and chords.** It adds how often each chord follows another one in
   the training pieces, a cost for each change of key, larger between distant keys, and the probability of a change of
   chord. The inversion is the most probable bass note while the chord lasts.

It learned from [When in Rome](https://doi.org/10.5334/tismir.165), TAVERN, BPS-FH without its even sonatas, the quartets op. 20 of
Haydn and the chorales of Bach. The circular filters, the frames and the costs are ours, so this is not a copy of any of those papers.

`cadences()` has no network: it looks at the last two bars of each phrase of `segment()` and names the cadence with the last two
chords of `harmony()`.

**The non-commercial weights.** `harmony("noncommercial")` is the same network and the same search. Only the training
changes: it also has the analyses of the Annotated Beethoven Corpus and 1,031 pieces of the Distant Listening Corpus, 1,556
pieces in total. That takes the accuracy from 48.5% to 58.4% in the [245 movements of the test](https://carlosholivan.github.io/musicaiz/accuracy.html).
Those analyses forbid the commercial use, so these weights are not in the package. They are downloaded the first time from
[this folder](https://github.com/carlosholivan/musicaiz/tree/main/noncommercial_weights), 0.3 MB, with a warning, and
their license is [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

### `voices()`

1. The notes are read in order. When some notes start together, each one can continue any voice that is free, or start a new one.
2. **A network with 22 numbers for each possible link says how good it is**: the distance in pitch to the last note of the voice and to
   its average, the silence or the overlap between them, how many voices it would cross, if there is a closer
   candidate, and how many voices are sounding. Another one says if the note starts a voice.
3. **All the notes of the moment are assigned together**, with the best sum of probabilities (the Hungarian method), so two notes never go to
   the same voice.

A voice is a chain of links, as in [Karystinaios et al. (2023)](https://arxiv.org/abs/2304.14848). They use a graph neural network
that sees the whole piece, and it is more accurate. Ours decides from left to right and cannot correct a decision, but it only
needs numpy.

### `melody()`

1. The notes are sorted by their start, and from high to low. Each one has 16 numbers: its pitch and length, its place in the
   chord, if something sounds over it, the jump from the highest note before and to the next one, and how loud it is compared with the notes
   around it.
2. **The network reads the sequence of notes** and gives two probabilities: that the note is the melody, and that somebody is singing at
   that moment. The second one leaves the introductions and the interludes without melody.
3. In each moment the most probable note stays, if it is over one half. If the piece does not look like a song, the second
   probability is not used, because a piece for instruments has melody all the time.

It knows which note is the melody because in POP909 it has its own track, and in the songs of OpenScore it is the part of the
voice. The idea of learning it with a convolutional network is of
[Simonetta et al. (2019)](https://arxiv.org/abs/1906.10547). They read the pianoroll as an image, and we read the list of notes.

### `fugue()`

It is new in version 0.7.0. It has no model, only rules with a few numbers.

1. **The voices** are the tracks if each one has a voice, and if not, the ones of `voices()`.
2. **To compare a melody with a place of the piece**, each note is looked for in its exact moment, in any of the 73 transpositions. It counts 1 if the pitch is
   the same, 0.9 if it is one semitone away, which is a change of mode, and 0.4 if it is two, as in tonal answers. The mean is the likeness.
3. **The subject starts with the first voice.** To know where it ends, that voice is compared with the first entry of the other ones. It ends where they are not
   the same any more. Then all the entries are searched, and the end is corrected with them.
4. **The entries** are the places with a likeness of 0.84 or more, with most of the notes in one voice. The same is done with the subject upside down, twice as slow and twice
   as fast.
5. **A countersubject** is what other voice plays with one of the first answers, if it comes back with other entries: in two or more of them, and at least in a
   quarter of all.
6. An **episode** is a bar or more without the subject. In a **stretto** an entry starts before the previous one has ended.

[Giraud et al. (2015)](https://doi.org/10.1162/COMJ_a_00300) have the same goals, and they compare intervals and lengths with dynamic programming. This way of
comparing is ours.

### `motifs()`

It is new in version 0.7.0. It has no model either.

1. **Each track is divided in voices**, with the network of `voices()`.
2. **The melodies of 3 to 16 notes with the same rhythm are put together**, if they start in the same part of the beat. Two of them are the same motif if
   3 of each 4 intervals change by 2 semitones or less.
3. **Each motif has a value in bits.** A rare interval or rhythm has more information than a scale. The value is the information of all its occurrences, minus what it takes to
   write the motif once and to say where each occurrence is. It is higher if there are longer notes or silences around the motif than inside.
4. **The best one is chosen, its notes are taken out, and it starts again**, up to 10 motifs.
5. Each one is also searched in the places where the rhythm has more notes or the melody goes to other voice, with the comparison of `fugue()`. The same finds
   the inverted ones, in motifs of 6 notes or more.

To choose what compresses the piece and take it out is the idea of COSIATEC, one of the algorithms that come from
[Meredith et al. (2002)](https://doi.org/10.1076/jnmr.31.4.321.14162). They look for exact transpositions in all the notes. Ours looks at one voice each time, accepts changes,
and gives each note its information.

### `difficulty()`

It is new in version 0.7.0.

1. **The two hands of the piano are separated.** From all the ways to divide each chord in two, dynamic programming finds the ones where the
   hands move and open less in the whole piece. If each hand is in its own track, that is the division.
2. **Eleven measures describe the part**: attacks per second in the fast moments, semitones per second that the hand moves, notes in each attack, how much the hand opens,
   speed of the second hand, how often one hand plays without the other, variety of rhythms, notes off the beat, black keys, notes out of the scale, and range.
3. **Each measure goes from 0**, in an easy piece, **to its weight**, in a difficult one. The score is the sum, so there is always an explanation.
   The weights cannot be negative: nothing makes a piece easier by being faster or wider.
4. **The weights and the limits of the levels** come from 8,209 pieces for piano of [PDMX](https://arxiv.org/abs/2409.10831), in the public domain, with the level that they have in MuseScore.
5. **Other instruments** use the 8 measures that do not need a keyboard, and are compared with the most difficult that they can play. The range is measured
   over three octaves. The piece has the score of its hardest instrument.

The length of the piece and the number of different notes would give a better result with this data, but they do not make a passage more difficult, so we do not use them.
The idea of adding measures that can be read is of RubricNet, by [Ramoneda et al. (2024)](https://arxiv.org/abs/2408.00473). The measures, the weights, the hands and the
data are ours, and we did not use their model or their datasets.

### `detect_beats()` and `align()`

1. **Each second is cut in 50 frames**, and each frame says which notes start, their register, pitch class, length and
   strength, and how many are sounding. The bars and the tempo of the file are ignored.
2. **The network gives the probability of a beat and of a downbeat in each frame.** Each layer looks twice as far as the one before, as in
   [Davies and Böck (2019)](https://doi.org/10.23919/EUSIPCO.2019.8902578), so it sees more than a minute at each side.
3. **Dynamic programming finds the sequence of beats**, with bars of 2, 3 or 4 beats and between 25 and 300 beats per
   minute. Changing the tempo or the metre has a cost. It is the idea of the bar pointer model of Krebs et al. (2015).
4. **`align()` divides each beat** in 1, 2, 3, 4, 6 or 8 parts. It balances how far the notes have to move and how
   simple the division is, as in [Cemgil et al. (2000)](https://doi.org/10.1162/014892600559218). Then it writes the notes in
   their place, with a change of tempo in each beat, so the piece sounds almost the same.

There are few performances with their beats that can be used commercially. So **we perform scores with a program**: in each step of
the training it takes a score, whose beats are known, and plays it with a tempo that moves, ritardandos, chords
that are not together, ornaments and different strength. The real performances of ASAP only measure the result.

### `load_dataset()`

It has no model. It is a list with the address, the license, the paper and the official splits of each dataset. The file is
downloaded from the place where its authors published it, checked, and unpacked in a folder of your computer
(`MUSICAIZ_CACHE` changes it). If the download is cut, it continues where it was. musicaiz does not copy or publish any
dataset.

### Train them again

Each script says at the top which repositories it needs. Without `--write` it only measures:

````
python scripts/train_harmony.py path/to/dilemmadata path/to/When-in-Rome --write
python scripts/train_voices.py path/to/the/corpora --write
python scripts/train_melody.py path/to/Lieder --write
python scripts/train_beats.py path/to/the/corpora --write
````

The papers of each method and of the music that trained it are in [Citing](https://carlosholivan.github.io/musicaiz/citing.html).

## Evaluate generated music

Since version 0.4.0, compare the music of your model with real music:

````python
report = musicaiz.evaluate("generated/", "reference/", metrics="all", label="My model")
print(report.summary())      # each metric with its confidence interval, and the result of real music
print(report.to_latex())     # the table for the paper
report.save("my_model.json")
````

Or `musicaiz evaluate generated/ reference/` in the terminal. Each piece is described with 20 metrics. For every one except the
copies, the distances inside each set and between both sets are compared with the overlapped area (OA, 1 is alike) and the
Kullback-Leibler divergence (KLD, 0 is alike). Real music against itself does not get 1, so the report also gives what it gets.
The formulas belong to a protocol, `mz-1`, that never changes, so the results of different papers can be compared.

| Metric | What it calculates | What it notices best |
|---|---|---|
| `pitch_count` | number of different pitches | wrong notes far away, change of key |
| `pitch_range` | highest pitch - lowest pitch | wrong notes far away |
| `pitch_class_histogram` | share of the time of each of the 12 pitch classes | wrong notes a semitone away |
| `pitch_class_transitions` | share of the consecutive notes that go from one class to another, 12 x 12 | wrong notes |
| `pitch_interval` | mean of \|p(i+1) - p(i)\| in each track | leaps of melodies |
| `pitch_entropy_1`, `pitch_entropy_4` | mean of -Σ h·log₂ h of the pitch classes in 1 bar, and in 4 | wrong notes |
| `scale_consistency` | largest share of the notes inside one major or minor scale | wrong notes, change of key |
| `note_count` | number of notes | empty bars, missing notes |
| `ioi` | mean time between consecutive starts | rhythm, empty bars |
| `note_length_histogram` | share of the notes with each of 12 lengths | rhythm |
| `note_length_transitions` | share of the consecutive notes that go from one length to another, 12 x 12 | rhythm |
| `groove_similarity` | mean, over the pairs of bars, of the share of 16ths where both have a start or neither has it | rhythm, if the notes are on the grid |
| `polyphony` | time of all the pitches / time with any sound | missing or shorter notes |
| `empty_bars` | bars without sound / bars | empty bars |
| `copied_notes` | share of the notes in fragments of 12 that are also in the reference, in any key | models that copy |
| `chord_degrees` | share of the time of each root, from the tonic of the local key | wrong notes a semitone away |
| `chord_transitions` | share of the consecutive chords that go from one of those roots to another | wrong notes, order of the bars in pop |
| `chords_per_bar` | chords / bars | little: empty bars |
| `motif_repetition` | mean likeness of each motif with the most similar one | repetition: the order of the bars, wrong notes and rhythm in pop |

To know what each one is worth, we damaged half of the pieces in nine ways and compared them with the other half, in 354
chorales of Bach and in 354 pop songs:

![OA that each metric loses with each kind of damage, in chorales and in pop songs](https://raw.githubusercontent.com/carlosholivan/musicaiz/main/docs/images/metrics_sensitivity.png)

- **No metric notices everything**, so look at the whole table and not at one number.
- **Weak points**: bars in another order are hardly noticed in chorales, and a model that gets stuck in a loop lowers no metric by
  more than .27. Listen to the pieces too.
- **Two pairs say almost the same**: the histograms and the transitions of pitch classes (Spearman correlation of .92-.93) and of note
  lengths (.90-.96). Do not count them twice.
- They say if two sets are alike, not if the music is good. They have not been compared with the opinion of listeners.

[The 20 metrics](https://carlosholivan.github.io/musicaiz/metrics.html) has the exact formulas, the OA with
each damage and all the correlations. The [guide](https://carlosholivan.github.io/musicaiz/guide/evaluate.html) explains how
to read a report, and this [notebook](https://github.com/carlosholivan/musicaiz/blob/main/examples/evaluate_your_model.ipynb)
evaluates three small models.

## Accuracy

Measured on [BPS-FH](https://github.com/Tsung-Ping/functional-harmony) (first movements of the 32 Beethoven piano
sonatas) with `python scripts/evaluate_bps_fh.py path/to/BPS_FH_Dataset`. The pieces are built from the note lists of the
dataset.

**Segments**, F1 of the boundaries. The start and the end of the piece are not counted, since any method finds them.
*Equal parts* divides each movement in segments of the same length. The model is measured with 8-fold cross-validation,
so always in movements that it was not trained with (`python scripts/train_segmentation.py path/to/BPS_FH_Dataset`):

| Level | Model, 1 beat | G-PELT, 1 beat | Equal parts, 1 beat | Model, 1 bar | G-PELT, 1 bar | Equal parts, 1 bar |
|---|---|---|---|---|---|---|
| Phrases | **.320** | .123 | .028 | **.396** | .226 | .088 |
| Motifs | **.454** | .275 | .162 | **.580** | .437 | .373 |
| Sections | **.209** | .000 | .021 | **.209** | .010 | .046 |

The sections are still missed more often than found, and the model gives about twice as many sections and phrases as the
annotators. In 177 chorales of Bach, whose phrases of about 2 bars are compared with the motifs, the model gets .910 and
.939, also with cross-validation, and finds 6.5 segments per chorale where there are 6.4.

This is not the evaluation protocol of the G-PELT paper, so these numbers cannot be compared with the published ones.

**Harmony**, accuracy over time in the 16 movements with an even number, which were not used to train the network or to adjust
the rules:

| | Key | Root | Triad | Quality | Inversion | All at once |
|---|---|---|---|---|---|---|
| `harmony()` | **84.8%** | **81.5%** | **80.4%** | **81.0%** | **75.4%** | **55.7%** |
| `harmony("rules")` | 81.9% | 80.0% | 78.9% | 76.1% | 73.2% | 53.7% |

The difference is larger in other music, see [Compared with a neural network](#compared-with-a-neural-network).

The segmentation model was trained with these sonatas and chorales, and the parameters of G-PELT and the harmony were
adjusted with these sonatas. The next section measures the segments in other styles. Expect worse results in MIDI files
that are not aligned with the bars.

### Voices, melody and beats

All of them are measured in music that they were not trained with. `python scripts/train_voices.py`, `train_melody.py` and
`train_beats.py` measure the models again, and train them with `--write`.

**Voices**, F1 of the links between consecutive notes of a voice. The other two columns are the ones published by
[Karystinaios et al. (2023)](https://arxiv.org/abs/2304.14848) for the same collections, although the editions and the
number of pieces can be different:

| Music | Pieces | `voices()` | HMM, McLeod and Steedman (2016) | Graph neural network, Karystinaios et al. (2023) |
|---|---|---|---|---|
| Fugues of Bach, book I | 24 | .964 | .964 | **.976** |
| Fugues of Bach, book II | 24 | .960 | .964 | **.972** |
| Inventions of Bach | 15 | .994 | .992 | **.997** |
| Sinfonias of Bach | 15 | .975 | .982 | **.985** |
| Quartets of Haydn | 210 | .841 | .781 | **.872** |

The graph neural network is the best one in all of them. The one of musicaiz has only 1,400 weights.

**Melody**, in songs where it has its own track. The *skyline* is the highest note of each moment:

| Music | Songs | `melody()`, F1 | Skyline, F1 | `melody()`, accuracy | Skyline, accuracy |
|---|---|---|---|---|---|
| Chinese pop (POP909) | 90 | **.785** | .514 | **91.2%** | 65.3% |
| Songs of Schubert, Schumann and Wolf | 101 | **.789** | .513 | **93.1%** | 72.3% |

In music only for instruments it has not been measured, because nobody has annotated where the melody is in the files that
we have.

**Fugues.** The reference is the analysis that [Giraud, Groult, Leguy and Levé](https://www.algomus.fr/fugues/bach/index.html) published of the 24 fugues
of the Well-Tempered Clavier, book I. The numbers of `fugue()` were chosen with the 12 fugues with an even BWV number, and **the other 12 were only used to
measure**. An entry is right if it starts at a quarter note or less from the one of the reference:

| Fugues | Voices | Entries, precision | Entries, recall | End of the subject | First countersubject, precision | Recall |
|---|---|---|---|---|---|---|
| 12 that were not used | in the score | .861 | .828 | 9 of 12 | .845 | .700 |
| 12 that were not used | all in one track | .827 | .790 | 9 of 12 | .780 | .657 |
| 12 of the design | in the score | .977 | .969 | 11 of 12 | .804 | .759 |

- **It fails in four subjects.** BWV 849 has three subjects, and only the first one, with 5 notes, is searched. In BWV 851 and 854 it takes some notes after the subject,
  and in 867 the end is also different. Musicologists do not always agree where a subject ends, so you can say it with `subject_notes`.
- **Inverted entries** in the 24 fugues: 26 of the 28 that it finds are in the reference, which has 39.
- Augmentations, strettos and episodes have not been measured. It has only been measured with Bach. `python scripts/validate_fugues.py` gives these numbers.

**Motifs.** In [BPS-Motif](https://archives.ismir.net/ismir2023/paper/000032.pdf) (Hsiao et al., 2023) musicians annotated the motifs of the first movements of the 32 piano sonatas of Beethoven.
The numbers of `motifs()` were chosen with the 16 sonatas with an even number, and **the other 16 were only used to measure**. These are the F1 of the
measures of MIREX: if each motif is found (establishment), how many of its occurrences are found (occurrence), and both with partial matches
(three layers):

| | Sonatas | Establishment | Occurrence | Three layers |
|---|---|---|---|---|
| `motifs()` | 16 that were not used | .532 | .360 | .210 |
| `motifs()` | all | .559 | **.346** | **.213** |
| Hsiao et al. (2023), published | all | **.673** | .200 | .165 |
| COSIATEC, published in the same paper | all | .286 | .155 | .074 |

- **It misses many motifs.** The method of that paper finds more of them. `motifs()` is better at finding all the places of each one, and it needs about 1 second for each movement.
- **There is no complete agreement about what a motif is**, so all the methods have low numbers. Use it to look for ideas, not as the final analysis.
- The inverted ones have not been measured. In pop, the first motifs are usually the ones of the accompaniment.
- `python scripts/validate_motifs.py` gives these numbers.

**Difficulty.** The composers of the test are not in the training. The levels are the three of MuseScore, and in the mean each one counts the same, because there are few
advanced pieces:

| | Pieces | Level right, mean of the three | Beginner | Intermediate | Advanced | Spearman |
|---|---|---|---|---|---|---|
| `difficulty()`, new composers | 5,909 | **83.5%** | 83.6% | 76.8% | 89.9% | **.800** |
| `difficulty()`, only the ones for two hands | 4,448 | 78.0% | 67.2% | 76.8% | 89.9% | .704 |
| Only the range | 5,909 | 75.5% | 82.3% | 49.2% | 95.0% | .744 |
| Only the speed | 5,909 | 54.7% | 54.9% | 26.0% | 83.2% | .261 |

MuseScore does not say how it gives its levels, so this is not the opinion of a teacher. A second check are collections whose order is known, found by their title in
PDMX. Some of the ones for piano were in the training, but no piece for violin was:

| Piano | Pieces | Median score | | Violin | Pieces | Median score |
|---|---|---|---|---|---|---|
| Beyer | 4 | 16 | | Wohlfahrt, op. 45 | 4 | 22 |
| Lemoine, op. 37 | 13 | 43 | | Kreutzer, 42 studies | 2 | 48 |
| Burgmüller, op. 100 | 3 | 51 | | Bach, sonatas and partitas | 10 | 58 |
| Czerny, op. 299 | 8 | 55 | | Paganini, caprices | 12 | 75 |
| Czerny, op. 740 | 6 | 69 | | | | |
| Chopin, studies | 20 | 73 | | | | |
| Liszt | 47 | 85 | | | | |

- **It only knows the notes and the tempo.** It does not see trills, grace notes, bows, fingerings or expression. The sixth caprice of Paganini, which is a study of
  tremolo, has 35 points. Slow and deep music can also be harder than its score.
- **In other instruments the levels have not been checked**, only the order of those collections. Use the score to compare parts for the same instrument.
- **A file with a whole book** has a higher score than each of its pieces, because it changes key and register.
- `python scripts/train_difficulty.py` gives these numbers.

**Beats and downbeats**, F1 with a tolerance of 70 ms:

| Music | Performances | Beats | Downbeats |
|---|---|---|---|
| Classical piano (ASAP) | 431 | .625 | .429 |
| Pop piano (POP909), if the annotations from the audio and the MIDI file agree | 33 | .899 | .749 |

- **In classical piano there are many mistakes.** Models trained with other pieces of ASAP find more beats, but fewer
  downbeats: .830 and .141 [Liu et al. (2022)](https://zenodo.org/records/7316682), and .781 and .278
  [Murgul and Heizmann (2025)](https://arxiv.org/abs/2507.00466), with the numbers that the second paper gives and other test
  pieces. musicaiz was not trained with ASAP because its license does not allow the commercial use.
- **`align()` helps, but it does not solve everything.** In 87 of those performances, the chord and the key are the ones of
  the score 53.6% of the time before `align()`, and 59.6% after it.

### Segments in other music

The default model of `segment()` as it comes, in music that it was not trained with. Nothing was adjusted with these pieces. F1 at 1
beat, with 95% confidence intervals over the pieces:

| Music | Pieces | Phrases | Motifs | Equal parts, the best of 8 |
|---|---|---|---|---|
| Classical, 18th century | 58 | .490 (.444-.536) | **.503** | .281 |
| Romantic and 20th century | 62 | **.475** (.414-.538) | .401 | .333 |
| Baroque | 123 | .324 (.286-.362) | **.414** | .341 |
| Chinese pop (POP909) | 834 | **.488** (.473-.502) | .438 | .361 |
| Folk songs with one voice (Essen) | 7,505 | .120 (.116-.124) | .687 (.681-.692) | **.766** |

All the columns are compared with the annotated phrases. In folk songs they have about 2 bars, so the level that fits them is the one
of the motifs. *Equal parts* cuts every 2, 4, 8 or 16 bars, and the best choice of each row is shown, so it knows
more than musicaiz.

- **It works** in classical and romantic music for keyboard, and in pop.
- **With a tolerance of 1 bar it wins less**: classical .572 against .516, romantic .528 against .455, pop .628 against .602, but Baroque
  .382 against .590.
- **It has no clear advantage in Baroque music**, and with several instruments it is worse: in the 80 movements of the first three rows that
  are not only for keyboard the phrases get .273 and equal parts .322.
- **In folk songs, cutting every 2 bars is better than musicaiz.**
- **It is far from people.** In POP909 a second annotator gets .831 where musicaiz gets .488.

The first three rows are 243 movements of the [Distant Listening Corpus](https://doi.org/10.1038/s41597-025-04976-z), from 21 collections. The
results at 1 bar, by instrument and by country, and the pieces that were not used are in
[Validation](https://carlosholivan.github.io/musicaiz/validation.html). Jazz, music without bars and orchestral music have not been measured.

### Files

Files where musicaiz and another library read exactly the same notes:

| Files | Read | Same as | Same as | Notes that are equal, on average |
|---|---|---|---|---|
| 7,420 MIDI (Lakh, MAESTRO, Groove, POP909, ASAP) | 7,405 | symusic: 5,606 of 7,373 | pretty_midi: 6,503 of 7,353 | 99.5%, and 99.99% counting only starts and pitches |
| 2,547 MusicXML (OpenScore, ASAP, music21) | 2,547 | partitura: 2,317 of 2,542 | music21: 99 of 233 | 98.8% |

These numbers need an explanation, because **the other libraries do not agree with each other either**: symusic and pretty_midi do in 5,563 of 7,353
files, and partitura and music21 in 99 of 230.

- **MIDI**: almost every difference comes from notes of the same pitch that overlap. The format does not say which `note_off` ends
  each one, and pretty_midi leaves some of them out. The 15 files that musicaiz does not read are damaged, and the other two do
  not read them either.
- **MusicXML**: most of the different notes are in a few scores whose parts have bars of different length. The rest are ties, above all in
  two voices or from a grace note. Grace notes and repeats are not compared, because musicaiz does not read them.

[Validation](https://carlosholivan.github.io/musicaiz/validation.html) has the results of each collection.

This check also found four errors in how version 0.4.1 reads MusicXML: cue notes, two kinds of ties and rests longer than
their bar. They are corrected in version 0.5.0.

### Compare your system

Since version 0.4.0, `musicaiz.benchmarks` gives anybody the same pieces, folds and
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

| | musicaiz | musicaiz, `harmony("noncommercial")` | AnalysisGNN |
|---|---|---|---|
| Harmony, all at once (key without mode) | 48.5% | **58.4%** | 54.2% |
| Phrases, F1 at 1 bar | .464 | the same | .391 |
| Time per sonata, 4 CPU cores | **0.7 s** | the same | 1.1 s |
| Installed size | **55 MB** | the same | 7.4 GB |

**With the weights that anybody can use, AnalysisGNN is more accurate in harmony**: the difference is between 2.6 and 8.6 points (95% confidence interval,
resampling the collections). With `harmony("rules")`, the only method until version 0.4.1, musicaiz gets 42.8%. The root of the
chord is almost the same in both (78.8% and 79.8%), and AnalysisGNN is better above all in the inversions. In phrases the
interval includes zero, so neither is better.

**With the non-commercial weights, musicaiz is more accurate**: the difference is between 2.1 and 6.5 points. It is the fairer
comparison, because then both learned from other pieces of the same collections. AnalysisGNN is still better in the inversions
(81.9% and 78.4%). To repeat it, add `--method noncommercial`. These weights have seen the Beethoven sonatas of the table of
[Accuracy](#accuracy), so there is no number for them there.

Use AnalysisGNN if you need the best inversions and have scores with the spelling of the notes. Use musicaiz if you have MIDI
files, many pieces or no PyTorch. The times are the median of 16 sonatas for musicaiz and 18 for AnalysisGNN, and the size of
AnalysisGNN includes the GPU libraries of PyTorch.

## Compared with other libraries

musicaiz analyzes and evaluates music. Other libraries are better at other things, and it [converts from and to
them](#with-other-libraries):

| | musicaiz | [Partitura](https://github.com/CPJKU/partitura) | [symusic](https://github.com/Yikai-Liao/symusic) | [MusPy](https://github.com/salu133445/muspy) | [MidiTok](https://github.com/Natooz/MidiTok) |
|---|---|---|---|---|---|
| Best at | form, harmony, evaluation, speed | complete scores, performances | complete MIDI files | datasets, representations | tokens |
| Reads | MIDI, MusicXML, ABC | MIDI, MusicXML, MEI, Humdrum, Match, MuseScore | MIDI, ABC | MIDI, MusicXML, ABC, MuseScore | MIDI, ABC |
| Grace notes, articulations, slurs | no | **yes** | no | no | no |
| Unfolds the repeats | no | **yes** | no | **yes** | no |
| Key | piece and local keys | piece | no | no | no |
| Roman numerals, sections, phrases, motifs, melody | **yes** | no | no | no | no |
| Voices | yes | yes | no | no | no |
| Fugues, motifs that come back, difficulty | **yes** | no | no | no | no |
| Performances | beats and bars, and writes them as a score | beats and tempo | no | no | no |
| Tokenizers | 8 | with MidiTok | no | 4 representations | **10, and trains them** |
| Metrics | 20, and compares sets of pieces | no | no | 14 of each piece | no |
| License | AGPL-3.0 | Apache 2.0 | MIT | MIT | MIT |
| Pedals and controls | yes | yes | yes | no | yes |
| Read a MIDI file of Lakh | **0.17 ms**, 18 ms with bars and beats | 73 ms | 0.22 ms | 35 ms | |
| Read a MIDI file of MAESTRO | **0.36 ms**, 37 ms with bars and beats | 156 ms | 0.46 ms | 90 ms | |
| Read a MusicXML song | 20 ms | 126 ms | | **13 ms** | |
| Read and get REMI tokens, Lakh | **1.3 ms** | | | | 19 ms |
| Read and get REMI tokens, MAESTRO | **2.0 ms** | | | | 26 ms |
| Import | **0.02 s** | 1.6 s | 0.08 s | 1.4 s | 0.29 s |
| Installed, with what it needs | **55 MB** | 183 MB | 59 MB | 347 MB | 89 MB |

The speed is the time per file with one thread, in 50 files of each collection. **musicaiz reads a MIDI file 1.3 times faster than symusic,
with its pedals, controls and pitch bends, and writes its tokens faster than MidiTok: Octuple 2 to 5 times, and REMI, MMM, CPWord, BEAT and the
ones of the Music Transformer 10 to 33 times.** `load` makes the notes, bars and beats when you first use them, which is the longer time. pretty_midi needs
33 and 81 ms for the same MIDI files, and music21 180 ms for the songs.

[The complete comparison](https://carlosholivan.github.io/musicaiz/comparison.html) has more functions, more tasks and which one to
use for each thing.

## Reproduce the numbers

Every number of this page comes from a script of [scripts](https://github.com/carlosholivan/musicaiz/tree/main/scripts):

| Number | Script and arguments | Data | Time |
|---|---|---|---|
| Files, MIDI | `check_formats.py midi lakh=... maestro=... groove=... pop909=... asap=...` | Lakh (1 of 64), MAESTRO, Groove, POP909, ASAP | 2.5 min |
| Files, MusicXML | `check_formats.py musicxml asap=... lieder=... quartets=... music21=corpus --second 60` | ASAP, OpenScore, music21 | 10 min |
| Pedals, controls and lyrics | `check_events.py lakh maestro groove pop909 asap` | the same MIDI files | 1 min |
| Tokens of the Anticipatory Music Transformer | `check_anticipation.py pytorch_model.bin lakh maestro` | Lakh, MAESTRO and the [small model](https://huggingface.co/stanford-crfm/music-small-800k) | 2 min |
| Conversions | `check_converters.py lakh maestro lieder` | 200 files of each one | 3 min |
| Segments: G-PELT and equal parts. Harmony | `evaluate_bps_fh.py BPS_FH_Dataset` | BPS-FH | 40 s |
| Segments: model, sonatas and chorales | `train_segmentation.py BPS_FH_Dataset` | BPS-FH, music21 | 2.5 min |
| Segments in other music | `validate_segmentation.py --dlc ... --pop ... --essen ...` | DLC, POP909, Essen | 3 min |
| Comparison with AnalysisGNN | `compare_analysisgnn.py dilemmadata` | DLC | 2 min |
| Voices | `train_voices.py corpora` | fugues, inventions and quartets of Haydn in Humdrum | 3 min |
| Fugues | `validate_fugues.py fugues.html bach-wtc-fugues` | fugues in Humdrum, and the analysis of Algomus | 10 s |
| Motifs | `validate_motifs.py Beethoven_motif` | [BPS-Motif](https://github.com/Wiilly07/Beethoven_motif) | 25 s |
| Difficulty | `train_difficulty.py PDMX.tar.gz` | [PDMX](https://zenodo.org/records/15571083) | 45 s |
| Melody | `train_melody.py Lieder` | POP909, OpenScore Lieder | 2 min |
| Beats, and harmony after `align()` | `train_beats.py corpora` | ASAP, POP909 | 5 min |
| What each metric notices, chorales | `describe_metrics.py --save chorales.json` | music21 | 1.5 min |
| What each metric notices, pop | `describe_metrics.py POP909/*/???.mid --save pop909.json` | POP909 | 5 min |
| Speed and size | `benchmark_libraries.py --midi maestro lakh --musicxml lieder --files 50` | MAESTRO, Lakh, Lieder | 15 min |
| [Table of benchmarks](https://carlosholivan.github.io/musicaiz/benchmarks.html) | `benchmark_table.py` | BPS-FH, downloaded by the script | 5 s |

- **Hardware**: a virtual machine with 4 cores of an Intel Xeon and 15 GB of memory, without GPU, with Linux. The times are of this machine.
- **Versions**: Python 3.13.18, numpy 2.5.5, symusic 0.6.0, pretty_midi 0.2.11.post0, muspy 0.5.0, partitura 1.9.1, music21 10.5.3, miditok 3.1.1,
  scikit-learn 1.10.0 and musicaiz 0.5.0. The numbers of `fugue()`, `motifs()` and `difficulty()` are of version 0.7.0.
- **Runs**: accuracy, files and metrics are run once, because everything random has a fixed seed and gives the same result again. Speed is the median of
  6 runs, in 3 turns of each library, after one of each turn that is not counted.
- **Configuration**: the default parameters of every function. The model of the first table of [Accuracy](#accuracy) is the exception: it is
  trained again for each fold, without the pieces that it is measured with. *Equal parts* knows the best length for each dataset.

[Reproduce the numbers](https://carlosholivan.github.io/musicaiz/reproduce.html) also says where each dataset is, which version was used and how to
install the same environment. The time and the size of AnalysisGNN were measured with its own installation, with
`predict_analysisgnn.py`.

## Modules

| Module | Contents |
|---|---|
| [loaders](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/loaders.py) | the `Musa` object: notes, beats, bars and instruments of a piece |
| [io](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/io/), [batch](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/batch.py) | readers and writers of each format, many files in parallel |
| [structure](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/structure/), [rhythm](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/rhythm/) | notes, bars, instruments, time signatures, quantization, beats of a performance |
| [harmony](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/harmony/) | intervals, chords, keys and harmonic analysis |
| [features](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/features/) | segmentation, motifs, voices, fugues, difficulty, melody, graphs, self-similarity, pitch and rhythm features |
| [algorithms](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/algorithms/) | key profiles, chord prediction, harmonic transposition |
| [plotters](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/plotters/) | pianorolls and scores |
| [tokenizers](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/tokenizers/) | the 8 tokenizers, from and to tokens |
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

musicaiz has the [AGPL v3 license](https://github.com/carlosholivan/musicaiz/blob/main/LICENSE.md) (only version 3). You can use it for
free, also in a company and to earn money, but it has conditions that matter if you put it in a product:

| What you do | What the license asks for |
|---|---|
| Use it inside your company or your research, changed or not, without giving it to others | nothing. If people use a **changed** version through a network, they must be able to get its source code (section 13) |
| Sell or publish the music, the analyses, the tokens or the tables that you get with it | nothing: the results are not covered, but please [cite](#citing) the methods |
| Distribute a program that includes it, or give a changed copy to others | the complete program has the same license, with its source code and the notices |
| Offer a service on the internet with a **changed** version | the same: every user of the service must be able to get the source code of your version |
| Offer a service on the internet with the version of PyPI, without changes | section 13 does not ask for anything. Whether your own code is a modified version depends on how you combine them |

The license reaches the programs that are combined with musicaiz, not only its own files, and that is why many companies study
it before they use it. Look also at the licenses of the datasets, some do not allow commercial use. This is a summary and
not legal advice: the text of the license is what counts, and if you have a product, ask a lawyer.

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
| `harmony()` | Micchi, G., Gotham, M., & Giraud, M. (2020). [Not all roads lead to Rome: Pitch representation and model architecture for automatic harmonic analysis](https://doi.org/10.5334/tismir.45). *Transactions of the ISMIR*, 3(1), 42-54. And Nápoles López, N., Gotham, M., & Fujinaga, I. (2021). [AugmentedNet: A Roman numeral analysis network with synthetic training examples and additional tonal tasks](https://zenodo.org/records/5624533). *ISMIR*, 404-411. Our network is smaller and different, but it takes the tasks from them. |
| The analyses used to train `harmony()` | Gotham, M., Micchi, G., Nápoles López, N., & Sailor, M. (2023). [When in Rome: A meta-corpus of functional harmony](https://doi.org/10.5334/tismir.165). *Transactions of the ISMIR*, 6. Devaney, J., Arthur, C., Condit-Schultz, N., & Nisula, K. (2015). [Theme and variation encodings with Roman numerals (TAVERN)](https://ir.webis.de/anthology/2015.ismir_conference-2015.101/): A new data set for symbolic music analysis. *ISMIR*, 728-734. And BPS-FH, below. |
| `harmony("noncommercial")` | The papers of `harmony()`, and Neuwirth, M., Harasim, D., Moss, F. C., & Rohrmeier, M. (2018). [The Annotated Beethoven Corpus (ABC): A dataset of harmonic analyses of all Beethoven string quartets](https://doi.org/10.3389/fdigh.2018.00016). *Frontiers in Digital Humanities*, 5, 16. And Hentschel et al. (2025), below, for the Distant Listening Corpus. |
| `harmony("rules")` | Raphael, C., & Stoddard, J. (2004). [Functional harmonic analysis using probabilistic models](https://muse.jhu.edu/article/172092). *Computer Music Journal*, 28(3), 45-52. And Uehara, Y. (2024). [Unsupervised learning of harmonic analysis based on neural HSMM with code quality templates](https://arxiv.org/abs/2403.04135). *arXiv:2403.04135*. Our algorithm takes ideas from both, it does not reproduce them. |
| `voices()` | Karystinaios, E., Foscarin, F., & Widmer, G. (2023). [Musical voice separation as link prediction: Modeling a musical perception task as a multi-trajectory tracking problem](https://arxiv.org/abs/2304.14848). *IJCAI*, 3866-3874. Chew, E., & Wu, X. (2004). Separating voices in polyphonic music: A contig mapping approach. *CMMR*, 1-20. And McLeod, A., & Steedman, M. (2016). [HMM-based voice separation of MIDI performance](https://doi.org/10.1080/09298215.2015.1136650). *Journal of New Music Research*, 45(1), 17-26. |
| `fugue()` | Giraud, M., Groult, R., Leguy, E., & Levé, F. (2015). [Computational fugue analysis](https://doi.org/10.1162/COMJ_a_00300). *Computer Music Journal*, 39(2), 77-96. Also for the analysis that measures it. |
| `motifs()` | Meredith, D., Lemström, K., & Wiggins, G. A. (2002). [Algorithms for discovering repeated patterns in multidimensional representations of polyphonic music](https://doi.org/10.1076/jnmr.31.4.321.14162). *Journal of New Music Research*, 31(4), 321-345. |
| The motifs that measure `motifs()` | Hsiao, Y. W., Hung, T. Y., Chen, T. P., & Su, L. (2023). [BPS-Motif: A dataset for repeated pattern discovery of polyphonic symbolic music](https://archives.ismir.net/ismir2023/paper/000032.pdf). *ISMIR*, 281-288. |
| `difficulty()` | Ramoneda, P., Eremenko, V., D'Hooge, A., Parada-Cabaleiro, E., & Serra, X. (2024). [Towards explainable and interpretable musical difficulty estimation: A parameter-efficient approach](https://arxiv.org/abs/2408.00473). *arXiv:2408.00473*. |
| The scores that train `difficulty()` | Long, P., Novack, Z., Berg-Kirkpatrick, T., & McAuley, J. (2025). [PDMX: A large-scale public domain MusicXML dataset for symbolic music processing](https://arxiv.org/abs/2409.10831). *ICASSP*. |
| `melody()` | Simonetta, F., Cancino-Chacón, C., Ntalampiras, S., & Widmer, G. (2019). [A convolutional approach to melody line identification in symbolic scores](https://arxiv.org/abs/1906.10547). *ISMIR*, 924-931. |
| `detect_beats()`, `align()` | Davies, M. E. P., & Böck, S. (2019). [Temporal convolutional networks for musical audio beat tracking](https://doi.org/10.23919/EUSIPCO.2019.8902578). *EUSIPCO*. Liu, L., Kong, Q., Morfi, V., & Benetos, E. (2022). [Performance MIDI-to-score conversion by neural beat tracking](https://zenodo.org/records/7316682). *ISMIR*, 395-402. Krebs, F., Böck, S., & Widmer, G. (2015). An efficient state-space model for joint tempo and meter tracking. *ISMIR*, 72-78. |
| `align()` | Cemgil, A. T., Desain, P., & Kappen, B. (2000). [Rhythm quantization for transcription](https://doi.org/10.1162/014892600559218). *Computer Music Journal*, 24(2), 60-76. |
| The songs used to train `melody()` and `detect_beats()` | Wang, Z., et al. (2020). [POP909: A pop-song dataset for music arrangement generation](https://arxiv.org/abs/2008.07142). *ISMIR*, 38-45. And Gotham, M., & Jonas, P. (2022). [The OpenScore Lieder Corpus](https://doi.org/10.17613/1my2-dm23). *Music Encoding Conference Proceedings 2021*, 131-136. |
| The performances that measure `detect_beats()` | Foscarin, F., McLeod, A., Rigaux, P., Jacquemard, F., & Sakai, M. (2020). [ASAP: A dataset of aligned scores and performances for piano transcription](https://zenodo.org/records/4245490). *ISMIR*, 534-541. |
| The comparison with AnalysisGNN | Karystinaios, E., Hentschel, J., Neuwirth, M., & Widmer, G. (2025). [AnalysisGNN: A unified music analysis model with graph neural networks](https://arxiv.org/abs/2509.06654). *CMMR*. And Hentschel, J., Rammos, Y., Neuwirth, M., & Rohrmeier, M. (2025). [A corpus and a modular infrastructure for the empirical study of (an)notated music](https://doi.org/10.1038/s41597-025-04976-z). *Scientific Data*, 12, 685. |
| `key()`, method `k-k` (default) | Krumhansl, C. L., & Kessler, E. J. (1982). Tracing the dynamic changes in perceived tonal organization in a spatial representation of musical keys. *Psychological Review*, 89(4), 334-368. |
| `key()`, method `temperley` | Temperley, D. (1999). What's key for key? The Krumhansl-Schmuckler key-finding algorithm reconsidered. *Music Perception*, 17(1), 65-100. |
| `key()`, method `a-s` | Albrecht, J., & Shanahan, D. (2013). The use of large corpora to train a new type of key-finding algorithm: An improved treatment of the minor mode. *Music Perception*, 31(1), 59-67. |
| `tokenize("remi")` | Huang, Y. S., & Yang, Y. H. (2020). Pop music transformer: Beat-based modeling and generation of expressive pop piano compositions. *ACM Multimedia*, 1180-1188. With several instruments, also Zeng, M., et al. (2021). [MusicBERT: Symbolic music understanding with large-scale pre-training](https://arxiv.org/abs/2106.05630), and for REMI+, von Rütte, D., Biggio, L., Kilcher, Y., & Hofmann, T. (2023). [FIGARO: Controllable music generation using learned and expert features](https://arxiv.org/abs/2201.10936). *ICLR*. |
| `tokenize("mmm")` | Ens, J., & Pasquier, P. (2020). [MMM: Exploring conditional multi-track music generation with the transformer](https://arxiv.org/abs/2008.06048). *arXiv:2008.06048*. |
| `tokenize("cpword")` | Hsiao, W. Y., Liu, J. Y., Yeh, Y. C., & Yang, Y. H. (2021). [Compound word transformer: Learning to compose full-song music over dynamic directed hypergraphs](https://arxiv.org/abs/2101.02402). *AAAI*, 35(1), 178-186. |
| `tokenize("octuple")` | Zeng, M., Tan, X., Wang, R., Ju, Z., Qin, T., & Liu, T. Y. (2021). [MusicBERT: Symbolic music understanding with large-scale pre-training](https://arxiv.org/abs/2106.05630). *Findings of ACL-IJCNLP*. |
| `tokenize("music_transformer")` | Huang, C. Z. A., et al. (2019). [Music Transformer: Generating music with long-term structure](https://arxiv.org/abs/1809.04281). *ICLR*. And Oore, S., Simon, I., Dieleman, S., Eck, D., & Simonyan, K. (2020). [This time with feeling: Learning expressive musical performance](https://arxiv.org/abs/1808.03715). *Neural Computing and Applications*, 32(4), 955-967. |
| `tokenize("anticipation")` | Thickstun, J., Hall, D., Donahue, C., & Liang, P. (2024). [Anticipatory Music Transformer](https://arxiv.org/abs/2306.08620). *Transactions on Machine Learning Research*. |
| `tokenize("beat")` | Qian, L., et al. (2026). [BEAT: Tokenizing and generating symbolic music by uniform temporal steps](https://arxiv.org/abs/2604.19532). *ICML*. |
| `tokenize("agogic")` | Chen, J., et al. (2026). [Agogic: Performance-timed music tokens for LLM-native text-to-symbolic-music generation](https://arxiv.org/abs/2608.03999). *arXiv:2608.03999*. |
| `evaluate`, metrics of each piece | Wu, S. L., & Yang, Y. H. (2020). [The Jazz Transformer on the front line: Exploring the shortcomings of AI-composed music through quantitative measures](https://arxiv.org/abs/2008.01307). *ISMIR* (entropies and groove similarity). And Dong, H. W., Chen, K., McAuley, J., & Berg-Kirkpatrick, T. (2020). [MusPy: A toolkit for symbolic music generation](https://arxiv.org/abs/2008.01951). *ISMIR* (polyphony and scale consistency). |
| `evaluate`, `eval` | Yang, L. C., & Lerch, A. (2020). [On the evaluation of generative models in music](https://doi.org/10.1007/s00521-018-3849-7). *Neural Computing and Applications*, 32(9), 4773-4784. |
| `compute_ssm(ssm_type="louie")` | Louie, W. [MusicPlot: Interactive self-similarity matrix for music structure visualization](https://wlouie1.github.io/MusicPlot/musicplot_paper.pdf). |
| Rhythm features | Roig, C., Tardón, L. J., Barbancho, I., & Barbancho, A. M. (2014). [Automatic melody composition based on a probabilistic model of music style and harmonic rules](https://doi.org/10.1016/j.knosys.2014.08.018). *Knowledge-Based Systems*, 71, 419-434. |
| `get_syncopations`, `syncopation_per_bar` | Longuet-Higgins, H. C., & Lee, C. S. (1984). [The rhythmic interpretation of monophonic music](https://online.ucpress.edu/mp/article-abstract/1/4/424/46430). *Music Perception*, 1(4), 424-441. |
| The chorales used to train `segment()` | Cuthbert, M. S., & Ariza, C. (2010). [music21: A toolkit for computer-aided musicology and symbolic music data](https://dspace.mit.edu/handle/1721.1/84963). *ISMIR*. |
| The BPS-FH dataset | Chen, T. P., & Su, L. (2018). [Functional harmony recognition of symbolic music data with multi-task recurrent neural networks](https://ismir2018.ismir.net/doc/pdfs/178_Paper.pdf). *ISMIR*, 90-97. |

The accuracy, the validation and the comparison of this page also use these datasets and libraries. Cite them if you use them or their numbers:

| Work | Paper |
|---|---|
| Lakh MIDI Dataset | Raffel, C. (2016). [Learning-based methods for comparing sequences, with applications to audio-to-MIDI alignment and matching](http://colinraffel.com/publications/thesis.pdf). PhD thesis, Columbia University. |
| MAESTRO | Hawthorne, C., et al. (2019). [Enabling factorized piano music modeling and generation with the MAESTRO dataset](https://arxiv.org/abs/1810.12247). *ICLR*. |
| Groove MIDI Dataset | Gillick, J., Roberts, A., Engel, J., Eck, D., & Bamman, D. (2019). [Learning to groove with inverse sequence transformations](https://arxiv.org/abs/1905.06118). *ICML*. |
| POP909 | Wang, Z., et al. (2020). [POP909: A pop-song dataset for music arrangement generation](https://arxiv.org/abs/2008.07142). *ISMIR*. |
| Phrases of POP909 | Dai, S., Zhang, H., & Dannenberg, R. B. (2020). [Automatic analysis and influence of hierarchical structure on melody, rhythm and harmony in popular music](https://arxiv.org/abs/2010.07518). |
| ASAP | Foscarin, F., McLeod, A., Rigaux, P., Jacquemard, F., & Sakai, M. (2020). [ASAP: A dataset of aligned scores and performances for piano transcription](https://github.com/fosfrancesco/asap-dataset). *ISMIR*. |
| Essen folk songs | Schaffrath, H. (1995). [The Essen folksong collection in the Humdrum kern format](https://github.com/ccarh/essen-folksong-collection). Edited by D. Huron. CCARH. |
| OpenScore, songs | Gotham, M., & Jonas, P. (2022). [The OpenScore Lieder Corpus](https://github.com/OpenScore/Lieder). *Music Encoding Conference*. |
| OpenScore, quartets | Gotham, M. R. H., Redbond, M., Bower, B., & Jonas, P. (2023). [The OpenScore String Quartet corpus](https://github.com/OpenScore/StringQuartets). *DLfM*. |
| Partitura | Cancino-Chacón, C., et al. (2022). [Partitura: A Python package for symbolic music processing](https://arxiv.org/abs/2206.01071). *Music Encoding Conference*. |
| symusic | Liao, Y., Luo, Z., et al. (2024). [symusic: A swift and unified toolkit for symbolic music processing](https://github.com/Yikai-Liao/symusic). *ISMIR late-breaking demo*. |
| MidiTok | Fradet, N., et al. (2021). [MidiTok: A Python package for MIDI file tokenization](https://arxiv.org/abs/2310.17202). *ISMIR late-breaking demo*. |

`load_dataset(name).citation` gives the paper of each dataset. If you use other ones, cite the papers listed in [datasets](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/datasets/__init__.py).

## Contributing

Musicaiz software can be extended in different ways, see some example in [TODOs](https://github.com/carlosholivan/musicaiz/blob/main/TODOs.md). If you want to contribute, please follow the guidelines in [Develop](#develop)
