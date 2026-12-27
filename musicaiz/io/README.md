# Files

Readers and writers of MIDI, MusicXML, MEI, Humdrum and ABC, performances matched with their scores, and WAV sound.

## Use

````python
import musicaiz

score = musicaiz.load("sonata.mid")  # or .musicxml, .xml, .mxl, .mei, .krn, .abc
score.save("sonata.musicxml")        # or .mxl, .mei, .krn, .mid, .abc, and .wav to listen to it
````

The MIDI reader is written in C. It also reads pedals, controls, pitch bends, lyrics and markers. There is a version in Python that gives the same
result, for the computers where the extension cannot be compiled.

### What is written around the notes

````python
score = musicaiz.load("sonata.krn")
note = score.notes[0]
note.articulations, note.ornaments, note.fingering, note.voice, note.staff

piano = score.instruments[0]
piano.slurs, piano.directions, piano.pedals, piano.lyrics   # the directions are dynamics, hairpins and words
score.note_features()                                       # all of it in a table
````

New in version 1.1.0, as MEI, Humdrum and the match files:

````python
matched = musicaiz.load_match("mozart.match")   # a performance and its score, note by note
beats, tempo = matched.tempo_curve()
matched.expression()                            # tempo, velocity, timing and articulation of each note
````

### Repeats and grace notes

````python
score = musicaiz.load("minuet.musicxml")  # every bar once, as it is written
score.instruments[0].grace_notes          # apart from the notes, since they do not count in the bar

score.unfold().save("minuet.mid")         # with its repeats, endings, D.C., D.S. and codas
score.unfold(grace_notes=True)            # and its grace notes as normal notes
````

They are new in version 0.8.0. After a D.C. or a D.S. the repeats are not made again, and a file with several movements is played movement by
movement. See the [guide](https://carlosholivan.github.io/musicaiz/guide/load.html).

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

## Accuracy

### Notes that are equal to the ones of other libraries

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
  two voices or from a grace note.
- **Repeats and grace notes of MusicXML**, checked apart in 1,697 scores: 14,173 of 14,195 grace notes are equal to partitura, and the order of the bars
  is the same as in music21 in 280 of the 295 scores with repeats that both can play.
- **What is not read**: chord symbols, figured bass, tablatures, the verses after the first one and the layout of the pages.

### Humdrum, MEI and what is around the notes

With scores that come with music21:

| Check | Result |
|---|---|
| Notes of 75 Humdrum files, against the reader of verovio | the same in 75 of 75: 46,127 of 46,127 |
| The same, against partitura | the same in 70 of 75, and 99.4% of the notes |
| Parameters of 49 made-up performances in match files, against partitura | the same tempo, velocity and timing in 11,972 notes, and another articulation in 6 |

And what is still there after building 150 MusicXML scores again and reading what was written. Most of them are complete quartets and movements:

| Kept | MusicXML | MEI | Humdrum |
|---|---|---|---|
| Notes, with their time and name | 98.2% | 98.2% | 98.2% |
| Slurs | 98.1% | 97.9% | 93.4% |
| Articulations | 98.2% | 98.1% | 97.7% |
| Dynamics and hairpins | 96.1% | 95.5% | 77.4% |
| Lyrics | 99.2% | 99.2% | 99.2% |
| Grace notes | 99.6% | 99.6% | 99.6% |

- The notes that change are shorter than a 32nd note, or in groups of 5 or 7, and move to the nearest place. This is for scores that you have built or
  changed. A file that you convert without changing it keeps its rhythm.
- Humdrum writes a dynamic next to a note, so the ones between two notes move.
- The match files were read from what partitura writes and from examples of the old versions, not from a complete corpus.

`scripts/check_scores.py` repeats all this.

[Validation](https://carlosholivan.github.io/musicaiz/validation.html) has the results of each collection.

This check also found four errors in how version 0.4.1 reads MusicXML: cue notes, two kinds of ties and rests longer than
their bar. They are corrected in version 0.5.0.

Back to the [main page](https://github.com/carlosholivan/musicaiz/blob/main/README.md). All the papers are in [CITING.md](https://github.com/carlosholivan/musicaiz/blob/main/CITING.md), and how to repeat each number in [scripts](https://github.com/carlosholivan/musicaiz/blob/main/scripts/README.md).
