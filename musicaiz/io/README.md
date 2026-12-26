# Files

Readers and writers of MIDI, MusicXML and ABC, and WAV sound.

## Use

````python
import musicaiz

score = musicaiz.load("sonata.mid")  # or .musicxml, .xml, .mxl, .abc
score.save("sonata.musicxml")        # or .mxl, .mid, .abc, and .wav to listen to it
````

The MIDI reader is written in C. It also reads pedals, controls, pitch bends, lyrics and markers. There is a version in Python that gives the same
result, for the computers where the extension cannot be compiled.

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
  two voices or from a grace note. Grace notes and repeats are not compared, because musicaiz does not read them.

[Validation](https://carlosholivan.github.io/musicaiz/validation.html) has the results of each collection.

This check also found four errors in how version 0.4.1 reads MusicXML: cue notes, two kinds of ties and rests longer than
their bar. They are corrected in version 0.5.0.

Back to the [main page](https://github.com/carlosholivan/musicaiz/blob/main/README.md). All the papers are in [CITING.md](https://github.com/carlosholivan/musicaiz/blob/main/CITING.md), and how to repeat each number in [scripts](https://github.com/carlosholivan/musicaiz/blob/main/scripts/README.md).
