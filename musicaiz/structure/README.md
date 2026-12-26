# Notes, bars and instruments

The objects that a score is made of.

## Use

````python
score = musicaiz.load("sonata.mid")

note = score.notes[0]
note.pitch, note.note_name, note.octave, note.velocity
note.start_ticks, note.end_ticks, note.start_sec, note.end_sec

score.bars[0].time_sig, score.instruments[0].name
````

| File | What it has |
|---|---|
| [notes.py](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/structure/notes.py) | `Note`, and the names and the accidentals of the notes |
| [bars.py](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/structure/bars.py) | `Bar`, with its time signature and its notes |
| [instruments.py](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/structure/instruments.py) | `Instrument`, with its pedals, controls, pitch bends and lyrics, and the names of the MIDI programs |

The guide [Load and save music](https://carlosholivan.github.io/musicaiz/guide/load.html) explains how to use them.

Back to the [main page](https://github.com/carlosholivan/musicaiz/blob/main/README.md). All the papers are in [CITING.md](https://github.com/carlosholivan/musicaiz/blob/main/CITING.md), and how to repeat each number in [scripts](https://github.com/carlosholivan/musicaiz/blob/main/scripts/README.md).
