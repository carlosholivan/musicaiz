# With other libraries

## Use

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
the pedals, control changes, pitch bends, lyrics and markers. Annotations are lost, and with music21 also the others. Grace notes are only read, from music21. A
`LossyConversionWarning` tells which ones the piece had. Pickup bars
are completed with silence, and the repeats of a music21 score are not unfolded.

The same notes come back in 599 pieces, after going and coming: all with symusic and pretty_midi, 598 with muspy and 590 with music21.

This module also writes JSON and protobuf. Install the libraries with `pip install "musicaiz[interop]"`.

The [comparison](https://carlosholivan.github.io/musicaiz/comparison.html) says which library to use for each thing.

Back to the [main page](https://github.com/carlosholivan/musicaiz/blob/main/README.md). All the papers are in [CITING.md](https://github.com/carlosholivan/musicaiz/blob/main/CITING.md), and how to repeat each number in [scripts](https://github.com/carlosholivan/musicaiz/blob/main/scripts/README.md).
