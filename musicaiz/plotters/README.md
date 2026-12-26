# Pianorolls and scores

## Use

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
model has not seen, look at [Accuracy](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/features/README.md#accuracy):

![Score of the first movement of the Piano Sonata No. 12 with its segments and chords](https://raw.githubusercontent.com/carlosholivan/musicaiz/main/docs/images/score_segmented.png)

![Pianoroll of the same movement with its segments and chords](https://raw.githubusercontent.com/carlosholivan/musicaiz/main/docs/images/pianoroll_segmented.png)

### Fugues and motifs

Each theme has its color, in images of the pianoroll:

````python
score.plot("fugue.png", fugue=True, segments=False, harmony=False)
score.plot("motifs.png", motifs=2, segments=False, harmony=False)
````

![Bach, fugue in C minor, BWV 847](https://raw.githubusercontent.com/carlosholivan/musicaiz/main/docs/images/guide/fugue_bwv847.png)

The images need `pip install "musicaiz[plots]"`, and the scores `pip install "musicaiz[score]"`. See the [guide](https://carlosholivan.github.io/musicaiz/guide/plot.html).

Back to the [main page](https://github.com/carlosholivan/musicaiz/blob/main/README.md). All the papers are in [CITING.md](https://github.com/carlosholivan/musicaiz/blob/main/CITING.md), and how to repeat each number in [scripts](https://github.com/carlosholivan/musicaiz/blob/main/scripts/README.md).
