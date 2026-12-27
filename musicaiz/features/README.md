# Form, voices, melody, fugues, motifs and difficulty

The functions that say how a piece is made. All of them are methods of the score that `musicaiz.load` gives:

| Method | What it gives | Use | How it works | Accuracy |
|---|---|---|---|---|
| `score.segment()` | sections, phrases and motifs | [use](#sections-phrases-and-motifs) | [guide](https://carlosholivan.github.io/musicaiz/guide/segments.html) | [accuracy](#segments) |
| `score.motifs()` | the motifs that come back, and where | [use](#motifs-that-come-back) | [how](#motifs) | [accuracy](#accuracy-of-motifs) |
| `score.fugue()` | subject, answers, countersubjects, strettos and episodes | [use](#fugues) | [how](#fugue) | [accuracy](#accuracy-of-fugue) |
| `score.voices()`, `score.melody()` | the notes of each voice, and the ones of the melody | [use](#voices-and-melody) | [how](#voices) | [accuracy](#accuracy-of-voices-and-melody) |
| `score.tension()`, `score.spell()`, `score.note_features()` | tonal tension, names of the notes, and a table of the notes | [use](#tension-names-and-a-table-of-the-notes) | [how](#tension-and-spell) | [accuracy](#accuracy-of-spell) |
| `score.difficulty()` | how difficult each instrument is, and why | [use](#difficulty) | [how](#difficulty-1) | [accuracy](#accuracy-of-difficulty) |

This module also has graphs of a score, self-similarity matrices, and pitch and rhythm features. See the
[reference](https://carlosholivan.github.io/musicaiz/features.html).

## Use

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

### Voices and melody

````python
soprano, alto, *others = score.voices()  # from the highest one, with one note at a time in each
score.melody()                           # the notes that you would sing
````

They do not look at the tracks, so they work when all the notes are in the same one. The voices are chains of links
between notes, as in [Karystinaios et al. (2023)](https://arxiv.org/abs/2304.14848), and the melody comes from a
convolutional network, as in [Simonetta et al. (2019)](https://arxiv.org/abs/1906.10547). See [how it works](#voices).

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

### Tension, names and a table of the notes

````python
tension = score.tension()                 # a moment in each row: diameter, momentum and strain
tension["start_beat"][tension["strain"].argmax()]   # the farthest moment from the key

musicaiz.load("song.mid").spell()         # each note with the name that fits the music, F# or Gb

table = score.note_features()             # a note in each row: bar, beat, name, staff, articulations, slur, dynamics...
pandas.DataFrame(table)
````

They are new in version 1.1.0.

## How it works

### `segment()`

1. **Each beat has 84 signals**: silences, long notes, metre, changes of texture at both sides, the novelty of our paper, and the start and the end of the repeated passages.
2. **They say how likely a segment starts there.** In sections and motifs it is a logistic regression. In phrases it is the mean of a regression, which learned from sonatas, and
   of a small network, which also learned from songs and chorales, and knows how long and how dense the piece is.
3. **Dynamic programming finds the best segments of the whole piece**, with the usual length of each level. The phrases go from 1 bar in one song to 16 in one sonata, so
   their usual length is also chosen in each piece: most of them have that length, its half or its double.
4. A section always starts with a phrase, and a phrase with a motif.

The network of the phrases is new in version 1.0. It learned from 32 sonatas of Beethoven, 177 chorales of Bach and 2,000 songs with lyrics of
[PDMX](https://arxiv.org/abs/2409.10831), in the public domain, where a phrase is a line of the lyrics.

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

### `tension()` and `spell()`

1. **`tension()` puts each note on a spiral**, where a fifth is a quarter of a turn, with the constants of
   [Herremans and Chew (2016)](https://www.dorienherremans.com/sites/default/files/paper_tenor_dh_preprint_small.pdf). For the notes that sound in the beat around each moment it gives the largest distance between two of them
   (`diameter`), how much their center moves (`momentum`), and the distance from the center to the key (`strain`). A distance of 1 is the one from C to B#.
2. The key is the one of the key signature at that moment or, in a file without it, the one of `score.key()`.
3. **`spell()` is ps13s1**, of [Meredith (2006)](https://research.gold.ac.uk/id/eprint/1007). Each pitch class votes for a name of the note, and it has as many votes as times it appears in the 10 notes before
   and the 40 after. The algorithm depends on the name of the first note, so we move all the names to the ones with fewer sharps and flats.

## Accuracy

### Segments

The first table is measured on [BPS-FH](https://github.com/Tsung-Ping/functional-harmony), the first movements of the 32 piano sonatas of Beethoven, with
`python scripts/evaluate_bps_fh.py path/to/BPS_FH_Dataset`. The pieces are built from the note lists of the dataset.

F1 of the boundaries. The start and the end of the piece are not counted, since any method finds them.
*Equal parts* divides each movement in segments of the same length. The model is measured with 8-fold cross-validation,
so always in movements that it was not trained with (`python scripts/train_segmentation.py path/to/BPS_FH_Dataset PDMX.tar.gz --essen path/to/essen`):

| Level | Model, 1 beat | G-PELT, 1 beat | Equal parts, 1 beat | Model, 1 bar | G-PELT, 1 bar | Equal parts, 1 bar |
|---|---|---|---|---|---|---|
| Phrases | **.252** | .123 | .028 | **.296** | .226 | .088 |
| Motifs | **.439** | .275 | .162 | **.559** | .437 | .373 |
| Sections | **.199** | .000 | .021 | **.199** | .010 | .046 |

The sections are still missed more often than found, and the model gives about twice as many sections and phrases as the
annotators. In 177 chorales of Bach, whose phrases have about 2 bars, the phrases of the model get .863 and
.906, also with cross-validation, and it finds 6.5 per chorale where there are 6.4. In the melodies of songs that were not used to train they get .535, with 8.9 phrases where there are 8.5.

The phrases have a new model in version 1.0, which also learned from songs. In these sonatas it is worse than the one of version 0.8, which only learned from them and had .320 and
.396. In exchange it finds the phrases of short pieces, as the next table shows.

This is not the evaluation protocol of the G-PELT paper, so these numbers cannot be compared with the published ones.

### Segments in other music

The default model of `segment()` as it comes, in music that it was not trained with. Nothing was adjusted with these pieces. F1 at 1
beat, with 95% confidence intervals over the pieces:

| Music | Pieces | Phrases | Motifs | Equal parts, the best of 8 | Phrases, version 0.8 |
|---|---|---|---|---|---|
| Classical, 18th century | 58 | .480 (.425-.537) | **.521** | .281 | .490 |
| Romantic and 20th century | 62 | **.459** (.402-.515) | .425 | .333 | .475 |
| Baroque | 123 | .376 (.334-.419) | **.424** | .341 | .324 |
| Chinese pop (POP909) | 834 | **.481** (.467-.495) | .449 | .361 | .488 |
| Folk songs with one voice (Essen) | 7,505 | .733 (.728-.739) | .737 (.731-.742) | **.766** | .120 |

All the columns are compared with the annotated phrases. *Equal parts* cuts every 2, 4, 8 or 16 bars, and the best choice of each row is shown, so it knows
more than musicaiz.

- **It works** in classical and romantic music, in pop and in folk songs, without saying how long the phrases are.
- **In Baroque music it has no clear advantage over equal parts**: .376 against .341, and the intervals overlap. It is the same with several instruments: in the 80
  movements of the first three rows that are not only for keyboard the phrases get .341 and equal parts .322.
- **With a tolerance of 1 bar it wins less, or it loses**: classical .538 against .516, romantic .495 against .455, pop .610 against .602, Baroque
  .478 against .590 and folk .791 against .850.
- **In folk songs, cutting every 2 bars is still a little better.** But that needs to know that they are 2: in the songs of China, with phrases of 4 bars,
  musicaiz gets .713 and the best equal parts .620.
- **It is far from people.** In POP909 a second annotator gets .831 where musicaiz gets .481.

The first three rows are 243 movements of the [Distant Listening Corpus](https://doi.org/10.1038/s41597-025-04976-z), from 21 collections. The
results at 1 bar, by instrument and by country, and the pieces that were not used are in
[Validation](https://carlosholivan.github.io/musicaiz/validation.html). Jazz, music without bars and orchestral music have not been measured.

### Accuracy of `motifs()`

In [BPS-Motif](https://archives.ismir.net/ismir2023/paper/000032.pdf) (Hsiao et al., 2023) musicians annotated the motifs of the first movements of the 32 piano sonatas of Beethoven.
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

### Accuracy of `fugue()`

The reference is the analysis that [Giraud, Groult, Leguy and Levé](https://www.algomus.fr/fugues/bach/index.html) published of the 24 fugues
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

### Accuracy of `voices()` and `melody()`

They are measured in music that they were not trained with. `python scripts/train_voices.py` and `train_melody.py` measure them again.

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

### Accuracy of `difficulty()`

The composers of the test are not in the training. The levels are the three of MuseScore, and in the mean each one counts the same, because there are few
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

### Accuracy of `spell()`

We hid the names of the notes in 137 scores of music21, one of each collection in turn, with 166,293 notes:

| Names | Right |
|---|---|
| **`spell()`** | **98.2%** |
| Partitura, which has the same algorithm | 98.2% |

- With the numbers of Partitura and its same rules, `tension()` gives the same values. They differ in two things: musicaiz also counts the notes that start before
  the window and end inside it, and in a minor key it measures the distance to the minor tonic.
- `python scripts/check_scores.py` gives these numbers.

## Cite

| If you use | Please cite |
|---|---|
| `segment()`, default model | Foote, J. (2000). Automatic audio segmentation using a measure of audio novelty. *IEEE ICME*, 1, 452-455. Serrà, J., Müller, M., Grosche, P., & Arcos, J. L. (2014). [Unsupervised music structure annotation by time series structure features and segment similarity](https://petergrosche.github.io/publication/serra-2014-unsupervised). *IEEE Transactions on Multimedia*, 16(5), 1229-1240. Our signals of texture and repetition are inspired by them. |
| `segment("gpelt")` | Killick, R., Fearnhead, P., & Eckley, I. A. (2012). [Optimal detection of changepoints with a linear computational cost](https://arxiv.org/abs/1101.1438). *Journal of the American Statistical Association*, 107(500), 1590-1598. |
| `segment()`, `musa_to_graph` | Jeong, D., Kwon, T., Kim, Y., & Nam, J. (2019). [Graph neural network for music score data and modeling expressive piano performance](https://proceedings.mlr.press/v97/jeong19a.html). *ICML*, 3060-3070. |
| `voices()` | Karystinaios, E., Foscarin, F., & Widmer, G. (2023). [Musical voice separation as link prediction: Modeling a musical perception task as a multi-trajectory tracking problem](https://arxiv.org/abs/2304.14848). *IJCAI*, 3866-3874. Chew, E., & Wu, X. (2004). Separating voices in polyphonic music: A contig mapping approach. *CMMR*, 1-20. And McLeod, A., & Steedman, M. (2016). [HMM-based voice separation of MIDI performance](https://doi.org/10.1080/09298215.2015.1136650). *Journal of New Music Research*, 45(1), 17-26. |
| `fugue()` | Giraud, M., Groult, R., Leguy, E., & Levé, F. (2015). [Computational fugue analysis](https://doi.org/10.1162/COMJ_a_00300). *Computer Music Journal*, 39(2), 77-96. Also for the analysis that measures it. |
| `motifs()` | Meredith, D., Lemström, K., & Wiggins, G. A. (2002). [Algorithms for discovering repeated patterns in multidimensional representations of polyphonic music](https://doi.org/10.1076/jnmr.31.4.321.14162). *Journal of New Music Research*, 31(4), 321-345. |
| The motifs that measure `motifs()` | Hsiao, Y. W., Hung, T. Y., Chen, T. P., & Su, L. (2023). [BPS-Motif: A dataset for repeated pattern discovery of polyphonic symbolic music](https://archives.ismir.net/ismir2023/paper/000032.pdf). *ISMIR*, 281-288. |
| `difficulty()` | Ramoneda, P., Eremenko, V., D'Hooge, A., Parada-Cabaleiro, E., & Serra, X. (2024). [Towards explainable and interpretable musical difficulty estimation: A parameter-efficient approach](https://arxiv.org/abs/2408.00473). *arXiv:2408.00473*. |
| `spell()` | Meredith, D. (2006). [The ps13 pitch spelling algorithm](https://research.gold.ac.uk/id/eprint/1007). *Journal of New Music Research*, 35(2), 121-159. |
| `tension()` | Herremans, D., & Chew, E. (2016). [Tension ribbons: Quantifying and visualising tonal tension](https://www.dorienherremans.com/sites/default/files/paper_tenor_dh_preprint_small.pdf). *TENOR*. And Chew, E. (2000). *Towards a mathematical model of tonality*. PhD thesis, MIT, for the spiral array. |
| The scores that train `difficulty()` | Long, P., Novack, Z., Berg-Kirkpatrick, T., & McAuley, J. (2025). [PDMX: A large-scale public domain MusicXML dataset for symbolic music processing](https://arxiv.org/abs/2409.10831). *ICASSP*. |
| `melody()` | Simonetta, F., Cancino-Chacón, C., Ntalampiras, S., & Widmer, G. (2019). [A convolutional approach to melody line identification in symbolic scores](https://arxiv.org/abs/1906.10547). *ISMIR*, 924-931. |
| The songs used to train `melody()` and `detect_beats()` | Wang, Z., et al. (2020). [POP909: A pop-song dataset for music arrangement generation](https://arxiv.org/abs/2008.07142). *ISMIR*, 38-45. And Gotham, M., & Jonas, P. (2022). [The OpenScore Lieder Corpus](https://doi.org/10.17613/1my2-dm23). *Music Encoding Conference Proceedings 2021*, 131-136. |
| `compute_ssm(ssm_type="louie")` | Louie, W. [MusicPlot: Interactive self-similarity matrix for music structure visualization](https://wlouie1.github.io/MusicPlot/musicplot_paper.pdf). |
| Rhythm features | Roig, C., Tardón, L. J., Barbancho, I., & Barbancho, A. M. (2014). [Automatic melody composition based on a probabilistic model of music style and harmonic rules](https://doi.org/10.1016/j.knosys.2014.08.018). *Knowledge-Based Systems*, 71, 419-434. |
| `get_syncopations`, `syncopation_per_bar` | Longuet-Higgins, H. C., & Lee, C. S. (1984). [The rhythmic interpretation of monophonic music](https://online.ucpress.edu/mp/article-abstract/1/4/424/46430). *Music Perception*, 1(4), 424-441. |
| The songs that train the phrases of `segment()` | Long, P., Novack, Z., Berg-Kirkpatrick, T., & McAuley, J. (2025). [PDMX: A large-scale public domain MusicXML dataset for symbolic music processing](https://arxiv.org/abs/2409.10831). *ICASSP*. |
| The chorales used to train `segment()` | Cuthbert, M. S., & Ariza, C. (2010). [music21: A toolkit for computer-aided musicology and symbolic music data](https://dspace.mit.edu/handle/1721.1/84963). *ISMIR*. |

`segment()` also uses the novelty of our paper in Neurocomputing, see [CITING.md](https://github.com/carlosholivan/musicaiz/blob/main/CITING.md).

Back to the [main page](https://github.com/carlosholivan/musicaiz/blob/main/README.md). All the papers are in [CITING.md](https://github.com/carlosholivan/musicaiz/blob/main/CITING.md), and how to repeat each number in [scripts](https://github.com/carlosholivan/musicaiz/blob/main/scripts/README.md).
