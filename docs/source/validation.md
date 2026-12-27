# Validation

What was measured beyond the pieces that musicaiz was built with: thousands of files from other sources, and segments in other
composers, periods, instruments and styles. The [accuracy](accuracy.md) page has the main results, and [this one](reproduce.md)
says how to repeat them.

## MIDI files

Each file is read by musicaiz and by two other libraries. Two libraries agree if they give the same notes, however many times each one
appears. The collections are different on purpose:

- **Lakh**: 2,783 files of the [Lakh MIDI Dataset](https://colinraffel.com/projects/lmd/), one of every 64, chosen by their name.
  They come from the internet, and some are damaged.
- **MAESTRO** v3.0.0: 1,276 piano performances.
- **Groove**: 1,150 drum performances.
- **POP909**: 909 piano arrangements of pop songs.
- **ASAP**: 1,302 piano scores and performances.

**Files with exactly the same notes**: start and end in ticks, pitch, velocity, program and drum mark.

| Collection | Files | musicaiz reads | Same as symusic | Same as pretty_midi | symusic same as pretty_midi | Equal notes |
|---|---|---|---|---|---|---|
| Lakh | 2,783 | 2,768 | 1,505 of 2,736 | 2,379 of 2,716 | 1,462 of 2,716 | 98.79% |
| MAESTRO | 1,276 | 1,276 | 1,275 of 1,276 | 1,276 of 1,276 | 1,275 of 1,276 | 100.00% |
| Groove | 1,150 | 1,150 | 926 of 1,150 | 938 of 1,150 | 926 of 1,150 | 99.80% |
| POP909 | 909 | 909 | 900 of 909 | 909 of 909 | 900 of 909 | 99.96% |
| ASAP | 1,302 | 1,302 | 1,000 of 1,302 | 1,001 of 1,302 | 1,000 of 1,302 | 99.68% |
| **All** | 7,420 | 7,405 | 5,606 of 7,373 | 6,503 of 7,353 | 5,563 of 7,353 | 99.46% |

**Files with the same starts and pitches**, without the other fields:

| Collection | Same as symusic | Same as pretty_midi | symusic same as pretty_midi | Equal notes |
|---|---|---|---|---|
| Lakh | 2,615 of 2,736 | 2,526 of 2,716 | 2,473 of 2,716 | 99.98% |
| MAESTRO | 1,275 of 1,276 | 1,276 of 1,276 | 1,275 of 1,276 | 100.00% |
| Groove | 1,132 of 1,150 | 938 of 1,150 | 928 of 1,150 | 99.96% |
| POP909 | 909 of 909 | 909 of 909 | 909 of 909 | 100.00% |
| ASAP | 1,278 of 1,302 | 1,001 of 1,302 | 1,000 of 1,302 | 100.00% |
| **All** | 7,209 of 7,373 | 6,650 of 7,353 | 6,585 of 7,353 | 99.99% |

*Equal notes* is the mean, over the files, of the share of the notes that are equal in musicaiz and symusic.

**The two other libraries do not agree with each other either**, and musicaiz agrees with each of them more often than they do between
them. What is behind the differences:

- **Notes of the same pitch that overlap** in the same channel. MIDI does not say which note ends with each `note_off`, and each
  library chooses. Against symusic this is most of the cases, and only changes the ends of the notes.
- **Notes that are left out**: pretty_midi gives fewer notes than musicaiz in 702 of the 703 files where the starts and pitches are not the
  same. In the ones that we looked at, they are notes of the same pitch that overlap or start together.
- **Programs**: if a track does not have a program, musicaiz takes the one that another track gave to the same channel. In 16 files the other two
  libraries agree and musicaiz does not, all in fields other than the start and the pitch.
- **Damaged files**: musicaiz cannot read 15 files, symusic 47 and pretty_midi 67. The 15 are not readable by any of the three.

### Pedals, controls, pitch bends, lyrics and markers

In the 7,373 files that musicaiz and symusic can read. Each cell has the files where all of them are the same, of the ones that have any:

| Collection | Read by both | Controls, with the pedals | Pitch bends | Lyrics | Markers |
|---|---|---|---|---|---|
| Lakh | 2,736 | 2,494 of 2,502 | 1,257 of 1,258 | 373 of 373 | 388 of 390 |
| MAESTRO | 1,276 | 1,274 of 1,274 | | | |
| Groove | 1,150 | 1,045 of 1,045 | | | |
| POP909 | 909 | 834 of 834 | 4 of 4 | | |
| ASAP | 1,302 | 1,290 of 1,290 | | | 1 of 1 |

The controls of a channel that has no notes after them are lost in both, and the lyrics and markers without text are not counted.
`scripts/check_events.py` compares them.

## MusicXML scores

The same with the start, the length and the sounding pitch of each note, without repeats, grace notes nor unpitched percussion.
The other libraries are partitura and music21, which is slower and only read one of every 10 scores or so.

- **Lieder**: songs with piano of the 19th century, of [OpenScore](https://github.com/OpenScore/Lieder).
- **Quartets**: string quartets of [OpenScore](https://github.com/OpenScore/StringQuartets).
- **ASAP**: piano scores.
- **music21**: the MusicXML files that come with music21, from the Middle Ages to the 20th century.

| Collection | Scores | musicaiz reads | Same as partitura | Same as music21 | partitura same as music21 | Equal notes |
|---|---|---|---|---|---|---|
| ASAP | 235 | 235 | 211 of 235 | 11 of 60 | 11 of 60 | 99.95% |
| Lieder | 1,462 | 1,462 | 1,334 of 1,462 | 21 of 60 | 21 of 60 | 99.45% |
| Quartets | 196 | 196 | 165 of 193 | 15 of 53 | 15 of 51 | 98.76% |
| music21 | 654 | 654 | 607 of 652 | 52 of 60 | 52 of 59 | 96.91% |
| **All** | 2,547 | 2,547 | 2,317 of 2,542 | 99 of 233 | 99 of 230 | 98.79% |

*Equal notes* is the mean, over the scores, of the share of the notes that are equal in musicaiz and partitura. music21 has the same notes
as each of the others in less than half of the scores, but its median score has 99.8% of equal notes. In the ones that we looked at, it leaves some ties of chords
without joining.

The repeats and the grace notes, which are new in version 0.8.0, were checked apart in the 1,697 scores of Lieder and ASAP:

- **Grace notes**: 860 of the 864 scores that have them are equal to partitura, and 14,173 of 14,195 grace notes.
- **Repeats**: 333 scores have some sign of repetition. music21 gives an order of the bars in 295, and it is the same one in 280. We looked at 12 of
  the 15 that are different. In 10 of them music21 plays one ending after another, plays one time less or goes back too far, and in the other two
  the signs of the file can be read in more than one way.
- **Several movements in one file**, as in the string quartets of OpenScore: musicaiz goes back to the start of the movement, and music21
  to the start of the file. So they cannot be compared, and we only checked 12 of them by hand.

`scripts/check_repeats.py` compares them.

What is behind the 225 scores that are not equal to partitura, in a sample of one of every three:

- **Parts whose bars have different lengths**, for example a voice in 4/4 over a piano in 12/8, or a file with a bar that is too short in one
  part. musicaiz starts each bar together in all the parts, and the other two let one part move away from the rest. This changes many notes in a few
  scores, and it is most of the notes that are different. In one of the scores partitura and music21 agree and musicaiz does not, and it is because of this.
- **Notes tied to a grace note.** partitura leaves them out and musicaiz reads them.
- **The same pitch tied in two voices at the same time.** Each library joins them in its own way.

musicaiz reads the 2,547 scores, partitura fails in 5 and music21 in 7 of its 240. This check found four errors in the MusicXML reader
of version 0.4.1, which are already corrected in version 0.5.0: it did not read cue notes, it joined ties whose notes do not touch, it did not join the
ties that go from one voice to another, and a rest longer than its bar moved the other parts.

## Humdrum, MEI and complete scores

New in version 1.1.0. The tables are in [the page of the files](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/io/README.md#humdrum-mei-and-what-is-around-the-notes): the notes of 75 Humdrum files are the same as in the
reader of verovio, and after building a score again it still has between 93% and 99% of its slurs, articulations and lyrics.

## Segments

`segment()` with the parameters that it has for every piece, in music that it was not trained with. Nothing was adjusted with these
pieces. The value of a piece is the F1 of the boundaries, without counting its start and its end. The
intervals are 95% bootstrap intervals over the pieces.

- **Distant Listening Corpus** (DLC): 243 movements, from Corelli to the 20th century, with the phrases that
  experts wrote in the score, from 21 collections.
- **POP909**: 834 songs with the phrases that two people annotated for
  [Dai, Zhang and Dannenberg (2020)](https://arxiv.org/abs/2010.07518). The last column is the second person against the first.
- **Essen**: 7,505 folk songs with one voice, with the phrases of the
  [collection](https://github.com/ccarh/essen-folksong-collection). The collection cannot be used commercially, so it was only used to measure.

*Equal parts* cuts every 2, 4, 8 or 16 bars, from the first downbeat or from the first note. The column has the best of the eight for each
row, so it knows more than musicaiz.

**Tolerance of 1 beat**

| Music | Pieces | Bars per phrase | Phrases | Motifs | Equal parts | Second person |
|---|---|---|---|---|---|---|
| **Distant Listening Corpus** | 243 | 6.0 | .422 (.391-.453) | .448 (.422-.473) | .320 (.290-.350), 4 bars |  |
| Baroque | 123 | 4.6 | .376 (.334-.419) | .424 (.387-.463) | .341 (.294-.388), 4 bars |  |
| Classical | 58 | 7.1 | .480 (.425-.537) | .521 (.481-.559) | .281 (.254-.312), 2 bars |  |
| Romantic and 20th century | 62 | 8.0 | .459 (.402-.515) | .425 (.379-.468) | .333 (.263-.405), 8 bars |  |
| Only keyboard | 163 | 7.1 | .462 (.426-.498) | .477 (.449-.507) | .325 (.289-.361), 4 bars |  |
| Other instruments and ensembles | 80 | 4.4 | .341 (.293-.390) | .387 (.344-.433) | .322 (.281-.366), 2 bars |  |
| **POP909** | 834 | 6.4 | .481 (.467-.495) | .449 (.436-.461) | .361 (.343-.381), 4 bars | .831 (.820-.841) |
| **Essen** | 7,505 | 2.2 | .733 (.728-.739) | .737 (.731-.742) | .766 (.759-.772), 2 bars |  |
| Germany | 4,930 | 2.2 | .741 (.734-.748) | .788 (.781-.794) | .853 (.846-.860), 2 bars |  |
| China | 1,847 | 4.0 | .713 (.702-.725) | .602 (.594-.610) | .620 (.604-.637), 4 bars |  |
| Other countries | 728 | 2.2 | .730 (.709-.752) | .733 (.716-.751) | .816 (.795-.835), 2 bars |  |

**Tolerance of 1 bar**

| Music | Pieces | Bars per phrase | Phrases | Motifs | Equal parts | Second person |
|---|---|---|---|---|---|---|
| **Distant Listening Corpus** | 243 | 6.0 | .497 (.470-.525) | .589 (.568-.612) | .531 (.505-.558), 4 bars |  |
| Baroque | 123 | 4.6 | .478 (.438-.520) | .618 (.587-.648) | .590 (.553-.628), 4 bars |  |
| Classical | 58 | 7.1 | .538 (.492-.586) | .629 (.592-.664) | .516 (.475-.555), 4 bars |  |
| Romantic and 20th century | 62 | 8.0 | .495 (.436-.551) | .495 (.451-.536) | .455 (.402-.508), 4 bars |  |
| Only keyboard | 163 | 7.1 | .511 (.478-.546) | .581 (.554-.608) | .523 (.492-.555), 4 bars |  |
| Other instruments and ensembles | 80 | 4.4 | .468 (.420-.515) | .607 (.567-.647) | .582 (.541-.621), 2 bars |  |
| **POP909** | 834 | 6.4 | .610 (.599-.621) | .585 (.575-.595) | .602 (.588-.616), 4 bars | .884 (.877-.890) |
| **Essen** | 7,505 | 2.2 | .791 (.786-.796) | .810 (.806-.815) | .850 (.845-.854), 2 bars |  |
| Germany | 4,930 | 2.2 | .800 (.794-.806) | .872 (.868-.877) | .922 (.918-.926), 2 bars |  |
| China | 1,847 | 4.0 | .762 (.753-.772) | .641 (.633-.649) | .791 (.780-.802), 4 bars |  |
| Other countries | 728 | 2.2 | .800 (.783-.817) | .820 (.807-.833) | .896 (.884-.907), 2 bars |  |

`segment("gpelt")` gets less in the three collections. Its parameters were chosen for long movements of piano sonatas and here
they were left as they are, so its result says little about shorter or simpler pieces:

| Music | Phrases, 1 beat | Motifs, 1 beat | Phrases, 1 bar | Motifs, 1 bar |
|---|---|---|---|---|
| Distant Listening Corpus | .144 (.126-.162) | .170 (.159-.182) | .328 (.302-.355) | .237 (.220-.254) |
| POP909 | .117 (.110-.125) | .135 (.131-.138) | .295 (.284-.306) | .184 (.181-.187) |
| Essen | .005 (.004-.006) | .002 (.002-.003) | .031 (.029-.034) | .087 (.083-.090) |

### What changed in version 1.0

The phrases have a new model, that also learned from songs and that finds the usual length of the phrases of each piece. It was chosen with other pieces. These
ones were measured twice: the first model cut a minuet of the examples every 2 bars, and it was changed with the other pieces, not with these results. F1 of the phrases at 1 beat:

| Music | Version 0.8 | Version 1.0 |
|---|---|---|
| Baroque | .324 (.286-.362) | .376 (.334-.419) |
| Classical | .490 (.444-.536) | .480 (.425-.537) |
| Romantic and 20th century | .475 (.414-.538) | .459 (.402-.515) |
| Other instruments and ensembles | .273 (.229-.316) | .341 (.293-.390) |
| POP909 | .488 (.473-.502) | .481 (.467-.495) |
| Essen | .120 (.116-.124) | .733 (.728-.739) |

It is a big gain in short songs. In the rest the intervals overlap.

### What to expect

- **Phrases** are found better than with equal parts at 1 beat in classical and romantic music, in pop, and in the folk songs of China. In
  Baroque music the difference is small (.376 against .341).
- **At 1 bar the advantage gets smaller or disappears**. It stays in classical and romantic music. In the whole DLC equal parts is
  better (.531 against .497), and in POP909 both are similar (.602 and .610).
- **With several instruments** it is similar to equal parts: the intervals overlap.
- **In folk songs** cutting every 2 bars is still a little better (.766 against .733), and it is better above all in Germany. In China, where the phrases are longer, musicaiz is better
  (.713 against .620).
- **Two people** agree much more with each other than musicaiz with any of them.

### What was left out

- 2 movements of the DLC with only one phrase, and 4 first movements of Beethoven that are also in BPS-FH.
- 75 songs of POP909 whose labels do not have the length of the song.
- 968 songs of Essen: 950 without a single time signature, 17 with only one phrase and 1 without notes.

Jazz, orchestral music, music without bars and performances that do not follow the bars of the file have not been measured.
