# The metrics and the listeners

`musicaiz.evaluate` says if generated music is like the reference. Is it also the music that people prefer? This page compares
the metrics with public ratings of listeners, and has a [study](#your-own-study) that you can do with your own model.

**In short:** do not use the metrics to choose the best piece of a model. With more than 5,000 pairs of harmonies, the best metric
agreed with the person 56% of the times, and chance is 50%.

## How it is measured

`evaluate` only uses distances between pieces. If the metrics say something of what people like, the pieces that they prefer
should be closer to the reference. So we calculate the mean distance of each piece to the reference, with the same features
as the `mz-1` protocol, and compare it with the ratings. Nothing was adjusted with these data.

## Harmonies of the Bach Doodle

In the [Bach Doodle](https://magenta.tensorflow.org/datasets/bach-doodle) of Google (CC BY 4.0), people wrote a melody of two bars, a
model added three voices in the style of Bach, and they could say if the result was poor, neutral or good. We take the
people who called one harmony poor and another one good **for the same melody**: 5,166 pairs, in 8 of the 192 parts of the
dataset. The reference is 1,870 fragments of two bars of the chorales of Bach.

*Closer* is how often the good harmony is closer to Bach than the poor one. The 95% interval is ± .014 or less.

| Metric | Closer | p, corrected |
|---|---|---|
| `pitch_entropy_1` | **.558** | < .001 |
| `pitch_entropy_4` | **.541** | < .001 |
| `note_count` | .525 | < .001 |
| `note_length_histogram` | .524 | .002 |
| `note_length_transitions` | .516 | .05 |
| `pitch_count` | .515 | .04 |
| `groove_similarity` | .515 | .03 |
| `ioi` | .512 | .11 |
| `chord_transitions` | .510 | .23 |
| `chords_per_bar` | .510 | .19 |
| `polyphony` | .503 | .73 |
| `scale_consistency` | .500 | 1 |
| `chord_degrees` | .494 | .53 |
| `motif_repetition` | .490 | .23 |
| `pitch_range` | .483 | .02 |
| `pitch_interval` | **.464** | < .001 |
| `pitch_class_histogram` | **.462** | < .001 |
| `pitch_class_transitions` | **.459** | < .001 |
| All together, with weights learned from other people | .563 | |

- **The differences are real but very small.** People prefer harmonies with a few less different notes in each bar, which is also
  what Bach does.
- **Four metrics go the other way.** The good harmonies are a little further from Bach in their pitch classes, in their leaps and
  in their range.
- **Being alike is not the same as being better.** The good harmonies have more notes of the scale than the poor ones in .556 of the
  pairs, but `scale_consistency` gives .500, because `evaluate` counts how far a piece is from Bach and not in which direction.
- **The order does not explain it.** The result is almost the same if the person heard the poor one first or the good one first.
- Parallel fifths and octaves, which are not a metric of `evaluate`, do not predict it either (.496).

`evaluate` compares sets and not pieces, so we also gave it the good harmonies and the poor ones, in 5 groups of about 1,000 pairs. The OA of
the good ones is higher in the 5 groups with 10 metrics, but only by .007 to .025. In `pitch_interval`, the poor ones win in the 5.

`copied_notes` and `empty_bars` cannot be measured here, since fragments of two bars have no copies of 12 notes nor empty bars.

## Generated chorales

[JS Fake Chorales](https://github.com/omarperacha/js-fakes) (CC BY 4.0) has 500 chorales of a model and 4,048 answers of people who had to
say if each one was by Bach. No metric is related with the answers: the largest correlation is .10 (p = .30, corrected).

But this dataset cannot say it either. The answers do not change between chorales more than by chance (chi² = 522 with 499
degrees, p = .23): with about 8 answers for each one, there is no proof that some of them convince more than others.

## What this does not say

- Both datasets compare pieces **of the same model**, that are very alike. A metric can fail here and still tell a good model from a bad one.
- In the Bach Doodle each person rated the harmony of their own melody, once, and nobody controlled how they listened.
- It is one style, Bach, and in the first dataset only two bars.

(your-own-study)=
## Your own study

The [listening_study](https://github.com/carlosholivan/musicaiz/tree/main/listening_study) folder has what is missing: a page to
listen to several models and rate them, and the analysis that compares the ratings with the metrics. It works with any music.

## Repeat it

```console
$ pip install -e . music21 scipy
$ python scripts/validate_listeners.py doodle bach-doodle.jsonl-00*-of-00192.gz    # 0, 24, 48, 72, 96, 120, 144 and 168
$ python scripts/validate_listeners.py chorales js-fakes
```

- Huang, C. A., Hawthorne, C., Roberts, A., Dinculescu, M., Wexler, J., Hong, L., & Howcroft, J. (2019). The Bach Doodle: Approachable
  music composition with machine learning at scale. ISMIR. <https://arxiv.org/abs/1907.06637>
- Peracha, O. (2021). JS Fake Chorales: a synthetic dataset of polyphonic music with human annotation. <https://arxiv.org/abs/2107.10388>
