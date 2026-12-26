# The 20 metrics of `evaluate`

What each metric of `musicaiz.evaluate` calculates, which errors it notices, which ones it does not, and which metrics
say almost the same. To learn how to use them, start with [the guide](guide/evaluate.rst).

## The metrics at a glance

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

## How two sets are compared

Every piece is described with the 20 features below. For each one, three lists of Euclidean distances are calculated: between
every two generated pieces ($gg$), between every two reference pieces ($rr$), and between each generated piece
and each reference one ($gr$). A Gaussian kernel turns each list into a density $f$, all with the same bandwidth and the
same 512 points. Then

$$
\mathrm{OA} = \min\Big(\int \min(f_{gg}, f_{gr}),\ \int \min(f_{rr}, f_{gr})\Big)
\qquad
\mathrm{KLD} = \max\Big(\int f_{gg} \log\frac{f_{gg}}{f_{gr}},\ \int f_{rr} \log\frac{f_{rr}}{f_{gr}}\Big)
$$

An OA of 1 and a KLD of 0 mean that both sets are alike. Real music against real music does not reach 1, so every result
comes with its *floor*: the mean of 20 random splits of the reference in two halves. These formulas are the `mz-1` protocol and never change.

## The formulas

A piece has $N$ notes. Note $i$ has the pitch $p_i$ (in semitones), the start $s_i$ and the length $d_i$ (in quarter
notes). Notes are followed inside each track, sorted by start and then by pitch. Drums only count in the
metrics of rhythm and in `note_count` and `empty_bars`. $H(x) = -\sum_c x_c \log_2 x_c$ is the entropy.

### Pitch

| Metric | Formula | Values |
|---|---|---|
| `pitch_count` | number of different $p_i$ | 1 to 128 |
| `pitch_range` | $\max_i p_i - \min_i p_i$ | 0 to 127 semitones |
| `pitch_class_histogram` | $h_c = \sum_{i:\, p_i \bmod 12 = c} d_i \,/\, \sum_i d_i$ | 12 shares |
| `pitch_class_transitions` | $T_{ab}$ = share of the consecutive notes that go from the class $a$ to the class $b$ | 12 x 12 shares |
| `pitch_interval` | mean of $\lvert p_{i+1} - p_i \rvert$ | semitones |
| `pitch_entropy_1` | mean over the bars of $H(\text{pitch classes of the notes that start in the bar})$ | 0 to 3.58 bits |
| `pitch_entropy_4` | the same, for every 4 bars in a row | 0 to 3.58 bits |
| `scale_consistency` | $\max_S \lvert\{i : p_i \bmod 12 \in S\}\rvert / N$, over the major and natural minor scales $S$ | 0 to 1 |

### Rhythm and texture

| Metric | Formula | Values |
|---|---|---|
| `note_count` | $N$ | notes |
| `ioi` | mean of $u_{j+1} - u_j$, where $u$ are the different starts | quarter notes |
| `note_length_histogram` | share of the notes whose $d_i$ is closest to each of 12 lengths: whole to 16th, dotted half to dotted 16th, and triplets | 12 shares |
| `note_length_transitions` | share of the consecutive notes that go from one of those lengths to another | 12 x 12 shares |
| `groove_similarity` | mean, over the pairs of bars $a, b$ of the same length, of $1 - \frac{1}{Q} \sum_{q=1}^{Q} \lvert o_{aq} - o_{bq} \rvert$, where $o_{aq}$ is 1 if a note starts in the 16th $q$ of the bar $a$ | 0 to 1 |
| `polyphony` | $\sum_p (\text{time where the pitch } p \text{ sounds}) \,/\, (\text{time where anything sounds})$ | 1 or more |
| `empty_bars` | bars where nothing sounds / bars | 0 to 1 |

### Copies

| Metric | Formula | Values |
|---|---|---|
| `copied_notes` | share of the notes that are inside a fragment of 12 notes that is also in a reference piece, with the same intervals and times, in any key | 0 to 1 |

It is not compared with OA or KLD. Look at the share of copied notes, next to the one that the reference has inside itself.

### Harmony and structure

They use the analysis of musicaiz, which makes mistakes.

| Metric | Formula | Values |
|---|---|---|
| `chord_degrees` | share of the time of each root, in semitones from the tonic of the local key, in major and in minor | 24 shares |
| `chord_transitions` | share of the consecutive chords of the same key that go from one of those roots to another | 12 x 12 shares |
| `chords_per_bar` | chords / bars | chords |
| `motif_repetition` | mean over the motifs $m$ of $\max_{n \neq m} \lvert m \cap n \rvert / \lvert m \cup n \rvert$, where a motif is its set of (start in 16ths, pitch class). They are the motifs of `segment()` in version 0.8, so the metric does not change | 0 to 1 |

## Which errors they notice

Half of the pieces were damaged in a single way and compared with the other half. The figure has the OA that each metric
loses, compared with the same pieces without damage, when 30% of the notes or bars are damaged:

```{image} ../images/metrics_sensitivity.png
:class: on-white
:alt: OA that each of the 19 metrics loses with each of nine kinds of damage, in chorales of Bach and in pop songs. The numbers are in the tables below
```

The damages are:

- **Pitches up to an octave away** and **a semitone away**: random wrong notes, far or close.
- **Change of key**: the last 30% of the piece is transposed.
- **Starts and lengths**: notes that move up to a beat and change their length.
- **Shorter notes**: notes with half of their length.
- **Missing notes** and **empty bars**.
- **Bars in another order**.
- **Stuck in a loop**: the last 30% of the piece repeats the same bar.

What to take from it:

- **No metric is enough.** Each error is noticed by a few metrics and ignored by the rest. Look at the whole table, not at the average.
- **Wrong notes**: `scale_consistency`, `pitch_class_transitions` and `pitch_entropy_4` in both sets. If the notes are far, also `pitch_count` and
  `pitch_range`. `pitch_interval` hardly notices errors of a semitone.
- **Rhythm**: `note_length_transitions` and `note_length_histogram`. `groove_similarity` is the best one in the chorales, where all the
  notes are on the grid, but it loses only .12 in POP909, whose notes are played and are already off the grid.
- **Missing notes**: `polyphony`. `note_count` alone notices them much less.
- **Change of key**: almost only `scale_consistency`.
- **Bars in another order are the weak point.** Only `motif_repetition` and `chord_transitions` react, and in the chorales they
  hardly do. None of the 19 metrics measures the order of a whole piece.
- **A model stuck in a loop is noticed little**: no metric loses more than .27. Look also at `copied_notes` and listen to the pieces.
- **The damages do not cost the same in all music.** `motif_repetition` loses .80 with wrong notes in pop songs, which repeat their motifs
  exactly, and .36 in chorales.

### OA with 30% of damage

In bold, the damages that lower the OA by .20 or more.

**177 chorales of Bach against other 177**

| Metric | No damage | Octave | Semitone | Key | Starts | Shorter | Missing | Empty | Order | Loop |
|---|---|---|---|---|---|---|---|---|---|---|
| `pitch_count` | .98 | **.37** | **.59** | **.77** | .98 | .98 | .97 | .96 | .98 | .96 |
| `pitch_class_histogram` | .98 | .83 | **.52** | .84 | .98 | .98 | .97 | .97 | .98 | .95 |
| `pitch_class_transitions` | .97 | **.62** | **.36** | .82 | .96 | .97 | .94 | .94 | .97 | .90 |
| `pitch_range` | .97 | **.37** | .94 | .91 | .97 | .97 | .95 | .93 | .97 | .95 |
| `pitch_interval` | .98 | **.03** | .98 | .98 | .95 | .98 | .82 | .91 | .91 | .90 |
| `note_count` | .97 | .97 | .97 | .97 | .97 | .97 | .80 | .85 | .97 | .97 |
| `ioi` | .97 | .97 | .97 | .97 | **.58** | .97 | .94 | **.71** | .97 | .98 |
| `note_length_histogram` | .97 | .97 | .97 | .97 | **.55** | **.64** | .97 | .98 | .97 | .97 |
| `note_length_transitions` | .96 | .96 | .96 | .96 | **.36** | **.46** | .96 | .97 | .96 | .96 |
| `pitch_entropy_1` | .98 | .87 | **.69** | .98 | .98 | .98 | .79 | .98 | .98 | .98 |
| `pitch_entropy_4` | .98 | **.29** | **.06** | .94 | .98 | .98 | .97 | .90 | .98 | .93 |
| `groove_similarity` | .97 | .97 | .97 | .97 | **.11** | .97 | .96 | **.72** | .97 | .96 |
| `polyphony` | .97 | .92 | .92 | .97 | **.70** | **.20** | **.14** | .94 | .97 | .94 |
| `scale_consistency` | .98 | **.40** | **.07** | **.49** | .98 | .98 | .98 | .97 | .98 | .98 |
| `empty_bars` | .99 | .99 | .99 | .99 | .99 | .99 | .97 | **.03** | .99 | .99 |
| `chord_degrees` | .97 | .86 | **.70** | .93 | .94 | .97 | .94 | .84 | .96 | .86 |
| `chord_transitions` | .98 | .83 | **.71** | .97 | .94 | .98 | .93 | .84 | .94 | **.70** |
| `chords_per_bar` | .98 | .90 | .85 | .98 | .81 | .98 | .88 | **.75** | .98 | .97 |
| `motif_repetition` | .98 | **.70** | **.62** | .85 | **.43** | .97 | .81 | .82 | .89 | .79 |

**177 songs of POP909 against other 177**

| Metric | No damage | Octave | Semitone | Key | Starts | Shorter | Missing | Empty | Order | Loop |
|---|---|---|---|---|---|---|---|---|---|---|
| `pitch_count` | .97 | **.19** | **.46** | **.77** | .97 | .97 | .98 | .99 | .97 | .95 |
| `pitch_class_histogram` | .97 | **.73** | **.41** | .79 | .96 | .97 | .97 | .97 | .97 | .97 |
| `pitch_class_transitions` | .98 | **.53** | **.20** | **.70** | .92 | .98 | .94 | .98 | .97 | **.71** |
| `pitch_range` | .99 | **.60** | .98 | .98 | .99 | .99 | .98 | .98 | .99 | .96 |
| `pitch_interval` | .97 | **.53** | .97 | .97 | .95 | .97 | .94 | .95 | .94 | .89 |
| `note_count` | .97 | .97 | .97 | .97 | .97 | .97 | **.73** | **.61** | .97 | .95 |
| `ioi` | .98 | .98 | .98 | .98 | .86 | .98 | .96 | **.69** | .98 | .98 |
| `note_length_histogram` | .97 | .97 | .97 | .97 | **.67** | .86 | .97 | .96 | .97 | .87 |
| `note_length_transitions` | .96 | .95 | .96 | .96 | **.62** | .85 | .95 | .97 | .95 | **.73** |
| `pitch_entropy_1` | .98 | .81 | **.77** | .98 | .99 | .98 | .86 | .93 | .98 | .97 |
| `pitch_entropy_4` | .99 | **.64** | **.46** | .98 | .99 | .99 | .95 | **.77** | .94 | .91 |
| `groove_similarity` | .97 | .97 | .97 | .97 | .85 | .97 | .91 | **.69** | .97 | .97 |
| `polyphony` | .98 | .98 | .97 | .98 | .93 | **.74** | **.30** | **.69** | .98 | .92 |
| `scale_consistency` | .94 | **.31** | **.09** | **.47** | .94 | .94 | .94 | .95 | .94 | .95 |
| `empty_bars` | .96 | .96 | .96 | .96 | .96 | .95 | .92 | **.00** | .95 | .97 |
| `chord_degrees` | .95 | .82 | **.62** | .94 | .90 | .95 | .93 | .94 | .93 | **.75** |
| `chord_transitions` | .97 | **.49** | **.32** | .94 | **.77** | .95 | .86 | .82 | **.71** | .96 |
| `chords_per_bar` | .96 | .86 | .83 | .96 | .95 | .97 | .96 | .89 | .91 | .86 |
| `motif_repetition` | .98 | **.19** | **.18** | .94 | **.22** | .98 | **.38** | **.41** | **.34** | .91 |

## Which ones say the same

Spearman correlation between the distances of each pair of metrics, which are the only thing that OA and KLD use. With 1,
both metrics sort the pairs of pieces in the same way, and one of them would be enough. These are all the
pairs with more than .40 in one of the two sets:

| Metric | Metric | Chorales | POP909 |
|---|---|---|---|
| `note_length_histogram` | `note_length_transitions` | .96 | .90 |
| `pitch_class_histogram` | `pitch_class_transitions` | .93 | .92 |
| `pitch_entropy_1` | `chords_per_bar` | .53 | .71 |
| `chord_degrees` | `chord_transitions` | .43 | .58 |
| `pitch_entropy_1` | `pitch_entropy_4` | .21 | .74 |
| `ioi` | `note_length_histogram` | .53 | .36 |
| `pitch_entropy_4` | `chords_per_bar` | .15 | .75 |
| `ioi` | `note_length_transitions` | .47 | .27 |
| `pitch_count` | `scale_consistency` | .15 | .48 |
| `scale_consistency` | `chord_degrees` | .48 | .01 |
| `pitch_entropy_4` | `scale_consistency` | .43 | -.01 |

- `pitch_class_transitions` and `pitch_class_histogram`, and `note_length_transitions` and `note_length_histogram`, sort the pieces
  almost in the same way. Do not count them as two proofs. The transitions notice more damages, so if you only have
  room for one, keep the transitions.
- The metrics of harmony and entropy agree more in pop songs than in chorales. The correlations depend on the music, so
  calculate them with your own reference.
- `empty_bars`, `motif_repetition` and `pitch_interval` say something that no other metric says.

## What they cannot say

- They say if two sets are **alike**, not if the music is good. Compared with [the opinion of listeners](listeners.md), no metric is
  a judge of single pieces.
- They were checked with four-part chorales and with piano arrangements of pop songs. In other music, look first at the floor and
  at the damages with your own reference, with the script below.
- Each damage was measured alone. A real model makes several errors at once.

## Repeat it

```console
$ pip install musicaiz music21
$ python scripts/describe_metrics.py                          # chorales, about 3 minutes with 4 cores
$ python scripts/describe_metrics.py path/to/POP909/*/???.mid     # or your own reference
$ python scripts/validate_evaluation.py                       # the test that each metric had to pass
```

The definitions come from the papers listed in the [reference](evaluation.rst). `copied_notes`, `chord_degrees`,
`chord_transitions`, `chords_per_bar`, `empty_bars` and `motif_repetition` are our own implementation.
