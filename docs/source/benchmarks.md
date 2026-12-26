# Benchmarks

How well does a system find the harmony or the form of a piece? Here anybody can compare theirs with others: the pieces,
the folds and the formulas are the same for all, and the scores are calculated from the predictions that each one sends.

```{note}
New in version 0.4.0.
```

## BPS-FH

The first movements of the 32 piano sonatas of Beethoven, with the annotations of
[Chen and Su (2018)](https://github.com/Tsung-Ping/functional-harmony). There are 4 folds: the movements whose number has
the same remainder when it is divided by 4. A system can only learn from the other three.

### Functional harmony

Percentage of the time with the right answer, as the mean of the 4 folds. The **Roman numeral** needs the right degree,
quality and inversion. In parentheses, the 95% confidence interval.

<!-- bps-fh harmony -->

| System | Key | Degree | Quality | Inversion | Roman numeral | Key and numeral | Saw the test pieces | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [musicaiz, harmony\("rules"\)](https://github.com/carlosholivan/musicaiz) | 84.3 | 71.3 | 77.3 | 72.2 | **55.8** (52.6-59.2) | 54.2 | yes | Rules and Viterbi, no neural network. Weights chosen in each fold, but the rules were designed with the odd sonatas |
| [Always the tonic](https://github.com/carlosholivan/musicaiz) | 36.4 | 38.6 | 41.5 | 61.5 | **20.9** (18.7-23.4) | 9.2 | no | The tonic chord of the main key |

<!-- end bps-fh harmony -->

[Chen and Su (2021)](https://doi.org/10.5334/tismir.65) use the same folds. These are the results that they report. We have
not calculated them, and their code chooses the best epoch with the test pieces, which favors them:

| System | Key | Roman numeral |
| --- | --- | --- |
| Harmony Transformer, HT* | 79.1 | 41.7 |
| BTC | 77.7 | 38.0 |
| CRNN | 75.6 | 34.8 |

The rules of musicaiz were designed with the annotations of the odd sonatas. In the even ones, that had no part in that design, it
gets 57.5% of the Roman numerals.

### Phrases

F1 of the boundaries with a tolerance of a quarter note and of a bar, as the mean of the 32 pieces. The start and the end
of the piece do not count.

<!-- bps-fh phrases -->

| System | F1, 1 beat | F1, 1 bar | Saw the test pieces | Notes |
| --- | --- | --- | --- | --- |
| [musicaiz, segment\(\)](https://github.com/carlosholivan/musicaiz) | 34.0 | **40.9** (36.1-46.1) | no | The regression of version 0.8, trained in each fold. The motifs, also with chorales of Bach |
| [G-PELT, segment\('gpelt'\)](https://github.com/carlosholivan/musicaiz) | 11.7 | **23.3** (18.9-27.8) | yes | Default parameters, adjusted with these sonatas |
| [Equal parts](https://github.com/carlosholivan/musicaiz) | 8.0 | **16.2** (11.9-20.7) | no | Segments of the usual length in the other folds |

<!-- end bps-fh phrases -->

### Motifs

<!-- bps-fh motifs -->

| System | F1, 1 beat | F1, 1 bar | Saw the test pieces | Notes |
| --- | --- | --- | --- | --- |
| [musicaiz, segment\(\)](https://github.com/carlosholivan/musicaiz) | 46.6 | **60.5** (56.8-64.1) | no | The regression of version 0.8, trained in each fold. The motifs, also with chorales of Bach |
| [Equal parts](https://github.com/carlosholivan/musicaiz) | 20.8 | **46.9** (43.9-50.1) | no | Segments of the usual length in the other folds |
| [G-PELT, segment\('gpelt'\)](https://github.com/carlosholivan/musicaiz) | 26.9 | **44.4** (40.8-47.8) | yes | Default parameters, adjusted with these sonatas |

<!-- end bps-fh motifs -->

## Add your system

You can send one task or all of them. This
[notebook](https://github.com/carlosholivan/musicaiz/blob/main/examples/benchmark_your_system.ipynb) does all
the steps with a small system.

1. Install musicaiz with `pip install "musicaiz[datasets]"` and write a function that takes a piece and returns your
   predictions:

   ```python
   from musicaiz import benchmarks

   benchmark = benchmarks.load("bps-fh")   # downloads the annotations the first time

   predictions = {"harmony": {}, "motifs": {}}
   for train, test in benchmark.folds():
       model = my_training(train)          # piece.chords, piece.phrases and piece.motifs
       for piece in test:
           # piece.score has the notes, and piece.musa is the same with all the functions of musicaiz
           predictions["harmony"][piece.id] = model.chords(piece)
           predictions["motifs"][piece.id] = model.motifs(piece)

   print(benchmark.score(predictions))
   benchmark.save(predictions, "my_system.json", system="My system", url="https://github.com/me/my-system")
   ```

2. Open a [pull request](https://github.com/carlosholivan/musicaiz) that adds the file to `benchmarks/bps-fh/`, and run
   `python scripts/benchmark_table.py` to update this page. The CI scores it again.

If your system has seen annotations of these sonatas outside of the folds, also from other datasets, say it with
`trained_on_test=True`. It has a column in the table.

### What to predict

All the times are in quarter notes from the first downbeat, so a pickup is negative. `piece.beats(ticks)` converts the
ticks of `piece.musa`.

- **harmony**: a list of `(start, end, key, degree, quality, inversion)`, as `(4.0, 6.0, "c", "7/5", "d7", 0)`. The keys are
  written in lower case in minor. The degrees go from 1 to 7, with `+` or `-` if they are altered, and `7/5` is the seventh of
  the dominant. The qualities are `M`, `m`, `d`, `a`, `D7`, `M7`, `m7`, `h7`, `d7` and `a6`. `piece.chords_from(chords)` converts the
  chords of `musa.harmony()`.
- **phrases** and **motifs**: a list with the start of each one. A phrase starts where the label of the phrase or of the
  section changes, and a motif where any of the three labels does.

### About the annotations

- They are public, so a system could copy them. That is why each row has a link to its code.
- They are one reading of the music. Other experts would write another numeral in some places: here the 6/4 chord of a cadence is
  a tonic, and in other corpora a dominant.
- The phrases of the last repeat of sonata 2 are not annotated, so they are not scored.
- In sonatas 4 and 10 two chords overlap, and the first one counts.
