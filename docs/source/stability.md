# Stability

What you can rely on from version 1.0, and what is going to change.

## Versions

The versions have three numbers, as in [semantic versioning](https://semver.org):

| Version | What can change |
|---|---|
| 1.0.**1** | errors are corrected |
| 1.**1**.0 | there are new functions and new optional parameters, and the models can be better. Your code keeps working |
| **2**.0.0 | what was deprecated is removed |

- **What is public** is what the [reference](reference.rst) has: the names that you can import from `musicaiz` and from its modules, their parameters and their
  attributes. A test compares all of them with a list before each version.
- **What is not public** are the names that start with `_`, the modules `musicaiz.utils`, `musicaiz.wrappers`, `musicaiz.models` and `musicaiz.mcp`, the scripts, the demo, the
  names of the files with the weights, and the text of the errors and of the warnings. They can change in any version.
- **Python**: a version of Python that does not receive security updates any more can be left out in a minor version.

## The numbers can improve

The functions with a trained model (`segment`, `harmony`, `voices`, `melody`, `difficulty`, `detect_beats`) and the ones with rules (`fugue`, `motifs`, `cadences`) can give
another answer in a minor version, when they are more accurate. The release notes always say it, with the results before and after. The same version always gives the same answer.

If you publish numbers, write the version that you used, and fix it to repeat them:

```console
$ pip install musicaiz==1.0.0
```

`musicaiz.evaluate` is stricter, because its tables are compared between papers. Its protocol has a name, `mz-1`, that is in every table. What `mz-1` calculates does not change. If one day it has to, it
will have another name.

## What the results have in common

Every analysis gives objects with the same names:

| Attribute | What it is |
|---|---|
| `start_tick`, `end_tick` | where it starts, and where it ends. The end is not included |
| `start_sec`, `end_sec` | the same in seconds |
| `start_bar`, `end_bar` | its first and its last bar, both included. **The first bar of the piece is 0** |
| `notes` | its notes, if they are a melody |
| `to_dict()` | everything with only numbers, texts, lists and dictionaries |

- It is the same in `Segment`, `ChordLabel`, `Occurrence` (of motifs and fugues) and `Episode`. A `Cadence` is a moment, so it has `tick`, `sec` and `bar`.
- `to_dict()` is ready for JSON and for a table of pandas:

  ```python
  import pandas

  pandas.DataFrame([chord.to_dict() for chord in score.harmony()])
  ```

- **Keys** have two names. `score.key()` gives the one of `musicaiz.harmony.Tonality`, such as `F_SHARP_MINOR`, and the chords and cadences have a `key` that is easier to
  read, `F# minor`. Their `tonality` has the first one.
- **When there is no answer**, a list is empty: a piece without cadences gives `[]`. If the question makes no sense, there is a `ValueError` that says why: the
  key of a piece that only has drums, or the subject of a piece that is not a fugue.

## Deprecated

They work until version 2.0, with a `DeprecationWarning` that says what to use:

| Deprecated | Use |
|---|---|
| the module `musicaiz.eval` | [`musicaiz.evaluate`](guide/evaluate.rst). The numbers are not the same, because the protocol is other |
| `score.predict_key("temperley")` | `score.key("temperley")` |
| `score.writemidi(path)` | `score.save(path)` |
| `score.bar_beats_subdivs_analysis()` | `score.bars`, `score.beats` and `score.time_signature_changes` |
| `features.StructurePrediction` | `score.segment("gpelt")` |
| `features.predic_time_sig_numerator` | `features.predict_time_sig_numerator` |
| `algorithms.predict_chords` | `score.harmony()` |
| `converters.musa_to_prettymidi` | `score.to_pretty_midi()` |

To find them in your code, run your tests with `python -W error::DeprecationWarning`.

## From 0.8 to 1.0

Code that works with 0.8 should work with 1.0, but some results are other:

- **`segment()`** finds the phrases with a new model, so they are in other places, and the motifs too.
- **`key()`** gives a `ValueError` in pieces where every key is equally good, like a chromatic scale. It was a `ZeroDivisionError`.
- **`fugue.episodes`** has objects with bars and seconds. They can still be used as pairs, `for start, end in fugue.episodes`.
- **`score.instruments[0].notes`** has the notes of the instrument. It was always empty.
- **Names with `_`** are not in the lists of `features`, `algorithms` and `rhythm` any more.
