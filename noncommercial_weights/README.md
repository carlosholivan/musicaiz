# Weights that cannot be used commercially

These files are **not** part of the package of musicaiz and they do not have its license. They are under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), the license of the analyses that they learned from.
musicaiz only downloads them if you ask for them.

| File | Used by | Trained with |
|---|---|---|
| `harmony-1.npz` | `score.harmony("noncommercial")` | The pieces of `harmony()`, and also the [Annotated Beethoven Corpus](https://github.com/DCMLab/ABC) (Neuwirth et al., 2018) and the [Distant Listening Corpus](https://doi.org/10.1038/s41597-025-04976-z) (Hentschel et al., 2025), both CC BY-NC-SA 4.0 |

`python scripts/train_harmony.py path/to/dilemmadata path/to/When-in-Rome --noncommercial --write` trains them again. If you use
them, cite both corpora.

A file is never changed once it is here. New weights get a new number, because the versions of musicaiz that are already
installed check that they download the same file.
