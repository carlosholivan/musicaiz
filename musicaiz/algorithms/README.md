# Algorithms

The simple methods, without any training, that other modules use.

## Use

````python
from musicaiz.algorithms import key_detection

score = musicaiz.load("sonata.mid")
key_detection(score.notes, method="temperley")  # or "k-k", "a-s", "5ths". score.key() is the same
````

| File | What it does |
|---|---|
| [key_profiles.py](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/algorithms/key_profiles.py) | the key of a list of notes, comparing how long each pitch class sounds with a profile of each key |
| [chord_prediction.py](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/algorithms/chord_prediction.py) | the chord of each beat, comparing its notes with the ones of every chord |
| [harmonic_shift.py](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/algorithms/harmonic_shift.py) | moves notes to other key, scale and chords, keeping the place of each note in its chord |

For the Roman numerals of a piece use `score.harmony()`, of the module [harmony](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/harmony/README.md), which is more accurate.

## Cite

| If you use | Please cite |
|---|---|
| `key()`, method `k-k` (default) | Krumhansl, C. L., & Kessler, E. J. (1982). Tracing the dynamic changes in perceived tonal organization in a spatial representation of musical keys. *Psychological Review*, 89(4), 334-368. |
| `key()`, method `temperley` | Temperley, D. (1999). What's key for key? The Krumhansl-Schmuckler key-finding algorithm reconsidered. *Music Perception*, 17(1), 65-100. |
| `key()`, method `a-s` | Albrecht, J., & Shanahan, D. (2013). The use of large corpora to train a new type of key-finding algorithm: An improved treatment of the minor mode. *Music Perception*, 31(1), 59-67. |

Back to the [main page](https://github.com/carlosholivan/musicaiz/blob/main/README.md). All the papers are in [CITING.md](https://github.com/carlosholivan/musicaiz/blob/main/CITING.md), and how to repeat each number in [scripts](https://github.com/carlosholivan/musicaiz/blob/main/scripts/README.md).
