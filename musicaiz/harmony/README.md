# Harmony

Keys, Roman numerals and cadences of a piece, and the theory behind them: intervals, chords and scales.

## Use

Local keys, Roman numerals and cadences:

````python
for chord in score.harmony():
    print(chord.bar, chord.key, chord.numeral)  # 0 F minor i, 3 F minor V65...

score.cadences()                # the one that closes each phrase
score.harmony("noncommercial")  # more accurate, but its weights cannot be used commercially
score.harmony("rules")          # the method of the versions before, without any training
````

A small neural network, written with numpy, gives the probability of each key, chord and bass note, and the Viterbi
algorithm finds the best sequence for the whole piece. The network learns several related tasks at once, as in
[Micchi et al. (2020)](https://doi.org/10.5334/tismir.45) and
[AugmentedNet (Nápoles López et al., 2021)](https://zenodo.org/records/5624533), and its layers treat
the 12 transpositions in the same way, so it has only 140,000 weights. It was trained only with analyses whose license
allows any use. `noncommercial` also learned from others that forbid the commercial use, and it is downloaded the first time.
[How it works](#harmony-1) explains it step by step.

Chords and scales, without any piece:

````python
from musicaiz.harmony import Chord, Tonality

Chord("Cm7b5").get_notes(inversion=0)
Tonality.E_MINOR.scale_notes("NATURAL")
Tonality.get_chord_from_degree(tonality="E_MINOR", degree="V", scale="NATURAL", chord_type="triad")
````

## How it works

### `harmony()`

1. **The piece is cut in frames of an eighth note.** For each frame and each of the 12 pitch classes there are 10 numbers: how
   long it sounds, if it sounds in the low register, if a note starts, if it is the lowest or the highest note, how full the
   texture is, and where the beats, the bars and the middle of the bars are.
2. **The network looks at the circle of 12 pitch classes.** Its filters use the interval between two classes and not
   their names, so a piece in C major and the same one in F# major get the same analysis, without learning
   from copies in all the keys. The layers look further and further away, up to 189 frames at each side.
3. **It answers four questions at once**: the chord, the bass note, the complete Roman numeral with its key, and if the chord
   changes here. Learning related tasks together is the idea of [Micchi et al. (2020)](https://doi.org/10.5334/tismir.45)
   and [AugmentedNet](https://zenodo.org/records/5624533). To learn, it was also given pieces without the metre or without some notes,
   so that it can read worse files.
4. **The Viterbi algorithm chooses the whole sequence of keys and chords.** It adds how often each chord follows another one in
   the training pieces, a cost for each change of key, larger between distant keys, and the probability of a change of
   chord. The inversion is the most probable bass note while the chord lasts.

It learned from [When in Rome](https://doi.org/10.5334/tismir.165), TAVERN, BPS-FH without its even sonatas, the quartets op. 20 of
Haydn and the chorales of Bach. The circular filters, the frames and the costs are ours, so this is not a copy of any of those papers.

`cadences()` has no network: it looks at the last two bars of each phrase of `segment()` and names the cadence with the last two
chords of `harmony()`.

**The non-commercial weights.** `harmony("noncommercial")` is the same network and the same search. Only the training
changes: it also has the analyses of the Annotated Beethoven Corpus and 1,031 pieces of the Distant Listening Corpus, 1,556
pieces in total. That takes the accuracy from 48.5% to 58.4% in the [245 movements of the test](https://carlosholivan.github.io/musicaiz/accuracy.html).
Those analyses forbid the commercial use, so these weights are not in the package. They are downloaded the first time from
[this folder](https://github.com/carlosholivan/musicaiz/tree/main/noncommercial_weights), 0.3 MB, with a warning, and
their license is [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

## Accuracy

### Harmony

Measured on [BPS-FH](https://github.com/Tsung-Ping/functional-harmony), the first movements of the 32 piano sonatas of Beethoven, with
`python scripts/evaluate_bps_fh.py path/to/BPS_FH_Dataset`. The pieces are built from the note lists of the dataset.

Accuracy over time in the 16 movements with an even number, which were not used to train the network or to adjust
the rules:

| | Key | Root | Triad | Quality | Inversion | All at once |
|---|---|---|---|---|---|---|
| `harmony()` | **84.8%** | **81.5%** | **80.4%** | **81.0%** | **75.4%** | **55.7%** |
| `harmony("rules")` | 81.9% | 80.0% | 78.9% | 76.1% | 73.2% | 53.7% |

The difference is larger in other music, see [Compared with a neural network](#compared-with-a-neural-network).

The segmentation model was trained with these sonatas and chorales, and the parameters of G-PELT and the harmony were
adjusted with these sonatas. [Segments in other music](https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/features/README.md#segments-in-other-music) measures other styles. Expect worse results in MIDI files
that are not aligned with the bars.

### Compared with a neural network

[AnalysisGNN](https://github.com/manoskary/analysisgnn) (Karystinaios et al., 2025) is a graph neural network that analyzes
harmony and form. Both were measured in 245 movements of the
[Distant Listening Corpus](https://doi.org/10.1038/s41597-025-04976-z), from Corelli to Bartók. Neither was trained with
them, but AnalysisGNN was trained with other pieces of the same collections. To repeat it, run
`python scripts/compare_analysisgnn.py path/to/dilemmadata`:

| | musicaiz | musicaiz, `harmony("noncommercial")` | AnalysisGNN |
|---|---|---|---|
| Harmony, all at once (key without mode) | 48.5% | **58.4%** | 54.2% |
| Phrases, F1 at 1 bar | **.497** | the same | .391 |
| Time per sonata, 4 CPU cores | **0.7 s** | the same | 1.1 s |
| Installed size | **55 MB** | the same | 7.4 GB |

**With the weights that anybody can use, AnalysisGNN is more accurate in harmony**: the difference is between 2.6 and 8.6 points (95% confidence interval,
resampling the collections). With `harmony("rules")`, the only method until version 0.4.1, musicaiz gets 42.8%. The root of the
chord is almost the same in both (78.8% and 79.8%), and AnalysisGNN is better above all in the inversions. In phrases
musicaiz is better at 1 bar, between .01 and .22, and at 1 beat the interval includes zero.

**With the non-commercial weights, musicaiz is more accurate**: the difference is between 2.1 and 6.5 points. It is the fairer
comparison, because then both learned from other pieces of the same collections. AnalysisGNN is still better in the inversions
(81.9% and 78.4%). To repeat it, add `--method noncommercial`. These weights have seen the Beethoven sonatas of the first
table, so there is no number for them there.

Use AnalysisGNN if you need the best inversions and have scores with the spelling of the notes. Use musicaiz if you have MIDI
files, many pieces or no PyTorch. The times are the median of 16 sonatas for musicaiz and 18 for AnalysisGNN, and the size of
AnalysisGNN includes the GPU libraries of PyTorch.

## Cite

| If you use | Please cite |
|---|---|
| `harmony()` | Micchi, G., Gotham, M., & Giraud, M. (2020). [Not all roads lead to Rome: Pitch representation and model architecture for automatic harmonic analysis](https://doi.org/10.5334/tismir.45). *Transactions of the ISMIR*, 3(1), 42-54. And Nápoles López, N., Gotham, M., & Fujinaga, I. (2021). [AugmentedNet: A Roman numeral analysis network with synthetic training examples and additional tonal tasks](https://zenodo.org/records/5624533). *ISMIR*, 404-411. Our network is smaller and different, but it takes the tasks from them. |
| The analyses used to train `harmony()` | Gotham, M., Micchi, G., Nápoles López, N., & Sailor, M. (2023). [When in Rome: A meta-corpus of functional harmony](https://doi.org/10.5334/tismir.165). *Transactions of the ISMIR*, 6. Devaney, J., Arthur, C., Condit-Schultz, N., & Nisula, K. (2015). [Theme and variation encodings with Roman numerals (TAVERN)](https://ir.webis.de/anthology/2015.ismir_conference-2015.101/): A new data set for symbolic music analysis. *ISMIR*, 728-734. And BPS-FH, below. |
| `harmony("noncommercial")` | The papers of `harmony()`, and Neuwirth, M., Harasim, D., Moss, F. C., & Rohrmeier, M. (2018). [The Annotated Beethoven Corpus (ABC): A dataset of harmonic analyses of all Beethoven string quartets](https://doi.org/10.3389/fdigh.2018.00016). *Frontiers in Digital Humanities*, 5, 16. And Hentschel et al. (2025), below, for the Distant Listening Corpus. |
| `harmony("rules")` | Raphael, C., & Stoddard, J. (2004). [Functional harmonic analysis using probabilistic models](https://muse.jhu.edu/article/172092). *Computer Music Journal*, 28(3), 45-52. And Uehara, Y. (2024). [Unsupervised learning of harmonic analysis based on neural HSMM with code quality templates](https://arxiv.org/abs/2403.04135). *arXiv:2403.04135*. Our algorithm takes ideas from both, it does not reproduce them. |
| The comparison with AnalysisGNN | Karystinaios, E., Hentschel, J., Neuwirth, M., & Widmer, G. (2025). [AnalysisGNN: A unified music analysis model with graph neural networks](https://arxiv.org/abs/2509.06654). *CMMR*. And Hentschel, J., Rammos, Y., Neuwirth, M., & Rohrmeier, M. (2025). [A corpus and a modular infrastructure for the empirical study of (an)notated music](https://doi.org/10.1038/s41597-025-04976-z). *Scientific Data*, 12, 685. |
| `key()`, method `k-k` (default) | Krumhansl, C. L., & Kessler, E. J. (1982). Tracing the dynamic changes in perceived tonal organization in a spatial representation of musical keys. *Psychological Review*, 89(4), 334-368. |
| `key()`, method `temperley` | Temperley, D. (1999). What's key for key? The Krumhansl-Schmuckler key-finding algorithm reconsidered. *Music Perception*, 17(1), 65-100. |
| `key()`, method `a-s` | Albrecht, J., & Shanahan, D. (2013). The use of large corpora to train a new type of key-finding algorithm: An improved treatment of the minor mode. *Music Perception*, 31(1), 59-67. |
| The BPS-FH dataset | Chen, T. P., & Su, L. (2018). [Functional harmony recognition of symbolic music data with multi-task recurrent neural networks](https://ismir2018.ismir.net/doc/pdfs/178_Paper.pdf). *ISMIR*, 90-97. |

Back to the [main page](https://github.com/carlosholivan/musicaiz/blob/main/README.md). All the papers are in [CITING.md](https://github.com/carlosholivan/musicaiz/blob/main/CITING.md), and how to repeat each number in [scripts](https://github.com/carlosholivan/musicaiz/blob/main/scripts/README.md).
