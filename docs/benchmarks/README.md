# musicaiz, research systems and commercial tools

How musicaiz does against other systems, in drawings. Each number has one of two origins:

- **Solid bars were measured by us**, with the script that [Reproduce](#reproduce) names. When both bars of a block are solid, the systems had the same pieces and the same measure.
- **Hatched bars were published by others**, in the paper or page that is linked here. The measure is the same unless we say it, but the pieces can be different.

A system without a number that can be compared has no bar. [What has no bar](#what-has-no-bar) says which ones, and why. December 2026, musicaiz 0.8.0.

![musicaiz and a research system in nine tasks](overview.png)

musicaiz is ahead in four of the nine corners (phrases, countersubject, occurrences of the motifs and downbeats) and behind in five. In the phrases the difference is not
clear. The rival changes from corner to corner: it is the best one that we could compare in each task.

## Harmony

![Six measures of the harmony, musicaiz and AnalysisGNN](harmony.png)

With the weights that anybody can use, [AnalysisGNN](https://arxiv.org/abs/2509.06654) is more accurate. With the non-commercial ones, which learned from the same collections as AnalysisGNN,
musicaiz is better in the root, the quality, the chord and everything at once. In the key the difference is not clear, and in the inversions AnalysisGNN is still better.

## Analysis

![Bars for harmony, phrases, fugues, motifs, voices and beats](analysis.png)

| Block | The other systems | To read it well |
|---|---|---|
| Harmony, phrases | [AnalysisGNN](https://arxiv.org/abs/2509.06654), measured by us | In phrases, the confidence interval of the difference includes zero (-.078 to +.236): neither is clearly better |
| Roman numerals | Harmony Transformer, BTC and CRNN, from [Chen and Su (2021)](https://doi.org/10.5334/tismir.65) | The same folds. The rules of musicaiz were designed with the odd sonatas; in the even ones they get 57.5. The other three chose their best epoch with the test pieces |
| Fugues | The algorithm of [Giraud et al. (2015)](https://doi.org/10.1162/COMJ_a_00300), measured by us in the analyses that [their page](https://www.algomus.fr/fugues/bach/index.html) shows | The 12 fugues that were not used to design `fugue()`. In the 24, the entries are almost the same: musicaiz .903 and theirs .912. The reference is also of those authors |
| Motifs | [Hsiao et al. (2023)](https://archives.ismir.net/ismir2023/paper/000032.pdf), and COSIATEC in the same paper | `motifs()` was adjusted with 16 of the 32 sonatas. In the other 16 it gets 53.2 and 36.0 |
| Voices | [Karystinaios et al. (2023)](https://arxiv.org/abs/2304.14848), and McLeod and Steedman (2016) in the same paper | The same collections, maybe other editions. In the fugues they used 12 and we used 24 |
| Beats | [Murgul and Heizmann (2025)](https://arxiv.org/abs/2507.00466), and PM2S (Liu et al., 2022) in the same paper | They were trained with other pieces of ASAP, and measured in some of them. musicaiz was not trained with ASAP, and it is measured in 431 performances |

## Notes of a recording

![Bars for three collections of recordings](transcription.png)

**The networks are not ours**: `transcribe()` runs [Transkun](https://arxiv.org/abs/2404.09466), [YourMT3+](https://arxiv.org/abs/2407.04822) and [Basic Pitch](https://arxiv.org/abs/2203.09893), so the merit is of their authors.
The numbers of [Melodyne](https://www.celemony.com/), a commercial program, and MT3 are from table 2 of [Gardner et al. (2022)](https://arxiv.org/abs/2111.03017). They used Melodyne 5.1.1 with its default settings, 30 recordings
of MAESTRO and 30 of Slakh, and all of URMP. We used 25 performances of MAESTRO (120 seconds of each), 26 songs of Slakh (60 seconds, without the drums) and the 9 groups of URMP
that YourMT3+ kept for its test. Melodyne is made to edit sound and not to write scores, and a newer version could be better.

## Commercial transcription

![Bars of the tests of Songscription and Klangio](commercial.png)

These are tests of two companies that sell transcription, [Songscription](https://www.songscription.ai/blog/state-of-the-art-music-transcription) (9 October 2026) and
[Klangio](https://klang.io/blog/music-transcription-benchmark-2026/) (22 October 2026). **Nobody independent has repeated them**, and some of their recordings are private. We show them because both include models that musicaiz can use:

- With several instruments, in the test of Songscription, its own service and Mirelo are ahead of YourMT3+, and Klangio is almost the same (0.6 points).
- In piano, in the same test, Songscription and Klangio are far ahead of YourMT3+ and Basic Pitch. Neither test has Transkun, which is what `transcribe(model="piano")` uses, so we do not know which one is better.
- **To write a score, the commercial ones are much better** than YourMT3+ with MuseScore. Nobody has measured the scores that musicaiz writes with `align()`, and [they have to be corrected by hand](../../musicaiz/audio/README.md#where-it-fails).

These numbers cannot be compared with the ones of the drawing before: the recordings and the measures are different.

## Time

![Bars of time](speed.png)

Measured by us, and the times of all the libraries are in [the complete comparison](../source/comparison.md#speed). The first number of musicaiz and the one of symusic are only to read the file. The next ones
also make a Python object for each note. A commercial service has no bar, because its time includes sending the file and waiting for a turn.

## What has no bar

| Task | Commercial tools | Research systems |
|---|---|---|
| Keys and Roman numerals of a score | We did not find any with a published accuracy. [One study](https://sol.sbc.org.br/index.php/sbcm/article/download/43948/43711/) measures the chords that the API of Music AI finds in recordings of songs. It is another task, with other music, so it cannot be put beside ours | [Compared](#harmony) |
| Sections, phrases and motifs of a score | We did not find any with a published accuracy. The ones that we found divide recordings of songs | [Compared](#analysis) |
| Fugues, voices | We did not find any | [Compared](#analysis) |
| Difficulty | We did not find any with a published accuracy | [RubricNet](https://arxiv.org/abs/2408.00473) gets 41.4% in 9 levels, and `difficulty()` 83.5% in 3 levels of other pieces. **These two numbers cannot be compared** |
| Main melody | We did not find any | We have not looked for one with the same songs |
| Notes of a recording | [Melodyne](#notes-of-a-recording), and [the tests of two companies](#commercial-transcription) | [Compared](#notes-of-a-recording) |

**We have not run any commercial tool.** Klangio gives access to its API only after asking for it, and the pages of Klangio, Songscription and AnthemScore cannot be reached from the machine where we measure.
We also would have to read what their conditions say about tests before using a free trial for this.

If you know a system that is missing, or have better numbers of one, [open an issue](https://github.com/carlosholivan/musicaiz/issues).

## Reproduce

All the numbers are in [results.json](results.json), with the source of each one. To draw them again:

````
pip install matplotlib
python docs/benchmarks/draw.py
````

| Drawing | Script | Data |
|---|---|---|
| Harmony and phrases, with AnalysisGNN | `scripts/compare_analysisgnn.py`, and again with `--method noncommercial` | DLC |
| Roman numerals | `scripts/benchmark_table.py` | BPS-FH |
| Fugues, both systems | `docs/benchmarks/compare_fugues.py fugues.html bach-wtc-fugues`, 6 seconds | fugues in Humdrum, and the page of Algomus |
| Motifs, voices, beats, notes of a recording, time | [the scripts](../../scripts/README.md) of each one | |

The harmony, the phrases and the fugues were measured again for this page, with version 0.8.0. The others are the ones that musicaiz already had in its documentation.
