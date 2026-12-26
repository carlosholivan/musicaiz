# Listening study

Do people prefer the music that the metrics of `musicaiz.evaluate` call better? This folder has a study to find out: a page where
people listen and rate, and the analysis. What is already known is in [the metrics and the listeners](../docs/source/listeners.md).

## Do it

```console
$ pip install -e . music21 scipy
$ python listening_study/build.py study --system fakes=js-fakes/midi --contact "your name and email"
$ python listening_study/analyse.py study --simulate 60     # is it big enough? With invented answers
```

`study/index.html` is one file, without anything external. Put it on any web server, or send it. The participants open it, in English or
Spanish, on a phone or a computer. **Keep `study/key.json` for you** until the end: it says who made each excerpt.

Try it first with two or three people and with another `--seed`, so their answers are not mixed with the real ones.

At the end each participant downloads a file with their answers and gives it to you. If you have a server, `--endpoint https://...`
adds a button that sends the same JSON there by POST. Put all the files in a folder:

```console
$ python listening_study/analyse.py study answers/ --save result.json
```

To study your own models, give a folder for each one. One of them should be real music, that is not in the reference:

```console
$ python listening_study/build.py study --reference real/ --system real=other_real/ --system a=model_a/ --system b=model_b/
```

## The protocol

**Question.** Are the excerpts that people like more closer to the reference, in each metric of the `mz-1` protocol?

**Music.** 32 excerpts of 6 bars of each system, all with the same instrument, tempo and loudness, so only the notes change. By default there are 6
systems that go from good to bad, and a real model can be added with `--system`:

| System | What it is |
|---|---|
| `bach` | chorales of Bach |
| `pitches` | chorales with 10% of the notes moved up to an octave |
| `rhythm` | chorales with 30% of the notes moved or with another length |
| `shuffle` | chorales with their bars in another order |
| `chords` | a small model that knows which chord follows another |
| `voices` | the same for each voice alone, so they do not listen to each other |

`fakes` in the example above are 500 chorales of a neural network, [JS Fake Chorales](https://github.com/omarperacha/js-fakes). They are
CC BY 4.0, so mention them if you publish the page or the results.

No chorale appears twice, and the reference is another 100 chorales that nobody hears.

**Participants.** 60 or more adults, with any musical training. The page asks for their training, how much classical music they listen to and
what they are listening with. It does not ask for names, emails or anything else.

**What they do.** About 15 minutes: two excerpts to practise, 4 of each system in random order, and 3 that come back at the end to
know if they are consistent. They must listen to the end before they answer, from 1 to 7:

1. How much do you like it?
2. Does the music make sense, from start to end?
3. Who do you think wrote it, a computer or a person?

Everything is heard the same number of times if the participants have consecutive numbers: give them the links `index.html?p=1`, `?p=2`
and so on. Without a number, the page chooses one at random.

**Decisions made before the answers.** They are in the first lines of [analyse.py](analyse.py): who counts, which ratings count and what the main
result is. If you change something, do it before looking at the answers and say so in the paper.

**Why these sizes.** With invented people whose ratings of the same piece change by 1.2 points, and 7 systems, this is how often the study
finds a metric (p < .05, corrected for all of them) that has this real correlation with what people like:

| Excerpts of each system | People | .2 | .3 | .4 | .5 |
|---|---|---|---|---|---|
| 16 | 30 | 8% | 30% | 56% | 87% |
| 16 | 100 | 12% | 38% | 70% | 92% |
| 32 | 30 | 18% | 44% | 80% | 98% |
| **32** | **60** | 26% | 62% | 92% | 100% |

More excerpts help more than more people. A correlation under .3 can be missed, so say that it was not found, not that it does not exist.

## Before you start

- If you will publish it, ask the ethics committee of your university first. Many journals want the approval before the first participant.
- Register the protocol before collecting answers, for example in OSF, so everybody can see that nothing was chosen later.
- Read the text of the first page and change it if your institution asks for another consent: it is in [page.html](page.html).
