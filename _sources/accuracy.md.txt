# Accuracy

## Form, voices, melody, fugues, motifs and difficulty

```{include} ../../musicaiz/features/README.md
:start-after: "## Accuracy"
:end-before: "## Cite"
```

## Harmony of a piece

```{include} ../../musicaiz/harmony/README.md
:start-after: "## Accuracy"
:end-before: "## Cite"
```

## Performances

```{include} ../../musicaiz/rhythm/README.md
:start-after: "## Accuracy"
:end-before: "## Cite"
```

## Recordings

```{include} ../../musicaiz/audio/README.md
:start-after: "## Accuracy"
:end-before: "## License of the models"
```

## Files

```{include} ../../musicaiz/io/README.md
:start-after: "## Accuracy"
:end-before: "Back to the"
```

## Compare your system

Since version 0.4.0, `musicaiz.benchmarks` gives anybody the same pieces, folds and
formulas, and there is a [public table](https://carlosholivan.github.io/musicaiz/benchmarks.html) with the results. It
matches the levels and the ends of the pieces a bit differently, so its numbers are not the ones above:

````python
benchmark = musicaiz.benchmarks.load("bps-fh")
predictions = benchmark.predict(lambda piece: {"harmony": piece.chords_from(piece.musa.harmony())})
print(benchmark.score(predictions))
````

This [notebook](https://github.com/carlosholivan/musicaiz/blob/main/examples/benchmark_your_system.ipynb)
writes a small system and measures it.
