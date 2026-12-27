# An assistant that works with scores

A server of the [Model Context Protocol](https://modelcontextprotocol.io) (MCP). With it, an assistant such as Claude can load a score,
analyze it, correct it and save it, or write the notes of a recording, with musicaiz.

## Use

It needs Python 3.11 or later:

````
pip install "musicaiz[mcp,score]"
````

It is new in version 0.8.0. `transcribe_recording` is new in 1.1.0, and since 1.1.1 it also takes direct links to audio files. For recordings that are not WAV, or to use the better models:

````
pip install "musicaiz[mcp,score,audio,piano]"
````

Then you can ask, for example: *Transcribe https://example.org/sonata.ogg, a piano alone, and explain its form.* The pages that play a recording, such as YouTube, do not work.

In Claude Code, choose the folder that has your scores. It cannot read or write out of it:

````
claude mcp add musicaiz -- musicaiz mcp --folder ~/scores
````

[Work with an assistant](https://carlosholivan.github.io/musicaiz/guide/assistants.html) explains how to add it to other programs, with an example.

## Tools

| To | Tools |
|---|---|
| Open, look and save | `load_score`, `transcribe_recording`, `describe_score`, `read_notes`, `draw_score`, `save_score` |
| Analyze | `analyze_harmony`, `find_segments`, `find_fugue`, `find_motifs`, `find_melody`, `rate_difficulty` |
| Evaluate | `measure_score`, `evaluate_folders` |
| Correct | `check_score`, `edit_notes`, `transpose`, `set_signatures`, `align_score`, `undo` |

The changes stay in memory until `save_score` writes a file, and a file that exists is only replaced with `overwrite`.

## How it works

`server.py` has the tools. Each one calls a function of the library and gives its result as short JSON, with bars and beats counted from 1.
`editing.py` makes the changes and looks for errors. The server runs in your computer and sends nothing to the internet (it only downloads the models, and the recordings whose link you give), but
the assistant that uses it receives the notes and the analyses.

The analyses are the ones of the library, with [the same mistakes](https://github.com/carlosholivan/musicaiz/blob/main/README.md#how-good-it-is).

## Accuracy of check_score

`check_score` separates two things. The **errors** are facts: repeated or overlapped notes, very short ones, and bars that do not have the
length of their time signature. The **strange notes** are neither in the chord nor in the scale of the key, and they are only a place to look at first.
To know what they are worth, we moved one note of each piece a semitone, 4 times:

| Music | Pieces | Wrong notes that it finds | Right notes that it points at |
|---|---|---|---|
| Chorales of Bach | 60 | 121 of 240 (50%) | 0.4% |
| Quartets of Haydn, Mozart and Beethoven | 24 | 52 of 96 (54%) | 2.4% |

So it does not see half of the wrong notes. `scripts/validate_strange_notes.py` repeats it.

## Where it fails

- **A corrected score is written again.** Its notes, slurs, articulations, dynamics, pedals, first verse, grace notes and repeats are kept (since version 1.1.0),
  but not the layout of its pages, its chord symbols nor the other verses. Without changes, the original engraving is kept. `save_score` says it.
- **It only works with programs that start it in your computer**, such as Claude Desktop and Claude Code. It does not accept remote connections.
- The assistant can be wrong too. Look at the changes before you replace a file.

Back to the [main page](https://github.com/carlosholivan/musicaiz/blob/main/README.md).
