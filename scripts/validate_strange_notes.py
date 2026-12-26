"""How many wrong notes the tool `check_score` of the MCP server finds, and how many right ones it points at.

In each piece, one note is moved a semitone, 4 times. The pieces come with music21, which has to be installed:

    python scripts/validate_strange_notes.py

It takes about a minute with 4 processes.
"""

import random
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import music21

import musicaiz
from musicaiz.io import NoteEvent
from musicaiz.mcp.editing import edit, note_id, strange_notes

SETS = {
    "Chorales of Bach": (["bach/*.mxl"], 60),
    "Quartets of Haydn, Mozart and Beethoven": (["haydn/**/*.mxl", "mozart/**/*.mxl", "beethoven/**/*.mxl"], 24),
}
TIMES = 4


def name(note) -> str:
    return note_id(note.instrument_idx, NoteEvent(note.start_ticks, note.end_ticks, note.pitch))


def measure(file: Path):
    """Notes, notes that it points at, and wrong notes that it finds. None if the piece is too short."""
    warnings.simplefilter("ignore")
    musa = musicaiz.load(file)
    notes = [n for n in musa.notes if not n.is_drum]
    if len(notes) < 60:
        return None
    chance, found = random.Random(file.name), 0
    for _ in range(TIMES):
        note, move = chance.choice(notes), chance.choice([-1, 1])
        change = {"id": name(note), "pitch": note.pitch + move}
        wrong, ids = edit(musa, lambda editor: editor.change([change]))
        found += ids[0] in {name(n) for n, _ in strange_notes(wrong)}
    return len(notes), len(strange_notes(musa)), found


def main():
    corpus = Path(music21.__path__[0]) / "corpus"
    print("| Music | Pieces | Wrong notes that it finds | Right notes that it points at |\n|---|---|---|---|")
    with ProcessPoolExecutor() as pool:
        for label, (patterns, number) in SETS.items():
            files = sorted(f for pattern in patterns for f in corpus.glob(pattern))
            random.Random(0).shuffle(files)
            results = [r for r in pool.map(measure, files[:number]) if r]
            notes, pointed, found = (sum(column) for column in zip(*results))
            total = TIMES * len(results)
            print(f"| {label} | {len(results)} | {found} of {total} ({found / total:.0%}) | {pointed / notes:.1%} |")


if __name__ == "__main__":
    main()
