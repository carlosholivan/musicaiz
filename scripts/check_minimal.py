"""Uses the main features with a clean install, where only numpy is available."""

import sys
import tempfile
from pathlib import Path

import musicaiz


def main():
    fixtures = Path(sys.argv[1])
    for path, musa in musicaiz.load_many(fixtures, func=musicaiz.load, workers=2, chunksize=1):
        with tempfile.TemporaryDirectory() as folder:
            musa.plot(Path(folder) / "roll.html")
            musa.save(Path(folder) / "copy.musicxml", segments=True, harmony=True)
            musa.save(Path(folder) / "copy.mid")
        print(path.name, musa.key(), musa.segment(), len(musa.harmony()), "chords")
        musa.tokenize("remi")


if __name__ == "__main__":  # the processes of load_many import this file in Windows and macOS
    main()
