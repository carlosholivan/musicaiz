Know how difficult it is
========================

``difficulty`` says how difficult a score is to play, and why:

.. doctest::

    >>> difficulty = score.difficulty()
    >>> difficulty.level, round(difficulty.score)
    ('beginner', 25)
    >>> causes = difficulty.hardest.causes
    >>> sorted(causes, key=causes.get, reverse=True)[:2]     # what counts the most
    ['hands', 'range']

The score goes from 0 to 100. The causes are points, and all of them together are the score:

- **speed**: how many times each hand plays in a second, in the fast moments.
- **movement**: how far and how fast the hand moves.
- **chords**: how many notes it plays together, and how much it opens.
- **hands**: how much the second hand plays, and if it is different from the first one.
- **rhythm**: different lengths, and notes off the beat.
- **keys**: black keys, and notes out of the scale.
- **range**: from the lowest note to the highest one.

Several instruments
-------------------

Each instrument has its own result, and the piece has the one of the hardest instrument:

.. code-block:: python

    difficulty = musicaiz.load("quartet.musicxml").difficulty()
    for part in difficulty.parts:
        print(part.name, round(part.score), part.level)
    difficulty.hardest.name

Two tracks of piano are the two hands of the same person, if each one can be played with one hand. The drums are not analyzed.

How far to trust it
-------------------

- The level was learned from pieces for piano, with the three levels of MuseScore. It is not the grade of an exam.
- For **other instruments**, use the score to compare parts for the same instrument. The level has not been checked.
- It only knows the notes and the tempo of the file. It does not see trills, grace notes, bows, fingerings or expression.
- A recorded performance needs ``align`` first, see :doc:`performances`.

How it works is in :doc:`../how_it_works`, the measurements in :doc:`../accuracy`, and the paper that it takes the idea from in :doc:`../citing`.
Reference: :func:`musicaiz.features.find_difficulty`.
