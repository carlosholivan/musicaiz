Analyze the harmony
===================

The key of the piece
--------------------

.. doctest::

    >>> score.key()
    'G_MAJOR'

It compares how often each pitch class appears with a profile of each key. The profiles are the ones of Krumhansl and
Kessler, and there are others:

.. doctest::

    >>> score.key("temperley"), score.key("a-s")    # Temperley, and Albrecht and Shanahan
    ('G_MAJOR', 'G_MAJOR')

The chords and the changes of key
---------------------------------

``harmony`` returns one chord after another, each one with its key and its Roman numeral:

.. doctest::

    >>> chords = score.harmony()
    >>> for chord in chords[21:25]:
    ...     print(chord.bar, chord.start_sec, chord.key, chord.numeral)
    18 27.0 G major vi
    19 28.5 G major V/V
    20 31.25 G major V64
    21 31.5 G major I6

.. list-table::
    :header-rows: 1
    :widths: 30 70

    * - Attribute
      - Contents
    * - ``key``, ``tonic``
      - the key at that moment, such as ``G major``, and its tonic
    * - ``numeral``
      - the degree with its inversion: ``V65`` is a dominant seventh in first inversion, and ``V/V`` the dominant of
        the dominant
    * - ``degree``
      - the same, without the inversion
    * - ``root``, ``quality``, ``inversion``
      - the chord by itself. The root is a pitch class, where C is 0
    * - ``start_sec``, ``end_sec``, ``bar``
      - when it sounds. There are also ``start_tick`` and ``end_tick``

Cadences
--------

``cadences`` returns the cadence that closes each phrase:

.. doctest::

    >>> for cadence in score.cadences():
    ...     print(cadence.bar, cadence.type.name, cadence.key, cadence.numerals)
    15 PERFECT G major ('V', 'I')
    31 PERFECT G major ('V', 'I')

They can be perfect, imperfect, half, deceptive or plagal. They depend on the phrases and the chords that musicaiz finds,
so check them: in 56 classical pieces with the cadences annotated, 45% of the ones it finds are in the exact place and
68% within one bar, and it finds a third of the ones annotated.

How it works
------------

There is no neural network, so it needs nothing but numpy:

1. Every beat is split in two halves. musicaiz takes the notes that sound in each one, and the lowest note.
2. It compares them with 10 types of chord on the 12 roots.
3. A table says which chords usually follow each other in a key.
4. The Viterbi algorithm chooses the best sequence of keys and chords for the whole piece.

A chord that lasts less than half a beat is not found. The weights were adjusted with sonatas of Beethoven, so expect
worse results in other styles. The measurements are in :doc:`../accuracy`, and the papers that it takes ideas from are in
:doc:`../citing`.

Reference: :func:`musicaiz.harmony.analyze_harmony`.
