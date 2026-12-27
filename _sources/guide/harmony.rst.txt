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
    >>> for chord in chords[16:20]:
    ...     print(chord.bar, chord.start_sec, chord.key, chord.numeral)
    17 25.5 G major V6
    18 27.0 G major vi
    19 28.5 G major V/V
    21 31.5 G major V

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
    7 HALF G major ('I', 'V')
    15 PERFECT G major ('V', 'I')
    31 PERFECT G major ('V', 'I')

They can be perfect, imperfect, half, deceptive or plagal. They depend on the phrases and the chords that musicaiz finds,
so check them: in 83 classical pieces with the cadences annotated, 45% of the ones it finds are in the exact place and
75% within one bar, and it finds 42% of the ones annotated.

The tension
-----------

.. note:: New in version 1.1.0.

``tension`` says how the notes of each moment are, in three numbers: how far from each other (``diameter``), from the previous moment
(``momentum``) and from the key (``strain``). They come from the spiral array, where the fifths are neighbours:

.. doctest::

    >>> tension = score.tension()
    >>> tension.dtype.names
    ('start_tick', 'start_sec', 'start_beat', 'diameter', 'momentum', 'strain')
    >>> float(tension["start_beat"][tension["strain"].argmax()])    # the farthest beat from G major
    53.0

They describe the notes and not what a listener feels. In a MIDI file the names of the notes are the ones of ``score.spell()``.

Choose the method
-----------------

.. list-table::
    :header-rows: 1
    :widths: 30 70

    * - Call
      - Method
    * - ``score.harmony()``
      - A small trained network. You can use it for anything that the license of musicaiz allows.
    * - ``score.harmony("noncommercial")``
      - The same network, which learned from three times as many pieces. It is more accurate: 58.4% against 48.5% in 245
        movements that neither has seen. Some of those analyses forbid the commercial use, so its weights are not in the
        package: they are downloaded the first time, and their license is CC BY-NC-SA 4.0.
    * - ``score.harmony("rules")``
      - Rules of functional harmony that we wrote by hand. It was the only one until version 0.4, and
        ``musicaiz.evaluate`` still uses it, so that its results can be compared with the ones of other versions.

How it works
------------

Everything is written with numpy, so there is no need to install PyTorch:

1. Each quarter note is split in two halves. musicaiz takes the notes that sound in each one, the lowest and the highest
   note, and the metre.
2. A convolutional network gives the probability of each key, chord and bass note, and of a change of chord. It learned
   from analyses made by experts: string quartets, songs, piano music and chorales, from Monteverdi to Brahms.
3. The Viterbi algorithm chooses the best sequence of keys and chords for the whole piece. It knows which chords
   usually follow each other, and that the key does not change often.

A chord that lasts less than an eighth note is not found. Expect worse results in jazz and pop, because the network has
only learned from classical music. In a recorded performance, use ``align`` first, see :doc:`performances`.

Each step, and what the network learned from, is in :doc:`../how_it_works`. The measurements are in :doc:`../accuracy`, and the papers that it is based on are in :doc:`../citing`.

Reference: :func:`musicaiz.harmony.analyze_harmony`.
