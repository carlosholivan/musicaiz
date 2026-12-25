Build chords and scales
=======================

These objects do not need any file.

Keys and scales
---------------

.. doctest::

    >>> from musicaiz.harmony import Tonality
    >>> [note.name for note in Tonality.G_MAJOR.notes]
    ['G', 'A', 'B', 'C', 'D', 'E', 'F_SHARP']
    >>> Tonality.G_MAJOR.relative.name
    'E_MINOR'
    >>> [note.name for note in Tonality.E_MINOR.scale_notes("HARMONIC")]
    ['E', 'F_SHARP', 'G', 'A', 'B', 'C', 'D_SHARP']

``score.key()`` returns the name of one of them, so ``Tonality[score.key()]`` works.

Degrees
-------

The notes of the fifth degree of G major, and which chord it is:

.. doctest::

    >>> chord = Tonality.get_chord_notes_from_degree(tonality="G_MAJOR", degree="V", scale="MAJOR")
    >>> [note.name for note in chord]
    ['D', 'F_SHARP', 'A']

Chords
------

.. doctest::

    >>> from musicaiz.harmony import Chord
    >>> Chord("CM").get_notes(inversion=0)
    ['C', 'E', 'G']
    >>> Chord("CM7").get_notes(inversion=1)
    ['E', 'G', 'B', 'C']

A note without quality is a major chord, so ``C`` and ``CM`` are the same. The notes are named after their interval from
the root:

.. doctest::

    >>> Chord("Cm").get_notes()
    ['C', 'Eb', 'G']
    >>> Chord("A").get_notes()
    ['A', 'C#', 'E']

There are also suspended chords, ninths, elevenths and thirteenths:

.. doctest::

    >>> Chord("Gsus4").get_notes()
    ['G', 'C', 'D']
    >>> Chord("D9").get_notes()
    ['D', 'F#', 'A', 'C', 'E']

Intervals
---------

.. doctest::

    >>> from musicaiz.harmony import Interval
    >>> Interval("5P").semitones
    7
    >>> Interval.get_interval("C4", "D#4")  # the names of the notes decide the interval
    <IntervalSemitones.SECOND_AUGMENTED>
    >>> Interval.get_interval("C4", "Eb4")
    <IntervalSemitones.THIRD_MINOR>
    >>> Interval.get_interval("C4", "E5", compound=True)
    <IntervalSemitones.TENTH_MAJOR>

Syncopations
------------

A note is syncopated if it starts in a weak beat and lasts over a stronger one. Longuet-Higgins and Lee measure its
strength with the levels of the bar:

.. doctest::

    >>> from musicaiz.features import metrical_weights, syncopation_per_bar
    >>> from musicaiz.rhythm import TimeSignature
    >>> metrical_weights(TimeSignature("4/4"), subdivision=4)
    [0, -2, -1, -2]

.. code-block:: python

    syncopation_per_bar(score)                      # one number per bar, 0 if there are none
    syncopation_per_bar(score, instrument_idx=0)    # only the first instrument

Change the mode of a piece
--------------------------

.. doctest::

    >>> from musicaiz.algorithms import scale_change
    >>> minuet = musicaiz.load("minuet_in_g.musicxml")
    >>> notes = scale_change(
    ...     minuet.notes, "G_MAJOR", "MAJOR", "G_MINOR", "NATURAL", correction=True
    ... )
    >>> [note.note_name for note in notes[:7]]
    ['D', 'G', 'G', 'A', 'Bb', 'A', 'C']

Reference: :doc:`../harmony` and :doc:`../algorithms`.
