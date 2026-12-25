First steps
===========

In five minutes you will load a piece, look inside it, find its form and its harmony, and draw it.

Before you start
----------------

1. Install musicaiz with what it needs to draw:

   .. code-block:: console

       $ pip install "musicaiz[score,plots]"

2. Download :download:`minuet_in_g.musicxml <_static/examples/minuet_in_g.musicxml>`, the Minuet in G by Christian
   Petzold, to the folder where you run Python. Any MIDI or MusicXML file of yours works too.

1. Load it
----------

.. doctest::

    >>> import musicaiz
    >>> score = musicaiz.load("minuet_in_g.musicxml")
    >>> score
    Musa(file='minuet_in_g.musicxml', instruments=2, bars=32, notes=197)

``score`` is a :class:`~musicaiz.loaders.Musa`. Everything else in this page is a method or an attribute of it.

2. Look inside
--------------

.. doctest::

    >>> note = score.notes[0]
    >>> note.note_name, note.octave, note.pitch
    ('D', '5', 74)
    >>> note.start_sec, note.end_sec
    (0.0, 0.5)
    >>> [instrument.name for instrument in score.instruments]
    ['Right hand', 'Left hand']

3. Find the key and the chords
------------------------------

.. doctest::

    >>> score.key()
    'G_MAJOR'
    >>> for chord in score.harmony()[:5]:
    ...     print(chord.bar, chord.key, chord.numeral)
    0 G major I
    0 G major ii42
    1 G major I6
    2 G major IV
    3 G major I6

.. note::

    Python counts from 0, and so do the bars: ``bar 0`` is the first one. Only the images, and the ``bars`` argument of
    ``plot``, count from 1, as in a printed score.

4. Find the form
----------------

.. doctest::

    >>> segments = score.segment()
    >>> segments
    Segmentation(sections=1, phrases=3, motifs=12)
    >>> for phrase in segments.phrases:
    ...     print(phrase.label, "bars", phrase.start_bar, "to", phrase.end_bar)
    Phrase 1 bars 0 to 9
    Phrase 2 bars 10 to 20
    Phrase 3 bars 21 to 31

These are predictions, and they can be wrong. A musician would start the second half of this minuet in bar 16, and
musicaiz does not find it. :doc:`accuracy` says how often each result is right.

5. Draw it
----------

.. code-block:: python

    score.plot("minuet.png", view="score")

.. image:: ../images/guide/minuet_score.png
    :class: on-white
    :alt: The whole minuet with its segments and chords

Change the extension to ``.html`` for a page that you can open in the browser, such as
`this score <_static/examples/minuet_score.html>`_ or `this pianoroll <_static/examples/minuet_pianoroll.html>`_.

6. Save it
----------

.. doctest::

    >>> score.save("minuet.mid")
    >>> score.save("annotated.musicxml", segments=True, harmony=True)

The second file opens in MuseScore or Sibelius with the segments and the chords written on the score.

What next
---------

- :doc:`guide/load` explains what else is in ``score``.
- :doc:`guide/batch` does all this with a folder of files.
- :doc:`guide/tokenize` turns the music into tokens for a model.
