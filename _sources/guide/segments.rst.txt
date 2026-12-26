Find the form
=============

``segment`` divides a piece at three levels, from the longest to the shortest: **sections**, **phrases** and **motifs**.

.. doctest::

    >>> segments = score.segment()
    >>> segments
    Segmentation(sections=1, phrases=4, motifs=12)

There is nothing to adjust. The same parameters are used in every piece.

Use the result
--------------

Each segment says where it is in bars, seconds, ticks and notes:

.. doctest::

    >>> phrase = segments.phrases[1]
    >>> phrase.label
    'Phrase 2'
    >>> phrase.start_bar, phrase.end_bar    # both included, from 0
    (8, 15)
    >>> phrase.start_sec, phrase.end_sec
    (12.0, 24.0)
    >>> notes = score.notes[phrase.first_note : phrase.last_note + 1]
    >>> len(notes)
    52

A motif can start in the middle of a bar, so the last bar of one can be the first bar of the next. Use the ticks or the
notes when you need the exact place.

To see it, ``score.plot("minuet.png")`` draws the segments over the notes. See :doc:`plot`.

Which motifs are the same
-------------------------

``segment`` says where each motif starts and ends. ``motifs`` finds the melodies that come back, and gives all the places of each one:

.. doctest::

    >>> first = score.motifs()[0]
    >>> [n.note_name for n in first.notes]
    ['G', 'A', 'B', 'C', 'D']
    >>> [(place.form, place.start_bar + 1) for place in first.occurrences[:4]]
    [('same', 1), ('transposed', 3), ('varied', 7), ('same', 9)]

.. code-block:: python

    score.plot("motifs.png", motifs=2, segments=False, harmony=False)

.. figure:: ../../images/guide/motifs_minuet.png

    The two first motifs of the minuet.

Each place has its notes, bar, ticks, voice, and ``interval``, the semitones from the first time. ``motif.inverted`` has the ones that are upside
down. The motifs are in order: the first one explains more notes of the piece, and the last ones can be of little interest, so ask for fewer with
``score.motifs(3)``. For the subject of a fugue there is a better function, see :doc:`fugues`.

Choose the method
-----------------

.. list-table::
    :header-rows: 1
    :widths: 30 70

    * - Call
      - Method
    * - ``score.segment()``
      - A small trained model. It looks at silences, metre, changes of texture and repeated passages, and finds how long
        the phrases of the piece usually are. It is the most accurate, and it needs the bars and the beats of the file.
    * - ``score.segment("gpelt")``
      - `G-PELT <https://doi.org/10.1016/j.neucom.2025.132208>`_, the method of our paper. It only uses the timing of
        the notes, so it also works when the bars of the file are wrong. Use it to reproduce the paper.

.. figure:: ../../images/guide/gpelt.png
    :class: on-white
    :alt: From the MIDI or MusicXML file to a graph, its adjacency matrix, its novelty curve and the boundaries

    G-PELT step by step: the notes become a graph, and the changes in its novelty curve are the boundaries. Figure from the
    `preprint of the paper <https://arxiv.org/abs/2303.13881>`_.

How far to trust it
-------------------

- **Phrases** are useful in songs, chorales and classical music. In pop and in Baroque music many of them are in another place.
- **Sections** are missed more often than found. Take them as a hint.
- In **other styles**, such as jazz, or in performances that do not follow the bars of the file, expect worse results.

- ``motifs`` misses many of the motifs that a musician would write down. It is good to look for ideas.

The measurements are in :doc:`../accuracy`. Reference: :func:`musicaiz.features.segment` and :func:`musicaiz.features.find_motifs`.
