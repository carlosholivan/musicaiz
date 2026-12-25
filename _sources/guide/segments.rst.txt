Find the form
=============

``segment`` divides a piece at three levels, from the longest to the shortest: **sections**, **phrases** and **motifs**.

.. doctest::

    >>> segments = score.segment()
    >>> segments
    Segmentation(sections=1, phrases=2, motifs=12)

There is nothing to adjust. The same parameters are used in every piece.

Use the result
--------------

Each segment says where it is in bars, seconds, ticks and notes:

.. doctest::

    >>> phrase = segments.phrases[1]
    >>> phrase.label
    'Phrase 2'
    >>> phrase.start_bar, phrase.end_bar    # both included, from 0
    (16, 31)
    >>> phrase.start_sec, phrase.end_sec
    (24.0, 48.0)
    >>> notes = score.notes[phrase.first_note : phrase.last_note + 1]
    >>> len(notes)
    98

A motif can start in the middle of a bar, so the last bar of one can be the first bar of the next. Use the ticks or the
notes when you need the exact place.

To see it, ``score.plot("minuet.png")`` draws the segments over the notes. See :doc:`plot`.

Choose the method
-----------------

.. list-table::
    :header-rows: 1
    :widths: 30 70

    * - Call
      - Method
    * - ``score.segment()``
      - A small trained model. It looks at silences, metre, changes of texture and repeated passages. It is the most
        accurate, and it needs the bars and the beats of the file.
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

- **Phrases and motifs** are useful in pieces like the ones that the model learned from: piano sonatas of Beethoven and
  chorales of Bach.
- **Sections** are missed more often than found. Take them as a hint.
- In **other styles**, or in performances that do not follow the bars of the file, expect worse results.

The measurements are in :doc:`../accuracy`. Reference: :func:`musicaiz.features.segment`.
