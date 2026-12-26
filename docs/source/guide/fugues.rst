Analyze a fugue
===============

In a fugue, a voice plays a subject alone and the others enter with it, one after the other. ``fugue`` finds where it is in the
whole piece, and what the other voices play against it:

.. code-block:: python

    score = musicaiz.load("fugue_in_c_minor.mid")
    fugue = score.fugue()

    for entry in fugue.entries:
        print(entry.form, "in bar", entry.start_bar + 1, "voice", entry.voice + 1)

.. code-block:: text

    subject in bar 1 voice 2
    answer in bar 3 voice 1
    subject in bar 7 voice 3
    subject in bar 11 voice 1
    answer in bar 15 voice 2
    subject in bar 20 voice 1
    subject in bar 26 voice 3
    subject in bar 29 voice 1

It is the fugue BWV 847 of Bach. This draws it:

.. code-block:: python

    score.plot("fugue.png", fugue=True, segments=False, harmony=False)

.. figure:: ../../images/guide/fugue_bwv847.png

    Each entry of the subject (S), the answers (A) and the two countersubjects (CS). What is gray between them are the episodes.

What it gives
-------------

- ``subject``: the notes of the first entry.
- ``entries``: the subject, and the answers, which are a fourth or a fifth away. ``interval`` are the semitones from the first one.
- ``tonal_answer``: if the first answer changes some notes to stay in the key. If not, it is a real answer.
- ``countersubjects``: a list for each one, with all the times that it appears.
- ``transformed``: the subject inverted, augmented (twice as slow) or diminished (twice as fast).
- ``strettos``: pairs of entries where the second one does not wait for the end of the first one.
- ``episodes``: where there is no subject for a bar or more, with their bars, seconds and ticks.

Each entry has its notes, bar, ticks, voice, and ``likeness``, the share of the notes that are like in the subject.

If you do not agree with the subject
------------------------------------

Sometimes there is more than one good answer to where a subject ends. If you know how many notes it has, say it, and the rest is found with them:

.. code-block:: python

    score.fugue(subject_notes=12)

What it cannot do
-----------------

- The first voice has to start alone, or almost, with the subject. If not, there is a ``ValueError``.
- In a fugue with two or three subjects it only looks for the first one.
- A recorded performance needs ``align`` first, see :doc:`performances`.

How it works is in :doc:`../how_it_works`, the measurements in :doc:`../accuracy`, and the paper that it is based on in :doc:`../citing`.
Reference: :func:`musicaiz.features.find_fugue`.
