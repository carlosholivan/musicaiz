Compare generated music
=======================

Does the music of your model look like the music that it learned from? ``musicaiz.evaluate`` compares two folders and
gives a table for your paper.

.. note:: New in version 0.4.0.

This `notebook <https://github.com/carlosholivan/musicaiz/blob/main/examples/evaluate_your_model.ipynb>`__ has three
small models to try it, and one of them only copies.

.. code-block:: python

    import musicaiz

    if __name__ == "__main__":
        report = musicaiz.evaluate("generated/", "reference/", label="My model")
        print(report.summary())
        report["pitch_range"].oa      # one of the results
        report.save("my_model.json")
        print(report.to_latex())      # the table for the paper

Or in the terminal:

.. code-block:: console

    $ musicaiz evaluate generated/ reference/ --save my_model.json
    $ musicaiz compare my_model.json other_model.json    # LaTeX table with both

It takes folders, lists of files or scores that are already in memory, also of symusic, muspy, pretty_midi and music21.

An example with Bach
--------------------

We take half of the chorales that music21 includes and move 30% of their notes up to an octave. Then we compare them with
the other half. These are some of the rows:

.. code-block:: text

    metric                 generated  reference     OA          95%  OA floor    KLD  KLD floor
    pitch_range               47.029     35.441  0.375  0.306-0.444     0.959  1.096      0.011
    pitch_interval             4.635      2.230  0.025  0.002-0.048     0.966  7.095      0.013
    scale_consistency          0.837      0.933  0.372  0.309-0.436     0.965  1.152      0.008
    note_length_histogram          -          -  0.964  0.937-0.992     0.952  0.009      0.013
    copied_notes               0.007      0.116      -            -         -      -          -

- **generated** and **reference** are the means of each set. The melodies leap twice as much as the ones of Bach.
- **OA**, the overlapped area, goes from 0 to 1. The closer to 1, the more alike. **KLD** is 0 when they are alike.
- **floor** is what real music gets, half of the reference against the other half. Compare your model with it, not with 1.
  The rhythm was not changed, and its OA is as good as the floor.
- **95%** is the confidence interval. If the ones of two models overlap a lot, you cannot say that one is better.
- **copied_notes** is the share of notes in fragments of 12 notes that are also in the reference, in any key. If it is much
  higher than the one of the reference, the model copies. Bach reused his chorales, so here it is 11.6%.

Choose what to measure
----------------------

.. code-block:: python

    musicaiz.evaluate("generated/", "reference/", metrics="all")
    musicaiz.evaluate("generated/", "reference/", metrics=["core", "motif_repetition"])

``core`` has the pitch, the rhythm and the copies, and it is the default. ``harmony`` and ``structure`` use the analysis of
musicaiz, which makes mistakes. :doc:`../metrics` has the formula of each one, the errors that it notices and
which ones say almost the same.

Results that others can reproduce
---------------------------------

The formulas belong to a protocol, ``mz-1``, that never changes once it is published. The report keeps the protocol, the
version of musicaiz and a fingerprint of both sets, and ``musicaiz compare`` refuses results of different references.
Write in your paper something like *evaluated with the mz-1 protocol of musicaiz 0.4.0*, and publish the JSON file.

.. important::

    Use at least 100 pieces in each folder. These measures say if two sets are alike, and not if the music is good.

Do the metrics work?
--------------------

This is the test that each metric had to pass to be included. :doc:`../metrics` goes further, with nine kinds of damage, two
kinds of music and the correlations.

Each one had to notice music that was spoiled on purpose. This is the OA of the chorales with more and more changes
(``python scripts/validate_evaluation.py``):

.. list-table::
    :header-rows: 1

    * - Metric
      - What was changed
      - Floor
      - 0%
      - 10%
      - 30%
      - 60%
    * - ``pitch_count``
      - pitch of notes
      - .967
      - .977
      - .769
      - .358
      - .170
    * - ``pitch_class_histogram``
      - pitch of notes
      - .968
      - .963
      - .916
      - .773
      - .346
    * - ``pitch_class_transitions``
      - pitch of notes
      - .966
      - .971
      - .878
      - .583
      - .084
    * - ``pitch_range``
      - pitch of notes
      - .959
      - .973
      - .647
      - .375
      - .213
    * - ``pitch_interval``
      - pitch of notes
      - .966
      - .966
      - .264
      - .025
      - .001
    * - ``note_count``
      - notes removed
      - .955
      - .969
      - .974
      - .853
      - .473
    * - ``ioi``
      - start and length of notes
      - .954
      - .982
      - .861
      - .576
      - .249
    * - ``note_length_histogram``
      - start and length of notes
      - .952
      - .964
      - .912
      - .543
      - .046
    * - ``note_length_transitions``
      - start and length of notes
      - .951
      - .963
      - .858
      - .335
      - .012
    * - ``pitch_entropy_1``
      - pitch of notes
      - .969
      - .989
      - .974
      - .832
      - .642
    * - ``pitch_entropy_4``
      - pitch of notes
      - .973
      - .983
      - .846
      - .252
      - .034
    * - ``groove_similarity``
      - start and length of notes
      - .966
      - .978
      - .632
      - .146
      - .017
    * - ``polyphony``
      - notes removed
      - .953
      - .939
      - .232
      - .140
      - .023
    * - ``scale_consistency``
      - pitch of notes
      - .965
      - .991
      - .912
      - .372
      - .042
    * - ``empty_bars``
      - bars emptied
      - .992
      - .995
      - .286
      - .045
      - .001
    * - ``chord_degrees``
      - pitch of notes
      - .952
      - .963
      - .966
      - .874
      - .680
    * - ``chord_transitions``
      - pitch of notes
      - .962
      - .974
      - .978
      - .862
      - .587
    * - ``chords_per_bar``
      - pitch of notes
      - .963
      - .990
      - .979
      - .895
      - .763
    * - ``motif_repetition``
      - order of bars
      - .958
      - .968
      - .950
      - .904
      - .812

``chord_degrees``, ``chord_transitions`` and ``note_count`` only notice big changes. ``copied_notes`` goes from .138 to .632
when 60% of the pieces are replaced with pieces of the reference. The length of the phrases and of the motifs and the changes
of key did not pass this test, so they are not included. Neither is the Fréchet Music Distance, which needs a neural network.

The pitch counts, the range, the polyphony and the scale consistency are equal to the ones of muspy in 51 chorales, and the
entropies and the groove similarity are equal to the ones of MusDr in the 18 chorales whose bars have the same length.

The older module
----------------

.. deprecated:: 1.0.0
    ``musicaiz.eval`` will be removed in version 2.0, see :doc:`../stability`.

``musicaiz.eval`` is the first version of these measures. It is still here for the code that uses it, and it needs
``musicaiz[analysis,plots]``.

.. code-block:: python

    from musicaiz import eval

    if __name__ == "__main__":
        # 1. Measure every file
        real = eval.get_all_dataset_measures("path/to/real")
        generated = eval.get_all_dataset_measures("path/to/generated")

        # 2. How different are the pieces of each folder from each other?
        real_distances = eval.euclidean_distance(real)
        generated_distances = eval.euclidean_distance(generated)

        # 3. Compare both answers
        result = eval.compute_oa_kld(real_distances, generated_distances, "real", "generated")
        print(result["generated"]["PCH"])    # {'KLD': ..., 'OA': ...}

For each measure there are two numbers:

- **OA**, the overlapped area, goes from 0 to 1. The closer to 1, the more alike.
- **KLD**, the Kullback-Leibler divergence. The closer to 0, the more alike. It is not symmetric: the one of ``"real"``
  goes from real to generated, and the other one the opposite way.

.. list-table::
    :header-rows: 1

    * - Pitch
      -
      - Rhythm
      -
    * - ``PC``
      - different pitches
      - ``NC``
      - number of notes
    * - ``PCH``
      - pitch class histogram
      - ``IOI``
      - time between notes
    * - ``PCTM``
      - pitch class transitions
      - ``NLH``
      - note length histogram
    * - ``PR``
      - range
      - ``NLTM``
      - note length transitions
    * - ``PI``
      - average interval
      -
      -

``eval.plot_measures`` draws them all, and ``eval.get_distribution`` draws the histogram of one of them.

.. important::

    Use tens of pieces in each folder. With a few, the distributions mean nothing, and the KLD can be huge.

Measure one piece
-----------------

.. doctest::

    >>> from musicaiz import features
    >>> features.get_highest_lowest_pitches(score.notes)
    (83, 43)
    >>> features.pitch_counts(score.notes)    # different pitches
    25

Reference: :doc:`../evaluation` and :doc:`../features`.
