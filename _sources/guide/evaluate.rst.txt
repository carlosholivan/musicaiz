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

    metric                   generated  reference     OA          95%  OA floor    KLD  KLD floor
    pitch_range                 47.917     35.441  0.333  0.264-0.401     0.961  1.276      0.012
    pitch_interval               4.668      2.230  0.024  0.000-0.049     0.965  7.285      0.018
    scale_consistency            0.840      0.933  0.378  0.314-0.443     0.965  1.122      0.008
    note_length_histogram            -          -  0.965  0.938-0.991     0.950  0.009      0.014
    copied_notes                 0.005      0.116      -            -         -      -          -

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
musicaiz, which makes mistakes. The :doc:`reference <../evaluation>` has the definition of each metric.

Results that others can reproduce
---------------------------------

The formulas belong to a protocol, ``mz-1``, that never changes once it is published. The report keeps the protocol, the
version of musicaiz and a fingerprint of both sets, and ``musicaiz compare`` refuses results of different references.
Write in your paper something like *evaluated with the mz-1 protocol of musicaiz 0.4.0*, and publish the JSON file.

.. important::

    Use at least 100 pieces in each folder. These measures say if two sets are alike, and not if the music is good.

Do the metrics work?
--------------------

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
      - .965
      - .977
      - .764
      - .371
      - .168
    * - ``pitch_class_histogram``
      - pitch of notes
      - .968
      - .963
      - .920
      - .779
      - .349
    * - ``pitch_class_transitions``
      - pitch of notes
      - .968
      - .971
      - .878
      - .585
      - .094
    * - ``pitch_range``
      - pitch of notes
      - .965
      - .973
      - .615
      - .333
      - .220
    * - ``pitch_interval``
      - pitch of notes
      - .967
      - .966
      - .248
      - .024
      - .000
    * - ``note_count``
      - notes removed
      - .954
      - .969
      - .975
      - .847
      - .482
    * - ``ioi``
      - start and length of notes
      - .952
      - .982
      - .873
      - .564
      - .240
    * - ``note_length_histogram``
      - start and length of notes
      - .953
      - .964
      - .910
      - .533
      - .054
    * - ``note_length_transitions``
      - start and length of notes
      - .954
      - .963
      - .850
      - .321
      - .014
    * - ``pitch_entropy_1``
      - pitch of notes
      - .969
      - .989
      - .976
      - .837
      - .633
    * - ``pitch_entropy_4``
      - pitch of notes
      - .972
      - .983
      - .848
      - .265
      - .036
    * - ``groove_similarity``
      - start and length of notes
      - .966
      - .978
      - .640
      - .128
      - .021
    * - ``polyphony``
      - notes removed
      - .949
      - .939
      - .231
      - .131
      - .029
    * - ``scale_consistency``
      - pitch of notes
      - .964
      - .991
      - .899
      - .378
      - .063
    * - ``empty_bars``
      - bars emptied
      - .988
      - .995
      - .233
      - .023
      - .000
    * - ``chord_degrees``
      - pitch of notes
      - .954
      - .964
      - .965
      - .892
      - .687
    * - ``chord_transitions``
      - pitch of notes
      - .964
      - .975
      - .979
      - .858
      - .568
    * - ``chords_per_bar``
      - pitch of notes
      - .962
      - .990
      - .978
      - .883
      - .744
    * - ``motif_repetition``
      - order of bars
      - .953
      - .979
      - .969
      - .915
      - .806

``chord_degrees``, ``chord_transitions`` and ``note_count`` only notice big changes. ``copied_notes`` goes from .138 to .632
when 60% of the pieces are replaced with pieces of the reference. The length of the phrases and of the motifs and the changes
of key did not pass this test, so they are not included. Neither is the Fréchet Music Distance, which needs a neural network.

The pitch counts, the range, the polyphony and the scale consistency are equal to the ones of muspy in 51 chorales, and the
entropies and the groove similarity are equal to the ones of MusDr in the 18 chorales whose bars have the same length.

The older module
----------------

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
