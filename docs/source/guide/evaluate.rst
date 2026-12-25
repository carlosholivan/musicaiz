Compare generated music
=======================

Does the music of your model look like the music that it learned from? ``musicaiz.eval`` compares two folders with the
method of `Yang and Lerch (2020) <https://doi.org/10.1007/s00521-018-3849-7>`_. It needs ``musicaiz[analysis,plots]``.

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

How to read it
--------------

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

    Use tens of pieces in each folder. With a few, the distributions mean nothing, and the KLD can be huge. These
    measures say if two sets are alike, and not if the music is good.

Measure one piece
-----------------

.. doctest::

    >>> from musicaiz import features
    >>> features.get_highest_lowest_pitches(score.notes)
    (83, 43)
    >>> features.pitch_counts(score.notes)    # different pitches
    25

Reference: :doc:`../evaluation` and :doc:`../features`.
