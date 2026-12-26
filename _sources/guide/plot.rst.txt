Draw scores and pianorolls
==========================

Give ``plot`` a file name. The extension is the format, and ``view`` chooses between the pianoroll and the score:

.. code-block:: python

    score.plot("pianoroll.html")
    score.plot("pianoroll.png")
    score.plot("score.html", view="score")
    score.plot("score.png", view="score")

.. list-table::
    :header-rows: 1

    * - View
      - Formats
      - Needs
    * - ``pianoroll``
      - ``.html``
      - nothing else
    * - ``pianoroll``
      - ``.png``, ``.svg``, ``.pdf``
      - ``musicaiz[plots]``
    * - ``score``
      - ``.html``, ``.png``, ``.svg``
      - ``musicaiz[score]``

Pianoroll
---------

.. image:: ../../images/guide/minuet_pianoroll.png
    :class: on-white
    :alt: Pianoroll of the minuet with its segments over the notes and its chords under them

`Open the interactive version <../_static/examples/minuet_pianoroll.html>`_. It is one file that works without
connection, so you can send it by email.

Score
-----

.. image:: ../../images/guide/minuet_score.png
    :class: on-white
    :alt: Score of the minuet with its segments and chords

S is a section, P a phrase and m a motif. One phrase of every two is shaded. `Open the page of the score
<../_static/examples/minuet_score.html>`_.

Choose what to show
-------------------

.. code-block:: python

    score.plot("notes.png", segments=False, harmony=False)     # only the notes
    score.plot("start.png", view="score", bars=(1, 8))         # bars 1 to 8, counting from 1
    score.plot("paper.pdf", bars=(1, 16), bars_per_row=8)      # vector image for a paper
    score.plot("poster.png", dpi=300)
    score.plot("big.png", view="score", zoom=4)

A long score does not fit in one image. The next ones are saved as ``score-2.png``, ``score-3.png`` and so on.

Only some instruments
---------------------

``Pianoroll`` (matplotlib) and ``PianorollHTML`` (plotly) draw the programs that you choose with one color each. In the
second one, click on the legend to hide the notes of an instrument, or of a pitch:

.. code-block:: python

    from musicaiz.plotters import Pianoroll, PianorollHTML

    plot = PianorollHTML(score, unit="secs", legend="instrument")    # or unit="ticks", legend="pitch"
    plot.plot_instruments(program=[0, 48], bar_start=0, bar_end=16, filename="pianoroll")

Edit it in MuseScore
--------------------

.. code-block:: python

    score.save("annotated.musicxml", segments=True, harmony=True)

Reference: :doc:`../plotters`.
