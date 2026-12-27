musicaiz
========

Load a score or a MIDI file in Python and find its **key**, its **chords** and its **form**. Then draw it, turn it into
tokens to train a model, or do the same with thousands of files.

.. code-block:: console

    $ pip install "musicaiz[score,plots]"

.. code-block:: python

    import musicaiz

    score = musicaiz.load("minuet_in_g.musicxml")   # or .mid, .mxl, .mei, .krn, .abc
    score.key()                                     # 'G_MAJOR'
    score.plot("minuet.png", view="score")

.. figure:: ../images/guide/minuet_score_start.png
    :class: on-white
    :alt: First 7 bars of a minuet with its section, phrases and motifs over the score and the Roman numerals under it

    What ``score.plot`` draws: the section (S), the phrases (P) and the motifs (m) over the score, and the chords under it.
    Nobody wrote them in the file. musicaiz finds them.

**New here?** The :doc:`introduction` takes five minutes and has a score to follow it.

What do you want to do?
-----------------------

.. grid:: 1 2 2 3
    :gutter: 3

    .. grid-item-card:: Load and save music
        :link: guide/load
        :link-type: doc

        MIDI, MusicXML, MEI, Humdrum and ABC, and how to get to the notes, bars and instruments.

    .. grid-item-card:: Find the form
        :link: guide/segments
        :link-type: doc

        Sections, phrases and motifs, with nothing to adjust.

    .. grid-item-card:: Analyze the harmony
        :link: guide/harmony
        :link-type: doc

        The key, the changes of key and the Roman numerals.

    .. grid-item-card:: Find the voices and the melody
        :link: guide/voices
        :link-type: doc

        Which notes belong together, also when they are in one track.

    .. grid-item-card:: Analyze a fugue
        :link: guide/fugues
        :link-type: doc

        Subject, answers, countersubjects, inversions, strettos and episodes.

    .. grid-item-card:: Know how difficult it is
        :link: guide/difficulty
        :link-type: doc

        A score from 0 to 100 for each instrument, and what makes it difficult.

    .. grid-item-card:: Read recorded performances
        :link: guide/performances
        :link-type: doc

        The real beats and bars of a MIDI file that was played, and the expression of the performer.

    .. grid-item-card:: Analyze a recording
        :link: guide/recordings
        :link-type: doc

        From a WAV or MP3 file to a score with its bars and chords.

    .. grid-item-card:: Draw scores and pianorolls
        :link: guide/plot
        :link-type: doc

        Interactive pages, and images for a paper.

    .. grid-item-card:: Get tokens for a model
        :link: guide/tokenize
        :link-type: doc

        REMI, MMM, BEAT and 5 more, or any tokenizer of miditok. Train your own with BPE.

    .. grid-item-card:: Process a dataset
        :link: guide/batch
        :link-type: doc

        Thousands of files in parallel. The damaged ones do not stop it.

    .. grid-item-card:: Use it with other libraries
        :link: guide/libraries
        :link-type: doc

        symusic, muspy, pretty_midi, music21 and miditok.

    .. grid-item-card:: Build chords and scales
        :link: guide/theory
        :link-type: doc

        Intervals, chords, keys and degrees, without any file.

    .. grid-item-card:: Listen to it
        :link: guide/listen
        :link-type: doc

        The sound of a piece, a chord or a scale in a WAV file.

    .. grid-item-card:: Compare generated music
        :link: guide/evaluate
        :link-type: doc

        Measure your model against a reference, with a table for the paper.

    .. grid-item-card:: Work with an assistant
        :link: guide/assistants
        :link-type: doc

        Claude, or another one, analyzes and corrects your scores.

How the library is organized
----------------------------

.. figure:: ../images/musicaiz_general.png
    :class: on-white
    :alt: Modules of musicaiz: music theory, processing, generation, evaluation, visualization and exports

    The modules of musicaiz, from `its paper <https://doi.org/10.1016/j.softx.2023.101365>`_.

You rarely need to import these modules. ``musicaiz.load`` returns an object that already has the most common functions,
and the rest are in the :doc:`API reference <reference>`.

.. toctree::
    :hidden:
    :caption: Start here

    install
    introduction

.. toctree::
    :hidden:
    :caption: Guides

    guide/load
    guide/segments
    guide/harmony
    guide/voices
    guide/fugues
    guide/difficulty
    guide/performances
    guide/recordings
    guide/plot
    guide/tokenize
    guide/batch
    guide/libraries
    guide/theory
    guide/listen
    guide/evaluate
    guide/assistants

.. toctree::
    :hidden:
    :caption: Reference

    reference
    stability
    metrics
    listeners
    how_it_works
    accuracy
    validation
    benchmarks
    comparison
    recent_models
    reproduce
    license
    citing
