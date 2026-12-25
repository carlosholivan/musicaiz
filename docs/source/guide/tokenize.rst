Get tokens for a model
======================

.. doctest::

    >>> tokens = score.tokenize("remi")
    >>> tokens.split()[:8]
    ['BAR=0', 'TIME_SIG=3/4', 'SUB_BEAT=0', 'TEMPO=120', 'INST=0', 'PITCH=74', 'DUR=4', 'VELOCITY=80']

.. list-table::
    :header-rows: 1
    :widths: 20 80

    * - Name
      - How it writes the music
    * - ``remi``
      - by position in the bar, all the instruments together
    * - ``mmm``
      - one instrument after another, with a token when each note starts and another when it ends. By default it makes
        one sequence for each window of 4 bars
    * - ``cpword``
      - like ``remi``, with the tokens in groups of fixed size

.. image:: ../../images/mmm_tokens.png
    :class: on-white
    :width: 75%
    :align: center
    :alt: A bar of music and its MMM tokens

Options
-------

Pass the options of the tokenizer by name:

.. doctest::

    >>> tokens = score.tokenize("remi", sub_beat="THIRTY_SECOND")
    >>> tokens = score.tokenize("mmm", window_size=8, hop_length=4)
    >>> tokens = score.tokenize("mmm", windowing=False)    # the whole piece in one sequence

The options of each one are in :class:`~musicaiz.tokenizers.REMITokenizerArguments`,
:class:`~musicaiz.tokenizers.MMMTokenizerArguments` and :class:`~musicaiz.tokenizers.CPWordTokenizerArguments`.

From tokens to music
--------------------

.. doctest::

    >>> from musicaiz.tokenizers import CPWordTokenizer
    >>> tokens = score.tokenize("cpword")
    >>> generated = CPWordTokenizer.tokens_to_musa(tokens)
    >>> len(generated.notes)
    197
    >>> generated.save("generated.mid")

With miditok
------------

.. note:: New in the version after 0.3.0. It needs ``musicaiz[interop]``.

`miditok <https://miditok.readthedocs.io>`_ has more tokenizers, and it can train them. Give yours to musicaiz, and it
will also work with MusicXML files:

.. code-block:: python

    import miditok

    tokenizer = miditok.REMI()
    tokens = score.tokenize(tokenizer)
    generated = musicaiz.from_miditok(tokens, tokenizer)

A whole dataset
---------------

See :ref:`tokenize-dataset`. Reference: :doc:`../tokenizers`.
