Get tokens for a model
======================

.. doctest::

    >>> tokens = score.tokenize("remi")
    >>> tokens.split()[:8]
    ['BAR=0', 'TIME_SIG=3/4', 'SUB_BEAT=0', 'TEMPO=120', 'INST=0', 'PITCH=74', 'DUR=4', 'PITCH=55']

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
    * - ``octuple``
      - by note, with 8 tokens each: bar, position, instrument, pitch, duration, velocity, time signature and tempo
    * - ``music_transformer``
      - the events of a performance in seconds, without bars nor instruments. For piano pieces that were played
    * - ``anticipation``
      - by note, with its time in steps of 10 ms, its duration, and its instrument and pitch. It is the one of the
        Anticipatory Music Transformer, and gives the numbers of its published models
    * - ``beat``
      - a piano roll beat by beat. Each pitch has a pattern of 4 steps, with silence, onset or sustain
    * - ``agogic``
      - by note, in steps of 10 ms and with velocities. The time is written only when it advances, and the instrument when it changes

:doc:`../recent_models` says which published models use them, and which other tokenizers there are.

.. image:: ../../images/mmm_tokens.png
    :class: on-white
    :width: 75%
    :align: center
    :alt: A bar of music and its MMM tokens

Options
-------

Pass the options of the tokenizer by name:

.. doctest::

    >>> tokens = score.tokenize("remi", velocity=True)
    >>> tokens = score.tokenize("mmm", window_size=8, hop_length=4)
    >>> tokens = score.tokenize("mmm", windowing=False)    # the whole piece in one sequence

Without ``velocity=True``, the tokens of ``remi``, ``mmm`` and ``cpword`` do not have the velocity of the notes, and they have the maximum one when they
become music again. The options of each one are in :class:`~musicaiz.tokenizers.REMITokenizerArguments`,
:class:`~musicaiz.tokenizers.MMMTokenizerArguments` and :class:`~musicaiz.tokenizers.CPWordTokenizerArguments`.

From tokens to music
--------------------

.. doctest::

    >>> from musicaiz.tokenizers import REMITokenizer
    >>> tokens = score.tokenize("remi", velocity=True)
    >>> generated = REMITokenizer.tokens_to_musa(tokens)
    >>> len(generated.notes)
    197
    >>> generated.save("generated.mid")

The other tokenizers do the same. The tokens do not say the length of their time unit. If you change it to tokenize, with
``sub_beat`` or with the ``time_unit`` of ``mmm``, pass the same one to ``tokens_to_musa``:

.. doctest::

    >>> from musicaiz.tokenizers import MMMTokenizer
    >>> tokens = score.tokenize("mmm", windowing=False, time_unit="SIXTEENTH")
    >>> generated = MMMTokenizer.tokens_to_musa(tokens, time_unit="SIXTEENTH")
    >>> len(generated.notes)
    197

With a published model
----------------------

The models of the `Anticipatory Music Transformer <https://huggingface.co/stanford-crfm/music-medium-800k>`_ read numbers.
``to_ids`` gives them in sequences of the length of these models, and ``from_ids`` makes tokens from what they generate:

.. doctest::

    >>> from musicaiz.tokenizers import AnticipationTokenizer
    >>> tokens = score.tokenize("anticipation")
    >>> tokens.split()[:3]
    ['TIME=0', 'DUR=50', 'NOTE=0-74']
    >>> ids = AnticipationTokenizer.to_ids(tokens)
    >>> ids[0][:7]
    [55026, 55025, 55025, 55025, 0, 10050, 11074]
    >>> generated = AnticipationTokenizer.tokens_to_musa(AnticipationTokenizer.from_ids(ids[0]))
    >>> len(generated.notes)
    197

musicaiz does not run the model. With ``transformers`` and ``torch`` it is ``AutoModelForCausalLM.from_pretrained(name)``.

With miditok
------------

.. note:: New in version 0.4.0. It needs ``musicaiz[interop]``.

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
