Use it with other libraries
===========================

.. note:: New in version 0.4.0.

If your music is already in another library, you do not need to write a file. ``musicaiz.load`` takes the object:

.. code-block:: python

    score = musicaiz.load(symusic_score)    # or a muspy, pretty_midi or music21 object

And this sends it back:

.. list-table::
    :header-rows: 1

    * - Library
      - From it
      - To it
    * - symusic
      - ``musicaiz.from_symusic(x)``
      - ``score.to_symusic()``
    * - muspy
      - ``musicaiz.from_muspy(x)``
      - ``score.to_muspy()``
    * - pretty_midi
      - ``musicaiz.from_pretty_midi(x)``
      - ``score.to_pretty_midi()``
    * - music21
      - ``musicaiz.from_music21(x)``
      - ``score.to_music21()``
    * - miditok
      - ``musicaiz.from_miditok(tokens, tokenizer)``
      - ``score.tokenize(tokenizer)``

What is kept
------------

- **Kept:** the notes, the instruments, the tempos and the time and key signatures. With symusic, pretty_midi and muspy, also
  the pedals, control changes, pitch bends, lyrics and markers.
- **Lost:** annotations, and with music21 also the pedals, controls, pitch bends and lyrics. A
  ``LossyConversionWarning`` says which ones the piece had.
- **Grace notes:** they are read from music21, but they are not written in any of these libraries. To keep how they sound, call
  ``score.unfold(grace_notes=True)`` before.
- **Changed:** pickup bars are completed with silence, and the repeats of a music21 score are not unfolded.

JSON and protobuf
-----------------

To use the music outside Python:

.. code-block:: python

    from musicaiz.converters import MusaJSON, musa_to_proto, proto_to_musa

    MusaJSON(score).save("minuet")        # writes minuet.json
    score = MusaJSON.from_json("minuet.json")
    message = musa_to_proto(score)        # needs musicaiz[protobuf]
    score = proto_to_musa(message)

Reference: :doc:`../converters`.
