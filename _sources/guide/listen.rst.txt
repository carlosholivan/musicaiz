Listen to a piece
=================

``save`` also writes the sound of the piece, without installing anything else:

.. code-block:: python

    import musicaiz

    score = musicaiz.load("minuet_in_g.musicxml")
    score.save("minuet.wav")

The sounds are simple tones, enough to check a piece: one that fades out for the piano and the plucked instruments, a
steady one for the rest, and noise for the drums. For realistic sounds, save a MIDI file and open it with a program that
has a SoundFont, such as MuseScore.

In a notebook
-------------

``synthesize`` returns the samples:

.. code-block:: python

    from IPython.display import Audio

    Audio(score.synthesize(), rate=22050)

Chords, intervals and scales
----------------------------

.. doctest::

    >>> from musicaiz.synthesis import synthesize_chord, synthesize_interval, synthesize_scale, write_wav
    >>> chord = synthesize_chord("Cm7", octave=4, duration=2)
    >>> arpeggio = synthesize_chord("Cm7", inversion=1, together=False, duration=0.3)
    >>> fifth = synthesize_interval("C4", "5P")
    >>> scale = synthesize_scale("A_MINOR", "HARMONIC")

.. code-block:: python

    write_wav("chord.wav", chord)

The argument ``program`` changes the instrument, with the numbers of General MIDI from 0 to 127. For example, 40 is a
violin.

Reference: :mod:`musicaiz.synthesis`.
