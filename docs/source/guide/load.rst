Load and save music
===================

.. code-block:: python

    import musicaiz

    score = musicaiz.load("minuet_in_g.musicxml")

.. list-table::
    :header-rows: 1

    * - Format
      - Extensions
      - Load
      - Save
    * - MIDI
      - ``.mid``, ``.midi``
      - yes
      - yes
    * - MusicXML
      - ``.musicxml``, ``.xml``, ``.mxl``
      - yes
      - yes
    * - ABC
      - ``.abc``
      - with ``musicaiz[abc]``
      - yes, without the velocities

The examples of the guides use the :download:`Minuet in G <../_static/examples/minuet_in_g.musicxml>` of the
:doc:`../introduction`.

Every bar of a MusicXML score appears once, as it is written. `Repeats and grace notes`_ explains how to play them. If the bars of two parts do not have the same length, which happens when they have different metres at the same time,
musicaiz starts each bar of all the parts together. :doc:`../validation` compares the notes with the ones of other libraries in thousands
of files.

Repeats and grace notes
-----------------------

.. note:: New in version 0.8.0.

``unfold`` gives the piece as it is played, with its repeats, endings, D.C., D.S. and codas one after the other:

.. code-block:: python

    played = score.unfold()
    played.save("sonata.mid")       # to listen to it, or to compare it with a recording

After a D.C. or a D.S. the repeats are not made again, which is the custom. A file with several movements is played movement by
movement. The original ``score`` does not change, and it is the one to analyze or to train a model, because nothing appears twice.

The grace notes are apart from ``score.notes``, since they do not count in the bar:

.. code-block:: python

    for grace in score.instruments[0].grace_notes:
        print(grace.tick, grace.pitch, grace.type, grace.slash)

    score.unfold(grace_notes=True)  # as normal notes, to listen to them

One without a slash that goes alone takes half of the next note. The others are short and sound just before the beat. This is a
simplification: how to play them depends on the period and on the performer.

Both are written again when you save a MusicXML file. A MIDI file only has them if you call ``unfold`` before.

What is inside
--------------

.. list-table::
    :header-rows: 1
    :widths: 35 65

    * - Attribute
      - Contents
    * - ``score.notes``
      - every note, sorted by its start
    * - ``score.bars``, ``score.beats``, ``score.subbeats``
      - the time grid, with the start and the end of each part
    * - ``score.instruments``
      - the name and the MIDI program of each instrument
    * - ``score.time_signature_changes``
      - list of time signatures, and when each one starts
    * - ``score.tempo_changes``
      - list of tempos, and when each one starts
    * - ``score.resolution``
      - ticks per quarter note
    * - ``score.lyrics``, ``score.markers``
      - the text of a MIDI file that is not in any instrument, with its ticks
    * - ``controls``, ``pitch_bends``, ``pedals`` and ``lyrics`` of each instrument
      - what a MIDI file has besides the notes. See :ref:`pedals`

Each note knows its pitch, its times and where it is:

.. doctest::

    >>> note = score.notes[2]
    >>> note.pitch, note.note_name, note.octave, note.velocity
    (67, 'G', '4', 80)
    >>> note.start_sec, note.end_sec      # in seconds
    (0.5, 0.75)
    >>> note.start_ticks, note.end_ticks  # in ticks
    (96, 144)
    >>> note.bar_idx, note.beat_idx, note.instrument_idx
    (0, 1, 0)

A MIDI file does not store the names of the notes. They follow its key signature or, if it does not have one, the black
keys are sharps. You can also give the key:

.. code-block:: python

    score = musicaiz.load("song.mid", tonality="E_FLAT_MAJOR")   # Eb, Bb and Ab, not D#, A# and G#

.. _pedals:

Pedals, controls and pitch bends
--------------------------------

.. note:: New in version 0.5.0.

A MIDI file keeps them when it is loaded and saved. The ticks are the ones of the notes:

.. code-block:: python

    piano = musicaiz.load("performance.mid").instruments[0]
    piano.pedals       # [(start, end), ...], when the sustain pedal is down
    piano.controls     # [(ticks, number, value), ...], such as 64 for the pedal or 7 for the volume
    piano.pitch_bends  # [(ticks, value), ...], from -8192 to 8191, and 0 is the centre

They do not change the end of the notes, which is when the key is released.

Get the notes of some bars
--------------------------

Bars and beats are counted from 0, and the end is not included:

.. doctest::

    >>> [note.note_name for note in score.get_notes_in_bar(0)]
    ['D', 'G', 'G', 'A', 'B', 'A', 'C']
    >>> len(score.get_notes_in_bars(0, 8))
    47
    >>> right_hand = [note for note in score.notes if note.instrument_idx == 0]
    >>> len(right_hand)
    126

Quantize a performance
----------------------

A MIDI file recorded from a keyboard is never exactly on the beat. This moves its notes to the grid:

.. code-block:: python

    score = musicaiz.load("performance.mid", quantize=True, subdivision_note="sixteenth")

Only the notes: only numpy
--------------------------

If you do not need bars nor instruments, this is the fastest way in:

.. doctest::

    >>> notes = musicaiz.read_notes("minuet_in_g.musicxml")
    >>> notes["pitch"][:5]
    array([55, 74, 67, 69, 57], dtype=int16)
    >>> notes.dtype.names
    ('start_tick', 'end_tick', 'start_sec', 'end_sec', 'pitch', 'velocity', 'track', 'program', 'is_drum')

Save
----

The extension is the format:

.. doctest::

    >>> score.save("minuet.mid")
    >>> score.save("minuet.mxl")

MusicXML files can also have the segments and the chords written on the score:

.. doctest::

    >>> score.save("annotated.musicxml", segments=True, harmony=True)

Reference: :doc:`../loaders`, :doc:`../io` and :doc:`../structure`.
