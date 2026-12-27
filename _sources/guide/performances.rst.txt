Read recorded performances
==========================

A MIDI file recorded with a piano or a keyboard has the right notes and seconds, but its bars mean nothing: whoever
played it did not follow a metronome. Everything that needs the bars, such as the form and the harmony, gets worse with
those files, and musicaiz warns you. ``align`` solves it:

.. code-block:: python

    performance = musicaiz.load("recording.mid")
    score = performance.align()     # the same music, with its real beats and bars

    score.segment(), score.harmony()
    score.save("recording.musicxml")

``align`` finds the beats and the bars, moves each note to its place in them, and writes a change of tempo in each beat.
So it sounds almost the same: the seconds only change by the few hundredths that a note was away from its place.
``performance`` does not change. The pedals stay where they were.

This one is the minuet of the other guides with a tempo that moves all the time, written as a recording:

.. doctest::

    >>> import warnings
    >>> from musicaiz.rhythm import is_aligned
    >>> performance = musicaiz.load("minuet_performance.mid")
    >>> is_aligned(performance)
    False
    >>> performance.bars[0].time_sig.time_sig    # what the file says
    '4/4'
    >>> aligned = performance.align()
    >>> aligned.bars[0].time_sig.time_sig        # what is played
    '3/4'
    >>> is_aligned(aligned)
    True

Only the beats
--------------

``detect_beats`` returns them without changing the notes:

.. doctest::

    >>> beats = performance.detect_beats()
    >>> len(beats), round(beats.tempo)
    (96, 115)
    >>> beats.times[:4].round(1)        # seconds
    array([0.5, 1. , 1.6, 2.1])
    >>> beats.positions[:4]             # in the bar. 0 is the downbeat
    array([0, 1, 2, 0])

If they are wrong, or if you know them from another program, correct them and give them to ``align``:

.. code-block:: python

    from musicaiz.rhythm import BeatTrack

    score = performance.align(BeatTrack(times, positions, beats_per_bar))

A performance and its score
---------------------------

.. note:: New in version 1.1.0.

If you have the score and somebody has already matched it with the performance, the tempo and the expression of the performer can be
measured note by note. These files are the ones that end in ``.match``, the format of corpora such as Vienna 4x22, Batik-plays-Mozart
and (n)ASAP:

.. doctest::

    >>> matched = musicaiz.load_match("minuet_in_g.match")
    >>> matched.score.notes[0].note_name, round(matched.pairs[0][1].start_sec, 2)   # what is written, and when it was played
    ('D', 0.49)
    >>> len(matched.matches), len(matched.missed), len(matched.added)
    (47, 0, 0)
    >>> beats, tempo = matched.tempo_curve()
    >>> tempo[:4].round()                           # beats per minute in each moment
    array([111., 111., 100., 113.])

``expression`` gives four numbers for each note: the tempo of its moment, the velocity, how far it is from the notes that are written
with it, and how long it is held:

.. doctest::

    >>> table = matched.expression()
    >>> table.dtype.names
    ('onset_beat', 'duration_beat', 'pitch', 'beat_period', 'velocity', 'timing', 'articulation')

``render`` plays the score with a table like that one, which you can change or get from a model:

.. code-block:: python

    table["timing"] = 0                             # both hands exactly together
    matched.render(table).save("together.mid")

musicaiz does not match a performance with its score: it reads the ones that are already matched, and ``matched.save("x.match")`` writes
them. The length of each note is until the key is released, without the pedal.

How it works
------------

1. A small neural network, written with numpy, gives the probability of a beat and of a downbeat in each moment. It looks
   at when the notes start, how long and loud they are, and their pitch.
2. The best sequence of beats is found with dynamic programming. It knows bars of 2, 3 and 4 beats, and it prefers a
   tempo and a metre that do not change much.
3. Each beat is divided in 1, 2, 3, 4, 6 or 8 parts: the simplest division that is close to the notes. If most of them
   are in three parts, the metre is compound, such as 6/8.

How far to trust it
-------------------

- **Pop songs** with a steady tempo come out well.
- In **romantic piano music**, with a free tempo, there are usually mistakes. The beats are found more often than the
  first beat of each bar.
- Bars of **5 or 7 beats** are not found, and a piece can come out at double or half its tempo.

Each step, and what the network learned from, is in :doc:`../how_it_works`. The measurements are in :doc:`../accuracy`, and the papers behind each step in :doc:`../citing`. Reference:
:func:`musicaiz.rhythm.detect_beats`, :func:`musicaiz.rhythm.align` and :doc:`../performance`.
