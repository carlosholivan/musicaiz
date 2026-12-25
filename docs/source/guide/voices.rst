Find the voices and the melody
==============================

Many files have all the notes in one or two tracks. musicaiz can find which ones belong together.

The voices
----------

``voices`` divides the notes in lines with one note at a time, as if each one was for a singer:

.. doctest::

    >>> voices = score.voices()
    >>> [n.note_name + n.octave for n in voices[0][:6]]     # the highest one
    ['D5', 'G4', 'A4', 'B4', 'C5', 'D5']
    >>> [n.note_name + n.octave for n in voices[1][:6]]
    ['G3', 'A3', 'B3', 'C4', 'B3', 'A3']

It does not use the tracks, so it also works with a fugue that is written in a single one. It only uses the time in quarter
notes, so with a recording it is better to use ``align`` first, see :doc:`performances`.

It works best with real voices: fugues, chorales, inventions and quartets. In music with chords of a changing number of
notes there is not a right answer.

The melody
----------

``melody`` returns the notes that you would sing:

.. doctest::

    >>> melody = score.melody()
    >>> [n.note_name + n.octave for n in melody[:6]]
    ['D5', 'G4', 'A4', 'B4', 'C5', 'D5']

They are notes of ``score.notes``, so they have their bar, their seconds and the rest. The melody can go under the
accompaniment, and there are gaps where only the accompaniment sounds. It learned from pop songs and from songs for voice
and piano, and it works in seconds, so it does not need the bars.

How they work
-------------

- **Voices**. When some notes start, a small neural network says how well each one continues each voice: how far they are
  in pitch and time, if they would cross another voice, and similar things. Then the best assignment of all of them
  together is chosen.
- **Melody**. A convolutional network reads the notes in order and gives the probability of each one. The most probable
  note of each moment stays, if it is over one half.

Both are written with numpy. Each step, and what the network learned from, is in :doc:`../how_it_works`. The measurements are in :doc:`../accuracy`, and the papers that they are based on in
:doc:`../citing`. Reference: :func:`musicaiz.features.separate_voices` and :func:`musicaiz.features.find_melody`.
