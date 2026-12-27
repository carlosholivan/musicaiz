Analyze a recording
===================

``transcribe`` listens to a recording and returns a score, that works as any other piece:

.. code-block:: python

    import musicaiz

    score = musicaiz.transcribe("recording.wav")

    score.key(), score.harmony(), score.segment()
    score.plot("recording.html", view="score")
    score.save("recording.musicxml")        # to correct it in MuseScore

WAV files need nothing else. For MP3, FLAC and OGG files, use ``pip install "musicaiz[audio]"``. The first time, it
downloads the weights of the model, which are 0.1 MB. The recording never leaves your computer.

Since version 1.1.1, it can also be the direct link to a recording that you are allowed to download, for example one of Wikimedia Commons or the Internet Archive:

.. code-block:: python

    score = musicaiz.transcribe("https://example.org/recording.flac")

It has to be the link of the file. The pages that play a recording, such as the ones of YouTube, do not work.

If it is a piano
----------------

There is a much better model for recordings where only a piano plays. It also gives the pedals and how strong each note is:

.. code-block:: console

    $ pip install "musicaiz[piano]"

.. code-block:: python

    score = musicaiz.transcribe("recording.mp3", model="piano")

It downloads 59 MB the first time, and it is slower. PyTorch is not needed.

If there are several instruments
--------------------------------

For groups, bands and songs there is another model, that writes each instrument in its own track, with the drums and the voice:

.. code-block:: console

    $ pip install "musicaiz[multi]"

.. code-block:: python

    song = musicaiz.transcribe("song.mp3", model="multi")

    for i, instrument in enumerate(song.instruments):
        print(instrument.name, len([n for n in song.notes if n.instrument_idx == i]))

    song.save("song.mid")                   # each instrument in its track

It downloads 190 MB the first time, and it needs about 2 GB of memory. PyTorch is not needed. It does not say how strong the notes are, so
all of them have the same velocity.

The exact seconds
-----------------

By default, the beats and the bars are found with :doc:`align <performances>`, and each note is moved to its place. To keep the notes
as they were played:

.. code-block:: python

    performance = musicaiz.transcribe("recording.wav", align=False)
    performance.save("recording.mid")

    score = performance.align()             # the same as transcribe() without align=False

If there are too many or too few notes
--------------------------------------

The default model has three parameters. With higher thresholds it writes fewer notes:

.. code-block:: python

    musicaiz.transcribe("recording.wav", onset_threshold=0.6, note_threshold=0.4, min_length=0.1)

Samples in memory
-----------------

The sound can also come from another program, with its samples per second:

.. code-block:: python

    musicaiz.transcribe((samples, 44100))

How far to trust it
-------------------

- **A piano alone, with its model**: the notes are almost perfect. What fails is the beats, as in any performance.
- **Groups of instruments**: with ``multi``, one of every five notes is wrong or missing, and one of every three with the default model.
  The key and the chords resist better than the notes.
- **Real songs** with singers are the hardest ones. Take the result as a draft. Only ``multi`` writes the drums and says who plays each note.

The numbers are in :doc:`../accuracy`, and each step in :doc:`../how_it_works`. Reference: :func:`musicaiz.audio.transcribe`.
