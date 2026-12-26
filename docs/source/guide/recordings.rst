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

If it is a piano
----------------

There is a much better model for recordings where only a piano plays. It also gives the pedals and how strong each note is:

.. code-block:: console

    $ pip install "musicaiz[piano]"

.. code-block:: python

    score = musicaiz.transcribe("recording.mp3", model="piano")

It downloads 59 MB the first time, and it is slower. PyTorch is not needed.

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
- **Any other music**: one of every three notes is wrong or missing in groups of instruments, but the key and the chords resist
  better than the notes.
- **All the notes are in one instrument**, because the models do not say who plays each one. Drums are not written, and nothing has been
  measured with singers or with complete songs.

The numbers are in :doc:`../accuracy`, and each step in :doc:`../how_it_works`. Reference: :func:`musicaiz.audio.transcribe`.
