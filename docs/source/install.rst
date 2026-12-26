Install
=======

musicaiz needs Python 3.9 or later:

.. code-block:: console

    $ pip install musicaiz

This only brings numpy with it, and it is enough to load, save, segment, analyze and tokenize MIDI and MusicXML files.

Extras
------

Some functions need other packages. Ask for them by the name of the extra:

.. code-block:: console

    $ pip install "musicaiz[score,plots]"

.. list-table::
    :header-rows: 1
    :widths: 20 80

    * - Extra
      - Install it to
    * - ``score``
      - draw scores, in HTML, PNG and SVG
    * - ``plots``
      - make images of the pianoroll, other plots and graphs
    * - ``abc``
      - read ABC files
    * - ``audio``
      - get the notes of MP3, FLAC and OGG files. WAV files do not need it
    * - ``piano``
      - the same, with the model for recordings of a piano
    * - ``multi``
      - the same, with the model that writes each instrument, the drums and the voice in its track
    * - ``interop``
      - convert from and to symusic, muspy, pretty_midi, music21 and miditok
    * - ``analysis``
      - use the older module ``musicaiz.eval``. ``musicaiz.evaluate`` does not need it
    * - ``datasets``
      - read the annotations of the BPS-FH dataset
    * - ``protobuf``
      - convert to protobuf
    * - ``mcp``
      - let an assistant work with your scores, see :doc:`guide/assistants`. Python 3.11 or later
    * - ``models``
      - train the PyTorch models
    * - ``all``
      - everything except ``interop``, ``mcp`` and ``models``

If you call a function without its extra, the error says which one to install.

Latest changes
--------------

To use what is not in PyPI yet:

.. code-block:: console

    $ pip install git+https://github.com/carlosholivan/musicaiz

To change musicaiz itself:

.. code-block:: console

    $ git clone https://github.com/carlosholivan/musicaiz
    $ cd musicaiz
    $ pip install -e ".[tests]"
    $ pytest

MIDI files are read by a small extension in C, which is already compiled in the packages of PyPI for Linux, Windows and macOS.
To install from GitHub you need a C compiler. Without one everything works and gives the same results, but reading MIDI files
and getting their tokens is much slower. This line fails if you do not have it:

.. code-block:: console

    $ python -c "import musicaiz._fast"

Next, the :doc:`introduction`.
