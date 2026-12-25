Process a dataset
=================

``load_many`` reads every file of a folder and its subfolders, with one process per CPU:

.. code-block:: python

    import musicaiz

    batch = musicaiz.load_many("path/to/dataset")
    for path, notes in batch:
        print(path, notes["pitch"].mean())

By default you get the notes as a numpy array, which is the fastest. Files that cannot be read are skipped, and you can
see them at the end:

.. code-block:: python

    for path, reason in batch.errors.items():
        print(path, reason)

Known datasets in one line
--------------------------

``load_dataset`` downloads a dataset the first time, from where its authors published it, and gives you its files:

.. code-block:: python

    maestro = musicaiz.load_dataset("maestro")

    for path, notes in maestro.load("train"):   # the same as load_many, only with the pieces of the split
        print(path.name, len(notes))

    maestro.files                               # every path
    maestro.license, maestro.citation           # what its authors ask for

.. list-table::
    :header-rows: 1
    :widths: 18 42 12 16 12

    * - Name
      - Contents
      - Download
      - License
      - Splits
    * - ``maestro``
      - 1,276 performances of piano competitions (`Hawthorne et al., 2019 <https://arxiv.org/abs/1810.12247>`_)
      - 58 MB
      - CC BY-NC-SA 4.0
      - official
    * - ``pop909``
      - 909 pop songs with melody, bridge and piano (`Wang et al., 2020 <https://arxiv.org/abs/2008.07142>`_)
      - 50 MB
      - MIT
      -
    * - ``lakh``
      - 178,561 files of all styles (`Raffel, 2016 <https://colinraffel.com/projects/lmd/>`_)
      - 1.7 GB
      - CC BY 4.0
      - by the name of the file: ``e`` is validation and ``f`` is test
    * - ``lakh-matched``, ``lakh-clean``
      - 116,189 files of Lakh in the folder of a known song, where 45,129 are different, or 17,128 with the artist and
        the title in their name
      - 1.3 GB, 223 MB
      - CC BY 4.0
      -
    * - ``aria``, ``aria-unique``
      - 371,053 piano performances transcribed from audio, or 32,522 with one for each piece
        (`Bradshaw and Colton, 2025 <https://arxiv.org/abs/2504.15071>`_)
      - 2 GB, 254 MB
      - CC BY-NC-SA 4.0
      -
    * - ``asap``
      - 1,066 performances with the beats and the scores (`Foscarin et al., 2020 <https://github.com/CPJKU/asap-dataset>`_)
      - 365 MB
      - CC BY-NC-SA 4.0
      -
    * - ``jsb``
      - 382 chorales of Bach, converted to MIDI (`Boulanger-Lewandowski et al., 2012 <https://arxiv.org/abs/1206.6392>`_)
      - 1 MB
      - not stated
      - official
    * - ``nottingham``
      - 1,034 folk tunes with chords (`Jukedeck <https://github.com/jukedeck/nottingham-dataset>`_)
      - 2 MB
      - GPL-3.0
      -
    * - ``groove``
      - 1,150 drum performances (`Gillick et al., 2019 <https://arxiv.org/abs/1905.06118>`_)
      - 3 MB
      - CC BY 4.0
      - official

They are kept in ``~/.cache/musicaiz``, or in the folder of the variable ``MUSICAIZ_CACHE``. If the download is cut, run it
again and it continues. If you already have the dataset, use ``load_dataset("maestro", path="path/to/maestro")``.

.. important::

    A license with NC does not allow commercial use. Cite the paper of the datasets that you use.

Do more with each file
----------------------

``func`` is what to do with each file. Write a function that takes a path and returns what you want to keep:

.. code-block:: python

    import musicaiz

    def analyze(path):
        score = musicaiz.load(path)
        return {"key": score.key(), "phrases": len(score.segment().phrases)}

    if __name__ == "__main__":
        for path, result in musicaiz.load_many("path/to/dataset", func=analyze):
            print(path, result)

.. important::

    The function runs in other processes. Define it in a file and not inside another function, and start the work under
    ``if __name__ == "__main__"``. In a notebook, or to find an error in your function, use ``workers=1``.

Return numbers or strings when you can. Complete ``Musa`` objects are big, and sending them between processes takes time.

.. _tokenize-dataset:

Tokenize a known dataset
------------------------

These classes know the folders of each dataset. They write the tokens in one file for training, another for validation
and another for test:

.. code-block:: python

    from musicaiz.datasets import JSBChorales
    from musicaiz.tokenizers import MMMTokenizerArguments, MMMTokenizer

    JSBChorales().tokenize(
        dataset_path="path/to/JSB Chorales",
        output_path="tokens",
        tokenize_split="all",
        args=MMMTokenizerArguments(window_size=8, hop_length=4),
    )
    vocabulary = MMMTokenizer.get_vocabulary("tokens")

.. list-table::
    :header-rows: 1

    * - Class
      - Dataset
      - Contents
    * - :class:`~musicaiz.datasets.JSBChorales`
      - `JSB Chorales <http://www-ens.iro.umontreal.ca/~boulanni/icml2012>`_
      - chorales of Bach
    * - :class:`~musicaiz.datasets.Maestro`
      - `MAESTRO <https://magenta.tensorflow.org/datasets/maestro>`_
      - piano performances
    * - :class:`~musicaiz.datasets.LakhMIDI`
      - `Lakh MIDI <https://colinraffel.com/projects/lmd/>`_
      - songs of many styles
    * - :class:`~musicaiz.datasets.BPSFH`
      - `BPS-FH <https://github.com/Tsung-Ping/functional-harmony>`_
      - sonatas of Beethoven with annotated harmony and form. It is for analysis, so it has no ``tokenize``

They work with folders that you already have. Reference: :doc:`../batch` and :doc:`../datasets`.
