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

musicaiz does not download them. Reference: :doc:`../batch` and :doc:`../datasets`.
