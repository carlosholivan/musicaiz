Work with an assistant
======================

An assistant such as Claude can use musicaiz to load your scores, analyze them, correct them and save them. You ask in
your own words, and it chooses the functions. They talk through the
`Model Context Protocol <https://modelcontextprotocol.io>`_ (MCP), so it works with any program that can start
an MCP server in your computer. It does not accept remote connections.

.. note:: New in version 0.8.0. It needs Python 3.11 or later.

Add it
------

.. code-block:: console

    $ pip install "musicaiz[mcp,score]"

``score`` is there to draw scores. To transcribe recordings, use ``"musicaiz[mcp,score,audio,piano]"``. In **Claude Code**, choose the folder that has your music:

.. code-block:: console

    $ claude mcp add musicaiz -- musicaiz mcp --folder ~/scores

In **Claude Desktop** and many other programs, add it to their configuration file, which in Claude Desktop is
``claude_desktop_config.json``. Write the complete paths:

.. code-block:: json

    {
      "mcpServers": {
        "musicaiz": {
          "command": "/path/to/python",
          "args": ["-m", "musicaiz", "mcp", "--folder", "/path/to/scores"]
        }
      }
    }

With ``--folder``, the server cannot read or write anything out of that folder. Without it, it can use any file that you can.

Ask
---

- *Analyze sonata.mid: its key, its form and the cadence of each phrase.*
- *Is there any wrong note in the bars 20 to 30 of quartet.musicxml? Show me them before you change anything.*
- *Transcribe https://example.org/sonata.ogg, a piano alone, and explain its form.*
- *Transcribe concert.wav, a piano alone, and explain its harmony and its form.*
- *Transpose song.mid to a key that is easier for piano, and tell me how the difficulty changes.*
- *Is fugue.mid a real or a tonal fugue? Where are its strettos?*
- *Compare the folder generated with the folder reference, and explain the table to me.*

What it can do
--------------

.. list-table::
    :header-rows: 1
    :widths: 25 75

    * - To
      - Tools
    * - Open, look and save
      - ``load_score``, ``transcribe_recording``, ``describe_score``, ``read_notes``, ``draw_score``, ``save_score``
    * - Analyze
      - ``analyze_harmony``, ``find_segments``, ``find_fugue``, ``find_motifs``, ``find_melody``, ``rate_difficulty``
    * - Evaluate
      - ``measure_score``, ``evaluate_folders``
    * - Correct
      - ``check_score``, ``edit_notes``, ``transpose``, ``set_signatures``, ``align_score``, ``undo``

It opens MIDI, MusicXML, MEI, Humdrum and ABC, and saves them too, together with WAV, web pages and images. It also writes the notes of
recordings (WAV, and MP3, FLAC or OGG with ``musicaiz[audio]``), as :doc:`recordings` explains, from a file or from its direct link. The pages that play a recording, such as YouTube, do not work. ABC files need ``musicaiz[abc]`` to be read,
and images of the pianoroll need ``musicaiz[plots]``.

Your files are safe
-------------------

- The changes stay in memory until the assistant saves a file, and ``undo`` takes them back.
- A file that exists is not replaced unless the assistant asks for it on purpose.
- The server runs in your computer and sends nothing to the internet. It only opens it to download the models
  and the recordings whose link you give. The assistant does receive the notes and the
  analyses, like everything that you write to it.

What it cannot do
-----------------

- **Keep the pages of a score that was corrected.** The notes, slurs, articulations, dynamics, pedals, grace notes, repeats and the
  first verse are kept, but the layout, the chord symbols and the other verses are not. Save it with another name.
  Without changes, everything is kept.
- **Find every wrong note.** ``check_score`` finds about half of the notes that are wrong by a semitone, and it also points at
  some that are right. The measurements are in the
  `page of the module <https://github.com/carlosholivan/musicaiz/blob/main/musicaiz/mcp/README.md>`__.
- **Be always right.** The analyses make the mistakes that :doc:`../accuracy` explains, and the assistant can add its own.

From Python
-----------

:func:`musicaiz.mcp.create_server` returns the server, to add your own tools to it:

.. code-block:: python

    from musicaiz.mcp import create_server

    server = create_server("scores/")

    @server.tool()
    def composer(name: str) -> str:
        """Who wrote a piece of my collection."""
        return my_catalogue[name]

    server.run()
