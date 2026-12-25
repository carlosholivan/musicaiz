"""
Converters
==========

This module converts symbolic music from and to other formats and libraries.


Other libraries
---------------

The pieces keep their notes, instruments, tempos, time and key signatures. A
``LossyConversionWarning`` tells which data of the source are not kept.

.. autosummary::
    :toctree: generated/

    from_symusic
    from_muspy
    from_music21
    from_pretty_midi
    from_miditok
    to_symusic
    to_muspy
    to_music21
    to_pretty_midi
    to_miditok
    LossyConversionWarning


JSON
----

.. autosummary::
    :toctree: generated/

    MusaJSON


Pretty MIDI
-----------

.. autosummary::
    :toctree: generated/

    prettymidi_note_to_musicaiz
    musicaiz_note_to_prettymidi


Protobufs
----------

.. autosummary::
    :toctree: generated/

    musa_to_proto
    proto_to_musa
"""

from .libraries import (
    LossyConversionWarning,
    from_miditok,
    from_music21,
    from_muspy,
    from_pretty_midi,
    from_symusic,
    to_miditok,
    to_music21,
    to_muspy,
    to_pretty_midi,
    to_symusic,
)

from .musa_json import (
    MusaJSON,
    BarJSON,
    InstrumentJSON,
    NoteJSON,
)

from .pretty_midi_musa import (
    prettymidi_note_to_musicaiz,
    musicaiz_note_to_prettymidi,
    musa_to_prettymidi,
)

from .musa_protobuf import (
    musa_to_proto,
    proto_to_musa
)

from . import protobuf

__all__ = [
    "LossyConversionWarning",
    "from_symusic",
    "from_muspy",
    "from_music21",
    "from_pretty_midi",
    "from_miditok",
    "to_symusic",
    "to_muspy",
    "to_music21",
    "to_pretty_midi",
    "to_miditok",
    "MusaJSON",
    "BarJSON",
    "InstrumentJSON",
    "NoteJSON",
    "prettymidi_note_to_musicaiz",
    "musicaiz_note_to_prettymidi",
    "musa_to_prettymidi",
    "protobuf",
    "musa_to_proto",
    "proto_to_musa"
]
