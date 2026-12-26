Rhythm
======

Time signatures, note lengths and quantization. The advanced quantizer follows `Absil
<https://www.fransabsil.nl/archpdf/advquant.pdf>`_, which describes the one of Logic Pro.

.. currentmodule:: musicaiz.rhythm

Timing
------

.. autosummary::
    :toctree: generated/

    TimingConsts
    NoteLengths
    ms_per_tick
    ticks_per_bar
    ms_per_note
    get_subdivisions
    TimeSignature

Quantizer
---------

.. autosummary::
    :toctree: generated/

    QuantizerConfig
    basic_quantizer
    advanced_quantizer
    get_ticks_from_subdivision

Beats
-----

The beats and the bars of a performance, see :doc:`guide/performances`.

.. autosummary::
    :toctree: generated/

    BeatTrack
    detect_beats
    align
    is_aligned
