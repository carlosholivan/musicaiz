"""
Plotters
========

This module allows to plot Musa objects.


Pianoroll
---------

.. autosummary::
    :toctree: generated/

    Pianoroll
    PianorollHTML
    plot_one_hot


HTML views
----------

Pages with the pianoroll or the engraved score, the segments and the harmony.

.. autosummary::
    :toctree: generated/

    pianoroll_html
    score_html


Images
------

The same information in a PNG, SVG or PDF file.

.. autosummary::
    :toctree: generated/

    pianoroll_image
    score_image

"""

from .html import pianoroll_html, score_html
from .image import pianoroll_image, score_image
from .pianorolls import Pianoroll, PianorollHTML, plot_one_hot

__all__ = [
    "Pianoroll",
    "PianorollHTML",
    "pianoroll_html",
    "pianoroll_image",
    "plot_one_hot",
    "score_html",
    "score_image",
]
