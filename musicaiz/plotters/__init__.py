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


HTML views
----------

Pages with the pianoroll or the engraved score, the segments and the harmony.

.. autosummary::
    :toctree: generated/

    pianoroll_html
    score_html

"""

from .html import pianoroll_html, score_html
from .pianorolls import Pianoroll, PianorollHTML

__all__ = [
    "Pianoroll",
    "PianorollHTML",
    "pianoroll_html",
    "score_html",
]
