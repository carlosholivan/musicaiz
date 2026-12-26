"""
Audio
=====

From a recording to a score that can be analyzed.

.. autosummary::
    :toctree: generated/

    transcribe
    read_audio
"""

from .reader import read_audio
from .transcription import transcribe

__all__ = ["read_audio", "transcribe"]
