"""
Evaluation (deprecated)
=======================

The first version of the evaluation. Use :func:`musicaiz.evaluate`, which has more measures, confidence intervals and a
fixed protocol. This module will be removed in musicaiz 2.0.
"""

from musicaiz import _eval
from musicaiz._deprecation import warn_deprecated
from musicaiz._eval import *  # noqa: F401, F403

# its private names could also be imported
globals().update({name: value for name, value in vars(_eval).items() if not name.startswith("__")})

warn_deprecated("musicaiz.eval", "musicaiz.evaluate")
