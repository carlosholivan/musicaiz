"""Warnings of what will be removed in the next major version. The policy is in ``docs/source/stability.md``."""

import sys
import warnings

REMOVED_IN = "2.0"


def warn_deprecated(old: str, new: str) -> None:
    """Says what to use instead. The warning points to the code of the user, not to the one of musicaiz."""
    frame = sys._getframe(1)
    while frame.f_back is not None and frame.f_globals.get("__name__", "").split(".")[0] in ("musicaiz", "importlib"):
        frame = frame.f_back
    warnings.warn_explicit(
        f"{old} is deprecated and will be removed in musicaiz {REMOVED_IN}. Use {new}.", DeprecationWarning,
        frame.f_code.co_filename, frame.f_lineno, frame.f_globals.get("__name__"),
        frame.f_globals.setdefault("__warningregistry__", {}),
    )
