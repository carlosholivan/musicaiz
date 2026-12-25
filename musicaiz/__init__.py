"""Symbolic music analysis, generation and visualization.

>>> import musicaiz as mz
>>> score = mz.load("song.mid")          # also .musicxml, .mxl and .abc
>>> score.key()
>>> score.segment()
>>> score.harmony()
>>> score.save("song.musicxml")
"""

from importlib import import_module as _import_module

from musicaiz.version import __version__

_API = {
    "Musa": "musicaiz.loaders",
    "load": "musicaiz.loaders",
    "load_many": "musicaiz.batch",
    "read_notes": "musicaiz.io",
}
_SUBMODULES = [
    "structure", "rhythm", "harmony", "features", "plotters", "tokenizers",
    "datasets", "converters", "algorithms",
]
_OTHER_MODULES = ["batch", "eval", "io", "loaders", "models", "utils", "wrappers"]


def __getattr__(name):
    """Imports submodules when they are first used, so importing musicaiz is fast."""
    if name in _SUBMODULES or name in _OTHER_MODULES:
        return _import_module(f"musicaiz.{name}")
    if name in _API:
        value = getattr(_import_module(_API[name]), name)
    elif name.startswith("__"):
        raise AttributeError(name)
    else:
        for module in map(_import_module, (f"musicaiz.{m}" for m in _SUBMODULES)):
            if name in getattr(module, "__all__", ()):
                value = getattr(module, name)
                break
        else:
            raise AttributeError(f"module 'musicaiz' has no attribute '{name}'")
    globals()[name] = value
    return value


def __dir__():
    return sorted([*globals(), *_API, *_SUBMODULES, *_OTHER_MODULES])


__all__ = ["__version__", *_API, *_SUBMODULES]
