"""Optional dependencies are imported the first time they are used."""

from importlib import import_module


class LazyModule:
    """Stands for a module that may not be installed.

    Importing musicaiz stays fast and light, and a missing package is
    reported with the command that installs it.
    """

    def __init__(self, name: str, extra: str):
        self._name = name
        self._extra = extra
        self._package = "protobuf" if "pb2" in name else name.split(".")[0]

    def __getattr__(self, attribute: str):
        try:
            module = import_module(self._name)
        except ImportError as error:
            raise ImportError(
                f"This function needs '{self._package}'. "
                f"Install it with: pip install musicaiz[{self._extra}]"
            ) from error
        return getattr(module, attribute)
