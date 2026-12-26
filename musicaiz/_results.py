"""What the results of every analysis have in common. It is explained in ``docs/source/stability.md``."""

from __future__ import annotations

from dataclasses import fields
from enum import Enum
from typing import Any, Dict, Tuple

import numpy as np

_NOTE = ("pitch", "start_tick", "end_tick", "start_sec", "end_sec", "velocity")


def plain(value: Any) -> Any:
    """The value with only numbers, texts, lists and dictionaries, as in JSON."""
    from musicaiz.structure import Note

    if isinstance(value, AsDict):
        return value.to_dict()
    if isinstance(value, Note):
        ticks = int(value.start_ticks), int(value.end_ticks)
        numbers = int(value.pitch), *ticks, float(value.start_sec), float(value.end_sec), int(value.velocity)
        return dict(zip(_NOTE, numbers))
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    return value


class AsDict:
    """Adds ``to_dict`` to a dataclass."""

    _properties: Tuple[str, ...] = ()  # that are also in the dictionary

    def to_dict(self) -> Dict[str, Any]:
        """The result with only numbers, texts, lists and dictionaries, ready for JSON or for a table of pandas."""
        names = [f.name for f in fields(self)] + list(self._properties)
        return {name: plain(getattr(self, name)) for name in names}
