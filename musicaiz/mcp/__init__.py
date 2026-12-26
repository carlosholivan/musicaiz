"""musicaiz as an MCP server, so an assistant can load, analyze, correct and export scores.

It needs ``pip install "musicaiz[mcp]"`` and Python 3.11 or later. Start it with ``musicaiz mcp``.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Optional, Union

if TYPE_CHECKING:
    from mcp.server import MCPServer

__all__ = ["create_server"]


def create_server(folder: Optional[Union[str, Path]] = None) -> MCPServer:
    """
    The server with all its tools. ``create_server().run()`` starts it.

    Parameters
    ----------

    folder: Optional[Union[str, Path]]
        The only folder where files can be read and written. By default, any of them.

    Raises
    ------

    ImportError
        If the package ``mcp`` is not installed.
    """
    try:
        from mcp.server import MCPServer  # noqa: F401
    except ImportError as error:
        raise ImportError(
            "The MCP server needs Python 3.11 or later, and version 2 of 'mcp'. "
            'Install it with: pip install "musicaiz[mcp]"'
        ) from error
    from musicaiz.mcp.server import build

    return build(folder)
