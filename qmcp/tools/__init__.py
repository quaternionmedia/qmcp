"""Tool system for QMCP."""

from qmcp.tools.registry import Tool, ToolRegistry, tool_registry


def published_registry() -> ToolRegistry:
    """The registry holding every tool the server publishes.

    Importing a tool module registers its tools, so this imports each one the
    server serves -- the built-in tools, the tools that drive alfred, the tools
    that read apothecary, looksatwords, dossier and codecartographer, the tools
    that read a family's hub, and the tools that triage a repository -- and
    returns the shared registry. The server and `qmcp tools list` both read it,
    so the two list the same tools.
    """
    import qmcp.tools.dossier as _dossier  # noqa: F401  (qmcp's tools, not the application)
    from qmcp.tools import alfred as _alfred  # noqa: F401
    from qmcp.tools import apothecary as _apothecary  # noqa: F401
    from qmcp.tools import builtin as _builtin  # noqa: F401
    from qmcp.tools import codecartographer as _codecartographer  # noqa: F401
    from qmcp.tools import family as _family  # noqa: F401
    from qmcp.tools import looksatwords as _looksatwords  # noqa: F401
    from qmcp.tools import repository as _repository  # noqa: F401

    return tool_registry


__all__ = ["Tool", "ToolRegistry", "published_registry", "tool_registry"]
