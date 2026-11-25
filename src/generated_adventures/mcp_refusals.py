"""Refusals an agent at an MCP server can read.

For an unexpected exception, mcp tells the client only "Error executing tool
<name>", so an agent can't tell what to fix. The game's tools refuse with
ValueError (an unknown game, a turn already played, a reply that doesn't fit its
schema); ``refusals`` passes those on as ToolError, which the client reads in
full. Any other exception is a crash and stays hidden.
"""

import functools
import inspect
from collections.abc import Callable
from typing import cast

from mcp.server.mcpserver.exceptions import ToolError


def refusals[F: Callable](tool: F) -> F:
    """Wrap a tool so its ValueErrors reach the client as ToolErrors."""
    if inspect.iscoroutinefunction(tool):

        @functools.wraps(tool)
        async def refusing(*args, **kwargs):
            try:
                return await tool(*args, **kwargs)
            except ValueError as e:
                raise ToolError(str(e)) from e

        return cast(F, refusing)

    @functools.wraps(tool)
    def refusing_sync(*args, **kwargs):
        try:
            return tool(*args, **kwargs)
        except ValueError as e:
            raise ToolError(str(e)) from e

    return cast(F, refusing_sync)
