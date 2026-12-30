"""Tool registration system.

Tools are:
- Stateless
- Pure functions where possible
- Do not orchestrate or call other tools
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from qmcp.schemas.mcp import ToolDefinition


def _origin(handler: Callable[..., Any]) -> str:
    """Where a handler is defined, as `module.name`."""
    name = getattr(handler, "__qualname__", type(handler).__name__)
    return f"{getattr(handler, '__module__', '')}.{name}"


@dataclass
class Tool:
    """A registered MCP tool."""

    name: str
    description: str
    handler: Callable[[dict[str, Any]], Any]
    input_schema: dict[str, Any] = field(default_factory=dict)
    reads_only: bool = False
    """Declared at registration: the tool reads from a service and changes
    nothing there. It is the registration's word; nothing checks the handler."""

    def to_definition(self) -> ToolDefinition:
        """Convert to MCP tool definition for discovery."""
        return ToolDefinition(
            name=self.name,
            description=self.description,
            input_schema=self.input_schema,
            reads_only=self.reads_only,
        )

    def invoke(self, params: dict[str, Any]) -> Any:
        """Invoke the tool with given parameters."""
        return self.handler(params)


class ToolRegistry:
    """Registry for MCP tools.

    Provides:
    - Tool registration via decorator
    - Tool discovery
    - Tool invocation
    """

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(
        self,
        name: str,
        description: str,
        input_schema: dict[str, Any] | None = None,
        reads_only: bool = False,
    ) -> Callable[[Callable[[dict[str, Any]], Any]], Callable[[dict[str, Any]], Any]]:
        """Decorator to register a tool.

        Usage:
            @registry.register("echo", "Echo the input back")
            def echo(params: dict) -> str:
                return params.get("message", "")

        `reads_only` declares that the tool reads from a service and changes
        nothing there. Left out, the tool is published as not declared. A name
        another function holds is refused; the same function may register again,
        as it does when its module is reloaded.
        """

        def decorator(
            func: Callable[[dict[str, Any]], Any],
        ) -> Callable[[dict[str, Any]], Any]:
            tool = Tool(
                name=name,
                description=description,
                handler=func,
                input_schema=input_schema or {},
                reads_only=reads_only,
            )
            held = self._tools.get(name)
            if held is not None and _origin(held.handler) != _origin(func):
                raise ValueError(f"{name} is already registered, by {_origin(held.handler)}")
            self._tools[name] = tool
            return func

        return decorator

    def get(self, name: str) -> Tool | None:
        """Get a tool by name."""
        return self._tools.get(name)

    def list_tools(self) -> list[Tool]:
        """List all registered tools."""
        return list(self._tools.values())

    def list_definitions(self) -> list[ToolDefinition]:
        """List all tool definitions for discovery."""
        return [tool.to_definition() for tool in self._tools.values()]


# Global registry instance
tool_registry = ToolRegistry()
