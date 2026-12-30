"""What every published tool must say about itself: `docs/changing-tools.md`, checked.

A model calls a tool by what is published about it, so a description left
empty or an input left out of its schema is a wrong call later, with no error.
"""

import re
from pathlib import Path

import pytest

from qmcp.tools import published_registry
from qmcp.tools.registry import Tool, ToolRegistry

DOCS = "\n".join(page.read_text(encoding="utf-8")
                 for page in (Path(__file__).parents[1] / "docs").rglob("*.md"))


def broken_rules(tool: Tool, docs: str) -> list[str]:
    schema = tool.input_schema
    inputs = schema.get("properties", {})
    said = {
        "its name is lowercase words joined by _": re.fullmatch(r"[a-z][a-z0-9_]*", tool.name),
        "it has a description": tool.description.strip(),
        "its input is an object": schema.get("type") == "object",
        "each required input is declared": set(schema.get("required", [])) <= set(inputs),
        "each input has a type": all(
            one.get("type") or one.get("enum") or one.get("anyOf") for one in inputs.values()),
        "each input has a description": all(
            str(one.get("description") or "").strip() for one in inputs.values()),
        "a page in docs/ names it": re.search(rf"\b{re.escape(tool.name)}\b", docs),
    }
    return [rule for rule, kept in said.items() if not kept]


@pytest.mark.parametrize("tool", published_registry().list_tools(), ids=lambda tool: tool.name)
def test_a_published_tool_keeps_the_rules(tool):
    assert broken_rules(tool, DOCS) == []


GOOD = {"type": "object", "properties": {"id": {"type": "integer", "description": "Its id"}},
        "required": ["id"]}


@pytest.mark.parametrize(("changed", "rule"), [
    ({"name": "App-Tool"}, "its name is lowercase words joined by _"),
    ({"description": " "}, "it has a description"),
    ({"input_schema": {}}, "its input is an object"),
    ({"input_schema": {**GOOD, "required": ["title"]}}, "each required input is declared"),
    ({"input_schema": {**GOOD, "properties": {"id": {"description": "Its id"}}}},
     "each input has a type"),
    ({"input_schema": {**GOOD, "properties": {"id": {"type": "integer"}}}},
     "each input has a description"),
    ({"name": "app_other"}, "a page in docs/ names it"),
])
def test_each_rule_can_be_broken(changed, rule):
    tool = {"name": "app_tool", "description": "Reads", "input_schema": GOOD, **changed}
    docs = "`app_tool` `App-Tool`"
    assert broken_rules(Tool(handler=lambda params: None, **tool), docs) == [rule]


def test_a_second_tool_under_a_name_is_refused():
    registry = ToolRegistry()

    @registry.register("app_tool", "The first")
    def first(params):
        return 1

    with pytest.raises(ValueError, match="app_tool is already registered"):
        @registry.register("app_tool", "The second")
        def second(params):
            return 2

    assert registry.get("app_tool").invoke({}) == 1


def test_a_module_imported_again_registers_its_tool_again():
    registry = ToolRegistry()
    for answer in (1, 2):
        def tool(params, answer=answer):
            return answer
        registry.register("app_tool", "The same one")(tool)
    assert registry.get("app_tool").invoke({}) == 2
