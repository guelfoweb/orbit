from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from orbit.runtime.artifacts import (
    ARTIFACT_TOOL_NAME,
    ARTIFACT_VERIFY_TOOL_NAME,
    verify_artifact_definition,
    write_artifact_definition,
)
from orbit.runtime.directory_listing import execute_list_directory, list_directory_definition
from orbit.runtime.document_tool import execute_workspace_read, read_file_definition
from orbit.runtime.shell_guardrails import (
    exec_shell_full_definition,
    execute_exec_shell_full_command,
    validate_tool_no_mutation_policy,
)
from orbit.runtime.system_info import execute_system_info, system_info_definition
from orbit.runtime.tool_arguments import parse_tool_arguments
from orbit.runtime.web import execute_fetch_url, fetch_url_definition, search_web


@dataclass(frozen=True)
class ToolResult:
    name: str
    content: str


TOOL_NAMES = (
    "exec_shell_full_command",
    "fetch_url",
    "list_directory",
    "system_info",
    ARTIFACT_TOOL_NAME,
)
DEFAULT_TOOL_NAMES = TOOL_NAMES
INDEPENDENT_TOOL_NAMES = ("web_search", "read_file")
SELECTABLE_TOOL_NAMES = (*TOOL_NAMES, *INDEPENDENT_TOOL_NAMES)
RUNTIME_TOOL_NAMES = (*SELECTABLE_TOOL_NAMES, ARTIFACT_VERIFY_TOOL_NAME)


def tool_names() -> tuple[str, ...]:
    return TOOL_NAMES


def default_tool_names() -> tuple[str, ...]:
    return DEFAULT_TOOL_NAMES


def web_search_definition() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the public web by query and return titles, URLs and snippets.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "minLength": 1, "maxLength": 512}},
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    }


def tool_definitions(names: tuple[str, ...] | None = None) -> list[dict[str, Any]]:
    definitions = [
        exec_shell_full_definition(),
        fetch_url_definition(),
        list_directory_definition(),
        system_info_definition(),
        write_artifact_definition(),
        verify_artifact_definition(),
        web_search_definition(),
        read_file_definition(),
    ]
    allowed = set(DEFAULT_TOOL_NAMES if names is None else names)
    return [tool for tool in definitions if tool["function"]["name"] in allowed]


def execute_tool(
    name: str,
    arguments: str | dict[str, Any],
    *,
    workdir: Path,
    chunk_budget: dict[str, int] | None = None,
    user_prompt: str | None = None,
) -> ToolResult:
    del chunk_budget
    if name not in RUNTIME_TOOL_NAMES:
        return ToolResult(name=name, content=f"error: unknown tool: {name}")
    parsed = parse_tool_arguments(arguments)
    if isinstance(parsed, str):
        return ToolResult(name=name, content=parsed)
    policy_error = validate_tool_no_mutation_policy(name, parsed, user_prompt=user_prompt, workdir=workdir)
    if policy_error:
        return ToolResult(name=name, content=policy_error)
    if name == "fetch_url":
        return ToolResult(name=name, content=execute_fetch_url(parsed))
    if name == "read_file":
        return ToolResult(name=name, content=execute_workspace_read(parsed, workdir=workdir))
    if name == "web_search":
        query = parsed.get("query")
        if not isinstance(query, str) or not query.strip() or len(query) > 512:
            return ToolResult(name=name, content="error: web_search requires a query of up to 512 characters")
        return ToolResult(name=name, content=search_web(" ".join(query.split())))
    if name == "list_directory":
        return ToolResult(name=name, content=execute_list_directory(parsed, workdir=workdir))
    if name == "system_info":
        return ToolResult(name=name, content=execute_system_info(parsed))
    if name in {ARTIFACT_TOOL_NAME, ARTIFACT_VERIFY_TOOL_NAME}:
        return ToolResult(name=name, content="error: artifact generation requires runtime orchestration")
    return ToolResult(name=name, content=execute_exec_shell_full_command(parsed, workdir=workdir, user_prompt=user_prompt))
