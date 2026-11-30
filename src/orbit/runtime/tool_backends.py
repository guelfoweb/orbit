from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

from orbit.runtime.document_tool import WORKSPACE_READ_MARKER
from orbit.runtime.shell_guardrails import (
    validate_shell_full_contract,
    validate_tool_no_mutation_policy,
)
from orbit.runtime.tool_contract import (
    CanonicalToolDecision,
    canonical_rejection_content,
    validate_canonical_tool_call,
)
from orbit.runtime.tool_arguments import parse_tool_arguments
from orbit.runtime.tools import INDEPENDENT_TOOL_NAMES, RUNTIME_TOOL_NAMES, ToolResult, execute_tool, tool_definitions
from orbit.runtime.web import fetch_url_result_status
from orbit.tool_contract_config import resolve_tool_call_canonical_gate


class ServerToolBackend(Protocol):
    def server_tools(self) -> list[dict[str, Any]]:
        ...

    def execute_server_tool(self, name: str, arguments: dict[str, Any]) -> str:
        ...


@dataclass(frozen=True)
class ToolExecution:
    result: ToolResult
    source: str
    terminal_outcome: str = "executed"
    terminal_reason: str | None = None


class HybridToolExecutor:
    """Compatibility facade for the current shell-only tool runtime."""

    def __init__(
        self,
        *,
        backend: ServerToolBackend | None,
        workdir: Path,
        allowed_tool_names: tuple[str, ...],
        user_prompt: str | None = None,
        prefer_server: bool = True,
        artifact_writer: Callable[[dict[str, Any]], ToolExecution] | None = None,
        artifact_verifier: Callable[[dict[str, Any]], ToolExecution] | None = None,
    ) -> None:
        del backend, prefer_server
        self.workdir = workdir
        self.allowed_tool_names = allowed_tool_names
        self.user_prompt = user_prompt
        self.artifact_writer = artifact_writer
        self.artifact_verifier = artifact_verifier

    def tool_definitions(self) -> list[dict[str, Any]]:
        return tool_definitions(self.allowed_tool_names)

    def execute(
        self,
        name: str,
        arguments: str | dict[str, Any],
        *,
        chunk_budget: dict[str, int] | None,
        canonical_decision: CanonicalToolDecision | None = None,
    ) -> ToolExecution:
        gate = resolve_tool_call_canonical_gate()
        canonical_validated = False
        decision = canonical_decision
        if decision is None and (gate.enabled or name in INDEPENDENT_TOOL_NAMES):
            decision = validate_canonical_tool_call(
                name,
                arguments,
                tool_definitions=tool_definitions(self.allowed_tool_names),
                allowed_tool_names=self.allowed_tool_names,
                workdir=self.workdir,
                user_prompt=self.user_prompt,
            )
        if decision is not None:
            if not decision.accepted:
                content = canonical_rejection_content(name, decision)
                return ToolExecution(
                    ToolResult(name=name, content=content),
                    "orbit",
                    decision.terminal_decision,
                    decision.rejection_code,
                )
            assert decision.normalized_call is not None
            assert name == decision.normalized_call.name
            name = decision.normalized_call.name
            arguments = decision.normalized_call.arguments
            canonical_validated = True
        elif name not in self.allowed_tool_names:
            # Legacy rollback keeps the historical permission boundary. The
            # default canonical path receives this decision from the runtime.
            return ToolExecution(
                ToolResult(name=name, content=f"error: tool not available for this turn: {name}"),
                "orbit",
                "rejected_permission",
                "tool_not_enabled",
            )
        if name not in RUNTIME_TOOL_NAMES:
            return ToolExecution(
                ToolResult(name=name, content=f"error: unknown tool: {name}"),
                "orbit",
                "rejected_schema",
                "unknown_tool",
            )
        parsed = parse_tool_arguments(
            arguments,
            reject_duplicate_keys=name in {"write_artifact", "verify_artifact"},
        )
        if isinstance(parsed, str):
            return ToolExecution(ToolResult(name=name, content=parsed), "orbit", "rejected_parse", "invalid_arguments")
        if not canonical_validated:
            policy_error = validate_tool_no_mutation_policy(
                name,
                parsed,
                user_prompt=self.user_prompt,
                workdir=self.workdir,
            )
            if policy_error:
                return ToolExecution(
                    ToolResult(name=name, content=policy_error),
                    "orbit",
                    "rejected_policy",
                    "policy_read_only_mutation",
                )
        if name == "write_artifact":
            if self.artifact_writer is None:
                return ToolExecution(
                    ToolResult(name=name, content="error: artifact generation is unavailable on this backend"),
                    "orbit",
                    "runtime_error",
                    "artifact_backend_unavailable",
                )
            return self.artifact_writer(parsed)
        if name == "verify_artifact":
            if self.artifact_verifier is None:
                return ToolExecution(
                    ToolResult(name=name, content="error: artifact verification is unavailable"),
                    "orbit-artifact",
                    "runtime_error",
                    "artifact_verifier_unavailable",
                )
            return self.artifact_verifier(parsed)
        if name == "exec_shell_full_command" and not canonical_validated:
            contract_error = validate_shell_full_contract(parsed, user_prompt=self.user_prompt)
            if contract_error:
                return ToolExecution(
                    ToolResult(name=name, content=contract_error),
                    "orbit",
                    "rejected_guardrail",
                    "shell_contract",
                )
        result = execute_tool(name, parsed, workdir=self.workdir, chunk_budget=chunk_budget, user_prompt=self.user_prompt)
        outcome = "runtime_error" if _tool_result_is_error(name, result.content) else "executed"
        return ToolExecution(result, "orbit", outcome, "tool_error" if outcome == "runtime_error" else None)


def _tool_result_is_error(name: str, content: str) -> bool:
    if name == "read_file":
        return not content.startswith(WORKSPACE_READ_MARKER + "\n")
    if content.startswith("error:") or "\nerror:" in content:
        return True
    if content.startswith("shell_command_failed: true"):
        return True
    if name == "fetch_url":
        status = fetch_url_result_status(content)
        return status is not None and status != "ok"
    return False
