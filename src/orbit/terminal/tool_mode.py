from __future__ import annotations

from orbit.runtime.tools import SELECTABLE_TOOL_NAMES


ToolSpec = str

DEFAULT_ON_TOOL_NAMES = (
    "exec_shell_full_command",
    "fetch_url",
    "list_directory",
    "system_info",
    "write_artifact",
)

SPECIAL_TOOL_SPECS = ("off", "on")
USAGE = "off|on|tool[,tool...]|status|refresh"


def normalize_tool_spec(value: object, *, key: str = "tools") -> ToolSpec:
    if not isinstance(value, str):
        raise ValueError(f"invalid config key {key}: expected string")
    raw = value.strip().lower()
    if not raw:
        raise ValueError(f"invalid config key {key}: expected non-empty tool spec")
    if raw in SPECIAL_TOOL_SPECS:
        return raw
    names = tuple(name.strip() for name in raw.split(","))
    if _valid_selection(names):
        return ",".join(name for name in SELECTABLE_TOOL_NAMES if name in names)
    raise ValueError(f"invalid config key {key}: unsupported value {raw!r}; expected off, on or a list of tool names")


def tools_are_enabled(spec: ToolSpec) -> bool:
    return spec != "off"


def allowed_tool_names_for_spec(spec: ToolSpec) -> tuple[str, ...] | None:
    if spec == "off":
        return ()
    if spec == "on":
        return DEFAULT_ON_TOOL_NAMES
    names = tuple(spec.split(","))
    return names if _valid_selection(names) else ()


def _valid_selection(names: tuple[str, ...]) -> bool:
    return len(set(names)) == len(names) and all(name in SELECTABLE_TOOL_NAMES for name in names)
