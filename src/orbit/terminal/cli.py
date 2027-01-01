from __future__ import annotations

import argparse
import os
import sys
from urllib.parse import urlparse
import time

from orbit import __version__
from orbit.backend.base import RecoverableBackendError
from orbit.backend.llama_server import LlamaServerBackend
from orbit.dev.bench_core import main as bench_core_main
from orbit.dev.release_confidence import main as release_confidence_main
from orbit.native_llama.download_cli import main as native_download_main
from orbit.native_llama.model_store import main as config_main
from orbit.native_server.app import run_server
from orbit.runtime import ChatRuntime
from orbit.runtime.artifacts import cleanup_stale_artifact_entries
from orbit.runtime.messages import CHAT_SYSTEM_PROMPT, ROUTE_SYSTEM_PROMPT
from orbit.runtime.media import load_audio, load_image
from orbit.runtime.turn_trace import ModelStepMetrics
from orbit.runtime.workflow_mode import restored_workflow_mode
from orbit.terminal.config import add_config_arguments, load_app_config
from orbit.terminal.command_actions import CommandAction, build_list_action, build_models_action, build_read_action, build_search_action
from orbit.terminal.command_registry import resolve_command
from orbit.terminal.context_status import context_status_text
from orbit.terminal.history import PromptHistory
from orbit.terminal.prefill import MIN_PREFILL_ESTIMATE_SECONDS, estimate_prefill_tokens, estimate_prefill_tokens_after_tool_result
from orbit.terminal.prefill_estimator import CHAT_PREFILL_PROFILE, TOOL_PREFILL_PROFILE, PrefillEstimator, prefill_profile_for_phase
from orbit.terminal.repl import Repl
from orbit.terminal.commands import health_text, help_text, props_text, runtime_status, set_max_tokens, think_mode_text, tools_text
from orbit.terminal.session_selection import select_interactive_session
from orbit.terminal.status import TokenUsageAccumulator, estimate_context_status_tokens, format_turn_status, summarize_turn_token_usage
from orbit.terminal.streaming import StreamRenderer
from orbit.terminal.theme import dim, runtime_error_text, sanitize_terminal_text, warning_text
from orbit.terminal.tool_events import format_tool_activity_label, format_tool_call_event, format_tool_result_event
from orbit.terminal.tool_mode import allowed_tool_names_for_spec, tools_are_enabled


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="orbit",
        epilog=(
            "extra commands:\n"
            "  orbit download <repo-or-file.gguf>\n"
            "  orbit download --mmproj <repo>\n"
            "  orbit download --all [repo]\n"
            "  orbit build-direction --help\n"
            "  orbit experts mode {optimized,adaptive,custom}\n"
            "  orbit experts --help\n"
            "  orbit server [options]\n"
            "  orbit bench-core [options]\n"
            "  orbit release-confidence [options]\n"
            "  orbit config models-dir [PATH]\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("prompt", nargs="*", help="Prompt for one-shot mode. Omit for interactive mode.")
    parser.add_argument("--image", action="append", default=[], help="Attach a local image to a one-shot prompt.")
    parser.add_argument("--audio", action="append", default=[], help="Attach a local WAV or MP3 audio file to a one-shot prompt.")
    parser.add_argument("--health", action="store_true", help="Check backend connectivity and model metadata.")
    add_config_arguments(parser)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "download":
        return native_download_main(argv)
    if argv and argv[0] == "config":
        return config_main(argv[1:])
    if argv and argv[0] == "experts":
        from orbit.expert_profiles.cli import main as expert_main
        return expert_main(argv[1:])
    if argv and argv[0] == "build-direction":
        from orbit.native_llama.directional_steering import main as build_direction

        return build_direction(argv[1:])
    if argv and argv[0] == "server":
        return run_server(argv[1:])
    if argv and argv[0] == "bench-core":
        return bench_core_main(argv[1:], orbit_bin=sys.argv[0])
    if argv and argv[0] == "release-confidence":
        return release_confidence_main(argv[1:])
    args = build_parser().parse_args(argv)
    try:
        config = load_app_config(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    cleanup_stale_artifact_entries(config.workdir)

    backend = LlamaServerBackend(base_url=config.base_url, timeout=config.timeout)
    backend.thinking = config.think
    if args.health:
        print(health_text(backend, config))
        return 0
    model_info = backend.model_info()
    context_tokens = config.context_tokens or (model_info.context_length if model_info else None)
    if args.prompt:
        runtime = ChatRuntime(
            backend=backend,
            system_prompt=None if config.no_system else config.system,
            context_tokens=context_tokens,
            diagnostic_session_id=str(config.workdir),
        )
        prompt = " ".join(args.prompt)
        command_result = _handle_one_shot_command(prompt, runtime, config, backend)
        if command_result is not None:
            if isinstance(command_result, str):
                print(command_result)
                return 0
            if not command_result.needs_model:
                # Same boundary as the interactive REPL: command output holds
                # file content and filenames Orbit did not author.
                print(sanitize_terminal_text(command_result.output, allow_newlines=True))
                return 0
            if args.image or args.audio:
                print("error: slash-command evidence prompts do not accept --image/--audio", file=sys.stderr)
                return 1
            assert command_result.prompt is not None
            return _run_one_shot(
                runtime,
                command_result.prompt,
                image_paths=[],
                audio_paths=[],
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                workdir=config.workdir,
                tools=config.tools,
                thinking=config.think,
                render_markdown_mode=config.render_markdown,
                command_action=command_result,
            )
        return _run_one_shot(
            runtime,
            prompt,
            image_paths=args.image,
            audio_paths=args.audio,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            workdir=config.workdir,
            tools=config.tools,
            thinking=config.think,
            render_markdown_mode=config.render_markdown,
        )
    if args.image or args.audio:
        print("error: --image/--audio require a one-shot prompt", file=sys.stderr)
        return 1

    # Only the interactive path checks this. `--health` is the question itself,
    # and a one-shot already fails visibly on its single call; a session, by
    # contrast, would draw a prompt and then fail on whatever the analyst
    # typed, which reads as their mistake rather than a missing server.
    # A single documented escape hatch, for tests that drive the REPL as a
    # subprocess with no server behind it. Named so it cannot be mistaken for
    # a supported way to run without one, and read only here.
    if os.environ.get("ORBIT_SKIP_SERVER_READINESS") != "1" and not backend.health():
        print(
            f"error: Orbit server is not ready at {_endpoint_label(config.base_url)}. "
            "Start the server and try again.",
            file=sys.stderr,
        )
        return 1

    session = select_interactive_session(config.workdir)
    # Resuming, not merely reading: a stored history that cannot be parsed as a
    # conversation must not become the live one. On refusal the warning is
    # shown and the turn starts from empty history, leaving the file untouched.
    session_messages, session_warning = session.load_resumable()
    if session_warning:
        print(dim(warning_text(session_warning)), file=sys.stderr)
    # A recorded mode is honoured only where this process can actually
    # rebuild what it needs; anything else starts in CHAT and says why.
    workflow_mode, mode_warning = restored_workflow_mode(session.load_workflow_mode())
    if mode_warning:
        print(dim(warning_text(mode_warning)), file=sys.stderr)
    runtime = ChatRuntime(
        backend=backend,
        system_prompt=None if config.no_system else config.system,
        messages=session_messages or [],
        context_tokens=context_tokens,
        diagnostic_session_id=str(config.workdir),
    )
    history = PromptHistory.for_workdir(config.workdir)
    return Repl(
        runtime=runtime,
        backend=backend,
        config=config,
        session=session,
        history=history,
        workflow_mode=workflow_mode,
    ).run()


def _endpoint_label(base_url: str) -> str:
    """`host:port` for the error, falling back to whatever was configured."""
    parsed = urlparse(base_url)
    if parsed.hostname:
        return f"{parsed.hostname}:{parsed.port}" if parsed.port else parsed.hostname
    return base_url


def _handle_one_shot_command(
    prompt: str,
    runtime: ChatRuntime,
    config,
    backend: LlamaServerBackend,
) -> str | CommandAction | None:
    command = prompt.strip()
    if not command.startswith("/"):
        return None
    invocation = resolve_command(command)
    if invocation is None:
        return f"error: unknown command: {command}"
    handler = invocation.spec.handler
    arguments = invocation.arguments
    if handler == "read":
        return build_read_action(arguments, workdir=config.workdir)
    if handler == "search":
        return build_search_action(arguments, workdir=config.workdir)
    if handler == "list":
        return build_list_action(arguments, workdir=config.workdir)
    if handler == "models":
        return build_models_action(arguments)
    if handler == "status" and not arguments:
        return runtime_status(runtime, config, backend, tools_mode=config.tools)
    if handler == "status" and arguments in {"ctx", "context"}:
        return context_status_text(runtime.messages, context_tokens=runtime.context_tokens)
    if handler == "status":
        return f"error: usage: {invocation.spec.usage}"
    if handler in {"compact", "continue", "reset", "sessions", "exit"}:
        return f"error: {invocation.spec.name} is available only in interactive mode"
    if handler == "clear":
        return "terminal display clear unavailable in non-TTY mode"
    if handler == "tools" and not arguments:
        return tools_text(config.tools)
    if handler == "tools":
        return f"error: {invocation.spec.name} changes are available only in interactive mode"
    if handler == "think" and not arguments:
        return think_mode_text(config.think)
    if handler == "health" and not arguments:
        return health_text(backend, config)
    if handler == "props" and not arguments:
        return props_text(backend)
    if handler == "help" and not arguments:
        return help_text()
    if handler == "max_tokens":
        _, message = set_max_tokens(config, arguments)
        return message
    if handler == "think":
        value = arguments.lower()
        if value not in {"on", "off"}:
            return "error: usage: /think [off|on]"
        return f"think: {value}"
    return f"error: usage: {invocation.spec.usage}"


def _run_one_shot(
    runtime: ChatRuntime,
    prompt: str,
    *,
    image_paths: list[str],
    audio_paths: list[str],
    temperature: float,
    max_tokens: int,
    workdir,
    tools: str,
    thinking: bool,
    render_markdown_mode: str = "plain",
    command_action: CommandAction | None = None,
) -> int:
    prefill_estimator = PrefillEstimator()
    model_steps: list[ModelStepMetrics] = []
    backend_token_usage = TokenUsageAccumulator()
    backend_usage_observer_installed = False

    set_result_observer = getattr(getattr(runtime, "backend", None), "set_result_observer", None)
    if callable(set_result_observer):
        set_result_observer(backend_token_usage.add_result)
        backend_usage_observer_installed = True

    def record_model_step(metrics: ModelStepMetrics) -> None:
        model_steps.append(metrics)
        prefill_estimator.update(
            prompt_tokens=metrics.prompt_tokens,
            prompt_tokens_per_second=metrics.prompt_tokens_per_second,
            profile=prefill_profile_for_phase(metrics.phase),
        )

    tools_enabled = tools_are_enabled(tools)
    system_prompt = ROUTE_SYSTEM_PROMPT if tools_enabled else CHAT_SYSTEM_PROMPT
    prefill_tokens = estimate_prefill_tokens(runtime.messages, prompt, system_prompt=system_prompt)
    prefill_profile = TOOL_PREFILL_PROFILE if tools_enabled else CHAT_PREFILL_PROFILE
    prefill_seconds = prefill_estimator.estimate_seconds(prefill_tokens, profile=prefill_profile)
    renderer = StreamRenderer(
        prefill_estimate_seconds=_visible_prefill_seconds(prefill_seconds),
        prefill_estimate_tokens=prefill_tokens,
        thinking=thinking,
        render_markdown_mode=render_markdown_mode,
    )
    started = time.monotonic()
    print()
    renderer.start()
    try:
        images = [load_image(path) for path in image_paths]
        audios = [load_audio(path) for path in audio_paths]
        if command_action is not None and command_action.full_document_path is not None:
            result = runtime.answer_full_document_command(
                prompt,
                path=command_action.full_document_path,
                workdir=workdir,
                temperature=temperature,
                max_tokens=max_tokens,
                on_final_delta=renderer.write,
                on_progress=renderer.progress,
                on_model_step=record_model_step,
            )
        elif command_action is not None and command_action.evidence is not None:
            result = runtime.answer_from_acquired_evidence(
                prompt,
                evidence=command_action.evidence,
                workdir=workdir,
                temperature=temperature,
                max_tokens=max_tokens,
                on_final_delta=renderer.write,
                on_progress=renderer.progress,
                on_model_step=record_model_step,
            )
        elif images or audios:
            result = runtime.ask(
                prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                images=images,
                audios=audios,
                on_final_delta=renderer.write,
                on_progress=renderer.progress,
                on_model_step=record_model_step,
            )
        elif not tools_enabled:
            result = runtime.ask_chat(
                prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                on_final_delta=renderer.write,
                on_progress=renderer.progress,
                on_model_step=record_model_step,
            )
        else:
            allowed_tools = allowed_tool_names_for_spec(tools)
            result = runtime.ask_auto(
                prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                workdir=workdir,
                allowed_tool_names=allowed_tools,
                allow_workspace_media=allowed_tools is None or "exec_shell_full_command" in allowed_tools,
                on_final_delta=renderer.write,
                on_progress=renderer.progress,
                on_model_step=record_model_step,
                on_tool_call=lambda name, args: renderer.event(
                    format_tool_call_event(name, args),
                    next_activity=("tool", format_tool_activity_label(name, args)),
                ),
                on_tool_result=lambda name, chars, source, content: _show_tool_result(
                    renderer,
                    runtime,
                    prefill_estimator,
                    name,
                    chars,
                    source,
                    content,
                ),
            )
    except KeyboardInterrupt:
        renderer.finish(interrupted=True)
        print(dim("cancelled"), flush=True)
        return 130
    except (ValueError, TimeoutError) as exc:
        renderer.finish()
        print(runtime_error_text(exc), file=sys.stderr)
        return 1
    except RecoverableBackendError as exc:
        renderer.finish()
        print(runtime_error_text(exc), file=sys.stderr)
        return 1
    except Exception:
        renderer.finish()
        raise
    renderer.finish()
    if not model_steps:
        prefill_estimator.update(
            prompt_tokens=result.prompt_tokens,
            prompt_tokens_per_second=result.prompt_tokens_per_second,
            profile=prefill_profile_for_phase("final_from_tool" if tools_enabled else "chat_final"),
        )
    elapsed = time.monotonic() - started
    print("\n\n", end="", flush=True)
    print(
        dim(
            format_turn_status(
                result,
                elapsed_seconds=elapsed,
                estimated_context_tokens=estimate_context_status_tokens(runtime.messages),
                context_tokens=runtime.context_tokens,
                turn_token_usage=(
                    backend_token_usage.snapshot()
                    if backend_usage_observer_installed
                    else summarize_turn_token_usage(model_steps)
                ),
            )
        ),
        flush=True,
    )
    if result.finish_reason == "length":
        message = (
            "thinking or final output stopped because max_tokens was reached"
            if thinking
            else "output stopped because max_tokens was reached"
        )
        print(dim(message), flush=True)
        print(dim("rerun with --max-tokens N for a larger one-shot budget"), flush=True)
    return 0


def _visible_prefill_seconds(seconds: float | None) -> float | None:
    if seconds is None or seconds < MIN_PREFILL_ESTIMATE_SECONDS:
        return None
    return seconds


def _show_tool_result(renderer, runtime, prefill_estimator, name: str, chars: int, source: str | None, content: str | None) -> None:
    if content is not None:
        tokens = estimate_prefill_tokens_after_tool_result(runtime.messages, content)
        seconds = prefill_estimator.estimate_seconds(tokens, profile=prefill_profile_for_phase("final_from_tool"))
        renderer.set_prefill_estimate(_visible_prefill_seconds(seconds), tokens)
    renderer.event(
        format_tool_result_event(name, chars, source, content),
        trailing_blank_line=True,
        next_activity=("model", "working"),
    )


if __name__ == "__main__":
    raise SystemExit(main())
