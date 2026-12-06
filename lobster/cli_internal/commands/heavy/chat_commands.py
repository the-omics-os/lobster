"""
Chat command body and supporting functions.

Extracted from cli.py -- the `lobster chat` interactive loop and all
supporting functions (input, display, welcome/goodbye, handle_command).
"""

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional

import typer
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.prompt import Confirm
from rich.text import Text

from lobster.cli_internal.classic_interaction import handle_interrupt_classic
from lobster.cli_internal.commands.heavy.animations import (
    display_goodbye,
    display_welcome,
)
from lobster.cli_internal.commands.heavy.session_infra import (
    _add_command_to_history,
    _maybe_print_timings,
    init_client_with_animation,
    should_show_progress,
    validate_startup_or_raise_startup_diagnostic,
)
from lobster.cli_internal.commands.heavy.slash_commands import (
    _execute_command,
    check_for_missing_slash_command,
    execute_shell_command,
)
from lobster.cli_internal.startup_diagnostics import (
    StartupDiagnosticError,
    render_startup_diagnostic_rich,
)
from lobster.cli_internal.windows_runtime import warn_if_vc_runtime_missing
from lobster.core.catalog.factory import ctrl_c_ends_the_turn, note_run_status
from lobster.i18n import h
from lobster.ui import setup_logging
from lobster.ui.console_manager import get_console_manager
from lobster.utils.callbacks import TerminalCallbackHandler
from lobster.version import __version__

try:
    from prompt_toolkit import prompt
    from prompt_toolkit.completion import ThreadedCompleter
    from prompt_toolkit.formatted_text import HTML
    from prompt_toolkit.history import FileHistory
    from prompt_toolkit.styles import Style

    PROMPT_TOOLKIT_AVAILABLE = True
except ImportError:
    PROMPT_TOOLKIT_AVAILABLE = False

if TYPE_CHECKING:
    from lobster.core.client import AgentClient

logger = logging.getLogger(__name__)

console_manager = get_console_manager()
console = console_manager.console

# Global state shared across functions in this module
client = None


def get_user_input_with_editing(prompt_text: str, client=None) -> str:
    """
    Get user input with advanced arrow key navigation, command history, and autocomplete.

    Features:
    - Left/Right arrows for cursor movement
    - Up/Down arrows for command history navigation
    - Ctrl+R for reverse search through history
    - Home/End for line navigation
    - Backspace/Delete for editing
    - Tab completion for commands and files
    - Cloud-aware file completion
    - Full command history persistence
    """
    try:
        # Create history file path for persistent command history
        history_file = None
        if PROMPT_TOOLKIT_AVAILABLE:
            try:
                history_dir = Path.home() / ".lobster"
                history_dir.mkdir(exist_ok=True)
                history_file = FileHistory(str(history_dir / "lobster_history"))
            except Exception:
                # If history file creation fails, continue without it
                history_file = None

        # Try to use prompt_toolkit with autocomplete if available
        if PROMPT_TOOLKIT_AVAILABLE and client:
            # Clean prompt text - remove Rich markup, keep just the symbol
            import re

            clean_prompt = re.sub(r"\[.*?\]", "", prompt_text).strip()
            if not clean_prompt:
                clean_prompt = "❯ "

            # Create client-aware completer
            from lobster.cli_internal.commands.heavy.slash_commands import (
                LobsterContextualCompleter,
            )

            main_completer = ThreadedCompleter(LobsterContextualCompleter(client))

            # Custom style to match Rich orange theme
            style = Style.from_dict(
                {
                    "prompt": "#e45c47 bold",
                    "completion-menu.completion": "bg:#2d2d2d #00d7ff",  # Cyan text (colorblind safe, high contrast)
                    "completion-menu.completion.current": "bg:#0087ff #ffffff bold",  # Blue bg (colorblind safe)
                    "completion-menu.meta": "bg:#2d2d2d #ffd700",  # Gold text (colorblind safe, high contrast)
                    "completion-menu.meta.current": "bg:#0087ff #ffffff",  # Blue bg (colorblind safe)
                    "completion.command": "#00d7ff",  # Cyan (high contrast, colorblind safe)
                    "completion.file": "#ffd700",  # Gold/Yellow (high contrast, colorblind safe)
                }
            )

            # Use prompt_toolkit with autocomplete - orange prompt
            user_input = prompt(
                HTML(f"<style fg='#e45c47' bold='true'>{clean_prompt}</style>"),
                completer=main_completer,
                complete_while_typing=True,
                # Disable mouse support so terminal scroll remains usable
                mouse_support=False,  # FIXME change this back to True if needed. I deactivated to allow scrolling
                style=style,
                complete_style="multi-column",
                history=history_file,
            )
            return user_input.strip()

        elif PROMPT_TOOLKIT_AVAILABLE:
            # Clean prompt text for non-autocomplete mode too
            import re

            clean_prompt = re.sub(r"\[.*?\]", "", prompt_text).strip()
            if not clean_prompt:
                clean_prompt = "❯ "

            # Use prompt_toolkit without autocomplete (no client provided)
            user_input = prompt(
                HTML(f"<style fg='#e45c47' bold='true'>{clean_prompt}</style>"),
                # Disable mouse support so terminal scroll remains usable
                mouse_support=False,  # FIXME change this back to True if needed. I deactivated to allow scrolling
                history=history_file,
            )
            return user_input.strip()

        else:
            # Graceful fallback to current Rich input
            user_input = console_manager.console.input(
                prompt=prompt_text, markup=True, emoji=True
            )
            return user_input.strip()

    except (KeyboardInterrupt, EOFError):
        # Handle Ctrl+C or Ctrl+D gracefully
        raise KeyboardInterrupt
    except Exception as e:
        # Fallback on any other error (e.g., prompt_toolkit issues)
        console.print(
            h("[dim red]Input error, using fallback: {error}[/dim red]").format(error=e)
        )
        try:
            user_input = console_manager.console.input(
                prompt=prompt_text, markup=True, emoji=True
            )
            return user_input.strip()
        except (KeyboardInterrupt, EOFError):
            raise KeyboardInterrupt


def get_current_agent_name() -> str:
    """Get the current active agent name for display."""
    global client
    if client and hasattr(client, "callbacks") and client.callbacks:
        for callback in client.callbacks:
            if isinstance(callback, TerminalCallbackHandler):
                if hasattr(callback, "current_agent") and callback.current_agent:
                    # Format the agent name properly
                    agent_name = callback.current_agent.replace("_", " ").title()
                    return f"🦞 {agent_name}"
                # Check if there are any recent events that might indicate the active agent
                elif hasattr(callback, "events") and callback.events:
                    # Get the most recent agent from events
                    for event in reversed(callback.events):
                        if (
                            event.agent_name
                            and event.agent_name != "system"
                            and event.agent_name != "unknown"
                        ):
                            agent_name = event.agent_name.replace("_", " ").title()
                            return f"🦞 {agent_name}"
                break
    return "🦞 Lobster"


def _dna_helix_animation(width: int, duration: float = 0.7):
    """DNA sequence animation with colorful bases."""
    from lobster.cli_internal.commands.heavy.animations import (
        _dna_helix_animation as _impl,
    )

    _impl(width, duration)


def _show_workspace_prompt(client):
    """Display minimal oh-my-zsh style status with system information."""
    try:
        import shutil

        import psutil

        from lobster.config.agent_registry import AGENT_REGISTRY, _ensure_plugins_loaded
        from lobster.core.license_manager import get_current_tier
        from lobster.tools.gpu_detector import GPUDetector

        # Ensure plugins are loaded before accessing AGENT_REGISTRY
        _ensure_plugins_loaded()

        tier = get_current_tier()
        tier_color = {
            "free": "green",
            "premium": "yellow",
            "enterprise": "magenta",
        }.get(tier, "white")

        # Count agents
        child_agent_names = set()
        for config in AGENT_REGISTRY.values():
            if config.child_agents:
                child_agent_names.update(config.child_agents)
        agent_count = sum(
            1
            for name, config in AGENT_REGISTRY.items()
            if config.supervisor_accessible is not False
            and name not in child_agent_names
        )

        # Get current provider (same approach as /config command)
        try:
            from lobster.core.config_resolver import ConfigResolver

            # Use ConfigResolver with workspace path (same as /config command)
            resolver = ConfigResolver(workspace_path=Path(client.workspace_path))
            current_provider, _ = resolver.resolve_provider(
                runtime_override=getattr(client, "provider_override", None)
            )

            from lobster.config.constants import (
                PROVIDER_ICON_FALLBACK,
                PROVIDER_ICONS,
            )

            provider_icon = PROVIDER_ICONS.get(current_provider, PROVIDER_ICON_FALLBACK)
            provider_display = f"{provider_icon} {current_provider}"
        except Exception:
            # Fallback to unknown if resolution fails
            provider_display = "⚪ unknown"

        # Get system information
        # RAM
        ram_gb = round(psutil.virtual_memory().total / (1024**3))

        # GPU
        hw_rec = GPUDetector.get_hardware_recommendation()
        gpu_label = hw_rec["device"].upper()  # CUDA, MPS, or CPU

        # Disk space (workspace)
        try:
            workspace_path = (
                client.workspace_path
                if hasattr(client, "workspace_path")
                else Path.cwd()
            )
            disk_usage = shutil.disk_usage(workspace_path)
            disk_free_gb = round(disk_usage.free / (1024**3))
        except Exception:
            disk_free_gb = "?"

        # Check semantic search backend availability
        try:
            from lobster.vector.service import (  # noqa: F401
                VectorSearchService,
            )

            has_semantic = True
        except ImportError:
            has_semantic = False
        semantic_badge = " [dim]│ semantic[/]" if has_semantic else ""

        # Line 1: Application status
        console.print(
            h(
                "  [{tier_color}]●[/] lobster v{version} [{tier_color}]{tier}[/] [dim]│[/] {agent_count} agents{semantic_badge} [dim]│ local │[/] [dim italic]/help[/]"
            ).format(
                tier_color=tier_color,
                version=__version__,
                tier=tier,
                agent_count=agent_count,
                semantic_badge=semantic_badge,
            )
        )

        # Line 2-4: System resources (stacked for clarity)
        console.print(
            h("[dim]  └─ Compute:[/] {ram_gb}GB RAM [dim]│[/] {gpu_label}").format(
                ram_gb=ram_gb, gpu_label=gpu_label
            )
        )
        console.print(
            h("[dim]     Storage:[/] {disk_free_gb}GB free [dim](workspace)[/]").format(
                disk_free_gb=disk_free_gb
            )
        )
        console.print(
            h("[dim]     Provider:[/] {provider_display}").format(
                provider_display=provider_display
            )
        )
        console.print()
    except Exception as e:
        # Fallback to basic prompt if system info fails
        console.print(
            h("[dim red]Error loading system info: {error}[/dim red]").format(error=e)
        )
        console.print(f"  [green]●[/] lobster v{__version__}")
        console.print()


def _collect_classic_answers(interrupts: list[dict[str, Any]]) -> dict[str, Any]:
    """Address each answer to its LangGraph interrupt, including parallel pauses."""
    if any(not event.get("interrupt_id") for event in interrupts):
        raise ValueError("Cannot resume a question without its interrupt ID")
    return {
        event["interrupt_id"]: handle_interrupt_classic(event.get("data"))
        for event in interrupts
    }


def _note_turn_status(client, result: dict[str, Any]) -> None:
    """The session's catalog run ends as its latest turn did."""
    if result.get("success"):
        note_run_status(client, "completed")
    elif result.get("interrupted"):
        note_run_status(client, "aborted", reason="Ctrl-C")
    else:
        note_run_status(client, "errored", reason="error")


def _query_classic(client, user_input: str) -> dict[str, Any]:
    """Run a query and resume after any supervisor questions."""
    result = client.query(user_input, stream=False)
    while result.get("interrupts"):
        response = _collect_classic_answers(result["interrupts"])
        result = next(client.resume_from_interrupt(response, stream=False))
    return result


def _display_streaming_response(
    client,
    user_input: str,
    console: Console,
) -> Dict[str, Any]:
    """
    Display streaming response with live updates.

    Returns the final result dict for consistency with non-streaming path.
    """
    accumulated_text = ""
    last_agent = None
    final_result = {"success": False, "response": ""}

    try:
        # Show immediate feedback so the user knows work has started
        initial_status = Text()
        initial_status.append("◀ Lobster", style="dim")
        initial_status.append("  Thinking…", style="dim italic")

        with Live(
            initial_status, console=console, refresh_per_second=10, transient=True
        ) as live:
            stream_source = client.query(user_input, stream=True)
            while True:
                interrupts = []
                for event in stream_source:
                    event_type = event.get("type")

                    if event_type == "interrupt":
                        interrupts.append(event)

                    elif event_type == "content_delta":
                        accumulated_text += event.get("delta", "")
                        # Build display with agent indicator + text
                        display = Text()
                        if last_agent:
                            agent_display = last_agent.replace("_", " ").title()
                            display.append(f"◀ {agent_display}\n", style="dim")
                        display.append(accumulated_text)
                        live.update(display)

                    elif event_type == "agent_change":
                        agent = event.get("agent", "")
                        if event.get("status") == "working":
                            last_agent = agent
                            # Update status indicator before first content arrives
                            if not accumulated_text:
                                agent_display = agent.replace("_", " ").title()
                                status = Text()
                                status.append(f"◀ {agent_display}", style="dim")
                                status.append("  Working…", style="dim italic")
                                live.update(status)

                    elif event_type == "complete":
                        # Use accumulated text, or fallback to response from event
                        response_text = accumulated_text or event.get("response", "")
                        final_result = {
                            "success": True,
                            "response": response_text,
                            "last_agent": event.get("last_agent"),
                            "token_usage": event.get("token_usage"),
                            "plots": [],  # Plots handled separately
                        }

                    elif event_type == "error":
                        final_result = {
                            "success": False,
                            "error": event.get("error", "Unknown error"),
                        }
                        break

                if not interrupts:
                    break

                live.stop()
                if accumulated_text:
                    console.print(Markdown(accumulated_text))
                response = _collect_classic_answers(interrupts)
                accumulated_text = ""
                last_agent = None
                live.update(initial_status)
                live.start()
                stream_source = client.resume_from_interrupt(response, stream=True)

        return final_result

    except KeyboardInterrupt:
        return {
            "success": False,
            "error": "Interrupted by user",
            "interrupted": True,
            "response": accumulated_text,
        }
    except Exception as e:
        return {"success": False, "error": str(e)}


def chat_impl(
    workspace: Optional[Path] = typer.Option(
        None,
        "--workspace",
        "-w",
        help=h(
            "Workspace directory. Can also be set via LOBSTER_WORKSPACE env var. Default: ./.lobster_workspace"
        ),
    ),
    session_id: Optional[str] = typer.Option(
        None,
        "--session-id",
        "-s",
        help=h(
            "Session ID to continue (use 'latest' for most recent session in workspace)"
        ),
    ),
    reasoning: bool = typer.Option(
        False,
        "--reasoning",
        is_flag=True,
        help=h("Show agent reasoning and thinking process"),
    ),
    verbose: bool = typer.Option(
        False, "--verbose", "-v", help=h("Show detailed tool usage and agent activity")
    ),
    debug: bool = typer.Option(
        False,
        "--debug",
        "-d",
        help=h("Enable debug mode with enhanced error reporting"),
    ),
    profile_timings: Optional[bool] = typer.Option(
        None,
        "--profile-timings/--no-profile-timings",
        help=h("Enable timing diagnostics for data manager operations"),
    ),
    provider: Optional[str] = typer.Option(
        None,
        "--provider",
        "-p",
        help=h(
            "LLM provider to use (anthropic, bedrock, ollama, gemini, azure, openai, openrouter, nebius, ollama-cloud, omics-os). Overrides auto-detection."
        ),
    ),
    model: Optional[str] = typer.Option(
        None,
        "--model",
        "-m",
        help=h(
            "Model to use (e.g., claude-sonnet-5-5, gpt-6.2-sol, glm-5.3). Overrides configuration."
        ),
    ),
    stream: bool = typer.Option(
        True,
        "--stream/--no-stream",
        help=h("Enable real-time text streaming (default: on)"),
    ),
):
    """
    Start an interactive chat session with the multi-agent system.

    Use --session-id to continue a previous conversation:
      lobster chat --session-id latest
      lobster chat --session-id session_20241208_150000

    Use --reasoning to see agent thinking process. Use --verbose for detailed tool output.
    Use --ui to select the UI backend: auto, go, or classic.
    """
    # Enhanced error handling setup
    if debug:
        # Enable more detailed tracebacks in debug mode
        import rich.traceback

        rich.traceback.install(
            console=console_manager.error_console,
            width=None,
            extra_lines=5,
            theme="monokai",
            word_wrap=True,
            show_locals=True,  # Show local variables in debug mode
            suppress=[],
            max_frames=30,
        )

    # Configure logging level based on debug flag
    import logging

    if debug:
        setup_logging(logging.DEBUG)
    else:
        setup_logging(logging.WARNING)  # Suppress INFO logs

    warn_if_vc_runtime_missing(console)
    try:
        validate_startup_or_raise_startup_diagnostic(
            workspace=workspace,
            provider_override=provider,
        )
    except StartupDiagnosticError as exc:
        render_startup_diagnostic_rich(console, exc.diagnostic)
        raise typer.Exit(exc.diagnostic.exit_code)

    # Handle session loading for continuity (similar to query command)
    session_file_to_load = None
    session_id_for_client = None

    if session_id:
        from lobster.cli_internal.commands.heavy.session_infra import (
            resolve_session_continuation,
        )
        from lobster.core.workspace import resolve_workspace

        workspace_path = resolve_workspace(explicit_path=workspace, create=True)
        (
            session_file_to_load,
            session_id_for_client,
            found_existing_session,
        ) = resolve_session_continuation(workspace_path, session_id)

        if session_id == "latest":
            if found_existing_session and session_id_for_client:
                console.print(
                    h("[cyan]📂 Loading latest session: {session}[/cyan]").format(
                        session=session_id_for_client
                    )
                )
            else:
                console.print(
                    h(
                        "[yellow]⚠️  No previous sessions found - creating new session[/yellow]"
                    )
                )
                session_id_for_client = None
        elif found_existing_session and session_id_for_client:
            console.print(
                h("[cyan]📂 Loading session: {session}[/cyan]").format(
                    session=session_id_for_client
                )
            )
        else:
            console.print(
                h("[cyan]📂 Creating new session: {session}[/cyan]").format(
                    session=session_id
                )
            )

    # Show DNA animation (starts instantly thanks to lazy imports)
    display_welcome()

    # Eagerly preload Ollama model in background while client initializes.
    # This overlaps model weight loading with graph creation, so the model
    # is warm by the time the user types their first query.
    if provider and provider.lower() == "ollama" and model:
        try:
            from lobster.config.providers import get_provider

            _ollama = get_provider("ollama")
            if _ollama:
                _ollama.preload_model_async(model)
        except Exception:  # nosec B110 - optional model preload
            pass  # Non-critical — user gets normal cold-load if this fails

    # Initialize client (heavy imports happen here)
    try:
        client = init_client_with_animation(
            workspace,
            reasoning,
            verbose,
            debug,
            profile_timings,
            provider,
            model,
            session_id_for_client,
        )
    except (SystemExit, typer.Exit):
        raise  # Already handled with clean message
    except Exception as e:
        console.print(
            h("\n[red]✗[/red] init failed: {error}").format(error=str(e)[:80])
        )
        raise

    # Load session if found
    if session_file_to_load:
        try:
            load_result = client.load_session(session_file_to_load)
            console.print(
                h("[green]✓ Loaded {count} previous messages[/green]").format(
                    count=load_result["messages_loaded"]
                )
            )
            if load_result.get("original_session_id"):
                console.print(
                    h("[dim]  Original session: {session}[/dim]").format(
                        session=load_result["original_session_id"]
                    )
                )
        except Exception as e:
            console.print(
                h("[red]❌ Failed to load session: {error}[/red]").format(error=e)
            )
            console.print(h("[yellow]   Starting fresh session instead[/yellow]"))

    # Show compact session status
    _show_workspace_prompt(client)

    querying = False  # a turn is running: Ctrl-C or an error ends it
    while True:
        try:
            # Get current token usage for prompt prefix
            token_prefix = ""  # nosec B105 - display text, not a password
            try:
                token_usage = client.get_token_usage()
                if token_usage and "error" not in token_usage:
                    cost = token_usage.get("total_cost_usd", 0.0)
                    tokens = token_usage.get("total_tokens", 0)

                    # Get provider using ConfigResolver (same as /config command)
                    from lobster.core.config_resolver import ConfigResolver

                    resolver = ConfigResolver(
                        workspace_path=Path(client.workspace_path)
                    )
                    current_provider, _ = resolver.resolve_provider(
                        runtime_override=getattr(client, "provider_override", None)
                    )

                    from lobster.config.constants import (
                        PROVIDER_ICON_FALLBACK,
                        PROVIDER_ICONS,
                    )

                    provider_icon = PROVIDER_ICONS.get(
                        current_provider, PROVIDER_ICON_FALLBACK
                    )

                    if current_provider == "ollama":
                        # Ollama is free - show icon, FREE, and token count
                        token_prefix = f"[dim grey42]{provider_icon} · FREE · {tokens:,}t[/dim grey42] "
                    else:
                        # Cloud providers - show icon, cost, and token count
                        token_prefix = f"[dim grey42]{provider_icon} · ${cost:.4f} · {tokens:,}t[/dim grey42] "
            except Exception:  # nosec B110 - token display is optional
                pass

            # Prompt with token costs on the left
            user_input = get_user_input_with_editing(
                f"\n{token_prefix}[bold #e45c47]❯[/bold #e45c47] ", client
            )

            # Skip processing if input is empty or just whitespace
            if not user_input.strip():
                continue

            # Handle commands
            if user_input.startswith("/"):
                handle_command(user_input, client)
                continue

            # Check if user forgot the slash for a command
            potential_command = check_for_missing_slash_command(user_input)
            if potential_command:
                if Confirm.ask(
                    h("[yellow]Did you mean '{command}'?[/yellow]").format(
                        command=potential_command
                    ),
                    default=True,
                ):
                    # Replace first word with the slash command
                    words = user_input.split()
                    words[0] = potential_command
                    corrected_input = " ".join(words)
                    handle_command(corrected_input, client)
                    continue

            # Check if it's a shell command first
            if execute_shell_command(user_input):
                continue

            # Determine if streaming is appropriate
            # (disable when verbose/reasoning callbacks are handling output)
            use_streaming = stream and should_show_progress(client)

            querying = True
            note_run_status(client, None)  # no end status while the turn runs
            if use_streaming:
                with ctrl_c_ends_the_turn(client):
                    result = _display_streaming_response(client, user_input, console)
                querying = False
                _note_turn_status(client, result)

                # Show final markdown-rendered response
                if result["success"] and result.get("response"):
                    agent_name = result.get("last_agent", "supervisor")
                    agent_display = (
                        agent_name.replace("_", " ").title()
                        if agent_name and agent_name != "__end__"
                        else "Lobster"
                    )
                    console.print(f"\n[dim]◀ {agent_display}[/dim]")
                    console.print(Markdown(result["response"]))
            else:
                # Existing non-streaming path
                if should_show_progress(client):
                    console.print("[dim]...[/dim]", end="")

                with ctrl_c_ends_the_turn(client):
                    result = _query_classic(client, user_input)
                querying = False
                _note_turn_status(client, result)

                if should_show_progress(client):
                    console.print("\r   \r", end="")

                # Display response
                if result["success"]:
                    agent_name = result.get("last_agent", "supervisor")
                    agent_display = (
                        agent_name.replace("_", " ").title()
                        if agent_name and agent_name != "__end__"
                        else "Lobster"
                    )
                    console.print(f"\n[dim]◀ {agent_display}[/dim]")
                    console.print(Markdown(result["response"]))

            # Plots indicator (for both streaming and non-streaming)
            if result.get("success") and result.get("plots"):
                console.print(
                    h("[dim #e45c47]◆ {count} plot(s)[/dim #e45c47]").format(
                        count=len(result["plots"])
                    )
                )

            if not result.get("success"):
                console.print(f"\n[red]✗[/red] {result.get('error', 'Unknown error')}")

            _maybe_print_timings(client, "Chat Query")

        except KeyboardInterrupt:
            if querying:  # Ctrl-C stopped the turn
                querying = False
                note_run_status(client, "aborted", reason="Ctrl-C")
            if Confirm.ask(h("\n[dim]exit?[/dim]")):
                if hasattr(client, "_save_session_json"):
                    try:
                        client._save_session_json()
                    except Exception:  # nosec B110 - best-effort session save
                        pass
                display_goodbye()

                # Display session ID for continuity
                console.print(
                    "[dim]"
                    + h(
                        "Session: {session} (use --session-id latest to continue)"
                    ).format(session=client.session_id)
                    + "[/dim]"
                )

                console.print(
                    f"[dim]{h('◆ feedback:')} [link=https://forms.cloud.microsoft/e/AkNk8J8nE8]forms.cloud.microsoft/e/AkNk8J8nE8[/link][/dim]"
                )
                console.print(
                    f"[dim]{h('◆ issues:')} [link=https://github.com/the-omics-os/lobster/issues]github.com/the-omics-os/lobster/issues[/link][/dim]"
                )

                # Display session token usage summary
                if hasattr(client, "token_tracker") and client.token_tracker:
                    if verbose:
                        summary = client.token_tracker.get_verbose_summary()
                    else:
                        summary = client.token_tracker.get_minimal_summary()
                    if summary:
                        console.print(f"[dim]{summary}[/dim]")
                console.print()  # Empty line before exit
                # A chat ends as its last turn did; one without a turn, completed.
                note_run_status(client, "completed", if_unset=True)
                break
            continue
        except Exception as e:
            if querying:
                querying = False
                note_run_status(client, "errored", reason=type(e).__name__)
            # Enhanced error reporting with context
            error_message = str(e)
            error_type = type(e).__name__

            # Provide context-aware suggestions
            suggestions = {
                "FileNotFoundError": "Check if the file path is correct and the file exists",
                "PermissionError": "Check file permissions or run with appropriate privileges",
                "ConnectionError": "Check your internet connection and API keys",
                "TimeoutError": "The operation timed out. Try again or check your connection",
                "ImportError": "Required dependency missing. Try reinstalling the package",
                "ValueError": "Invalid input provided. Check your command syntax",
                "KeyError": "Missing configuration or data. Check your setup",
            }

            suggestion = suggestions.get(
                error_type, "Check the error details and try again"
            )

            console_manager.print_error_panel(
                f"{error_type}: {error_message}", suggestion
            )

            # In debug mode, also print the full traceback
            if debug:
                console_manager.error_console.print_exception(
                    width=None,
                    extra_lines=3,
                    theme="monokai",
                    word_wrap=True,
                    show_locals=True,
                )


def handle_command(command: str, client: "AgentClient"):
    """Handle slash commands with enhanced error handling."""
    cmd = command.lower().strip()

    try:
        # Execute command and capture summary for history
        command_summary = _execute_command(
            cmd, client, original_command=command.strip()
        )

        # Add to conversation history if summary provided
        if command_summary:
            _add_command_to_history(client, command, command_summary)

        _maybe_print_timings(client, f"Command {cmd}")

    except Exception as e:
        # Enhanced command error handling
        error_message = str(e)
        error_type = type(e).__name__

        # Log command failure to history
        error_summary = f"Failed: {error_type}: {error_message[:100]}"
        _add_command_to_history(client, command, error_summary, is_error=True)

        # Command-specific error suggestions
        if cmd.startswith("/read"):
            suggestion = "Check if the file exists and you have read permissions"
        elif cmd.startswith("/plot"):
            suggestion = "Ensure plots have been generated and saved to workspace"
        elif cmd in ["/files", "/data", "/metadata"]:
            suggestion = "Check if workspace is properly initialized"
        else:
            suggestion = "Check command syntax with /help"

        console_manager.print_error_panel(
            f"Command failed ({error_type}): {error_message}", suggestion
        )


# ============================================================================
# Queue Command Helpers (MOVED TO SHARED MODULE)
# ============================================================================
# The following functions have been extracted to lobster/cli_internal/commands/
# for reuse across CLI and Dashboard interfaces:
#
# - show_queue_status()    (was _show_queue_status)
# - queue_load_file()      (was _queue_load_file)
# - queue_list()           (was _queue_list)
# - queue_clear()          (was _queue_clear)
# - queue_export()         (was _queue_export)
#
# Import these from lobster.cli_internal.commands instead of defining them here.
# This ensures CLI and Dashboard use the same implementation (Single Source of Truth).
# ============================================================================
