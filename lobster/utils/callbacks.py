"""
Modern Terminal Callback Handler for Multi-Agent System.
Provides clean, informative display of agent reasoning and execution flow.
"""

import logging
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

from langchain_core.agents import AgentAction, AgentFinish
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult
from rich import box
from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.progress import Progress
from rich.table import Table
from rich.tree import Tree

from lobster.config.agent_registry import get_all_agent_names
from lobster.i18n import h
from lobster.utils.error_handlers import ErrorGuidance, get_error_registry

logger = logging.getLogger(__name__)

# A Bedrock model id: an optional inference-profile region, then a vendor and a dot.
_BEDROCK_ID = re.compile(
    r"(?:(?:us|eu|apac|global)\.)?(?:anthropic|amazon|meta|mistral|cohere|ai21|deepseek|qwen|openai)\."
)


class EventType(Enum):
    """Types of events in the agent system."""

    AGENT_START = "agent_start"
    AGENT_THINKING = "agent_thinking"
    AGENT_ACTION = "agent_action"
    AGENT_COMPLETE = "agent_complete"
    TOOL_START = "tool_start"
    TOOL_COMPLETE = "tool_complete"
    TOOL_ERROR = "tool_error"
    HANDOFF = "handoff"
    SYSTEM = "system"


@dataclass
class AgentEvent:
    """Represents an event in the agent execution."""

    type: EventType
    agent_name: str
    content: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)
    duration: Optional[float] = None


def _extract_task_description(
    input_str: str, inputs: dict[str, Any] | None = None
) -> str:
    """
    Extract task_description from tool input.

    Uses structured `inputs` dict (preferred) with fallback to `input_str`
    for simple string-only tools. Never parses input_str as JSON since
    it's a Python repr string, not JSON.

    Args:
        input_str: String representation of tool input (display only)
        inputs: Structured tool input dict (with injected args filtered out)

    Returns:
        Extracted task description or empty string if not found

    Examples:
        # Case 1: Simple string tool (graph.py delegation)
        input_str = "Download GSE109564"
        inputs = None
        -> Returns: "Download GSE109564"

        # Case 2: Multiple params (handoff_tool.py)
        input_str = "{'task_description': 'Download GSE109564', ...}"
        inputs = {'task_description': 'Download GSE109564'}
        -> Returns: "Download GSE109564"
    """
    # Strategy 1: Use structured inputs dict (preferred)
    if inputs and isinstance(inputs, dict):
        # Look for explicit 'task_description' field
        if "task_description" in inputs:
            return inputs["task_description"]

        # For tools with single parameter but different name
        # (e.g., 'task', 'description', 'query')
        if len(inputs) == 1:
            return next(iter(inputs.values()), "")

    # Strategy 2: Fallback for simple string-only tools
    # (When tool has signature: def tool(task_description: str))
    if not inputs:
        # input_str IS the raw parameter value (no parsing needed)
        return input_str if input_str else ""

    # Strategy 3: If we have inputs but no recognizable field, return empty
    return ""


class TerminalCallbackHandler(BaseCallbackHandler):
    """
    Modern Callback handler with Rich terminal display.
    Shows agent reasoning, tool usage, and execution flow in a clean format.
    """

    # The client that runs this callback sets it: its provider, read per call.
    provider_in_use: Optional[Callable[[], Optional[str]]] = None

    def __init__(
        self,
        console: Optional[Console] = None,
        verbose: bool = True,
        show_reasoning: bool = True,
        show_tools: bool = True,
        max_length: int = None,
        use_panels: bool = True,
        minimal: bool = False,
    ):
        """
        Initialize the terminal callback handler.

        Args:
            console: Rich console instance (creates new if None)
            verbose: Show detailed output
            show_reasoning: Display agent reasoning/thinking
            show_tools: Display tool usage
            max_length: Maximum length for content display
            use_panels: Use Rich panels for output
            minimal: Use minimal oh-my-zsh style output (◀ Agent Name)
        """
        self.console = console or Console()
        self.verbose = verbose
        self.show_reasoning = show_reasoning
        self.show_tools = show_tools
        self.max_length = max_length
        self.use_panels = use_panels
        self.minimal = minimal

        # State tracking
        self.current_agent: Optional[str] = None
        self.agent_stack: List[str] = []
        self.events: List[AgentEvent] = []
        self.start_times: Dict[str, datetime] = {}
        self._minimal_agent_shown: bool = (
            False  # Track if first agent shown in minimal mode
        )

        # Display components
        self.progress: Optional[Progress] = None
        self.current_task = None
        self._displayed_event_types: set[EventType] = set()

    def _mark_displayed(self, event_type: EventType) -> None:
        """Record that an event type produced visible terminal output."""
        self._displayed_event_types.add(event_type)

    def has_visible_output(self) -> bool:
        """Return True when this callback already rendered terminal activity."""
        return bool(self._displayed_event_types)

    def has_displayed_reasoning(self) -> bool:
        """Return True when reasoning text was already rendered live."""
        return EventType.AGENT_THINKING in self._displayed_event_types

    def _format_agent_name(self, name: str) -> str:
        """Format agent name for display."""
        if not name or name == "unknown":
            return "System"
        return name.replace("_", " ").title()

    def _truncate_content(self, content: str) -> str:
        """Truncate content if too long."""
        if not content:
            return ""
        content = str(content).strip()
        if self.max_length is not None and len(content) > self.max_length:
            return content[: self.max_length] + "..."
        return content

    def _format_duration(self, seconds: float) -> str:
        """Format duration for display."""
        if seconds < 1:
            return f"{seconds * 1000:.0f}ms"
        elif seconds < 60:
            return f"{seconds:.1f}s"
        else:
            return f"{seconds / 60:.1f}m"

    def _display_agent_event(self, event: AgentEvent):
        """Display an agent event with Rich formatting."""
        agent_display = self._format_agent_name(event.agent_name)

        # Minimal mode: only show the first non-supervisor agent, skip handoff noise
        if self.minimal:
            if event.type == EventType.AGENT_START:
                # Skip supervisor — only show the specialist agent
                if event.agent_name != "supervisor" and not self._minimal_agent_shown:
                    self.console.print(f"[dim]◀ {agent_display}[/dim]")
                    self._mark_displayed(EventType.AGENT_START)
                    self._minimal_agent_shown = True
            elif event.type == EventType.HANDOFF:
                to_agent = event.metadata.get("to", "Unknown")
                if to_agent != "supervisor" and not self._minimal_agent_shown:
                    self.console.print(
                        f"[dim]◀ {self._format_agent_name(to_agent)}[/dim]"
                    )
                    self._mark_displayed(EventType.HANDOFF)
                    self._minimal_agent_shown = True
            # Skip thinking, other events in minimal mode
            return

        # Standard verbose mode (existing behavior)
        if event.type == EventType.AGENT_START:
            if self.use_panels:
                panel = Panel(
                    h("[cyan]Starting analysis...[/cyan]"),
                    title=f"🤖 {agent_display}",
                    border_style="cyan",
                    box=box.ROUNDED,
                )
                self.console.print(panel)
            else:
                self.console.print(f"\n[cyan]🤖 {agent_display}[/cyan]")
            self._mark_displayed(EventType.AGENT_START)

        elif event.type == EventType.AGENT_THINKING and self.show_reasoning:
            if event.content:
                content = self._truncate_content(event.content)
                self.console.print(f"[dim]   💭 {content}[/dim]")
                self._mark_displayed(EventType.AGENT_THINKING)

        elif event.type == EventType.AGENT_ACTION:
            if event.content:
                self.console.print(f"[yellow]   ➤ {event.content}[/yellow]")
                self._mark_displayed(EventType.AGENT_ACTION)

        elif event.type == EventType.AGENT_COMPLETE:
            duration_str = ""
            if event.duration:
                duration_str = f" [{self._format_duration(event.duration)}]"
            self.console.print(
                h("[green]   ✓ {agent} complete{duration}[/green]").format(
                    agent=agent_display, duration=duration_str
                )
            )
            self._mark_displayed(EventType.AGENT_COMPLETE)

        elif event.type == EventType.HANDOFF:
            from_agent = event.metadata.get("from", "Unknown")
            to_agent = event.metadata.get("to", "Unknown")
            self.console.print(
                h("[cyan]🔄 Handoff: {src} → {dst}[/cyan]").format(
                    src=self._format_agent_name(from_agent),
                    dst=self._format_agent_name(to_agent),
                )
            )
            if event.content:
                self.console.print(
                    h("[dim]   Task: {task}[/dim]").format(
                        task=self._truncate_content(event.content)
                    )
                )
            self._mark_displayed(EventType.HANDOFF)

    def _display_tool_event(self, event: AgentEvent):
        """Display a tool event with Rich formatting."""
        if not self.show_tools:
            return

        tool_name = event.metadata.get("tool_name", "Unknown Tool")

        if event.type == EventType.TOOL_START:
            # Minimal oh-my-zsh style tool indicator
            self.console.print(f"[dim]  → {tool_name}[/dim]")
            self._mark_displayed(EventType.TOOL_START)
            if self.verbose and event.content:
                self.console.print(
                    h("[dim]      Input: {content}[/dim]").format(
                        content=self._truncate_content(event.content)
                    )
                )

        elif event.type == EventType.TOOL_COMPLETE:
            # Silent completion - only show start
            if self.verbose and event.content:
                self.console.print(
                    h("[dim]      Result: {content}[/dim]").format(
                        content=self._truncate_content(event.content)
                    )
                )
                self._mark_displayed(EventType.TOOL_COMPLETE)

        elif event.type == EventType.TOOL_ERROR:
            if self.verbose:
                self.console.print(
                    h("[red]      ✗ {tool} failed: {error}[/red]").format(
                        tool=tool_name, error=event.content
                    )
                )
                self._mark_displayed(EventType.TOOL_ERROR)

    # LangChain Callback Methods

    def on_llm_start(
        self, serialized: Dict[str, Any], prompts: List[str], **kwargs
    ) -> None:
        """
        Called when an LLM starts (completion models like GPT-3 davinci).

        NOTE: This only tracks run timing for the current agent.
        Agent switching is handled ONLY by _handle_handoff via handoff_to_* tools.
        We do NOT display events or change current_agent based on LLM model names.
        """
        # Only track start time for current agent if set
        if self.current_agent:
            self.start_times[self.current_agent] = datetime.now()

    def on_llm_end(self, response: LLMResult, **kwargs) -> None:
        """
        Called when an LLM finishes.

        NOTE: We only show reasoning content, NOT AGENT_COMPLETE events.
        Agent completion is implicit when the next handoff occurs or query ends.
        This matches the Textual callback behavior.
        """
        if not self.current_agent:
            return

        # Calculate duration (for timing tracking only)
        if self.current_agent in self.start_times:
            del self.start_times[self.current_agent]

        # Extract response content for reasoning display
        content = ""
        if response.generations and response.generations[0]:
            content = response.generations[0][0].text

        # Show reasoning/thinking if enabled (the actual agent thoughts)
        if self.show_reasoning and content:
            event = AgentEvent(
                type=EventType.AGENT_THINKING,
                agent_name=self.current_agent,
                content=content,
            )
            self.events.append(event)
            self._display_agent_event(event)

    def on_llm_error(
        self, error: Union[Exception, KeyboardInterrupt], **kwargs
    ) -> None:
        """Called when an LLM errors - now with modular error handling."""
        if isinstance(error, SystemExit):
            return  # the process is exiting (a SIGTERM), not an agent error
        provider = None
        if self.provider_in_use is not None:
            try:
                provider = self.provider_in_use()
            except Exception:  # advice only; never mask the original error
                provider = None
        guidance = get_error_registry().handle_error(error, provider=provider)

        # Format and display based on guidance
        self._display_error_guidance(guidance)

    def _display_error_guidance(self, guidance: ErrorGuidance):
        """
        Display error guidance with rich formatting.

        Args:
            guidance: ErrorGuidance object with structured error information
        """
        # Choose color based on severity
        severity_colors = {
            "warning": "yellow",
            "error": "red",
            "critical": "bold red on white",
        }
        border_color = severity_colors.get(guidance.severity, "red")

        # Build content
        content_lines = [f"[bold white]{guidance.description}[/bold white]", ""]

        # Add solutions
        if guidance.solutions:
            content_lines.append("[bold]Solutions:[/bold]")
            for i, solution in enumerate(guidance.solutions, 1):
                content_lines.append(f"  {i}. {solution}")
            content_lines.append("")

        # Add retry info
        if guidance.can_retry:
            retry_msg = "You can retry this operation"
            if guidance.retry_delay:
                retry_msg += f" (recommended wait: {guidance.retry_delay}s)"
            content_lines.append(f"[dim]{retry_msg}[/dim]")

        # Add documentation link
        if guidance.documentation_url:
            content_lines.append(
                f"[dim]📚 Documentation: {guidance.documentation_url}[/dim]"
            )

        # Add support contact
        if guidance.support_email:
            content_lines.append(f"[dim]📧 Support: {guidance.support_email}[/dim]")

        content = "\n".join(content_lines)

        # Display as panel
        panel = Panel(
            content,
            title=guidance.title,
            border_style=border_color,
            box=box.ROUNDED,
            expand=False,
            padding=(1, 2),
        )
        self.console.print(panel)

    def _extract_task_description(
        self, input_str: str, inputs: Dict[str, Any] | None = None
    ) -> str:
        """Extract the task description; see _extract_task_description()."""
        return _extract_task_description(input_str, inputs)

    def on_tool_start(
        self,
        serialized: Dict[str, Any],
        input_str: str,
        *,
        inputs: Dict[str, Any] | None = None,
        **kwargs,
    ) -> None:
        """Called when a tool starts."""
        # Handle None serialized
        if serialized is None:
            serialized = {}
        tool_name = serialized.get("name", "unknown_tool")

        # Track start time
        self.start_times[f"tool_{tool_name}"] = datetime.now()

        # PRIMARY handoff detection via tool names (matches Textual pattern)
        # LangGraph uses: handoff_to_<agent_name> and transfer_back_to_supervisor
        is_handoff = False
        if tool_name.startswith("handoff_to_"):
            is_handoff = True
            target_agent = tool_name.replace("handoff_to_", "")
            # Extract task description from tool input
            task_description = self._extract_task_description(input_str, inputs)
            self._handle_handoff(target_agent, task_description)
        elif tool_name.startswith("transfer_back_to_"):
            is_handoff = True
            task_description = self._extract_task_description(input_str, inputs)
            self._handle_handoff("supervisor", task_description)

        # Only show non-handoff tools in regular tool event
        if not is_handoff:
            event = AgentEvent(
                type=EventType.TOOL_START,
                agent_name=self.current_agent or "system",
                content=input_str,
                metadata={"tool_name": tool_name},
            )
            self.events.append(event)
            self._display_tool_event(event)

    def on_tool_end(self, output: str, **kwargs) -> None:
        """Called when a tool finishes."""
        # Find the tool name from the last tool start event
        tool_name = "unknown_tool"
        for event in reversed(self.events):
            if event.type == EventType.TOOL_START:
                tool_name = event.metadata.get("tool_name", "unknown_tool")
                break

        # Skip logging handoff tool completions (already handled in on_tool_start)
        if tool_name.startswith("handoff_to_") or tool_name.startswith(
            "transfer_back_to_"
        ):
            return

        # Calculate duration
        duration = None
        tool_key = f"tool_{tool_name}"
        if tool_key in self.start_times:
            duration = (datetime.now() - self.start_times[tool_key]).total_seconds()
            del self.start_times[tool_key]

        event = AgentEvent(
            type=EventType.TOOL_COMPLETE,
            agent_name=self.current_agent or "system",
            content=output,
            metadata={"tool_name": tool_name},
            duration=duration,
        )
        self.events.append(event)
        self._display_tool_event(event)

    def _handle_handoff(self, target_agent: str, task_description: str = "") -> None:
        """Handle agent handoff detected from tool call (matches Textual pattern).

        Uses hierarchy validation to correct the from_agent during parallel tool calls.
        When multiple agents are called in parallel by the supervisor, the current_agent
        state gets corrupted. Instead of complex run_id tracking, we validate the
        handoff against the known agent hierarchy and correct impossible transitions.

        Args:
            target_agent: The agent being handed off to
            task_description: Description of the task being delegated
        """
        if target_agent == self.current_agent:
            return  # No change

        # Get the supposed from_agent from current state (may be wrong during parallel calls)
        supposed_from_agent = self.current_agent or "system"

        # Validate and correct using agent hierarchy
        # If the handoff is impossible (e.g., data_expert → transcriptomics_expert),
        # correct it to supervisor (the only agent that can reach anywhere)
        from lobster.config.agent_registry import is_valid_handoff

        if is_valid_handoff(supposed_from_agent, target_agent):
            from_agent = supposed_from_agent
        else:
            # Impossible handoff detected - must be supervisor calling in parallel
            from_agent = "supervisor"

        # Create and display handoff event with task description
        event = AgentEvent(
            type=EventType.HANDOFF,
            agent_name="system",
            content=task_description,  # Include task description
            metadata={
                "from": from_agent,
                "to": target_agent,
            },
        )
        self.events.append(event)
        self._display_agent_event(event)

        # Update current agent tracking
        self.current_agent = target_agent
        if target_agent not in self.agent_stack:
            self.agent_stack.append(target_agent)

        # Track start time for new agent
        self.start_times[target_agent] = datetime.now()

        # Show agent start event
        start_event = AgentEvent(
            type=EventType.AGENT_START,
            agent_name=target_agent,
        )
        self.events.append(start_event)
        self._display_agent_event(start_event)

    def on_tool_error(
        self, error: Union[Exception, KeyboardInterrupt], **kwargs
    ) -> None:
        """Called when a tool errors."""
        event = AgentEvent(
            type=EventType.TOOL_ERROR,
            agent_name=self.current_agent or "system",
            content=str(error),
            metadata={"tool_name": "unknown_tool"},
        )
        self.events.append(event)
        self._display_tool_event(event)

    def on_agent_action(self, action: AgentAction, **kwargs) -> None:
        """Called when an agent takes an action."""
        event = AgentEvent(
            type=EventType.AGENT_ACTION,
            agent_name=self.current_agent or "system",
            content=f"Action: {action.tool} with input: {self._truncate_content(str(action.tool_input))}",
        )
        self.events.append(event)
        self._display_agent_event(event)

    def on_agent_finish(self, finish: AgentFinish, **kwargs) -> None:
        """Called when an agent finishes."""
        if self.agent_stack:
            self.agent_stack.pop()
            self.current_agent = self.agent_stack[-1] if self.agent_stack else None

    def on_chain_start(
        self, serialized: Dict[str, Any], inputs: Dict[str, Any], **kwargs
    ) -> None:
        """
        Called when a chain starts - BACKUP method for agent detection.

        PRIMARY detection happens in on_tool_start via handoff_to_* tools.
        This provides backup detection using the agent registry for cases
        where chains are named after agents.

        NOTE: LangGraph often sends empty chain names for LLM chains.
        We filter these out to avoid noise.
        """
        # Handle None values
        if serialized is None:
            serialized = {}
        if inputs is None:
            inputs = {}

        chain_name = serialized.get("name", "")

        # Skip empty chain names (often LLM chains in LangGraph)
        if not chain_name:
            return

        # Filter out known LLM model class names to avoid confusion
        llm_model_names = [
            "chatbedrock",
            "chatbedrockconverse",
            "chatanthropic",
            "chatollama",
            "llm",
            "chat",
        ]
        chain_name_lower = chain_name.lower()
        if any(model in chain_name_lower for model in llm_model_names):
            return

        # Detect agent transitions using the agent registry (BACKUP only)
        agent_names = get_all_agent_names()
        for agent_name in agent_names:
            if agent_name in chain_name_lower:
                if agent_name != self.current_agent:
                    self._handle_handoff(agent_name)
                break

    def on_chain_end(self, outputs: Dict[str, Any], **kwargs) -> None:
        """Called when a chain finishes."""
        pass

    # Custom methods for graph events

    def on_graph_step(self, node_name: str, state: Dict[str, Any]):
        """Called when the graph executes a step."""
        formatted_name = self._format_agent_name(node_name)

        # Create a tree view of the state
        if self.verbose and state:
            tree = Tree(f"[bold cyan]{formatted_name} State[/bold cyan]")
            for key, value in state.items():
                if key != "messages":  # Skip messages as they're usually too long
                    value_str = self._truncate_content(str(value))
                    tree.add(f"[yellow]{key}[/yellow]: {value_str}")

            if self.use_panels:
                self.console.print(Panel(tree, border_style="dim"))
            else:
                self.console.print(tree)

    def display_summary(self):
        """Display a summary of the execution."""
        if not self.events:
            return

        # Create summary table
        table = Table(title=h("Execution Summary"), box=box.ROUNDED)
        table.add_column(h("Agent"), style="cyan")
        table.add_column(h("Actions"), style="yellow")
        table.add_column(h("Tools Used"), style="magenta")
        table.add_column(h("Total Time"), style="green")

        # Aggregate data
        agent_stats = {}
        for event in self.events:
            agent = event.agent_name
            if agent not in agent_stats:
                agent_stats[agent] = {"actions": 0, "tools": set(), "duration": 0}

            if event.type == EventType.AGENT_ACTION:
                agent_stats[agent]["actions"] += 1
            elif event.type == EventType.TOOL_START:
                tool_name = event.metadata.get("tool_name", "unknown")
                agent_stats[agent]["tools"].add(tool_name)

            if event.duration:
                agent_stats[agent]["duration"] += event.duration

        # Add rows to table
        for agent, stats in agent_stats.items():
            table.add_row(
                self._format_agent_name(agent),
                str(stats["actions"]),
                ", ".join(stats["tools"]) if stats["tools"] else "None",
                (
                    self._format_duration(stats["duration"])
                    if stats["duration"] > 0
                    else "N/A"
                ),
            )

        self.console.print("\n")
        self.console.print(table)

    def reset(self):
        """Reset the callback handler state."""
        self.current_agent = None
        self.agent_stack = []
        self.events = []
        self.start_times = {}
        self._minimal_agent_shown = False
        self.current_task = None
        self._displayed_event_types = set()


class StreamingTerminalCallback(TerminalCallbackHandler):
    """
    Streaming version that updates display in real-time.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.live_display: Optional[Live] = None
        self.layout = Layout()

    def start_streaming(self):
        """Start live streaming display."""
        self.live_display = Live(
            self.layout, console=self.console, refresh_per_second=4, screen=False
        )
        self.live_display.start()

    def stop_streaming(self):
        """Stop live streaming display."""
        if self.live_display:
            self.live_display.stop()
            self.live_display = None

    def update_display(self, content: str):
        """Update the live display with new content."""
        if self.live_display:
            panel = Panel(
                content,
                title=f"🤖 {self._format_agent_name(self.current_agent)}",
                border_style="cyan",
            )
            self.layout.update(panel)


# Integration with the new agent_cli SimpleCallback
class SimpleTerminalCallback(TerminalCallbackHandler):
    """
    Simplified callback specifically for the agent_cli integration.
    Inherits from TerminalCallbackHandler but provides simpler interface.
    """

    def __init__(
        self, console: Console, show_reasoning: bool = True, minimal: bool = False
    ):
        super().__init__(
            console=console,
            verbose=False,  # Less verbose for CLI
            show_reasoning=show_reasoning,
            show_tools=False,  # Hide raw tool names by default
            use_panels=False,  # Simpler output for CLI
            minimal=minimal,  # oh-my-zsh style output
        )

    def on_agent_start(self, agent_name: str):
        """Simplified agent start notification."""
        event = AgentEvent(type=EventType.AGENT_START, agent_name=agent_name)
        self.events.append(event)
        formatted = self._format_agent_name(agent_name)
        self.console.print(
            h("\n[cyan]🤖 {agent} is thinking...[/cyan]").format(agent=formatted)
        )

    def on_agent_reasoning(self, reasoning: str):
        """Display agent reasoning."""
        if self.show_reasoning and reasoning:
            self.console.print(f"[dim]   💭 {self._truncate_content(reasoning)}[/dim]")

    def on_tool_use(self, tool_name: str, tool_input: Any):
        """Display tool usage."""
        # Minimal oh-my-zsh style tool indicator
        self.console.print(f"[dim]  → {tool_name}[/dim]")
        if self.verbose:
            self.console.print(
                f"[dim]      {self._truncate_content(str(tool_input))}[/dim]"
            )

    def on_agent_complete(self, agent_name: str):
        """Simplified agent completion."""
        # Silent - agent indicators shown at response time only
        pass


@dataclass
class TokenInvocation:
    """Represents a single LLM invocation with token usage."""

    timestamp: str
    agent: str
    model: str
    tool: Optional[str] = None
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    #: ``None`` means the model had no pricing entry, distinct from a zero-valued cost.
    cost_usd: Optional[float] = 0.0
    # Additive nominal evidence. Legacy input_tokens/cost_usd are NOT repriced.
    logical_input_tokens: Optional[int] = None
    logical_output_tokens: Optional[int] = None
    run_id: Optional[str] = None
    cache_read_tokens: Optional[int] = None
    cache_write_tokens: Optional[int] = None
    reasoning_tokens: Optional[int] = None
    input_token_basis: Optional[str] = None
    usage_source: Optional[str] = None
    usage_complete: bool = False
    provider: Optional[str] = None
    provider_source: Optional[str] = None
    requested_model: Optional[str] = None


class TokenTrackingCallback(BaseCallbackHandler):
    """
    Callback handler for tracking token usage and costs across all LLM invocations.

    This callback automatically extracts token usage from LLMResult objects,
    calculates costs based on model pricing, and aggregates data per agent/session.
    Works with both AWS Bedrock and Anthropic Direct API providers.

    Robust Agent Detection:
    - Multi-source detection: run_name, tags, metadata, registry validation
    - Filters out model class names (ChatBedrock, ChatAnthropic, etc)
    - Maintains agent state across invocations
    - Tracks run_id hierarchy for nested agent calls
    """

    # Known LLM model class names (case-insensitive) to filter out
    MODEL_CLASS_NAMES = frozenset(
        [
            "chatbedrock",
            "chatbedrockconverse",
            "chatanthropic",
            "chatollama",
            "llm",
            "chat",
            "chatmodel",
            "completionmodel",
            "bedrockllm",
        ]
    )

    def __init__(
        self,
        session_id: str,
        pricing_config: Optional[Dict[str, Dict[str, float]]] = None,
        provider_for_pricing: Optional[Callable[[], Optional[str]]] = None,
    ):
        """
        Initialize token tracking callback.

        Args:
            session_id: Unique session identifier
            pricing_config: Model pricing configuration (input/output per million tokens)
            provider_for_pricing: Called at pricing time for the active provider's name.
                That provider's catalog row for the model wins over ``pricing_config``
                (which keeps one row per id, the last provider's); no row, an unknown
                name or a failure falls back to ``pricing_config``.
        """
        self.session_id = session_id
        self.pricing_config = pricing_config or {}
        self._provider_for_pricing = provider_for_pricing
        self._provider_rows: Dict[str, Dict[str, Dict[str, float]]] = {}

        # Identify this tracker and its reset generation, so a mark taken before a reset or on
        # another tracker (a restored session) is recognised by ``cost_since``.
        self._instance = uuid.uuid4().hex
        self._epoch = 0

        # Aggregated totals
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_tokens = 0
        self.total_cost_usd = 0.0

        # Invocations whose model had no pricing entry. `total_cost_usd` is a sum over the
        # PRICED invocations only, so this count is what makes the total's completeness
        # legible: > 0 means the reported cost is a floor, not the actual spend.
        self.unpriced_invocations = 0
        self._unpriced_models: set = set()

        # Per-agent aggregation
        self.by_agent: Dict[str, Dict[str, Any]] = {}

        # Detailed invocation log
        self.invocations: List[TokenInvocation] = []
        # Only callbacks we actually receive are observable; SDK retries are not.
        self.missing_usage_invocations = 0
        self._usage_context: Dict[str, Dict[str, Optional[str]]] = {}
        self._terminal_usage_runs: set[str] = set()
        self.duplicate_usage_invocations = 0
        # Sparse additive evidence: absent on every legacy/no-cache summary.
        self._cache_cost_evidence: Dict[int, Dict[str, Any]] = {}
        self._cache_provider_labels: Dict[str, Optional[str]] = {}
        self._cache_identity_conflicts: set[str] = set()
        # Cache-cost fallbacks seen per reason: WARNING on the first, DEBUG after.
        self._cache_fallback_counts: Dict[str, int] = {}

        # Track current context (supervisor is always the first agent to run)
        self.current_agent: Optional[str] = "supervisor"
        self.current_tool: Optional[str] = None

        # Run ID tracking for hierarchy (prevents stale state)
        self.run_to_agent: Dict[str, str] = {}  # run_id -> agent_name
        self.current_run_id: Optional[str] = None

        # Cache valid agent names from registry (lazy-loaded)
        self._valid_agents: Optional[set] = None

        # AQUADIF runtime monitoring (set externally by AgentClient if monitoring enabled)
        # IMPORTANT: Only this callback should call the monitor — never Terminal/Streaming handlers
        self.aquadif_monitor = None

        # Routing telemetry. Set externally by AgentClient. Reuses this same
        # injection point rather than adding a third observation seam; like the AQUADIF
        # monitor it is observational and fail-open, and only this callback feeds it so
        # display handlers cannot double-count.
        self.routing_telemetry = None

        # Delegation returns captured for claim verification. None disables
        # capture; AgentClient sets it to a list when verification is enabled. Needed
        # because artifact manifests appear ONLY in handoff returns and never in the
        # final response, so without this there is nothing to check claims against.
        self.handoff_returns: Optional[List[str]] = None

        # Bound the buffer so a long session cannot grow it without limit.
        self.max_handoff_returns: int = 50

        # Every tool's output goes to the reply check (AgentClient sets it). Tools
        # nest (a handoff runs an expert's tools), so names are kept per run.
        self.reply_facts = None
        self._tool_names: Dict[Any, str] = {}
        # The agents-as-tools graph never calls transfer_back_to_supervisor, and the
        # supervisor's model calls carry no agent name, so each handoff run keeps its
        # caller's label and gives it back when the handoff ends.
        self._agent_before_handoff: Dict[Any, Optional[str]] = {}
        self._handoff_parent: Dict[Any, Any] = {}

    # =================================================================
    # AGENT NAME DETECTION (Core Logic)
    # =================================================================

    def _get_valid_agents(self) -> set:
        """Lazy-load and cache valid agent names from registry."""
        if self._valid_agents is None:
            self._valid_agents = set(get_all_agent_names())
            # Add common system agents not in registry
            self._valid_agents.update(["supervisor", "system"])
        return self._valid_agents

    def _is_model_class(self, name: str) -> bool:
        """Check if name is a known LLM model class (not an agent)."""
        if not name:
            return False
        return name.lower() in self.MODEL_CLASS_NAMES

    def _is_valid_agent(self, name: str) -> bool:
        """
        Validate that name is an actual agent, not a model class.

        Returns:
            True if name is in AGENT_REGISTRY or known system agent
            False if name is a model class or invalid
        """
        if not name or self._is_model_class(name):
            return False

        # Check against agent registry
        valid_agents = self._get_valid_agents()
        return name in valid_agents

    def _extract_agent_name(
        self, serialized: Dict[str, Any], kwargs: Dict[str, Any]
    ) -> Optional[str]:
        """
        Extract agent name from multiple sources with validation.

        Priority order:
        1. run_name from config (explicit, most reliable)
        2. tags[0] from config (secondary indicator)
        3. metadata["agent_name"] (if present)
        4. kwargs["name"] (if validated)
        5. serialized["name"] (last resort, rarely useful)

        Args:
            serialized: LangChain serialized model info
            kwargs: Callback kwargs (contains run_name, tags, metadata)

        Returns:
            Valid agent name or None if not found
        """
        # Priority 1: Explicit run_name (set in graph.py:68)
        agent_name = kwargs.get("run_name")
        if agent_name and self._is_valid_agent(agent_name):
            return agent_name

        # Priority 2: Tags (first tag is often agent name)
        tags = kwargs.get("tags", [])
        if tags and isinstance(tags, list) and len(tags) > 0:
            candidate = tags[0]
            if self._is_valid_agent(candidate):
                return candidate

        # Priority 3: Metadata (explicit agent field)
        metadata = kwargs.get("metadata", {})
        if isinstance(metadata, dict):
            # Try multiple metadata keys
            for key in ["agent_name", "agent", "run_name"]:
                agent_name = metadata.get(key)
                if agent_name and self._is_valid_agent(agent_name):
                    return agent_name

        # Priority 4: kwargs["name"] (validate it's not a model class)
        agent_name = kwargs.get("name")
        if agent_name and self._is_valid_agent(agent_name):
            return agent_name

        # Priority 5: serialized["name"] (very unreliable, usually model class)
        if serialized:
            agent_name = serialized.get("name")
            if agent_name and self._is_valid_agent(agent_name):
                return agent_name

        # No valid agent found
        return None

    def _update_current_agent(
        self, detected_agent: Optional[str], run_id: Optional[str] = None
    ) -> None:
        """
        Update current_agent with fallback logic.

        Strategy:
        - If detected agent is valid, use it
        - If run_id is known, use mapped agent
        - Otherwise, keep current_agent unchanged (maintain state)

        Args:
            detected_agent: Agent name from detection
            run_id: Current run ID (for hierarchy tracking)
        """
        # Update run_id mapping if we have both
        if run_id and detected_agent:
            self.run_to_agent[str(run_id)] = detected_agent
            self.current_run_id = str(run_id)

        # Fallback chain
        if detected_agent:
            self.current_agent = detected_agent
        elif run_id and str(run_id) in self.run_to_agent:
            # Use run_id to recover agent from hierarchy
            self.current_agent = self.run_to_agent[str(run_id)]
        # else: keep current_agent unchanged (don't set to "unknown")

    # =================================================================
    # CALLBACK METHODS (LangChain Integration)
    # =================================================================

    def on_llm_start(
        self, serialized: Dict[str, Any], prompts: List[str], **kwargs
    ) -> None:
        """
        Called when a traditional completion LLM starts.

        NOTE: Chat models (Claude, GPT-4) use on_chat_model_start instead.
        This method is for legacy completion models (GPT-3 davinci, etc).
        """
        run_id = kwargs.get("run_id")
        detected_agent = self._extract_agent_name(serialized, kwargs)
        self._update_current_agent(detected_agent, run_id)
        self._remember_usage_context(kwargs)

    def on_chat_model_start(
        self,
        serialized: Dict[str, Any],
        messages: List[List[Any]],
        *,
        run_id: Optional[str] = None,
        parent_run_id: Optional[str] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> None:
        """
        Called when a chat model starts (Claude, GPT-4, Bedrock models).

        CRITICAL: This is the PRIMARY callback for Claude/Anthropic models.
        on_llm_start is NOT called for chat models.

        This method:
        1. Detects agent name from multiple sources
        2. Validates against AGENT_REGISTRY
        3. Tracks run_id hierarchy
        4. Maintains current_agent state
        """
        # Merge explicit args into kwargs for unified detection
        kwargs_merged = {
            **kwargs,
            "run_id": run_id,
            "parent_run_id": parent_run_id,
            "tags": tags or [],
            "metadata": metadata or {},
        }

        # DEBUG: Log what we receive (only in debug mode)
        import os

        if os.getenv("LOBSTER_LOG_LEVEL") == "DEBUG":
            from lobster.utils.logger import get_logger

            logger = get_logger(__name__)
            logger.debug(
                f"on_chat_model_start: tags={tags}, metadata={metadata}, run_name={kwargs.get('run_name')}"
            )

        detected_agent = self._extract_agent_name(serialized, kwargs_merged)
        self._update_current_agent(detected_agent, run_id)
        self._remember_usage_context(kwargs_merged)

    def _remember_usage_context(self, kwargs: Dict[str, Any]) -> None:
        """Keep supplied identity per run; never infer a seller from a model name."""
        metadata = kwargs.get("metadata") or {}
        if not isinstance(metadata, dict):
            return
        provider = metadata.get("provider") or metadata.get("ls_provider")
        model = metadata.get("model_id") or metadata.get("ls_model_name")
        identity = str(kwargs.get("run_id"))
        label = metadata.get("ls_provider")
        self._cache_provider_labels[identity] = (
            label if isinstance(label, str) else None
        )
        if (
            metadata.get("provider") is not None
            and label is not None
            and metadata["provider"] != label
        ):
            self._cache_identity_conflicts.add(identity)
        self._usage_context[identity] = {
            "provider": provider if isinstance(provider, str) else None,
            "provider_source": (
                ("metadata" if metadata.get("provider") else "ls_provider")
                if isinstance(provider, str)
                else None
            ),
            "requested_model": model if isinstance(model, str) else None,
        }

    def on_tool_start(
        self, serialized: Dict[str, Any], input_str: str, **kwargs
    ) -> None:
        """
        Track current tool context and detect agent handoffs.

        Agent handoffs are detected from handoff_to_* tool names, mirroring
        the pattern in TerminalCallbackHandler. This ensures token usage is
        attributed to the correct agent even when RunnableConfig metadata
        doesn't propagate through nested LangGraph runs.
        """
        if serialized is None:
            serialized = {}
        tool_name = serialized.get("name", "unknown_tool")
        self.current_tool = tool_name
        run_id = kwargs.get("run_id")
        self._tool_names[run_id] = tool_name

        # Detect agent handoffs (same pattern as TerminalCallbackHandler)
        if tool_name.startswith("handoff_to_"):
            target = tool_name.replace("handoff_to_", "")
            if self._is_valid_agent(target):
                # Parallel handoffs share their parent run, so a later one takes its
                # open sibling's caller rather than the sibling's expert.
                # shortcut: one label serves all concurrent experts, so a tool event
                # between two model calls can carry a sibling's name; expert model
                # calls relabel themselves from their metadata.
                parent = kwargs.get("parent_run_id")
                siblings = [
                    r
                    for r, p in self._handoff_parent.items()
                    if parent is not None and p == parent
                ]
                self._agent_before_handoff[run_id] = (
                    self._agent_before_handoff[siblings[0]]
                    if siblings
                    else self.current_agent
                )
                self._handoff_parent[run_id] = parent
                self.current_agent = target
        elif tool_name == "transfer_back_to_supervisor":
            self.current_agent = "supervisor"

        # AQUADIF monitoring — single injection point (fail-open)
        # IMPORTANT: Only TokenTrackingCallback calls the monitor.
        # Display handlers (Terminal, Textual, Streaming) must NOT call the monitor
        # to prevent double-counting in cloud sessions.
        if self.aquadif_monitor is not None:
            try:
                self.aquadif_monitor.record_tool_invocation(
                    tool_name=tool_name,
                    current_agent=self.current_agent or "unknown",
                )
            except (
                Exception
            ):  # nosec B110 # Advisory monitoring must not interrupt tool invocation.
                pass  # Fail-open: monitor exception never crashes tool invocation

        # Routing telemetry — same injection point, same fail-open contract.
        # Passes current_agent WITHOUT the "unknown" fallback: the recorder needs to
        # distinguish "no metadata signal" from a literal agent named unknown, since
        # that distinction is how it detects a blind tracer.
        if self.routing_telemetry is not None:
            try:
                self.routing_telemetry.record_tool_invocation(
                    tool_name=tool_name,
                    current_agent=self.current_agent,
                    # Run identity. These already exist here — the callback
                    # maintains `run_to_agent` and `current_run_id` — and were being dropped
                    # before telemetry. They give nesting (which a bare index cannot express)
                    # and the join key to `provenance.jsonl`.
                    run_id=kwargs.get("run_id"),
                    parent_run_id=kwargs.get("parent_run_id"),
                )
            except (
                Exception
            ):  # nosec B110 # Advisory telemetry must not interrupt tool invocation.
                pass  # Fail-open: telemetry exception never crashes tool invocation

    def on_tool_end(self, output: str, **kwargs) -> None:
        """Clear tool context when tool completes.

        Also captures delegation returns for claim verification. A handoff return
        is the only place an artifact manifest appears — it is absent from the final
        response the user sees — so without capturing it here there is nothing to check
        the supervisor's claims against.
        """
        run_id = kwargs.get("run_id")
        # A handoff's expert runs its own tools, so the last tool seen is not
        # necessarily the one that ended.
        finished_tool = self._tool_names.pop(run_id, None) or self.current_tool
        self.current_tool = None
        self._return_from_handoff(run_id)

        if self.reply_facts is not None:
            try:
                text = getattr(output, "content", output)
                self.reply_facts.add_tool_output(finished_tool or "", text)
            except (
                Exception
            ):  # nosec B110 # The reply check must not interrupt tool completion.
                pass

        if self.handoff_returns is not None and finished_tool:
            try:
                if finished_tool.startswith("handoff_to_"):
                    text = output if isinstance(output, str) else str(output)
                    if len(self.handoff_returns) < self.max_handoff_returns:
                        # Only the manifest tail is needed, so keep the slice bounded.
                        self.handoff_returns.append(text[-4000:])
            except (
                Exception
            ):  # nosec B110 # Optional manifest capture must not interrupt tool completion.
                pass  # Fail-open: capture never crashes a tool completion

    def on_tool_error(self, error: BaseException, **kwargs) -> None:
        """A tool that failed reported nothing; a failed handoff returns to its caller."""
        run_id = kwargs.get("run_id")
        self._tool_names.pop(run_id, None)
        self._return_from_handoff(run_id)

    def _return_from_handoff(self, run_id: Any) -> None:
        """Give the label back to the caller of a handoff run that ended."""
        if run_id in self._agent_before_handoff:
            self.current_agent = self._agent_before_handoff.pop(run_id)
            self._handoff_parent.pop(run_id, None)

    def on_llm_end(self, response: LLMResult, **kwargs) -> None:
        """
        Extract token usage from LLMResult and update tracking.

        Handles multiple provider formats:
        - Anthropic Direct API: llm_output["usage"]["input_tokens"]
        - AWS Bedrock: llm_output["usage"] or response_metadata
        - Standard LangChain: llm_output["token_usage"]["prompt_tokens"]
        """
        duplicate = self._observe_terminal_usage(kwargs.get("run_id"))
        identity = str(kwargs.get("run_id"))
        cache_provider = self._cache_provider_labels.pop(identity, None)
        provider_conflict = identity in self._cache_identity_conflicts
        self._cache_identity_conflicts.discard(identity)
        # Extract token usage from response
        usage = self._extract_token_usage(response)
        if not usage:
            self.missing_usage_invocations += 1
            self._usage_context.pop(str(kwargs.get("run_id")), None)
            return  # Preserve the legacy log and money; expose missing evidence.

        context = self._usage_context.pop(str(kwargs.get("run_id")), {})
        details = self._extract_usage_details(response, context.get("provider"))
        if duplicate:
            details["usage_complete"] = False

        # Extract model name
        model = self._extract_model_name(response)

        # Keep the exact legacy calculation unless cache evidence supports a
        # better-founded amount. Unknown cached dimensions retain today's cost.
        from lobster.pricing.cache_cost import price_cache_usage
        from lobster.pricing.usage import NormalizedUsage

        metadata, raw, _ = self._usage_observations(response)
        normalized = NormalizedUsage(
            details["logical_input_tokens"],
            details["logical_output_tokens"],
            details["cache_read_tokens"],
            details["cache_write_tokens"],
            details["reasoning_tokens"],
            details["input_token_basis"],
            details["usage_complete"],
        )
        decision = price_cache_usage(
            normalized,
            provider=cache_provider,
            model_id=model,
            usage_metadata=metadata,
            raw_usage=raw,
        )
        if decision.status != "legacy" and (
            provider_conflict
            or (context.get("requested_model") and context["requested_model"] != model)
        ):
            from lobster.pricing.cache_cost import CacheCostDecision

            decision = CacheCostDecision(
                "legacy_fallback", None, "pricing_identity_conflict", None
            )
        if decision.status == "catalog":
            cost = float(decision.cost)
        else:
            if (
                decision.status == "legacy_fallback"
                and self._price_row(model) is None
                and not self._is_local_model(model)
            ):
                # The single typed cache warning replaces the generic model-value
                # warning; the legacy unknown-price result remains exactly None.
                self._unpriced_models.add(model)
            cost = self._calculate_cost(
                model, usage["input_tokens"], usage["output_tokens"]
            )
        if decision.status != "legacy":
            evidence = {
                "cache_cost_status": "unpriced" if cost is None else decision.status
            }
            if decision.reason:
                evidence["cache_cost_reason"] = decision.reason
            if decision.snapshot:
                evidence["cache_cost_snapshot"] = decision.snapshot
            self._cache_cost_evidence[len(self.invocations)] = evidence
            if decision.status == "legacy_fallback":
                reason = decision.reason or "unknown"
                seen = self._cache_fallback_counts.get(reason, 0) + 1
                self._cache_fallback_counts[reason] = seen
                # A provider other than Bedrock has no cache price identity, so
                # every cached turn on it takes this fallback: expected, DEBUG.
                expected = reason == "pricing_identity_unknown"
                logger.log(
                    logging.WARNING if seen == 1 and not expected else logging.DEBUG,
                    "Cache cost fallback: reason=%s; logical_input_type=%s; "
                    "cache_read_type=%s; cache_write_type=%s; occurrence=%d "
                    "(later occurrences with this reason are logged at DEBUG)",
                    decision.reason,
                    type(normalized.logical_input).__name__,
                    type(normalized.cache_read).__name__,
                    type(normalized.cache_write).__name__,
                    seen,
                )

        # Create invocation record
        invocation = TokenInvocation(
            timestamp=datetime.now().isoformat(),
            agent=self.current_agent or "unknown",
            model=model,
            tool=self.current_tool,
            input_tokens=usage["input_tokens"],
            output_tokens=usage["output_tokens"],
            total_tokens=usage["total_tokens"],
            cost_usd=cost,
            run_id=str(kwargs["run_id"]) if kwargs.get("run_id") is not None else None,
            **details,
            **context,
        )
        self.invocations.append(invocation)

        # Update session totals
        self.total_input_tokens += usage["input_tokens"]
        self.total_output_tokens += usage["output_tokens"]
        self.total_tokens += usage["total_tokens"]
        # An unpriced invocation contributes NOTHING to the total and is counted separately,
        # so `total_cost_usd` stays an honest sum over the invocations it could actually
        # price, and `cost_complete` reports whether that sum covers the whole session.
        # Summing a zero placeholder here would make unpriced usage appear free.
        if cost is None:
            self.unpriced_invocations += 1
        else:
            self.total_cost_usd += cost

        # Update per-agent aggregation
        agent_name = self.current_agent or "unknown"
        if agent_name not in self.by_agent:
            self.by_agent[agent_name] = {
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "cost_usd": 0.0,
                "unpriced_invocations": 0,
                "invocation_count": 0,
            }

        self.by_agent[agent_name]["input_tokens"] += usage["input_tokens"]
        self.by_agent[agent_name]["output_tokens"] += usage["output_tokens"]
        self.by_agent[agent_name]["total_tokens"] += usage["total_tokens"]
        if cost is None:
            self.by_agent[agent_name]["unpriced_invocations"] += 1
        else:
            self.by_agent[agent_name]["cost_usd"] += cost
        self.by_agent[agent_name]["invocation_count"] += 1

    def on_llm_error(
        self, error: Union[Exception, KeyboardInterrupt], **kwargs
    ) -> None:
        """An observed failure without complete usage is not a free invocation."""
        self._observe_terminal_usage(kwargs.get("run_id"))
        self.missing_usage_invocations += 1
        self._usage_context.pop(str(kwargs.get("run_id")), None)
        self._cache_provider_labels.pop(str(kwargs.get("run_id")), None)
        self._cache_identity_conflicts.discard(str(kwargs.get("run_id")))

    def _observe_terminal_usage(self, run_id: Any) -> bool:
        if run_id is None:
            return False
        identity = str(run_id)
        duplicate = identity in self._terminal_usage_runs
        if duplicate:
            self.duplicate_usage_invocations += 1
        self._terminal_usage_runs.add(identity)
        return duplicate

    def _usage_observations(self, response: LLMResult):
        """Extract the existing metadata/native evidence without logging values."""
        generations = response.generations or []
        message = (
            getattr(generations[0][0], "message", None)
            if generations and generations[0]
            else None
        )
        metadata = getattr(message, "usage_metadata", None)
        llm_output = response.llm_output or {}
        message_metadata = getattr(message, "response_metadata", None)
        raw = None
        source = "raw_usage"
        if isinstance(message_metadata, dict):
            raw = message_metadata.get("usage") or message_metadata.get("token_usage")
            if raw is not None:
                source = "message_response_metadata"
        if raw is None:
            raw = llm_output.get("usage") or llm_output.get("token_usage")
        if raw is None:
            response_metadata = getattr(response, "response_metadata", None)
            if isinstance(response_metadata, dict):
                raw = response_metadata.get("usage") or response_metadata.get(
                    "token_usage"
                )
                source = "response_metadata"
        if isinstance(metadata, dict):
            source = "langchain_usage_metadata"
        return metadata, raw, source

    def _extract_usage_details(
        self, response: LLMResult, provider: Optional[str] = None
    ) -> Dict[str, Any]:
        """Normalize counts, retaining literal inactive behavior and warnings."""
        from lobster.pricing.cache_cost import (
            cache_observations_active,
            normalize_cache_observations,
        )
        from lobster.pricing.usage import normalize_usage

        metadata, raw, source = self._usage_observations(response)
        if cache_observations_active(metadata, raw):
            normalized = normalize_cache_observations(metadata, raw, provider)
        else:
            normalized = normalize_usage(metadata, raw, provider)
        generations = response.generations or []
        return {
            "logical_input_tokens": normalized.logical_input,
            "logical_output_tokens": normalized.output_incl_reasoning,
            "cache_read_tokens": normalized.cache_read,
            "cache_write_tokens": normalized.cache_write,
            "reasoning_tokens": normalized.reasoning,
            "input_token_basis": normalized.basis,
            "usage_source": source,
            "usage_complete": normalized.complete
            and len(generations) <= 1
            and all(len(group) <= 1 for group in generations),
        }

    def _extract_token_usage(self, response: LLMResult) -> Optional[Dict[str, int]]:
        """
        Extract token usage from LLMResult, handling different provider formats.

        Args:
            response: LLMResult object from LangChain

        Returns:
            Dict with input_tokens, output_tokens, total_tokens or None if not found
        """
        # Try newest LangChain format: usage_metadata in generations (LangChain 0.3+)
        # This is the primary location for newer Bedrock/Anthropic integrations
        if response.generations and len(response.generations) > 0:
            first_generation_list = response.generations[0]
            if first_generation_list and len(first_generation_list) > 0:
                generation = first_generation_list[0]

                # Check for usage_metadata on the generation's message
                if hasattr(generation, "message") and hasattr(
                    generation.message, "usage_metadata"
                ):
                    usage_metadata = generation.message.usage_metadata
                    if isinstance(usage_metadata, dict):
                        if (
                            "input_tokens" in usage_metadata
                            and "output_tokens" in usage_metadata
                        ):
                            return {
                                "input_tokens": usage_metadata.get("input_tokens", 0),
                                "output_tokens": usage_metadata.get("output_tokens", 0),
                                "total_tokens": usage_metadata.get(
                                    "total_tokens",
                                    usage_metadata.get("input_tokens", 0)
                                    + usage_metadata.get("output_tokens", 0),
                                ),
                            }

        llm_output = response.llm_output or {}

        # Try Anthropic format (input_tokens, output_tokens)
        if "usage" in llm_output:
            usage = llm_output["usage"]
            if "input_tokens" in usage and "output_tokens" in usage:
                return {
                    "input_tokens": usage.get("input_tokens", 0),
                    "output_tokens": usage.get("output_tokens", 0),
                    "total_tokens": usage.get("input_tokens", 0)
                    + usage.get("output_tokens", 0),
                }

        # Try standard LangChain format (prompt_tokens, completion_tokens)
        if "token_usage" in llm_output:
            usage = llm_output["token_usage"]
            return {
                "input_tokens": usage.get("prompt_tokens", 0),
                "output_tokens": usage.get("completion_tokens", 0),
                "total_tokens": usage.get("total_tokens", 0),
            }

        # Try response metadata (Bedrock alternative)
        if hasattr(response, "response_metadata") and response.response_metadata:
            metadata = response.response_metadata
            if "usage" in metadata:
                usage = metadata["usage"]
                if "input_tokens" in usage and "output_tokens" in usage:
                    return {
                        "input_tokens": usage.get("input_tokens", 0),
                        "output_tokens": usage.get("output_tokens", 0),
                        "total_tokens": usage.get("input_tokens", 0)
                        + usage.get("output_tokens", 0),
                    }

        # No token data found
        return None

    def _extract_model_name(self, response: LLMResult) -> str:
        """Extract model name from LLMResult."""
        # Try newest LangChain format: model in generation message response_metadata
        if response.generations and len(response.generations) > 0:
            first_generation_list = response.generations[0]
            if first_generation_list and len(first_generation_list) > 0:
                generation = first_generation_list[0]

                # Check for model in message's response_metadata (LangChain 0.3+)
                if hasattr(generation, "message") and hasattr(
                    generation.message, "response_metadata"
                ):
                    metadata = generation.message.response_metadata
                    if isinstance(metadata, dict):
                        if "model_name" in metadata:
                            return metadata["model_name"]
                        if "model_id" in metadata:
                            return metadata["model_id"]

        llm_output = response.llm_output or {}

        # Try multiple common fields in llm_output
        if "model_name" in llm_output:
            return llm_output["model_name"]
        if "model_id" in llm_output:
            return llm_output["model_id"]
        if "model" in llm_output:
            return llm_output["model"]

        # Try response metadata at response level
        if hasattr(response, "response_metadata") and response.response_metadata:
            metadata = response.response_metadata
            if "model_name" in metadata:
                return metadata["model_name"]
            if "model_id" in metadata:
                return metadata["model_id"]

        return "unknown"

    #: Model-name fragments that identify a genuinely-free local model. These are excluded
    #: from ``pricing_config`` on purpose (see ``get_all_models_with_pricing``, which skips
    #: the ollama provider), so their absence means zero cost rather than "unknown".
    _LOCAL_MODEL_MARKERS = (
        "ollama",
        "llama",
        "mistral",
        "phi",
        "qwen",
        "gemma",
        "deepseek-r1",
    )

    def _is_local_model(self, model: str) -> bool:
        """Whether an unpriced model is unpriced *because it is free*.

        Local (Ollama) ids are bare (``llama3:8b``, ``qwen2.5-7b``). A vendor-prefixed
        ``vendor/model`` id is a hosted model (e.g. OpenRouter) and is never assumed
        free, even when its name contains a local-model marker; only an explicit
        ``ollama`` id or OpenRouter's ``:free`` suffix counts as free.
        """
        lowered = (model or "").lower()
        if "ollama" in lowered or lowered.endswith(":free"):
            return True
        if "/" in lowered:
            return False
        return any(marker in lowered for marker in self._LOCAL_MODEL_MARKERS)

    def _price_row(self, model: str) -> Optional[Dict[str, float]]:
        """The active provider's catalog row for ``model``, else the merged table's.

        shortcut: "active" is the Client's global provider; an agent running on a
        per-agent provider override is priced by the global one. Nothing sets
        ``metadata["provider"]`` today; honour it here if that changes.
        """
        if self._provider_for_pricing is not None:
            try:
                name = self._provider_for_pricing()
                if isinstance(name, str) and name:
                    rows = self._provider_rows.get(name)
                    if rows is None:
                        from lobster.config.providers.registry import ProviderRegistry

                        rows = ProviderRegistry.get_all_models_with_pricing(name)
                        if rows:  # an unknown name is asked again, not cached empty
                            self._provider_rows[name] = rows
                    row = rows.get(model)
                    if row is not None:
                        return row
            except Exception as exc:  # pricing must never break a call
                logger.debug("Provider-aware pricing unavailable: %s", exc)
        return self.pricing_config.get(model)

    def _calculate_cost(
        self, model: str, input_tokens: int, output_tokens: int
    ) -> Optional[float]:
        """
        Calculate cost based on model pricing.

        Args:
            model: Model identifier
            input_tokens: Number of input tokens
            output_tokens: Number of output tokens

        Returns:
            Cost in USD, or ``None`` if the model has no pricing entry.

        ``None`` is not a decorative distinction. Returning ``0.0`` for an unpriced model
        makes "this model is free" and "we do not know what this cost" identical, and the
        zero then sums silently into ``total_cost_usd``. A genuinely free local model still
        returns ``0.0`` — see ``_is_local_model``. The two cases are distinguishable, which
        is the entire point.
        """
        pricing = self._price_row(model)
        if pricing is None:
            if self._is_local_model(model):
                return 0.0
            if model not in self._unpriced_models:
                self._unpriced_models.add(model)
                logger.warning(
                    "No pricing entry for model %r - recording cost as UNKNOWN (None), "
                    "not $0.00. Session cost totals will be reported as incomplete. "
                    "Add this model to the provider's ModelInfo catalog to enable cost "
                    "accounting.%s",
                    model,
                    (
                        " Note that Bedrock requires 'us.'/'global.'-prefixed "
                        "cross-region inference profile IDs for on-demand invocation, "
                        "so a config keyed only on bare model IDs will miss real "
                        "production calls."
                        if _BEDROCK_ID.match(model)
                        else ""
                    ),
                )
            return None

        input_cost = (input_tokens / 1_000_000) * pricing.get("input_per_million", 0.0)
        output_cost = (output_tokens / 1_000_000) * pricing.get(
            "output_per_million", 0.0
        )
        return input_cost + output_cost

    def get_usage_summary(self) -> Dict[str, Any]:
        """
        Get comprehensive token usage summary.

        Returns:
            Dict with session totals, per-agent breakdown, and invocation log
        """
        return {
            "session_id": self.session_id,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens": self.total_tokens,
            "total_cost_usd": round(self.total_cost_usd, 4),
            # Completeness of the figure above. `cost_complete=False` means at least one
            # invocation could not be priced, so `total_cost_usd` is a LOWER BOUND and any
            # derived metric (cost-per-answer, cost-per-token) must be withheld rather than
            # computed. Consumers that ignore these keys behave exactly as before.
            "cost_complete": self._cost_complete(),
            "unpriced_invocations": self.unpriced_invocations,
            "unpriced_models": sorted(self._unpriced_models),
            "missing_usage_invocations": self.missing_usage_invocations,
            "pending_usage_invocations": len(self._usage_context),
            "duplicate_usage_invocations": self.duplicate_usage_invocations,
            "usage_complete": self.missing_usage_invocations == 0
            and self.duplicate_usage_invocations == 0
            and not self._usage_context
            and all(inv.usage_complete for inv in self.invocations),
            "attempt_coverage": "callback_only",
            "by_agent": {
                agent: {
                    "input_tokens": stats["input_tokens"],
                    "output_tokens": stats["output_tokens"],
                    "total_tokens": stats["total_tokens"],
                    "cost_usd": round(stats["cost_usd"], 4),
                    "unpriced_invocations": stats.get("unpriced_invocations", 0),
                    "invocation_count": stats["invocation_count"],
                }
                for agent, stats in self.by_agent.items()
            },
            "invocations": [
                {
                    "timestamp": inv.timestamp,
                    "agent": inv.agent,
                    "model": inv.model,
                    "tool": inv.tool,
                    "input_tokens": inv.input_tokens,
                    "output_tokens": inv.output_tokens,
                    "total_tokens": inv.total_tokens,
                    "logical_input_tokens": inv.logical_input_tokens,
                    "logical_output_tokens": inv.logical_output_tokens,
                    "run_id": inv.run_id,
                    "cache_read_tokens": inv.cache_read_tokens,
                    "cache_write_tokens": inv.cache_write_tokens,
                    "reasoning_tokens": inv.reasoning_tokens,
                    "input_token_basis": inv.input_token_basis,
                    "usage_source": inv.usage_source,
                    "usage_complete": inv.usage_complete,
                    "provider": inv.provider,
                    "provider_source": inv.provider_source,
                    "requested_model": inv.requested_model,
                    # Stays None for an unpriced invocation: round(None) would raise, and
                    # coercing to 0.0 here would reintroduce the bug at the report boundary.
                    "cost_usd": (
                        None if inv.cost_usd is None else round(inv.cost_usd, 4)
                    ),
                    **self._cache_cost_evidence.get(index, {}),
                }
                for index, inv in enumerate(self.invocations)
            ],
        }

    def get_latest_cost(self) -> Dict[str, Any]:
        """
        Get cost info from the most recent invocation.

        Returns:
            Dict with latest cost and session total
        """
        latest_cost = 0.0
        if self.invocations:
            latest_cost = self.invocations[-1].cost_usd

        return {
            "latest_cost_usd": None if latest_cost is None else round(latest_cost, 4),
            "session_total_usd": round(self.total_cost_usd, 4),
            "total_tokens": self.total_tokens,
            "cost_complete": self._cost_complete(),
            "unpriced_invocations": self.unpriced_invocations,
            "missing_usage_invocations": self.missing_usage_invocations,
            "usage_complete": self.missing_usage_invocations == 0,
        }

    def _cost_complete(self) -> bool:
        """Whether the cost total covers every call: every call priced AND every call
        reported usage. A call without usage cannot be priced, so it is not free."""
        return self.unpriced_invocations == 0 and self.missing_usage_invocations == 0

    def mark(self) -> Dict[str, Any]:
        """Snapshot the session counters; pass it to ``cost_since`` at the end of a run.

        Pure read: cheap, and safe to take again (a continued turn marks again).
        """
        return {
            "instance": self._instance,
            "epoch": self._epoch,
            "cost": self.total_cost_usd,
            "tokens": self.total_tokens,
            "unpriced": self.unpriced_invocations,
            "missing_usage": self.missing_usage_invocations,
        }

    def cost_since(self, mark: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Cost of everything recorded after ``mark``: the run, not the session.

        ``get_latest_cost()["latest_cost_usd"]`` is the LAST LLM call of the session, which is
        not a run's cost. Never raises: a mark from another tracker, from before a ``reset()``,
        or malformed gives zero figures with ``run_cost_complete`` False (the run's cost is unknown).
        """
        unknown = {
            "run_cost_usd": 0.0,
            "run_total_tokens": 0,
            "run_cost_complete": False,
            "run_unpriced_invocations": 0,
            "run_missing_usage_invocations": 0,
        }
        try:
            if mark["instance"] != self._instance or mark["epoch"] != self._epoch:
                return unknown
            unpriced = self.unpriced_invocations - mark["unpriced"]
            missing = self.missing_usage_invocations - mark["missing_usage"]
            return {
                "run_cost_usd": round(self.total_cost_usd - mark["cost"], 4),
                "run_total_tokens": int(self.total_tokens - mark["tokens"]),
                "run_cost_complete": unpriced == 0 and missing == 0,
                "run_unpriced_invocations": unpriced,
                "run_missing_usage_invocations": missing,
            }
        except (KeyError, TypeError):
            return unknown

    def get_minimal_summary(self) -> str:
        """
        Get clean session cost summary for end-of-session display.

        For cloud providers (cost is available):
            "Session cost: <amount>"
        For local models:
            "Session: <tokens> tokens (local)"
        """
        if not self.invocations:
            if self.missing_usage_invocations:
                return "Session: usage not reported by the provider"
            return ""

        def format_tokens(count: int) -> str:
            """Format token count with k suffix for readability."""
            if count >= 1000:
                return f"{count / 1000:.1f}k"
            return str(count)

        total_str = format_tokens(self.total_tokens)

        # An unpriced session is NOT a local session. Falling through to "(local)" here is
        # how an unpriced paid session could be reported as local.
        if self.unpriced_invocations:
            if self.total_cost_usd > 0:
                cost_str = f"${self.total_cost_usd:.4f}".rstrip("0").rstrip(".")
                return (
                    f"Session cost: >{cost_str} ({total_str} tokens, cost incomplete)"
                )
            return f"Session: {total_str} tokens (cost unknown - model not priced)"

        if self.total_cost_usd > 0:
            cost_str = f"${self.total_cost_usd:.4f}".rstrip("0").rstrip(".")
            if cost_str == "$0.":
                cost_str = "$0.00"
            return f"Session cost: {cost_str}"
        elif self.missing_usage_invocations:
            return f"Session: {total_str} tokens (usage incomplete)"
        else:
            return f"Session: {total_str} tokens (local)"

    def get_verbose_summary(self) -> str:
        """
        Get detailed token usage summary with per-agent breakdown.

        Returns tree-style breakdown:
            "💰 <tokens> tokens (<cost>)"
        """
        if not self.invocations:
            return ""

        def format_tokens(count: int) -> str:
            if count >= 1000:
                return f"{count / 1000:.1f}k"
            return str(count)

        total_str = format_tokens(self.total_tokens)
        cost_str = f"${self.total_cost_usd:.4f}".rstrip("0").rstrip(".")
        if cost_str == "$0.":
            cost_str = "$0.00"
        # ">" marks the total as a lower bound over the priced invocations only.
        if self.unpriced_invocations:
            cost_str = f">{cost_str}, {self.unpriced_invocations} unpriced"

        lines = [f"💰 {total_str} tokens ({cost_str})"]

        # Per-agent breakdown, sorted by token count descending
        sorted_agents = sorted(
            self.by_agent.items(),
            key=lambda x: x[1]["total_tokens"],
            reverse=True,
        )
        for agent_name, stats in sorted_agents:
            display_name = agent_name.replace("_", " ").title()
            tokens_str = format_tokens(stats["total_tokens"])
            lines.append(f"  {display_name:<30s} {tokens_str}")

        return "\n".join(lines)

    def save_to_workspace(self, workspace_path: Path):
        """
        Save token usage data to workspace.

        Args:
            workspace_path: Path to session workspace directory
        """
        import json

        # Ensure workspace directory exists
        workspace_path.mkdir(parents=True, exist_ok=True)

        usage_file = workspace_path / "token_usage.json"
        with open(usage_file, "w") as f:
            json.dump(self.get_usage_summary(), f, indent=2)

    def reset(self):
        """Reset all tracking data."""
        self._epoch += 1
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_tokens = 0
        self.total_cost_usd = 0.0
        self._cache_cost_evidence.clear()
        self._cache_provider_labels.clear()
        self._cache_identity_conflicts.clear()
        self._cache_fallback_counts.clear()
        self.unpriced_invocations = 0
        self._unpriced_models = set()
        self.by_agent = {}
        self.invocations = []
        self.missing_usage_invocations = 0
        self._usage_context = {}
        self._terminal_usage_runs = set()
        self.duplicate_usage_invocations = 0
        self.current_agent = "supervisor"  # Supervisor is always first
        self.current_tool = None
        self._tool_names = {}
        self._agent_before_handoff = {}
        self._handoff_parent = {}
        # Reset new tracking state
        self.run_to_agent = {}
        self.current_run_id = None
        self._valid_agents = None  # Re-fetch on next use
