"""
LangGraph multi-agent graph for bioinformatics analysis.

Implementation using Tool Calling pattern: supervisor invokes sub-agents as tools.
This is simpler and more appropriate for centralized orchestration where users
only interact with the supervisor.

See: https://docs.langchain.com/oss/langchain/multi-agent#tool-calling
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import inspect
import re
import threading
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple

from langchain_core.tools import tool

if TYPE_CHECKING:
    from lobster.config.workspace_agent_config import WorkspaceAgentConfig

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphBubbleUp, GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import create_react_agent
from langgraph.store.memory import InMemoryStore
from pydantic import BaseModel, Field

from lobster.agents.artifact_manifest import (
    append_manifest,
    manifests_enabled,
    take_snapshot,
)
from lobster.agents.expert_builder import tidy_tool_descriptions
from lobster.agents.state import OverallState
from lobster.agents.supervisor import create_supervisor_prompt
from lobster.config.agent_registry import (
    canonical_agent_names,
    import_agent_factory,
    is_supervisor_accessible,
)
from lobster.config.inference_context import (
    BoundModelFactory,
    InferenceContext,
    validate_inference_binding,
)
from lobster.config.inference_runtime import capture_inference_binding
from lobster.config.llm_factory import create_llm
from lobster.config.providers.retired import RetiredModelError
from lobster.config.settings import get_settings
from lobster.config.supervisor_config import SupervisorConfig
from lobster.core.data_manager_v2 import DataManagerV2
from lobster.core.exceptions import InferenceRefused, reraise_inference_refusal
from lobster.core.tool_contract.apply import apply_tool_contract
from lobster.core.tool_contract.errors import ToolFailure
from lobster.i18n import t as _t
from lobster.tools.code_tool_switch import (
    SUPERVISOR_CODE_TOOL_DEFAULT,
    attach_code_tool,
)
from lobster.tools.lobster_docs_tool import create_lobster_docs_tool
from lobster.tools.todo_tools import create_todo_tools
from lobster.tools.workspace_tool import (
    create_delete_from_workspace_tool,
    create_get_content_from_workspace_tool,
    create_list_modalities_tool,
)
from lobster.utils.llm_response_utils import extract_text_from_llm_response
from lobster.utils.logger import get_logger

logger = get_logger(__name__)

# Tool calls of one model message run on separate threads, and native code that
# is not thread-safe (Numba's parallel kernels behind neighbors and UMAP) aborts
# the process when two calls reach it at once. Reentrant: a tool may call another.
_TOOL_LOCK = threading.RLock()


def _locked(func):
    @functools.wraps(func)
    def run(*args, **kwargs):
        with _TOOL_LOCK:
            return func(*args, **kwargs)

    run.holds_tool_lock = True
    return run


# MCP lobster_run with plan: until the plan question is answered, only these
# tools run: hand the input to the data expert, load and describe it, plan, ask.
# Every other call (custom code, analysis, QC, downloads, plots, a hand-off to
# another expert) is refused instead of run. Process-wide like the lock: one
# MCP run works at a time, and nothing else ever holds the gate.
PLAN_LOADER = "data_expert_agent"
PLAN_FIRST_TOOLS = frozenset(
    {
        f"handoff_to_{PLAN_LOADER}",
        "load_modality",
        "get_modality_details",
        "get_adapter_info",
        "list_available_modalities",
        "list_files",
        "glob_files",
        "retrieve_agent_result",
        "write_todos",
        "read_todos",
        "ask_user",
        "get_dashboard_schema",
        "get_question_reference",
        "read_lobster_docs",
    }
)
PLAN_REFUSAL = (
    "Refused: answer the plan first. Until the plan question is answered, only "
    "loading and describing the input file runs; then the plan is asked once "
    "with ask_user. Do not call this tool again before the answer."
)
_plan_refused: Optional[Callable[[str], None]] = None  # set while a plan waits


def hold_for_plan(refused: Callable[[str], None]) -> None:
    """Refuse every tool outside PLAN_FIRST_TOOLS, calling *refused* with its
    name, until :func:`open_plan`."""
    global _plan_refused
    _plan_refused = refused


def open_plan() -> None:
    global _plan_refused
    _plan_refused = None


def _refusal(name: str) -> Optional[str]:
    refused = _plan_refused
    if refused is None or name in PLAN_FIRST_TOOLS:
        return None
    refused(name)
    return PLAN_REFUSAL


# Attribute naming the tool an exception came from, read by the handoff result.
_FAILED_TOOL = "lobster_failed_tool"


def _name_failed_tool(error: Exception, name: str) -> None:
    """Record on ``error`` the tool that raised it; the innermost tool wins."""
    if getattr(error, _FAILED_TOOL, None) is None:
        with contextlib.suppress(AttributeError, TypeError):
            setattr(error, _FAILED_TOOL, name)


# The plan gate wraps every tool, so it also records which tool raised.
def _plan_first(name, func):
    @functools.wraps(func)
    def run(*args, **kwargs):
        try:
            return _refusal(name) or func(*args, **kwargs)
        except Exception as error:
            _name_failed_tool(error, name)
            raise

    run.plan_first = True
    return run


def _plan_first_async(name, coroutine):
    @functools.wraps(coroutine)
    async def run(*args, **kwargs):
        try:
            return _refusal(name) or await coroutine(*args, **kwargs)
        except Exception as error:
            _name_failed_tool(error, name)
            raise

    run.plan_first = True
    return run


def _tools_of(agent) -> Dict[str, Any]:
    """The tools of a compiled agent by name: its tool node's ``tools_by_name``."""
    graph = getattr(agent, "bound", agent)
    node = getattr(graph, "nodes", {}).get("tools")
    return getattr(getattr(node, "bound", None), "tools_by_name", None) or {}


def _one_tool_at_a_time(agent) -> None:
    """Hold the process tool lock around each sync tool function of `agent`,
    and put every tool behind the plan gate (:func:`hold_for_plan`).

    Hand-off tools stay outside the lock: the expert they start needs the lock
    for its own tools. Tools with a coroutine stay outside too: they wait on
    I/O or a subprocess, and taking the lock on the event loop would block it.
    """
    tools = _tools_of(agent)
    if not tools:
        name = getattr(getattr(agent, "bound", agent), "name", None)
        logger.warning(
            f"No tools found on agent {name!r}: no tool lock and no plan gate apply to it"
        )
    for t in tools.values():
        func = getattr(t, "func", None)
        coroutine = getattr(t, "coroutine", None)
        categories = (t.metadata or {}).get("categories") or []
        if not (
            func is None
            or coroutine is not None
            or "DELEGATE" in categories
            or getattr(func, "holds_tool_lock", False)
        ):
            func = t.func = _locked(func)
        if func is not None and not getattr(func, "plan_first", False):
            t.func = _plan_first(t.name, func)
        if coroutine is not None and not getattr(coroutine, "plan_first", False):
            t.coroutine = _plan_first_async(t.name, coroutine)
        apply_tool_contract(t)


# =============================================================================
# Graph Metadata Types (for API exposure)
# =============================================================================


@dataclass
class AgentInfo:
    """Serializable agent info for frontend consumption.

    This provides a clean, frontend-friendly representation of agent configuration
    that can be easily serialized to JSON for API responses.
    """

    name: str
    display_name: str
    description: str
    is_supervisor_accessible: bool
    parent_agent: Optional[str] = None  # For sub-agents like annotation_expert
    child_agents: Optional[List[str]] = None
    handoff_tool_name: Optional[str] = None

    def to_dict(self) -> Dict:
        """Serialize to dictionary for JSON responses."""
        return {
            "name": self.name,
            "display_name": self.display_name,
            "description": self.description,
            "is_supervisor_accessible": self.is_supervisor_accessible,
            "parent_agent": self.parent_agent,
            "child_agents": self.child_agents,
            "handoff_tool_name": self.handoff_tool_name,
        }


@dataclass
class GraphMetadata:
    """Metadata about the created graph for API exposure.

    This captures the state of the agent graph at creation time, including:
    - Which agents are available (after tier filtering)
    - Agent hierarchy (parent/child relationships)
    - Which agents the supervisor can directly access
    - Which agents were excluded due to subscription tier

    Use this to expose agent information to frontends via API.
    """

    subscription_tier: str
    available_agents: List[AgentInfo] = field(default_factory=list)
    supervisor_accessible_agents: List[str] = field(default_factory=list)
    filtered_out_agents: List[str] = field(default_factory=list)
    # The config's experts when none of them is installed (the session has none).
    uninstalled_experts: List[str] = field(default_factory=list)
    # Agent name -> one of the REASON_* values, for each agent left out of the graph.
    failed_agents: Dict[str, str] = field(default_factory=dict)

    @property
    def agent_count(self) -> int:
        """Number of available agents."""
        return len(self.available_agents)

    @property
    def supervisor_accessible_count(self) -> int:
        """Number of supervisor-accessible agents."""
        return len(self.supervisor_accessible_agents)

    def to_dict(self) -> Dict:
        """Serialize for JSON API response."""
        return {
            "subscription_tier": self.subscription_tier,
            "available_agents": [a.to_dict() for a in self.available_agents],
            "supervisor_accessible_agents": self.supervisor_accessible_agents,
            "filtered_out_agents": self.filtered_out_agents,
            "failed_agents": self.failed_agents,
            "agent_count": len(self.available_agents),
            "supervisor_accessible_count": len(self.supervisor_accessible_agents),
        }

    def get_agent_by_name(self, name: str) -> Optional[AgentInfo]:
        """Get agent info by name."""
        for agent in self.available_agents:
            if agent.name == name:
                return agent
        return None


def _get_parent_agent(agent_name: str, worker_agents: Dict) -> Optional[str]:
    """Find the parent agent for a given agent name.

    Args:
        agent_name: Name of the agent to find parent for
        worker_agents: Dictionary of agent configs

    Returns:
        Parent agent name if found, None otherwise
    """
    for parent_name, parent_config in worker_agents.items():
        if parent_config.child_agents and agent_name in parent_config.child_agents:
            return parent_name
    return None


# The final message create_react_agent writes when a run reaches its step limit
# with tool calls still pending (pinned by test_langgraph_assumptions).
NEED_MORE_STEPS = "Sorry, need more steps to process this request."

HANDOFF_STATUS_PREFIX = "Handoff status: "
HANDOFF_OK = "ok"
HANDOFF_FAILED = "failed"
HANDOFF_OUT_OF_STEPS = "out_of_steps"
HANDOFF_NO_TEXT = "no_text"

# Bounds of the context packet a handoff carries.
_PACKET_MODALITIES = 3
_PACKET_STEPS = 8
_PACKET_LINE_CHARS = 300


@dataclass(frozen=True)
class HandoffResult:
    """How a handoff ended, set by core: ``status`` is one of ``HANDOFF_*``."""

    status: str
    text: str

    def render(self) -> str:
        """The reply the delegating agent reads: a reply that did not end ``ok``
        starts with the ``Handoff status:`` line, in English for every language
        because the supervisor prompt rule reads that line."""
        if self.status == HANDOFF_OK:
            return self.text
        # English for every language: the supervisor prompt rule reads this line.
        return f"{HANDOFF_STATUS_PREFIX}{self.status}\n{self.text}"


def _named_modalities(names, task: str) -> List[str]:
    """Loaded modality names the task mentions, in order, the longest name first
    when one is part of another."""
    found: List[Tuple[int, int, str]] = []
    for name in sorted(set(names), key=len, reverse=True):
        for match in re.finditer(rf"(?<!\w){re.escape(name)}(?!\w)", task):
            if not any(s <= match.start() and match.end() <= e for s, e, _ in found):
                found.append((match.start(), match.end(), name))
                break
    return [name for _, _, name in sorted(found)][:_PACKET_MODALITIES]


def _steps_for(name: str, activities: List[Dict]) -> List[str]:
    """The logged steps that stored ``name`` or one of its parents, or took one of
    them as a parameter, oldest first."""
    parents = {}
    for activity in activities:
        for entry in activity.get("stored_modalities") or []:
            if entry.get("parent"):
                parents[entry.get("name")] = entry["parent"]
    names = {name}
    while parents.get(name) and parents[name] not in names:
        name = parents[name]
        names.add(name)
    lines = []
    for activity in activities:
        stored = {e.get("name") for e in activity.get("stored_modalities") or []}
        params = activity.get("parameters") or {}
        if stored & names or any(
            isinstance(v, str) and v in names for v in params.values()
        ):
            args = ", ".join(f"{k}={v!r}" for k, v in params.items())
            line = f"- {activity.get('type')}({args}) by {activity.get('agent')}"
            if len(line) > _PACKET_LINE_CHARS:
                line = line[: _PACKET_LINE_CHARS - 3] + "..."
            lines.append(line)
    return lines[-_PACKET_STEPS:]


def _context_packet(data_manager, task: str) -> str:
    """What Lobster knows of the modalities a task names: shape and the steps
    already logged for each. Built from the data manager, never by a model, and
    without loading any modality."""
    try:
        named = _named_modalities(data_manager.list_modalities(), task)
        if not named:
            return ""
        records = {r["name"]: r for r in data_manager.list_modality_records()}
        provenance = getattr(data_manager, "provenance", None)
        activities = list(getattr(provenance, "activities", None) or [])
    except Exception:
        logger.debug("No context packet for this handoff", exc_info=True)
        return ""
    lines = ["<Context from Lobster>"]
    for name in named:
        record = records.get(name) or {}
        if record.get("data_status") == "spilled":
            lines.append(f"Modality '{name}': spilled to disk.")
        elif record:
            lines.append(
                f"Modality '{name}': {record.get('n_obs', 0)} obs x "
                f"{record.get('n_vars', 0)} vars."
            )
        else:
            lines.append(f"Modality '{name}'.")
        steps = _steps_for(name, activities)
        if steps:
            lines.append("Steps already logged for it, oldest first:")
            lines.extend(steps)
    lines.append("</Context from Lobster>")
    return "\n".join(lines)


def _step_limit_text(agent_name: str) -> str:
    return _t("handoff.step_limit", agent=agent_name)


def _ending(result, agent_name: str) -> HandoffResult:
    messages = result.get("messages") if result else None
    if not messages:
        return HandoffResult(
            HANDOFF_NO_TEXT, f"Agent {agent_name} returned no response."
        )
    content = extract_text_from_llm_response(messages[-1], allow_empty=True)
    if not content:
        return HandoffResult(
            HANDOFF_NO_TEXT, f"Agent {agent_name} returned no text response."
        )
    if content.strip() == NEED_MORE_STEPS:
        return HandoffResult(HANDOFF_OUT_OF_STEPS, _step_limit_text(agent_name))
    return HandoffResult(HANDOFF_OK, content)


async def _run_handoff(
    agent, agent_name: str, task_description: str, store, data_manager=None
) -> HandoffResult:
    """Run one handoff and say how it ended.

    The agent gets the date, a context packet for the modalities the task names,
    and the task. An exception of the run becomes a ``failed`` result naming the
    tool and the exception type; the step limit becomes ``out_of_steps``; a run
    that ends without text becomes ``no_text``. Only an ``ok`` reply is written to
    the store.

    When handoff manifests are enabled (``LOBSTER_HANDOFF_MANIFEST``, on by default)
    and a ``data_manager`` is supplied, a compact manifest of the artifacts written
    during the handoff is appended to every result. It is the only way the supervisor
    learns that a specialist produced a modality or file; see ``artifact_manifest``.
    """
    # Config for proper callback attribution in nested LangGraph runs.
    # metadata propagates to all sub-calls via RunnableConfig.
    config = {
        "run_name": agent_name,
        "tags": [agent_name],
        "metadata": {"agent_name": agent_name},
    }

    # Snapshot before invoking so the diff covers exactly this handoff. Taken outside
    # any lock we hold, and never held across the child's execution.
    snapshot_before = None
    if data_manager is not None and manifests_enabled():
        snapshot_before = take_snapshot(data_manager)

    # The date is not in the expert's system prompt (it would change that
    # prompt every day), so it comes with the task.
    parts = [f"Today's date is {date.today()}."]
    packet = (
        _context_packet(data_manager, task_description)
        if data_manager is not None
        else ""
    )
    if packet:
        parts.append(packet)
    parts.append(task_description)
    try:
        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": "\n\n".join(parts)}]},
            config=config,
        )
    except GraphRecursionError:
        handoff = HandoffResult(HANDOFF_OUT_OF_STEPS, _step_limit_text(agent_name))
    except (GraphBubbleUp, RetiredModelError):
        raise
    except Exception as error:
        reraise_inference_refusal(error)
        tool_name = getattr(error, _FAILED_TOOL, None)
        what = (
            _t("handoff.failed_tool", agent=agent_name, tool=tool_name)
            if tool_name
            else _t("handoff.failed", agent=agent_name)
        )
        logger.warning(f"Handoff to {agent_name} failed: {what}: {error!r}")
        handoff = HandoffResult(
            HANDOFF_FAILED, ToolFailure.from_exception(error, what=what).text
        )
    else:
        handoff = _ending(result, agent_name)
    logger.debug(f"Agent {agent_name} ended: {handoff.status}")

    content = handoff.text
    # Dual-write: store full result for later retrieval
    if handoff.status == HANDOFF_OK and store is not None:
        from lobster.tools.store_tools import store_delegation_result

        store_key = store_delegation_result(store, agent_name, content)
        if store_key:
            content = f"{content}\n\n[store_key={store_key}]"

    if snapshot_before is not None:
        content = append_manifest(
            content,
            snapshot_before,
            take_snapshot(data_manager),
            agent_name=agent_name,
        )

    return HandoffResult(handoff.status, content)


async def _invoke_and_store(
    agent, agent_name: str, task_description: str, store, data_manager=None
) -> str:
    """Shared invoke pipeline for all delegation tools: the rendered
    :func:`_run_handoff` result."""
    handoff = await _run_handoff(
        agent, agent_name, task_description, store, data_manager
    )
    return handoff.render()


class _SavingHandoff(BaseModel):
    task_description: str = Field(
        description=(
            "Detailed description of what the agent should do, including all "
            "relevant context. Should be in task format starting with "
            "'Your task is to ...'"
        )
    )
    save_as: Optional[str] = Field(
        default=None,
        description=(
            "The file to save the result as when the user asks to save it "
            '("save it as pbmc_qc", "save as data/x.h5ad"); a name is saved as '
            "data/<name>.h5ad. Set it whenever the user says save: a modality "
            "name saves no file."
        ),
    )


async def _invoke_saving(
    agent, agent_name: str, task_description: str, save_as, store, data_manager
) -> str:
    """The data expert's handoff with ``save_as``: the file is written, or the reply
    says why not.

    The task gets one line asking for the save. When the expert has not written the
    file, the one modality this handoff loaded or changed is saved to it here, so a
    request to load a file and save it under a name never ends with only a load.
    """
    if not save_as or data_manager is None:
        return await _invoke_and_store(
            agent, agent_name, task_description, store, data_manager
        )
    from lobster.core.runtime.data_manager import RecordedInputError
    from lobster.services.data_management.modality_management_service import (
        ModalityManagementService,
        catalog_line,
    )

    service = ModalityManagementService(data_manager)
    try:
        target, shown = service.save_target(save_as)
    except ValueError as e:
        content = await _invoke_and_store(
            agent, agent_name, task_description, store, data_manager
        )
        return f"{content}\n\nNot saved to {save_as}: {e}"

    def stamp():
        try:
            st = target.stat()
        except OSError:
            return None
        return st.st_mtime_ns, st.st_size

    before = {n: id(a) for n, a in data_manager.modalities.items()}
    written_before = stamp()
    task = (
        f"{task_description}\n\nThe user asked to save the result as the file "
        f"{shown}: save it there with save_modality."
    )
    content = await _invoke_and_store(agent, agent_name, task, store, data_manager)
    if stamp() not in (None, written_before):
        return content  # the expert saved it
    changed = [n for n, a in data_manager.modalities.items() if before.get(n) != id(a)]
    if len(changed) != 1:
        return (
            f"{content}\n\nNot saved to {shown}: this handoff left no single "
            "modality to save. Ask the user which modality to save there."
        )
    refused = _refusal("save_modality")
    if refused:
        return f"{content}\n\nNot saved to {shown}: the plan question comes first."
    name = changed[0]

    def save():
        with _TOOL_LOCK:
            path, stats, ir = service.save_modality(name, save_as)
            data_manager.log_tool_usage(
                tool_name="save_modality",
                parameters={"modality_name": name, "filename": save_as},
                agent=agent_name,
                description=f"Saved modality {name} as {save_as}, as the handoff asked",
                ir=ir,
            )
            return stats

    try:
        stats = await asyncio.to_thread(save)
    except (RecordedInputError, ValueError) as e:
        return f"{content}\n\nNot saved to {shown}: {e}"
    return (
        f"{content}\n\nSaved modality '{name}' to {shown}, as asked. "
        f"{catalog_line(stats['catalog'])}"
    )


def _create_agent_tool(
    agent_name: str,
    agent,
    tool_name: str,
    description: str,
    store=None,
    data_manager=None,
    save_as: bool = False,
):
    """Create a tool that invokes a sub-agent (Tool Calling pattern).

    Used for supervisor → agent handoffs where the agent is already created.

    Args:
        agent_name: Internal name of the agent (for logging)
        agent: The compiled agent (Pregel) to invoke
        tool_name: Name for the tool (e.g., "handoff_to_research_agent")
        description: Description of when to use this tool
        store: Optional InMemoryStore for dual-write result storage
        data_manager: Optional DataManagerV2, enables artifact manifests
        save_as: Give the tool a ``save_as`` argument (the data expert's handoff)
    """
    _store = store
    _data_manager = data_manager

    if save_as:

        @tool(tool_name, description=description, args_schema=_SavingHandoff)
        async def invoke_agent_saving(
            task_description: str, save_as: Optional[str] = None
        ) -> str:
            """Invoke the data expert; see _SavingHandoff for the arguments."""
            logger.info(
                f"=== HANDOFF TO {agent_name} (save_as={save_as!r}) ===\n"
                f"{task_description[:500]}\n=== END HANDOFF ==="
            )
            return await _invoke_saving(
                agent, agent_name, task_description, save_as, _store, _data_manager
            )

        invoke_agent_saving.metadata = {"categories": ["DELEGATE"], "provenance": False}
        invoke_agent_saving.tags = ["DELEGATE"]

        from lobster.tools._async_compat import enable_sync_fallback

        return enable_sync_fallback(invoke_agent_saving)

    @tool(tool_name, description=description)
    async def invoke_agent(task_description: str) -> str:
        """Invoke a sub-agent with a task description.

        Args:
            task_description: Detailed description of what the agent should do,
                including all relevant context. Should be in task format starting
                with 'Your task is to ...'
        """
        logger.info(
            f"=== HANDOFF TO {agent_name} ===\n{task_description[:500]}\n=== END HANDOFF ==="
        )
        return await _invoke_and_store(
            agent, agent_name, task_description, _store, _data_manager
        )

    invoke_agent.metadata = {"categories": ["DELEGATE"], "provenance": False}
    invoke_agent.tags = ["DELEGATE"]

    from lobster.tools._async_compat import enable_sync_fallback

    return enable_sync_fallback(invoke_agent)


def _create_lazy_delegation_tool(
    agent_name: str,
    agents_dict: Dict[str, Any],
    description: str,
    store=None,
    data_manager=None,
):
    """Create delegation tool with lazy agent resolution.

    Used for parent → child handoffs where the child may not exist yet at
    tool creation time. Captures `agents_dict` by reference and resolves
    the agent at invocation time.

    Args:
        agent_name: Name of the child agent to delegate to
        agents_dict: Shared dict that will contain created agents
        description: Description for the tool
        store: Optional InMemoryStore for dual-write result storage
        data_manager: Optional DataManagerV2, enables artifact manifests

    Returns:
        Tool function with lazy agent resolution
    """
    _name = agent_name
    _dict = agents_dict
    _desc = description
    _store = store
    _data_manager = data_manager

    @tool(f"handoff_to_{_name}", description=f"Delegate task to {_name}. {_desc}")
    async def invoke_agent_lazy(task_description: str) -> str:
        """Invoke a sub-agent with a task description (lazy resolution).

        Args:
            task_description: Detailed description of what the agent should do,
                including all relevant context. Should be in task format starting
                with 'Your task is to ...'
        """
        # Lazy resolution: look up agent at invocation time
        agent = _dict.get(_name)

        if agent is None:
            from lobster.core.component_registry import (
                AGENT_TO_PACKAGE,
                get_install_command,
            )

            package = AGENT_TO_PACKAGE.get(_name)
            if package:
                cmd = get_install_command(package)
                logger.warning(
                    f"Agent '{_name}' not available — package '{package}' may not be installed"
                )
                return (
                    f"Agent '{_name}' is not available. "
                    f"It requires the '{package}' package.\n"
                    f"Install with: {cmd}"
                )
            else:
                logger.warning(
                    f"Agent '{_name}' not found in agents dict (config may have excluded it)"
                )
                return (
                    f"Agent '{_name}' is not available. "
                    f"It may be excluded by configuration or not yet supported."
                )

        logger.info(
            f"=== CHILD DELEGATION TO {_name} ===\n{task_description[:500]}\n=== END CHILD DELEGATION ==="
        )
        return await _invoke_and_store(
            agent, _name, task_description, _store, _data_manager
        )

    invoke_agent_lazy.metadata = {"categories": ["DELEGATE"], "provenance": False}
    invoke_agent_lazy.tags = ["DELEGATE"]

    from lobster.tools._async_compat import enable_sync_fallback

    return enable_sync_fallback(invoke_agent_lazy)


# (workspace, names) already told: once per project in a process, which is one
# session for the CLI and the TUI and several projects for the MCP server.
_told_uninstalled: set = set()


def uninstalled_experts_text(names: List[str]) -> str:
    from lobster.i18n import h

    return h(
        "None of this project's experts ({names}) are installed; "
        "run lobster agents install <package> or lobster init --force."
    ).format(names=", ".join(names))


# Why an agent is missing from the graph (GraphMetadata.failed_agents).
REASON_NOT_INSTALLED = "not installed"
REASON_IMPORT_FAILED = "import failed"
REASON_FACTORY_RAISED = "factory raised"
REASON_TIER = "filtered by tier"
REASON_NOT_IN_CONFIG = "not in config"


_REASON_KEYS = {
    REASON_NOT_INSTALLED: "not_installed",
    REASON_IMPORT_FAILED: "import_failed",
    REASON_FACTORY_RAISED: "factory_raised",
    REASON_TIER: "tier",
    REASON_NOT_IN_CONFIG: "not_in_config",
}
_AGENT_NAME = re.compile(r"[a-z0-9_]+")


def failed_agents_notice(failed: Dict[str, str]) -> str:
    """The first-reply notice for agents left out of the graph; "" when none.

    Names come from a plain-name pattern and reasons from the fixed table, one
    line per reason in table order, so every reply reads the same.
    """
    names_by_reason: Dict[str, List[str]] = {}
    for name, reason in sorted(failed.items()):
        if reason in _REASON_KEYS and _AGENT_NAME.fullmatch(name):
            names_by_reason.setdefault(reason, []).append(name)
    lines = [
        f"- {_t('agents.reason.' + _REASON_KEYS[reason])}: {', '.join(names_by_reason[reason])}"
        for reason in _REASON_KEYS
        if reason in names_by_reason
    ]
    if not lines:
        return ""
    return _t("agents.failed_notice", agents="\n".join(lines))


def _missing_agent_reasons(
    requested: List[str],
    all_agents: Dict,
    worker_agents: Dict,
    filtered_out_agents: List[str],
) -> Dict[str, str]:
    """Reasons for the agents left out before any factory runs."""
    reasons = {
        name: REASON_NOT_INSTALLED for name in requested if name not in all_agents
    }
    reasons.update({name: REASON_TIER for name in filtered_out_agents})
    if requested:  # a config list is active; installed agents it omits
        for name in all_agents:
            if name not in requested and name not in worker_agents:
                reasons.setdefault(name, REASON_NOT_IN_CONFIG)
    return reasons


def _uninstalled_experts(
    enabled_agents: Optional[List[str]],
    config: Optional["WorkspaceAgentConfig"],
    worker_agents: Dict,
    filtered_out_agents: List[str],
    workspace_path: Optional[Path] = None,
) -> List[str]:
    """The config's experts when not one of them is installed; warns once."""
    if enabled_agents is not None or not config or worker_agents:
        return []
    if filtered_out_agents:  # installed, removed by the license tier
        return []
    names = sorted(config.effective_agents())
    told = (str(workspace_path), tuple(names))
    if names and told not in _told_uninstalled:
        _told_uninstalled.add(told)
        logger.warning(uninstalled_experts_text(names))
    return names


def _resolve_worker_agents(
    enabled_agents: Optional[List[str]],
    config: Optional["WorkspaceAgentConfig"],
    agent_filter: callable,
    subscription_tier: str,
) -> Tuple[Dict, List[str], set]:
    """Resolve which agents to include in the graph.

    Applies three filters in order:
    1. enabled_agents param > config's list or preset > all discovered agents
    2. Auto-include child agents for enabled parents
    3. Tier-based agent_filter

    Args:
        enabled_agents: Explicit agent list (None = defer, [] = zero agents)
        config: Optional WorkspaceAgentConfig
        agent_filter: Callable(name, config) -> bool for tier gating
        subscription_tier: Current tier (for logging only)

    Returns:
        (worker_agents, filtered_out_agents, child_agent_names):
            - worker_agents: Dict of agent configs that passed all filters
            - filtered_out_agents: Names excluded by tier filter
            - child_agent_names: Set of names that are children (not supervisor-accessible)
    """
    from lobster.core.component_registry import component_registry

    all_agents = component_registry.list_agents()

    # Resolve enabled agents: param > config > all
    # `is not None` (not truthiness) so enabled_agents=[] means "zero agents"
    # the config's agents use truthiness because [] is their default (= no preference)
    if enabled_agents is not None:
        enabled_set = set(canonical_agent_names(enabled_agents))
        logger.debug(f"Using enabled_agents param: {enabled_set}")
    elif config and config.effective_agents():
        enabled_set = set(config.effective_agents())
        logger.debug(f"Using the config's agents: {enabled_set}")
    else:
        enabled_set = None  # All agents enabled
        logger.debug("No enabled_agents filter - using all available agents")

    # Filter to enabled agents
    if enabled_set is not None:
        worker_agents = {n: c for n, c in all_agents.items() if n in enabled_set}
        # Auto-include child agents for enabled parents
        child_additions = {}
        for agent_name, agent_config in list(worker_agents.items()):
            if agent_config.child_agents:
                for child_name in agent_config.child_agents:
                    if child_name not in worker_agents and child_name in all_agents:
                        child_additions[child_name] = all_agents[child_name]
        if child_additions:
            worker_agents.update(child_additions)
            logger.info(
                f"Auto-included child agents for enabled parents: {list(child_additions.keys())}"
            )
        skipped = enabled_set - set(worker_agents.keys())
        if skipped:
            logger.debug(f"Config requested agents not available: {skipped}")
    else:
        worker_agents = all_agents

    # Apply tier-based restrictions
    filtered_worker_agents = {}
    filtered_out_agents = []
    for agent_name, agent_config in worker_agents.items():
        if agent_filter(agent_name, agent_config):
            filtered_worker_agents[agent_name] = agent_config
        else:
            filtered_out_agents.append(agent_name)
    if filtered_out_agents:
        logger.info(
            f"Tier '{subscription_tier}' excludes agents: {filtered_out_agents}"
        )
    worker_agents = filtered_worker_agents

    # Pre-compute child agents for supervisor_accessible inference
    child_agent_names = set()
    for agent_config in worker_agents.values():
        if agent_config.child_agents:
            child_agent_names.update(agent_config.child_agents)
    if child_agent_names:
        logger.debug(
            f"Child agents (not supervisor-accessible by default): {child_agent_names}"
        )

    return worker_agents, filtered_out_agents, child_agent_names


def _require_factory_parameters(
    factory: Any, required_parameters: Tuple[str, ...]
) -> None:
    """Reject factories that cannot explicitly accept required runtime bindings.

    A catch-all ``**kwargs`` is not a capability declaration: it may silently
    discard a supplied binding. Validate before executing an installed plugin.
    """
    if inspect.iscoroutinefunction(factory):
        raise InferenceRefused("context")
    try:
        parameters = inspect.signature(factory).parameters
    except (TypeError, ValueError):
        raise InferenceRefused("context") from None
    supported_kinds = {
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    }
    if any(
        name not in parameters or parameters[name].kind not in supported_kinds
        for name in required_parameters
    ):
        raise InferenceRefused("context")


def _create_agents_single_pass(
    worker_agents: Dict,
    created_agents: Dict[str, Any],
    data_manager: DataManagerV2,
    callback_handler,
    store,
    subscription_tier: str,
    provider_override: Optional[str],
    model_override: Optional[str],
    workspace_path: Optional[Path],
    inference_context: Optional[InferenceContext] = None,
    model_factory: Optional[BoundModelFactory] = None,
    failures: Optional[Dict[str, str]] = None,
) -> Dict:
    """Create all agents in a single pass with lazy delegation tools.

    IMPORTANT: `created_agents` is mutated in-place. Lazy delegation tools
    capture this dict by reference and resolve agents at invocation time.
    Do NOT replace the dict object — only add to it.

    Args:
        worker_agents: Dict of agent configs to create (from _resolve_worker_agents)
        failures: Optional dict, filled with a REASON_* value per failed agent
        created_agents: Empty dict to populate with compiled agents (mutated in-place)
        data_manager: DataManagerV2 for agent factories
        callback_handler: Callback for streaming
        store: Optional InMemoryStore for dual-write
        subscription_tier: For factories that need it
        provider_override: For factories that need it
        model_override: For factories that need it
        workspace_path: For factories that need it

    Returns:
        Pruned worker_agents dict (failed agents removed)
    """
    strict_binding = validate_inference_binding(inference_context, model_factory)
    failed_agents = set()
    # Installed agents that failed only because the Visual C++ runtime is missing.
    runtime_failed = set()
    if failures is None:
        failures = {}

    for agent_name, agent_config in worker_agents.items():
        try:
            factory_function = import_agent_factory(agent_config.factory_function)
        except (ImportError, ModuleNotFoundError, AttributeError, SyntaxError) as e:
            reraise_inference_refusal(e)
            if strict_binding:
                raise InferenceRefused("context") from None
            from lobster.cli_internal.windows_runtime import runtime_failure_line
            from lobster.core.component_registry import AGENT_TO_PACKAGE

            reason = runtime_failure_line(e)
            if reason:  # the whole Numba block is for --debug only
                logger.debug(f"Skipping agent '{agent_name}': {e}")
                runtime_failed.add(agent_name)
            package = AGENT_TO_PACKAGE.get(agent_name)
            if package:
                logger.warning(
                    f"Skipping agent '{agent_name}' (package '{package}'): {reason or e}"
                )
            else:
                logger.warning(
                    f"Skipping agent '{agent_name}': factory import failed: {reason or e}"
                )
            failed_agents.add(agent_name)
            failures[agent_name] = REASON_IMPORT_FAILED
            continue

        # Explicit parameters are required; catch-all kwargs may discard bindings.
        if strict_binding:
            _require_factory_parameters(
                factory_function, ("inference_context", "model_factory")
            )

        # Create delegation tools LAZILY (reference dict, not agent instance)
        delegation_tools = None
        if agent_config.child_agents:
            delegation_tools = []
            for child_name in agent_config.child_agents:
                if child_name in worker_agents and child_name not in failed_agents:
                    child_config = worker_agents[child_name]
                    delegation_tools.append(
                        _create_lazy_delegation_tool(
                            child_name,
                            created_agents,  # Dict reference — resolved at invocation
                            child_config.handoff_tool_description
                            or child_config.description,
                            store=store,
                            data_manager=data_manager,
                        )
                    )
                else:
                    logger.debug(
                        f"Child '{child_name}' not enabled, skipping delegation tool"
                    )

        # Build kwargs for agent factory (standardized signature)
        factory_kwargs = {
            "data_manager": data_manager,
            "callback_handler": callback_handler,
            "agent_name": agent_config.name,
        }

        if strict_binding:
            factory_kwargs.update(
                inference_context=inference_context, model_factory=model_factory
            )

        # Add optional parameters based on factory signature
        sig = inspect.signature(factory_function)
        if "delegation_tools" in sig.parameters:
            factory_kwargs["delegation_tools"] = delegation_tools
        if "subscription_tier" in sig.parameters:
            factory_kwargs["subscription_tier"] = subscription_tier
        if "provider_override" in sig.parameters:
            factory_kwargs["provider_override"] = provider_override
        if "model_override" in sig.parameters:
            factory_kwargs["model_override"] = model_override
        if "workspace_path" in sig.parameters:
            factory_kwargs["workspace_path"] = workspace_path
        if "store" in sig.parameters:
            factory_kwargs["store"] = store

        try:
            created_agents[agent_name] = factory_function(**factory_kwargs).with_config(
                {"recursion_limit": 200}
            )
            _one_tool_at_a_time(created_agents[agent_name])
        except (InferenceRefused, RetiredModelError):
            # A retired model stops the start with its replacement; skipping
            # the agent would make it vanish with only a log line.
            raise
        except Exception as e:
            reraise_inference_refusal(e)
            if strict_binding:
                raise InferenceRefused("context") from None
            logger.warning(
                f"Skipping agent '{agent_name}': factory execution failed: {e}"
            )
            failed_agents.add(agent_name)
            failures[agent_name] = REASON_FACTORY_RAISED
            continue

        logger.debug(
            f"Created agent: {agent_config.display_name} ({agent_name}) [single pass]"
        )

    # Remove failed agents so downstream phases are consistent
    if failed_agents:
        worker_agents = {
            k: v for k, v in worker_agents.items() if k not in failed_agents
        }
        from lobster.core.component_registry import (
            AGENT_TO_PACKAGE,
            get_install_command,
        )

        missing_packages = {}
        # The package is installed; reinstalling it does not bring the runtime.
        for agent in sorted(failed_agents - runtime_failed):
            pkg = AGENT_TO_PACKAGE.get(agent)
            if pkg:
                missing_packages.setdefault(pkg, []).append(agent)

        if missing_packages:
            install_hints = []
            for pkg, agents in sorted(missing_packages.items()):
                cmd = get_install_command(pkg)
                install_hints.append(f"  {pkg} ({', '.join(agents)}): {cmd}")
            hints_str = "\n".join(install_hints)
            logger.warning(
                f"Agents failed to load ({len(failed_agents)}): {sorted(failed_agents)}.\n"
                f"Install missing packages:\n{hints_str}\n"
                f"Graph continues with {len(worker_agents)} agents."
            )
        else:
            logger.warning(
                f"Agents failed to load ({len(failed_agents)}): {sorted(failed_agents)}. "
                f"Graph continues with {len(worker_agents)} agents."
            )

    return worker_agents


def _build_supervisor_tools(
    worker_agents: Dict,
    created_agents: Dict[str, Any],
    child_agent_names: set,
    data_manager: DataManagerV2,
    store,
    llm=None,
    interactive: bool = True,
    typed_questions: bool = True,
) -> Tuple[List, List[str]]:
    """Build all supervisor tools: handoff, workspace, code execution, and todo.

    Args:
        worker_agents: Dict of agent configs (after filtering)
        created_agents: Dict of compiled agents (for handoff tool creation)
        child_agent_names: Set of agent names that are children (not supervisor-accessible)
        data_manager: DataManagerV2 for workspace/code tools
        store: Optional InMemoryStore for dual-write
        llm: Optional supervisor LLM for ask_user component selection
        interactive: Whether running in interactive mode. When False, ask_user is excluded.
        typed_questions: The typed-questions setting; False excludes ask_user too.

    Returns:
        (all_supervisor_tools, supervisor_accessible_names):
            - all_supervisor_tools: Full list of tools for the supervisor
            - supervisor_accessible_names: Names of agents the supervisor can handoff to
    """
    agent_tools = []
    supervisor_accessible_names = []

    for agent_name, agent_config in worker_agents.items():
        if is_supervisor_accessible(agent_config, child_agent_names):
            desc = agent_config.handoff_tool_description or (
                f"Delegate task to {agent_config.display_name}."
            )
            agent_tool = _create_agent_tool(
                agent_name=agent_config.name,
                agent=created_agents[agent_name],
                tool_name=agent_config.handoff_tool_name,
                description=desc,
                store=store,
                data_manager=data_manager,
                save_as=agent_config.name == PLAN_LOADER,
            )
            agent_tools.append(agent_tool)
            supervisor_accessible_names.append(agent_config.name)
            logger.debug(f"Created supervisor tool: {agent_config.handoff_tool_name}")

    # Shared workspace tools. `agent_name="supervisor"` records the executing agent in
    # provenance: these are attached to the supervisor's own tool list below, so
    # without it their activities were logged as `agent="data_manager"` — the object writing
    # the record — and the audit trail could not say who inspected or deleted what.
    list_available_modalities = create_list_modalities_tool(
        data_manager, agent_name="supervisor"
    )
    get_content_from_workspace = create_get_content_from_workspace_tool(
        data_manager, agent_name="supervisor"
    )
    delete_from_workspace = create_delete_from_workspace_tool(
        data_manager, agent_name="supervisor"
    )

    # Code execution fallback (switchable per agent: lobster.tools.code_tool_switch)
    code_tools = attach_code_tool(
        [], data_manager, "supervisor", default=SUPERVISOR_CODE_TOOL_DEFAULT
    )

    # Todo tools for planning
    write_todos, read_todos = create_todo_tools()

    utility_tools = [
        list_available_modalities,
        get_content_from_workspace,
        delete_from_workspace,
        write_todos,
        read_todos,
        create_lobster_docs_tool(),
        *code_tools,
    ]

    # Only include ask_user (and its dashboard and reference instructions) in interactive
    # mode (chat). In non-interactive mode (query), the supervisor must use
    # best-judgment.
    if interactive and typed_questions:
        from lobster.tools.user_interaction import (
            create_ask_user_tool,
            create_dashboard_schema_tool,
            create_question_reference_tool,
        )

        ask_user = create_ask_user_tool(
            llm=llm,
            data_manager=data_manager,
            workspace_path=data_manager.workspace_path,
        )
        utility_tools.append(ask_user)
        utility_tools.append(create_dashboard_schema_tool())
        utility_tools.append(create_question_reference_tool())

    all_supervisor_tools = agent_tools + utility_tools

    logger.debug(f"Supervisor-accessible agents: {supervisor_accessible_names}")
    logger.debug(
        f"Total agents created: {len(created_agents)}, "
        f"Supervisor tools: {len(agent_tools)}"
    )

    return all_supervisor_tools, supervisor_accessible_names


def _build_graph_metadata(
    worker_agents: Dict,
    supervisor_accessible_names: List[str],
    filtered_out_agents: List[str],
    subscription_tier: str,
) -> GraphMetadata:
    """Build GraphMetadata for API exposure.

    Pure function — reads from worker_agents and supervisor_accessible_names,
    produces a serializable GraphMetadata dataclass.
    """
    available_agent_infos = []
    for agent_name, agent_config in worker_agents.items():
        agent_info = AgentInfo(
            name=agent_config.name,
            display_name=agent_config.display_name,
            description=agent_config.description,
            is_supervisor_accessible=agent_config.name in supervisor_accessible_names,
            parent_agent=_get_parent_agent(agent_config.name, worker_agents),
            child_agents=agent_config.child_agents,
            handoff_tool_name=agent_config.handoff_tool_name,
        )
        available_agent_infos.append(agent_info)

    metadata = GraphMetadata(
        subscription_tier=subscription_tier,
        available_agents=available_agent_infos,
        supervisor_accessible_agents=supervisor_accessible_names,
        filtered_out_agents=filtered_out_agents,
    )

    logger.debug(
        f"Graph metadata: {len(available_agent_infos)} agents, "
        f"{len(supervisor_accessible_names)} supervisor-accessible"
    )

    return metadata


# Packages whose resolved version changes analysis behaviour or breaks imports.
_OBSERVED_DEPENDENCIES = (
    "lobster-ai",
    "anndata",
    "pandas",
    "numpy",
    "scanpy",
    "setuptools",
    "sgkit",
)

_dependency_versions_logged = False


def _log_dependency_versions() -> None:
    """Emit the resolved scientific stack once per process.

    Both cloud Dockerfiles install the engine as ``git+...@main`` with no
    constraints file and a cache-busting build arg, so every image re-resolves
    this stack from PyPI at build time. Without this line there is no way to
    tell, from outside a running container, which versions it actually got.

    ``pkg_resources`` presence is tracked because setuptools >=82 removed it and
    sgkit <= 0.9 imports it at module load; the genomics GWAS service supplies a
    stand-in for that import when it is absent.
    """
    global _dependency_versions_logged

    # Set the flag before doing the work: this is diagnostics, and a failure here
    # must never re-run per session or block graph construction.
    if _dependency_versions_logged:
        return
    _dependency_versions_logged = True

    try:
        import importlib.metadata as importlib_metadata
        import importlib.util
        import sys as _sys

        parts = [
            f"python=={_sys.version_info.major}.{_sys.version_info.minor}.{_sys.version_info.micro}"
        ]
        for name in _OBSERVED_DEPENDENCIES:
            try:
                parts.append(f"{name}=={importlib_metadata.version(name)}")
            except Exception:
                parts.append(f"{name}=absent")

        # find_spec does not execute the module, so this does not itself trigger
        # the pkg_resources deprecation warning.
        try:
            has_pkg_resources = importlib.util.find_spec("pkg_resources") is not None
        except Exception:
            has_pkg_resources = False
        parts.append(f"pkg_resources={'present' if has_pkg_resources else 'ABSENT'}")

        logger.info("Resolved dependency stack: %s", " ".join(parts))
    except Exception as exc:  # pragma: no cover - diagnostics must never break startup
        logger.debug("Could not report dependency versions: %s", exc)


def _typed_questions_on(workspace_path) -> bool:
    from lobster.config.typed_questions import typed_questions_on

    return typed_questions_on(workspace_path)


def create_bioinformatics_graph(
    data_manager: DataManagerV2,
    checkpointer: InMemorySaver = None,
    store: InMemoryStore = None,
    callback_handler=None,
    manual_model_params: dict = None,
    supervisor_config: Optional[SupervisorConfig] = None,
    subscription_tier: str = None,
    agent_filter: callable = None,
    provider_override: Optional[str] = None,
    model_override: Optional[str] = None,
    workspace_path: Optional[Path] = None,
    config: Optional["WorkspaceAgentConfig"] = None,
    enabled_agents: Optional[List[str]] = None,
    aquadif_monitor=None,
    interactive: bool = True,
    inference_context: Optional[InferenceContext] = None,
    model_factory: Optional[BoundModelFactory] = None,
    typed_questions: Optional[bool] = None,
) -> Tuple:
    """Create the bioinformatics multi-agent graph using langgraph_supervisor.

    Args:
        data_manager: DataManagerV2 instance for data operations
        checkpointer: Optional memory saver for conversation persistence
        store: Optional in-memory store for shared state
        callback_handler: Optional callback for streaming responses
        manual_model_params: Optional override for supervisor model parameters
        supervisor_config: Optional supervisor configuration
        subscription_tier: Subscription tier for feature gating (free/premium/enterprise).
            If None, will be auto-detected from license. Controls which agents are
            available and which handoffs are allowed.
        agent_filter: Optional callable(agent_name, agent_config) -> bool to filter
            which agents are included in the graph. Used for tier-based restrictions.
        provider_override: Optional explicit provider name (e.g., "bedrock", "anthropic", "ollama")
        model_override: Optional explicit model name (e.g., "llama3:70b-instruct", "claude-4-sonnet")
        workspace_path: Optional path to workspace directory
        config: Optional WorkspaceAgentConfig for agent filtering via TOML config.
            If provided with enabled_agents, this determines which agents to load.
        enabled_agents: Optional list of agent names to enable. Takes precedence
            over config.enabled_agents if both are provided.

        inference_context: Optional immutable generation identity supplied by a host.
        model_factory: Paired host factory with controlled native request clients.
            Both absent preserves local behavior; a partial pair is refused.

    Returns:
        Tuple of (compiled_graph, GraphMetadata):
            - compiled_graph: The compiled LangGraph ready for invocation
            - GraphMetadata: Metadata about available agents, tier, hierarchy

    Note: When invoking this graph, set the recursion_limit in the config to prevent
    hitting the default limit of 25. Example:
        config = {"recursion_limit": 1000, ...}
        graph.invoke(input, config)
    """
    strict_binding = validate_inference_binding(inference_context, model_factory)
    binding = capture_inference_binding(
        data_manager, inference_context, model_factory, inherit=False, replace=True
    )
    _log_dependency_versions()

    # Auto-detect subscription tier if not provided
    if subscription_tier is None:
        try:
            from lobster.core.license_manager import get_current_tier

            subscription_tier = get_current_tier()
        except ImportError:
            subscription_tier = "free"
    logger.debug(f"Creating graph with subscription tier: {subscription_tier}")

    # Create tier-based agent filter if not provided
    if agent_filter is None:
        from lobster.config.subscription_tiers import is_agent_available

        def agent_filter(name, config):
            return is_agent_available(name, subscription_tier)

    logger.debug("Creating bioinformatics multi-agent graph")

    # Supplied identity never consults ambient generation defaults.
    model_params = manual_model_params
    if model_params is None or (not strict_binding and not model_params):
        model_params = (
            {} if strict_binding else get_settings().get_agent_llm_params("supervisor")
        )

    supervisor_model = create_llm(
        "supervisor",
        model_params,
        provider_override=provider_override,
        model_override=model_override,
        workspace_path=workspace_path,
        **(
            {"inference_context": inference_context, "model_factory": model_factory}
            if strict_binding
            else {}
        ),
    )

    # Normalize callbacks to a flat list (fix double-nesting bug)
    # callback_handler may be a single callback, a list of callbacks, or None
    if callback_handler and hasattr(supervisor_model, "with_config"):
        callbacks = (
            callback_handler
            if isinstance(callback_handler, list)
            else [callback_handler]
        )
        supervisor_model = supervisor_model.with_config(callbacks=callbacks)

    # Agent discovery, filtering, and tier gating
    worker_agents, filtered_out_agents, child_agent_names = _resolve_worker_agents(
        enabled_agents=enabled_agents,
        config=config,
        agent_filter=agent_filter,
        subscription_tier=subscription_tier,
    )
    uninstalled = _uninstalled_experts(
        enabled_agents, config, worker_agents, filtered_out_agents, workspace_path
    )
    from lobster.core.component_registry import component_registry

    requested = (
        canonical_agent_names(enabled_agents)
        if enabled_agents is not None
        else (config.effective_agents() if config else [])
    )
    failed_reasons = _missing_agent_reasons(
        requested,
        component_registry.list_agents(),
        worker_agents,
        filtered_out_agents,
    )

    # Create all agents in a single pass with lazy delegation tools
    created_agents: Dict[str, Any] = {}
    create_failures: Dict[str, str] = {}
    worker_agents = _create_agents_single_pass(
        failures=create_failures,
        worker_agents=worker_agents,
        created_agents=created_agents,  # Mutated in-place (lazy tools capture by reference)
        data_manager=data_manager,
        callback_handler=callback_handler,
        store=store,
        subscription_tier=subscription_tier,
        provider_override=provider_override,
        model_override=model_override,
        workspace_path=workspace_path,
        **(
            {"inference_context": inference_context, "model_factory": model_factory}
            if strict_binding
            else {}
        ),
    )

    # Assemble all supervisor tools (handoff + workspace + code + todo)
    all_supervisor_tools, supervisor_accessible_names = _build_supervisor_tools(
        worker_agents=worker_agents,
        created_agents=created_agents,
        child_agent_names=child_agent_names,
        data_manager=data_manager,
        store=store,
        llm=supervisor_model,
        interactive=interactive,
        typed_questions=(
            _typed_questions_on(data_manager.workspace_path)
            if typed_questions is None
            else typed_questions
        ),
    )

    # Create supervisor prompt with active agents list
    system_prompt = create_supervisor_prompt(
        data_manager=data_manager,
        config=supervisor_config,
        active_agents=supervisor_accessible_names,
        interactive=interactive,
        tool_names=[t.name for t in all_supervisor_tools],
        expert_tools={
            name: list(_tools_of(agent)) for name, agent in created_agents.items()
        },
    )

    # ==========================================================================
    # Context Management: pre_model_hook + retrieve_agent_result
    # ==========================================================================
    pre_model_hook = None
    if store is not None:
        from lobster.agents.context_management import (
            create_supervisor_pre_model_hook,
            resolve_context_budget,
            resolve_context_window,
        )
        from lobster.tools.store_tools import create_retrieve_agent_result_tool

        # Add retrieval tool to supervisor
        retrieve_tool = create_retrieve_agent_result_tool(store)
        all_supervisor_tools.append(retrieve_tool)

        # Resolve context budget from provider config
        context_window = (
            inference_context.context_window
            if strict_binding
            else resolve_context_window(
                provider_override=provider_override,
                model_override=model_override,
                workspace_path=workspace_path,
            )
        )
        budget = resolve_context_budget(
            context_window=context_window,
            tools=all_supervisor_tools,
            system_prompt=system_prompt,
        )
        pre_model_hook = create_supervisor_pre_model_hook(max_tokens=budget)

        logger.info(
            f"Context management enabled: budget={budget} tokens"
            + (f" (window={context_window})" if context_window else " (default window)")
        )

    # ==========================================================================
    # Create supervisor using simple Tool Calling pattern
    # ==========================================================================
    # This is much simpler than the Handoffs pattern:
    # - Supervisor is a ReAct agent with tools that invoke sub-agents
    # - No graph-based routing, no Command/Send complexity
    # - Sub-agents are invoked directly and return results
    # - User only ever interacts with supervisor
    #
    # See: https://docs.langchain.com/oss/langchain/multi-agent#tool-calling

    # Create the supervisor as a ReAct agent
    supervisor_agent = create_react_agent(
        model=supervisor_model,
        tools=tidy_tool_descriptions(all_supervisor_tools),
        prompt=system_prompt,
        state_schema=OverallState,
        pre_model_hook=pre_model_hook,
        store=store,
    )
    _one_tool_at_a_time(supervisor_agent)

    # Wrap in a StateGraph with explicit "supervisor" node name
    # This ensures events are keyed by "supervisor" (backward compatible with client)
    workflow = StateGraph(OverallState)
    workflow.add_node("supervisor", supervisor_agent)
    workflow.add_edge(START, "supervisor")
    workflow.add_edge("supervisor", END)

    # Compile with checkpointer and store
    graph = workflow.compile(checkpointer=checkpointer, store=store)

    # Build metadata for API exposure
    metadata = _build_graph_metadata(
        worker_agents=worker_agents,
        supervisor_accessible_names=supervisor_accessible_names,
        filtered_out_agents=filtered_out_agents,
        subscription_tier=subscription_tier,
    )
    metadata.uninstalled_experts = uninstalled
    metadata.failed_agents = {**failed_reasons, **create_failures}

    # ==========================================================================
    # AQUADIF Monitoring: build tool_metadata_map and wire monitor
    # ==========================================================================
    if aquadif_monitor is not None:
        tool_metadata_map: Dict[str, Any] = {}

        # Collect from ALL supervisor tools (single source of truth)
        # This covers agent handoff tools, workspace tools, todo tools,
        # retrieve_agent_result, and execute_custom_code.
        for t in all_supervisor_tools:
            if hasattr(t, "metadata"):
                tool_metadata_map[t.name] = t.metadata

        # Collect every expert's tools from its tool node
        for agent in created_agents.values():
            for t in _tools_of(agent).values():
                if hasattr(t, "metadata"):
                    tool_metadata_map[t.name] = t.metadata

        # Populate monitor's tool map (monitor already attached to callback by reference)
        aquadif_monitor._tool_metadata_map = tool_metadata_map

        # Wire monitor to DataManagerV2 (setattr avoids changing DM constructor)
        data_manager._aquadif_monitor = aquadif_monitor

        logger.debug(f"AQUADIF monitor: {len(tool_metadata_map)} tools mapped")

    if binding is not None:
        from lobster.config.inference_runtime import InferenceBoundGraph

        graph = InferenceBoundGraph(graph, binding)
    return graph, metadata
