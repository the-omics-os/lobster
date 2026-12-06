"""
Clean Agent Client Interface for LangGraph Multi-Agent System.
Provides a simple, extensible interface for both CLI and future UI implementations.
"""

import hashlib
import json
import logging
import os
import uuid
from datetime import datetime
from pathlib import Path
from threading import RLock
from typing import Any, Dict, Generator, List, Optional

import pandas as pd
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    messages_from_dict,
    messages_to_dict,
)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.store.memory import InMemoryStore

from lobster.agents.graph import create_bioinformatics_graph
from lobster.core.session_identity import bind_client_session

# ---------------------------------------------------------------------------
# Stream speaker tracking
# ---------------------------------------------------------------------------

_SPECIALIST_SUFFIXES = ("_expert", "_agent", "_assistant")


def _with_truncation_note(content: Any) -> Any:
    """End a reply cut off at the output limit with the plain note."""
    return _with_note(content, truncation_note())


def _with_note(content: Any, note: str) -> Any:
    """End a reply, plain or with reasoning, with a note."""
    if not note:
        return content
    if isinstance(content, dict):
        return {
            **content,
            "text": content.get("text", "") + note,
            "combined": content.get("combined", "") + note,
        }
    return content + note


def _detect_speaker_transition(message_chunk: Any) -> Optional[str]:
    """Detect agent transitions from handoff/transfer_back tool calls.

    LangGraph streams tool-call chunks inline with content chunks.
    When the supervisor delegates via ``handoff_to_<agent>``, the tool
    call appears in the stream *between* the delegating agent's content
    and the receiving agent's content — exactly the right boundary.

    Returns the new active speaker name, or ``None`` if no transition.
    """
    for attr in ("tool_calls", "tool_call_chunks"):
        for tc in getattr(message_chunk, attr, None) or []:
            name = ""
            if isinstance(tc, dict):
                name = tc.get("name") or ""
            else:
                name = getattr(tc, "name", "") or ""
            if not name:
                continue
            if name.startswith("handoff_to_"):
                return name[len("handoff_to_") :]
            if name.startswith("transfer_back_to_"):
                return "supervisor"
    return None


def _is_main_agent_namespace(namespace: Any) -> bool:
    """Check whether a stream event belongs to the main (supervisor) agent.

    With ``subgraphs=True`` and the two-layer graph topology (StateGraph
    wrapping ``create_react_agent``), the supervisor's ReAct agent emits
    messages under a single-segment namespace like ``("supervisor:abc",)``.

    Classification rules:
    - Empty namespace ``()`` → main agent (outer graph-level events)
    - Single segment starting with ``"supervisor"`` → main agent
      (inner ReAct agent tokens — the actual LLM output)
    - Anything else (2+ segments, or segment not starting with
      ``"supervisor"``) → sub-agent
    """
    ns_key = tuple(namespace) if namespace else ()
    if ns_key == ():
        return True
    if len(ns_key) == 1 and str(ns_key[0]).startswith("supervisor"):
        return True
    return False


from lobster.config.inference_context import (
    BoundModelFactory,
    InferenceContext,
    InferenceModelSelection,
    resolve_inference_model,
    validate_inference_binding,
)
from lobster.config.output_bound import (
    stop_reason_of,
    stopped_at_length,
    truncation_note,
)
from lobster.config.settings import MODEL_PRICING
from lobster.config.workspace_agent_config import WorkspaceAgentConfig

# Import shared archive handling utilities
from lobster.core.archive_utils import (
    ArchiveContentType,
    ArchiveExtractor,
    ArchiveInspector,
    ContentDetector,
)

# Import component registry (lazy - don't trigger load_components at import time)
from lobster.core.component_registry import component_registry
from lobster.core.data_manager_v2 import DataManagerV2
from lobster.core.exceptions import InferenceRefused, reraise_inference_refusal

# Extraction cache manager loaded lazily to avoid triggering all agent imports at startup
_ExtractionCacheManager = None
_extraction_cache_checked = False


def _get_extraction_cache_manager():
    """Lazy loader for ExtractionCacheManager (premium feature)."""
    global _ExtractionCacheManager, _extraction_cache_checked
    if not _extraction_cache_checked:
        _ExtractionCacheManager = component_registry.get_service("extraction_cache")
        _extraction_cache_checked = True
    return _ExtractionCacheManager


from lobster.core.governance.reply_facts import ReplyFacts
from lobster.core.interfaces.base_client import BaseClient
from lobster.core.runtime.workspace import file_root
from lobster.core.workspace import resolve_workspace
from lobster.utils.callbacks import TerminalCallbackHandler, TokenTrackingCallback

# Configure logging
logger = logging.getLogger(__name__)


# A restored tool history grows with every turn, so it is kept and restored only
# up to this many estimated tokens (the context trimmer's chars/4 estimate). The
# 1.3.1 measurement sessions held 0.3-3k tokens of history after 4-5 turns, so
# this is dozens of tool turns; it stays below the message budget the trimmer
# leaves on a 128k-window model, so a restored history is not cut on arrival.
SESSION_TOOL_HISTORY_MAX_TOKENS = 32_000


def _context_digest(block: str) -> str:
    return hashlib.sha256(block.encode()).hexdigest()[:16]


def _tool_history_tokens(messages: List[BaseMessage]) -> int:
    from lobster.agents.context_management import _message_list_token_counter

    return _message_list_token_counter(messages)


class AgentClient(BaseClient):
    def __init__(
        self,
        data_manager: Optional[DataManagerV2] = None,
        session_id: str = None,
        enable_reasoning: bool = True,
        enable_langfuse: bool = False,
        workspace_path: Optional[Path] = None,
        custom_callbacks: Optional[List] = None,
        manual_model_params: Optional[Dict[str, Any]] = None,
        provider_override: Optional[str] = None,
        model_override: Optional[str] = None,
        interactive: bool = True,
        inference_context: Optional[InferenceContext] = None,
        model_factory: Optional[BoundModelFactory] = None,
        typed_questions: Optional[bool] = None,
    ):
        """
        Initialize the agent client with DataManagerV2.

        Args:
            data_manager: DataManagerV2 instance (creates new if None)
            session_id: Unique session identifier
            enable_reasoning: Show agent reasoning/thinking process
            enable_langfuse: Enable Langfuse debugging callback
            workspace_path: Path to workspace for file operations.
                Resolution order: explicit path > LOBSTER_WORKSPACE env var > cwd/.lobster_workspace
            custom_callbacks: Additional callback handlers
            manual_model_params: Manual model parameter overrides
            provider_override: Optional explicit provider name (e.g., "bedrock", "anthropic", "ollama", "gemini")
            model_override: Optional explicit model name (e.g., "llama3:70b-instruct", "claude-4-sonnet")
            interactive: Whether running in interactive mode (chat). When False (query mode),
                HITL tools like ask_user are excluded and the supervisor uses best-judgment.
            inference_context: Optional immutable generation identity for one run.
            model_factory: Paired factory. Bind a fresh run before the next query;
                interrupted execution resumes with its original binding.
        """
        validate_inference_binding(inference_context, model_factory)
        self._inference_context = inference_context
        self._model_factory = model_factory
        self._inference_client_lock = RLock()
        self._inference_run_consumed = False

        # Set up session
        self.session_id = (
            session_id or f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )
        self.enable_reasoning = enable_reasoning
        self.interactive = interactive

        # Set up workspace using centralized resolver
        self.workspace_path = resolve_workspace(
            explicit_path=workspace_path, create=True
        )
        # Read once: a rebuild in this session keeps the tools it started with.
        if typed_questions is None:
            from lobster.config.typed_questions import typed_questions_on

            typed_questions = typed_questions_on(self.workspace_path)

        # Compute session directory for provenance persistence
        self._session_dir = (
            self.workspace_path / ".lobster" / "sessions" / self.session_id
        )

        # Initialize DataManagerV2
        if data_manager is None:
            # Create session directory for provenance persistence
            self._session_dir.mkdir(parents=True, exist_ok=True)

            from rich.console import Console

            console = Console() if custom_callbacks else None
            self.data_manager = DataManagerV2(
                workspace_path=self.workspace_path,
                session_dir=self._session_dir,
                console=console,
            )
            logger.info("Initialized with DataManagerV2 (modular multi-omics)")
        else:
            self.data_manager = data_manager

            # An INJECTED data manager was almost certainly built as
            # `DataManagerV2(workspace_path=...)` with no `session_dir`, which disables
            # provenance persistence silently: activities accumulate in memory and are lost
            # at process exit, with no warning and no error. Attach the session directory so
            # provenance records are persisted for sessions using an injected manager.
            #
            # The client is the only party that knows the session identity, so it is the
            # right place to wire this. Fail-open: provenance is observability, and a
            # failure to persist it must never prevent a session from running.
            attach = getattr(self.data_manager, "attach_session_dir", None)
            if callable(attach):
                try:
                    self._session_dir.mkdir(parents=True, exist_ok=True)
                    attach(self._session_dir)
                except Exception as exc:  # pragma: no cover - defensive
                    logger.warning(
                        "Could not enable provenance persistence on the injected data "
                        "manager (%s); this session will not write provenance.jsonl",
                        exc,
                    )
            else:
                logger.warning(
                    "Injected data manager has no attach_session_dir(); provenance will "
                    "not be persisted for session %s",
                    self.session_id,
                )

        # This client owns the session identity that notebook exports show; a data
        # manager already bound to another session shows it as unknown.
        bind_client_session(self.data_manager, self.session_id)
        # Set up callbacks (the catalog adds its own below)
        self.callbacks = []
        # Optional workspace catalog: one run per session (off unless switched on).
        self._begin_catalog_run()

        self.profile_timings_enabled = getattr(
            self.data_manager, "profile_timings_enabled", False
        )
        self._publication_queue_ref = None
        self._publication_queue_unavailable = False

        # Store provider override for runtime switching
        self.provider_override = provider_override
        self.model_override = model_override

        # Initialize token tracking (always enabled)
        def _active_provider() -> Optional[str]:
            # Read per call, so a runtime provider switch is honoured.
            from lobster.config.llm_factory import LLMFactory

            return self.provider_override or LLMFactory.get_current_provider(
                self.workspace_path
            )

        self.token_tracker = TokenTrackingCallback(
            session_id=self.session_id,
            pricing_config=MODEL_PRICING,
            provider_for_pricing=_active_provider,
        )
        self.callbacks.append(self.token_tracker)

        # Catalog records and saved paths a reply names are checked against what
        # tools reported; a save reports itself through the data manager.
        self.reply_facts = ReplyFacts(file_root(self.workspace_path))
        self.token_tracker.reply_facts = self.reply_facts
        self.data_manager.reply_facts = self.reply_facts

        # AQUADIF runtime monitoring (opt-in, fail-open)
        # Constructed with empty tool_metadata_map; graph.py populates it after tool creation.
        from lobster.core.aquadif_monitor import AquadifMonitor

        self.aquadif_monitor = AquadifMonitor(tool_metadata_map={})
        self.token_tracker.aquadif_monitor = self.aquadif_monitor

        # Routing telemetry records the ordered tool sequence and splits code
        # execution into pre- vs post-handoff, so the escalation claim can be checked on
        # real sessions instead of assumed. Observational and fail-open, attached at the
        # same injection point as the AQUADIF monitor. Opt-in via LOBSTER_ROUTING_TELEMETRY
        # so it costs nothing unless requested.
        self.routing_telemetry = None
        if os.getenv("LOBSTER_ROUTING_TELEMETRY", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }:
            from lobster.core.governance.routing_telemetry import (
                RoutingTelemetryRecorder,
            )

            self.routing_telemetry = RoutingTelemetryRecorder(
                session_dir=getattr(self.data_manager.provenance, "session_dir", None),
                data_manager=self.data_manager,
            )
            self.token_tracker.routing_telemetry = self.routing_telemetry

        # Unsupported-claim detection checks the supervisor's outward claim
        # against the artifact manifest, so "successfully calculated..." with nothing
        # written is recorded rather than passing silently. A DETECTOR, not a gate — it
        # cannot stop the claim reaching the user; enforcement needs a graph edge the
        # single-node graph does not have. Needs handoff manifests (on by default via
        # LOBSTER_HANDOFF_MANIFEST); without them every check is 'undetermined' rather than 'clean'.
        self.claim_verification = None
        if os.getenv("LOBSTER_CLAIM_VERIFICATION", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }:
            from lobster.core.governance.claim_verification import (
                ClaimVerificationRecorder,
            )

            self.claim_verification = ClaimVerificationRecorder(
                session_dir=getattr(self.data_manager.provenance, "session_dir", None),
            )
            # Turn on delegation-return capture: manifests live only in handoff returns.
            self.token_tracker.handoff_returns = []

        if enable_langfuse and os.getenv("LANGFUSE_PUBLIC_KEY"):
            # Lazy import to avoid requiring langchain when langfuse is not used
            from langfuse.langchain import CallbackHandler as LangfuseCallback

            self.callbacks.append(LangfuseCallback())
        if custom_callbacks:
            self.callbacks.extend(custom_callbacks)
            for callback in custom_callbacks:
                if isinstance(callback, TerminalCallbackHandler):
                    callback.provider_in_use = _active_provider

        self.checkpointer = InMemorySaver()
        self.store = InMemoryStore()
        # Initialize graph - pass all callbacks and workspace_path

        # Load workspace agent config for filtering enabled agents (Phase 5)
        agent_config = None
        if self.workspace_path:
            try:
                agent_config = WorkspaceAgentConfig.load(self.workspace_path)
            except (
                Exception
            ):  # nosec B110 # Missing optional workspace preferences use the documented defaults.
                pass  # No config file or invalid - will use all agents

        self._graph_options = dict(
            data_manager=self.data_manager,
            checkpointer=self.checkpointer,
            store=self.store,
            callback_handler=self.callbacks,
            manual_model_params=manual_model_params,
            provider_override=provider_override,
            model_override=model_override,
            workspace_path=self.workspace_path,
            config=agent_config,
            aquadif_monitor=self.aquadif_monitor,
            interactive=self.interactive,
            typed_questions=typed_questions,
        )
        self.graph, self.graph_metadata = create_bioinformatics_graph(
            **self._graph_options,
            **(
                {"inference_context": inference_context, "model_factory": model_factory}
                if inference_context is not None
                else {}
            ),
        )

        # Conversation state
        self.messages: List[BaseMessage] = []
        # Hash of the last <Session context> block sent in this thread; None
        # sends the block with the next question.
        self._session_context_hash: Optional[str] = None
        # The block each question was sent with, by message id, so the session
        # file can restore the question as the model received it.
        self._session_context_by_id: Dict[str, str] = {}
        self.metadata: Dict[str, Any] = {
            "created_at": datetime.now().isoformat(),
            "session_id": self.session_id,
            "workspace": str(self.workspace_path),
        }

    def bind_inference_run(
        self,
        *,
        inference_context: InferenceContext,
        model_factory: BoundModelFactory,
        model_selection: InferenceModelSelection | None = None,
    ) -> None:
        """Rebuild for a new run after prior work drains, even with equal identity.

        No selection inherits the host-resolved context and clears stale initial
        overrides. Explicit selection must match that canonical pair before any
        state mutation or model creation; aliases/policy are resolved by the host.
        The host supplies fresh authorization/accounting closures. Data, history,
        callbacks, store and checkpoint objects are retained; active or interrupted
        graphs cannot be replaced. Construction failure never restores an ambient
        model or makes a consumed binding reusable.
        """
        if not validate_inference_binding(inference_context, model_factory):
            raise InferenceRefused("context")
        provider, model_id = resolve_inference_model(inference_context, model_selection)
        with self._inference_client_lock:
            self._inference_run_consumed = True
            options = {
                **self._graph_options,
                "provider_override": provider,
                "model_override": model_id,
                "manual_model_params": None,
            }
            graph, metadata = create_bioinformatics_graph(
                **options,
                inference_context=inference_context,
                model_factory=model_factory,
            )
            self.graph, self.graph_metadata = graph, metadata
            self._inference_context = inference_context
            self._model_factory = model_factory
            self.provider_override = provider
            self.model_override = model_id
            self._inference_run_consumed = False

    def query(
        self, user_input: str, stream: bool = False, cancel_event=None
    ) -> Dict[str, Any]:
        """Process one query; supplied mode requires a fresh binding per new run."""
        if getattr(self, "_inference_context", None) is None:
            return self._query(user_input, stream, cancel_event)
        with self._inference_client_lock:
            if self._inference_run_consumed:
                raise InferenceRefused("context")
            graph = self.graph
            binding = graph._binding
            with binding.use():
                self._inference_run_consumed = True
                result = self._query(user_input, stream, cancel_event)
        if not stream:
            return result

        def consume():
            # If replacement happened before consumption, this lease refuses.
            try:
                with binding.use():
                    yield from result
            finally:
                result.close()

        return consume()

    def _query(
        self, user_input: str, stream: bool = False, cancel_event=None
    ) -> Dict[str, Any]:
        """
        Process a user query through the agent system.

        Args:
            user_input: User's input text
            stream: Whether to stream the response
            cancel_event: Optional threading.Event — set to cooperatively cancel streaming

        Returns:
            With stream=False, a dictionary: success=True with response on
            completion; success=False with error on failure; or success=False
            with interrupts on pause (no response or error keys). Each interrupt
            contains data and interrupt_id; resume with {interrupt_id: answer}.
            With stream=True, an event generator (see _stream_query). Drain the
            current batch before resuming; a pause emits no complete event.
        """
        # Capture pre-query state so cancellation can cleanly rollback.
        pre_query_msg_count = len(self.messages)

        # Add user message. The copy sent to the model may carry the session
        # context; one id makes both the same message in the thread.
        self.messages.append(HumanMessage(content=user_input, id=str(uuid.uuid4())))

        config = {
            "configurable": {"thread_id": self.session_id},
            "callbacks": self.callbacks,
            "recursion_limit": 1000,  # High limit to support complex multi-agent analyses
        }

        # The thread holds the earlier turns, including the model's own answers
        # and tool results (load_session and reset keep it in step with
        # self.messages); self.messages keeps id-less copies of those answers,
        # so resending it would give the model each answer twice. Only an empty
        # or unreadable thread gets the whole history.
        thread_count = self._thread_message_count(config)
        if thread_count is None:
            # The whole history goes again and its plain questions replace the
            # ones sent with a block, so this question carries it.
            self._session_context_hash = None
            logger.warning(
                "Could not read the conversation thread; sending the whole history"
            )
        turn_messages = [self.messages[-1]] if thread_count else self.messages
        # The date and the workspace data go into the new question, only when
        # they changed, so the system prompt and earlier messages stay as sent.
        # self.messages keeps the question as the user wrote it.
        context = self._new_session_context()
        if context:
            self._session_context_by_id[self.messages[-1].id] = context
            turn_messages = [
                *turn_messages[:-1],
                HumanMessage(
                    content=f"{context}\n\n{user_input}", id=self.messages[-1].id
                ),
            ]
        graph_input = {"messages": turn_messages}

        # Reset per-turn delegation capture so one turn's manifests cannot be
        # credited to the next. Without this, a turn that wrote nothing would inherit
        # the previous turn's artifacts and its fabricated claim would look supported.
        if self.claim_verification is not None and (
            self.token_tracker.handoff_returns is not None
        ):
            self.token_tracker.handoff_returns.clear()
        self.reply_facts.start_turn(user_input)

        if stream:
            return self._stream_query(
                graph_input,
                config,
                cancel_event=cancel_event,
                pre_query_msg_count=pre_query_msg_count,
                pre_query_thread_count=thread_count,
            )

        result = self._run_query(graph_input, config)
        self._verify_response_claims(user_input, result)
        self._flush_routing_telemetry()
        return result

    def _flush_routing_telemetry(self) -> None:
        """Persist routing events after each turn.

        Fail-open, matching every other observability hook here: a telemetry write must never
        affect the response the user receives.
        """
        if self.routing_telemetry is None:
            return
        try:
            self.routing_telemetry.flush()
        except Exception as exc:  # noqa: BLE001 - telemetry never breaks a query
            logger.debug(f"Routing telemetry flush failed: {exc}")

    def _verify_response_claims(self, user_input: str, result: Dict[str, Any]) -> None:
        """Check this turn's response against the artifacts actually written.

        Observational and fail-open: a verification error must never affect the response
        the user receives, so the result dict is annotated at most, never altered.
        """
        if self.claim_verification is None:
            return
        if (
            result.get("success") is not True
            or result.get("interrupts")
            or result.get("error")
            or result.get("cancelled")
        ):
            return
        response = result.get("response")
        if not isinstance(response, str) or not response.strip():
            return
        try:
            check = self.claim_verification.record(
                user_request=user_input,
                response_text=response,
                handoff_returns=list(self.token_tracker.handoff_returns or []),
                tool_sequence=[
                    event.tool_name
                    for event in getattr(self.routing_telemetry, "events", [])
                ],
            )
            self.claim_verification.flush()
            if check is not None:
                # Surfaced for callers that want it (benchmarks, cloud UI). Advisory
                # only — nothing downstream branches on it.
                result["claim_check"] = check.verdict
        except Exception as exc:  # noqa: BLE001 - detection never breaks a query
            logger.debug(f"Claim verification skipped: {exc}")

    @property
    def publication_queue(self):
        if self._publication_queue_unavailable:
            return None
        if self._publication_queue_ref is None:
            pq = getattr(self.data_manager, "publication_queue", None)
            if pq is None:
                self._publication_queue_unavailable = True
                return None
            self._publication_queue_ref = pq
        return self._publication_queue_ref

    def _run_query(self, graph_input: Dict, config: Dict) -> Dict[str, Any]:
        """Run a query and return the complete response."""
        try:
            # Track execution
            start_time = datetime.now()
            events = []
            last_agent = None

            # Execute graph
            for event in self.graph.stream(
                input=graph_input, config=config, stream_mode="updates"
            ):
                events.append(event)

                # Safety net: detect HITL interrupts in non-interactive mode
                if "__interrupt__" in event and not self.interactive:
                    logger.warning(
                        "HITL interrupt fired in non-interactive mode — "
                        "returning error (ask_user should not be available)"
                    )
                    return {
                        "success": False,
                        "error": (
                            "The agent needed user clarification but is running "
                            "in non-interactive (query) mode. Re-run in "
                            "'lobster chat' for interactive sessions, or "
                            "provide more detail in your query."
                        ),
                        "session_id": self.session_id,
                    }

                if event.get("__interrupt__"):
                    return {
                        "success": False,
                        "interrupts": [
                            {
                                "data": getattr(intr, "value", intr),
                                "interrupt_id": getattr(intr, "id", None),
                            }
                            for intr in event["__interrupt__"]
                        ],
                        "session_id": self.session_id,
                    }

                # Track which agent is responding
                if event:
                    for node_name in event.keys():
                        if node_name and node_name != "__end__":
                            last_agent = node_name

            # Extract final response from the last event
            final_response = self._extract_response(events)

            # Update messages with the final response (not the raw events)
            # When reasoning is enabled, final_response is a dict with "combined" key
            # AIMessage.content requires string or list, so extract the combined text
            if final_response:
                if isinstance(final_response, dict):
                    # Use combined text for conversation history (preserves reasoning in response dict)
                    message_content = final_response.get("combined", "")
                else:
                    message_content = final_response
                self.messages.append(AIMessage(content=message_content))

            # Get token usage information
            token_cost = self.token_tracker.get_latest_cost()

            # Auto-save session for continuity (enables multi-turn lobster query)
            session_path = self._save_session_json()

            # Build response dict with structured reasoning support
            # When reasoning is enabled and present, final_response is a dict with:
            #   - "reasoning": extracted thinking/reasoning text
            #   - "text": main response text
            #   - "combined": full concatenated text (for backward compatibility)
            if isinstance(final_response, dict):
                response_data = {
                    "success": True,
                    "response": final_response.get("combined", ""),  # Backward compat
                    "reasoning": final_response.get(
                        "reasoning", ""
                    ),  # Separate reasoning
                    "text": final_response.get("text", ""),  # Separate main text
                    "duration": (datetime.now() - start_time).total_seconds(),
                    "events_count": len(events),
                    "session_id": self.session_id,
                    "session_path": str(session_path) if session_path else None,
                    "has_data": self.data_manager.has_data(),
                    "plots": (
                        self.data_manager.plot_manager.get_latest_plots(5)[0]
                        if self.data_manager.has_data()
                        else []
                    ),
                    "last_agent": last_agent,
                    "token_usage": token_cost,
                }
            else:
                # Simple string response (no reasoning)
                response_data = {
                    "success": True,
                    "response": final_response,
                    "duration": (datetime.now() - start_time).total_seconds(),
                    "events_count": len(events),
                    "session_id": self.session_id,
                    "session_path": str(session_path) if session_path else None,
                    "has_data": self.data_manager.has_data(),
                    "plots": (
                        self.data_manager.plot_manager.get_latest_plots(5)[0]
                        if self.data_manager.has_data()
                        else []
                    ),
                    "last_agent": last_agent,
                    "token_usage": token_cost,
                }
            return response_data

        except Exception as e:
            reraise_inference_refusal(e)
            # Enhanced error information for better debugging
            return {
                "success": False,
                "error": str(e),
                "error_type": type(e).__name__,
                "response": f"I encountered an error: {str(e)}",
                "session_id": self.session_id,
                "hint": "Run with --debug flag for detailed error information",
            }

    def _stream_query(
        self,
        graph_input: Dict,
        config: Dict,
        cancel_event=None,
        pre_query_msg_count: int | None = None,
        pre_query_thread_count: int | None = None,
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Stream query execution with token-by-token text streaming.

        Uses dual stream_mode=["messages", "updates"] with subgraphs=True,
        matching the proven cloud backend pattern (chat_stream.py). This yields
        3-tuples of (namespace, event_type, chunk) that provide true token-level
        streaming from the inner ReAct agent subgraph.

        Yields events in the following format:
        - {"type": "content_delta", "delta": "...", "source": "supervisor"} - Supervisor text (user-visible)
        - {"type": "agent_content", "delta": "...", "source": "<agent>"} - Specialist text (activity lane, not shown by default)
        - {"type": "agent_change", "agent": "...", "status": "working|complete"} - Agent transitions
        - {"type": "interrupt", "data": ..., "interrupt_id": "..."} - Paused for user input
        - {"type": "complete", ...} - Final completion event
        - {"type": "error", ...} - Error events

        Interrupt events have no response or error keys. Drain the current batch
        to collect pending interrupts before resuming with {interrupt_id: answer}.
        A pause ends the batch without a complete event.
        """
        try:
            start_time = datetime.now()
            last_agent = None
            accumulated_text = ""
            last_text_message_id = None
            seen_message_ids: set = set()
            seen_content_hashes: set = set()
            seen_compaction_signatures: set[tuple[str, Any, Any, Any]] = set()
            # True while the supervisor's latest model call ended at the length limit.
            reply_cut_off = False
            was_cancelled = False
            pending_interrupts = {}

            # Active speaker tracks which agent currently owns the
            # narrative.  Updated by handoff tool calls (start) and
            # their ToolMessage responses (end).
            active_speaker = "supervisor"
            pending_handoff_ids: set = set()

            for namespace, event_type, chunk in self.graph.stream(
                graph_input,
                config,
                stream_mode=["messages", "updates"],
                subgraphs=True,
            ):
                # Cooperative cancellation: break before yielding new content.
                if cancel_event and cancel_event.is_set():
                    was_cancelled = True
                    break

                # --- Handle "messages" events: text content streaming ---
                if event_type == "messages":
                    message_chunk, metadata = chunk

                    # Determine message type
                    message_type = type(message_chunk).__name__
                    is_chunk = message_type.endswith("Chunk")
                    message_id = getattr(message_chunk, "id", None)

                    # ToolMessages: check for handoff completion before
                    # filtering.  The ToolMessage whose tool_call_id
                    # matches a pending handoff means the sub-agent
                    # finished and the supervisor is speaking again.
                    if message_type in ("ToolMessage", "ToolMessageChunk"):
                        tc_id = getattr(message_chunk, "tool_call_id", None)
                        if tc_id and tc_id in pending_handoff_ids:
                            active_speaker = "supervisor"
                            pending_handoff_ids.discard(tc_id)
                        continue

                    # Track speaker transitions from handoff tool calls.
                    transition = _detect_speaker_transition(message_chunk)
                    if transition:
                        if transition != "supervisor":
                            # Record tool_call_id so we can detect when
                            # the handoff tool returns (via ToolMessage).
                            for attr in ("tool_calls", "tool_call_chunks"):
                                for tc in getattr(message_chunk, attr, None) or []:
                                    if not isinstance(tc, dict):
                                        continue
                                    name = tc.get("name") or ""
                                    tc_id = tc.get("id")
                                    if name.startswith("handoff_to_") and tc_id:
                                        pending_handoff_ids.add(tc_id)
                        active_speaker = transition

                    # Dedup: skip complete messages we already streamed
                    # as chunks.  LangGraph re-emits the subgraph's final
                    # complete message at the parent graph level.
                    if not is_chunk:
                        if message_id and message_id in seen_message_ids:
                            logger.debug(
                                f"Streaming: dedup skipped complete msg {message_id}"
                            )
                            continue
                        raw = message_chunk.content
                        content_str = raw if isinstance(raw, str) else str(raw)
                        if content_str:
                            h = hashlib.md5(
                                content_str.encode(), usedforsecurity=False
                            ).hexdigest()
                            if h in seen_content_hashes:
                                logger.debug(
                                    "Streaming: dedup skipped content-hash replay"
                                )
                                continue
                            seen_content_hashes.add(h)
                    if is_chunk and message_id:
                        seen_message_ids.add(message_id)

                    # Only process AI messages (AIMessage / AIMessageChunk)
                    if not isinstance(message_chunk, AIMessage):
                        continue

                    node_name = metadata.get("langgraph_node", "")
                    if node_name == "__end__":
                        continue

                    # Resolve source.  Namespace is ground truth
                    # (empty = supervisor, non-empty = sub-agent).
                    # Tool-call tracking gives the specific agent name;
                    # fall back to langgraph_node when no handoff was seen.
                    is_main = _is_main_agent_namespace(namespace)
                    if is_main:
                        source = "supervisor"
                    elif active_speaker != "supervisor":
                        source = active_speaker
                    else:
                        source = node_name or "specialist"

                    # A final reply cut off at the output limit gets a note below.
                    stop_metadata = getattr(message_chunk, "response_metadata", None)
                    if source == "supervisor" and stop_reason_of(stop_metadata):
                        reply_cut_off = stopped_at_length(stop_metadata)

                    # Emit agent change events for specialist agents
                    if source != "supervisor" and source != last_agent:
                        yield {
                            "type": "agent_change",
                            "agent": source,
                            "status": "working",
                            "timestamp": datetime.now().isoformat(),
                        }
                        last_agent = source

                    # Extract text content from message
                    content = message_chunk.content
                    text_fragments: list[str] = []
                    if isinstance(content, str) and content:
                        text_fragments.append(content)
                    elif isinstance(content, list):
                        for block in content:
                            if isinstance(block, dict) and block.get("type") == "text":
                                t = block.get("text", "")
                                if t:
                                    text_fragments.append(t)
                            elif isinstance(block, str) and block:
                                text_fragments.append(block)

                    # Route content into the correct event lane.
                    # Supervisor → content_delta (user-visible, accumulated)
                    # Specialist → agent_content (future UI lanes)
                    for frag in text_fragments:
                        if source == "supervisor":
                            # A new supervisor message (e.g. after a tool
                            # call) starts a new paragraph; fragments of the
                            # same message are joined as-is.
                            if (
                                accumulated_text
                                and message_id
                                and last_text_message_id
                                and message_id != last_text_message_id
                            ):
                                frag = "\n\n" + frag
                            last_text_message_id = message_id
                            accumulated_text += frag
                            yield {
                                "type": "content_delta",
                                "delta": frag,
                                "source": source,
                                "timestamp": datetime.now().isoformat(),
                            }
                        else:
                            yield {
                                "type": "agent_content",
                                "delta": frag,
                                "source": source,
                                "timestamp": datetime.now().isoformat(),
                            }

                    # Register accumulated-text hash for dedup.
                    if is_chunk and accumulated_text:
                        seen_content_hashes.add(
                            hashlib.md5(
                                accumulated_text.encode(),
                                usedforsecurity=False,
                            ).hexdigest()
                        )

                # --- Handle "updates" events: interrupts, compaction, agent transitions ---
                elif event_type == "updates":
                    if isinstance(chunk, dict):
                        # HITL interrupt detection (Phase 2).
                        if "__interrupt__" in chunk:
                            if not self.interactive:
                                logger.warning(
                                    "HITL interrupt fired in non-interactive streaming mode"
                                )
                                yield {
                                    "type": "error",
                                    "error": (
                                        "The agent needed user clarification but is running "
                                        "in non-interactive (query) mode. Re-run in "
                                        "'lobster chat' for interactive sessions, or "
                                        "provide more detail in your query."
                                    ),
                                }
                                return
                            for interrupt_obj in chunk["__interrupt__"]:
                                interrupt_id = getattr(interrupt_obj, "id", None)
                                pending_interrupts[
                                    interrupt_id or id(interrupt_obj)
                                ] = interrupt_obj
                            # Drain the graph so parallel tasks finish checkpointing.
                            # Nested and parent updates can report the same interrupt.
                            continue

                        for node_name, node_update in chunk.items():
                            if isinstance(node_update, dict):
                                compaction = node_update.get("context_compaction")
                                if isinstance(compaction, dict):
                                    before = compaction.get("before_count")
                                    after = compaction.get("after_count")
                                    budget = compaction.get("budget_tokens")
                                    signature = (node_name, before, after, budget)
                                    if signature not in seen_compaction_signatures:
                                        seen_compaction_signatures.add(signature)
                                        yield {
                                            "type": "context_compaction",
                                            "agent": node_name,
                                            "before_count": before,
                                            "after_count": after,
                                            "budget_tokens": budget,
                                            "timestamp": datetime.now().isoformat(),
                                        }
                            if node_name in ("__start__", "__end__"):
                                continue
                            if node_name != last_agent and node_name != "supervisor":
                                if (
                                    node_name.endswith("_expert")
                                    or node_name.endswith("_agent")
                                    or node_name.endswith("_assistant")
                                ):
                                    yield {
                                        "type": "agent_change",
                                        "agent": node_name,
                                        "status": "working",
                                        "timestamp": datetime.now().isoformat(),
                                    }
                                    last_agent = node_name

                else:
                    logger.debug(f"Streaming: unexpected event_type={event_type}")

            # On cancellation: rollback to pre-query state for a clean next turn.
            if was_cancelled:
                if pre_query_msg_count is not None:
                    self._rollback_cancelled_query(
                        config, pre_query_msg_count, pre_query_thread_count
                    )
                return

            if pending_interrupts:
                for intr in pending_interrupts.values():
                    yield {
                        "type": "interrupt",
                        "data": getattr(intr, "value", intr),
                        "interrupt_id": getattr(intr, "id", None),
                    }
                return

            # Check for lingering HITL interrupts that didn't appear in the
            # stream (e.g. the interrupt happened at the very end of a node).
            try:
                state = self.graph.get_state(config)
                if hasattr(state, "tasks") and state.tasks:
                    for task in state.tasks:
                        if hasattr(task, "interrupts") and task.interrupts:
                            for intr in task.interrupts:
                                yield {
                                    "type": "interrupt",
                                    "data": getattr(intr, "value", intr),
                                    "interrupt_id": getattr(intr, "id", None),
                                }
                            return
            except Exception:
                logger.debug("Failed to check lingering interrupts", exc_info=True)

            # Mark last agent as complete
            if last_agent:
                yield {
                    "type": "agent_change",
                    "agent": last_agent,
                    "status": "complete",
                    "timestamp": datetime.now().isoformat(),
                }

            if reply_cut_off:
                note = truncation_note()
                accumulated_text += note
                yield {
                    "type": "content_delta",
                    "delta": note,
                    "source": "supervisor",
                    "timestamp": datetime.now().isoformat(),
                }

            correction = self.reply_facts.correction(accumulated_text)
            if correction:
                accumulated_text += correction
                yield {
                    "type": "content_delta",
                    "delta": correction,
                    "source": "supervisor",
                    "timestamp": datetime.now().isoformat(),
                }

            # Persist assistant response for multi-turn context (parity with _run_query).
            # Without this, streaming chat mode loses conversation history.
            if accumulated_text:
                self.messages.append(AIMessage(content=accumulated_text))
                self._save_session_json()

            # Final completion event with metadata
            token_cost = self.token_tracker.get_latest_cost()
            yield {
                "type": "complete",
                "duration": (datetime.now() - start_time).total_seconds(),
                "session_id": self.session_id,
                "token_usage": token_cost,
                "last_agent": last_agent,
                "response": accumulated_text,
            }

        except Exception as e:
            reraise_inference_refusal(e)
            is_rate_limit = (
                "RateLimitError" in type(e).__name__ or "rate limit" in str(e).lower()
            )
            yield {
                "type": "error",
                "error": str(e),
                "error_type": type(e).__name__,
                "is_rate_limit": is_rate_limit,
                "session_id": self.session_id,
                "timestamp": datetime.now().isoformat(),
            }

    def resume_from_interrupt(
        self, response, stream: bool = True, cancel_event=None
    ) -> Generator[Dict[str, Any], None, None]:
        """Resume graph execution after an HITL interrupt.

        Args:
            response: Answers keyed by interrupt ID: {interrupt_id: answer}.
                A primitive response is also accepted.
            stream: Whether to stream the resumed execution.
            cancel_event: Optional threading.Event for cooperative cancellation.

        Yields:
            With stream=True, events as in _stream_query. Drain the current batch
            before resuming again; a pause emits no complete event.
            With stream=False, exactly one result dictionary as in query(),
            which may complete, fail, or pause again with interrupts and no
            response or error keys.
        """
        from langgraph.types import Command

        config = {
            "configurable": {"thread_id": self.session_id},
            "callbacks": self.callbacks,
            "recursion_limit": 1000,
        }
        stream_input = Command(resume=response)
        if stream:
            yield from self._stream_query(
                stream_input,
                config,
                cancel_event=cancel_event,
                pre_query_msg_count=len(self.messages),
                pre_query_thread_count=self._thread_message_count(config),
            )
        else:
            yield self._run_query(stream_input, config)

    def _new_session_context(self) -> Optional[str]:
        """The <Session context> block when it differs from the last one sent."""
        from lobster.agents.supervisor import build_session_context

        try:
            block = build_session_context(self.data_manager)
        except Exception:
            logger.debug("Could not build the session context", exc_info=True)
            return None
        digest = _context_digest(block)
        if digest == self._session_context_hash:
            return None
        self._session_context_hash = digest
        return block

    def _thread_message_count(self, config: Dict) -> Optional[int]:
        """How many messages the graph thread holds; None when it cannot be read."""
        try:
            return len(self.graph.get_state(config).values.get("messages") or [])
        except Exception:
            logger.debug("Could not read the thread state", exc_info=True)
            return None

    def _replace_thread_messages(self, messages: List[BaseMessage]) -> None:
        """Make the graph thread of this session hold exactly *messages*."""
        self.graph.update_state(
            {"configurable": {"thread_id": self.session_id}},
            {"messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), *messages]},
        )

    def _rollback_cancelled_query(
        self,
        config: Dict,
        pre_query_msg_count: int,
        pre_query_thread_count: int | None = None,
    ) -> None:
        """Roll back to pre-query state after user cancellation.

        Args:
            config: LangGraph config with thread_id.
            pre_query_msg_count: len(self.messages) BEFORE the query's
                HumanMessage was appended (captured at query() entry).
            pre_query_thread_count: messages in the graph thread before the
                query; the thread also holds tool calls and results, so it is
                cut at its own count. None leaves the thread as it is.
        """
        try:
            # 1. Roll back in-memory messages to pre-query state. The rolled-back
            # question may have carried the session context, so send it again.
            self.messages = self.messages[:pre_query_msg_count]
            self._session_context_hash = None

            # 2. Roll back graph state. The cancelled turn's writes can still be
            # pending rather than checkpointed, and removing one of those by id
            # fails, so put the earlier messages back whole.
            if pre_query_thread_count is not None:
                state = self.graph.get_state(config)
                graph_msgs = state.values.get("messages") or []
                if len(graph_msgs) > pre_query_thread_count:
                    self._replace_thread_messages(graph_msgs[:pre_query_thread_count])

            self._save_session_json()
        except Exception:
            logger.debug("Failed to rollback after cancel", exc_info=True)

    def _extract_response(self, events: List[Dict]) -> str | Dict[str, str]:
        """Extract the final response from events, expecting supervisor responses.

        Returns:
            When reasoning is enabled and present: Dict with reasoning/text/combined
            Otherwise: Simple string with response text
        """
        if not events:
            return "No response generated."

        # Process events in reverse chronological order to find the last supervisor response
        for event in reversed(events):
            # Check for supervisor key first
            if "supervisor" not in event:
                # Log any unexpected keys
                unexpected_keys = [key for key in event.keys() if key != "supervisor"]
                if unexpected_keys:
                    logger.warning(
                        f"Unexpected event keys found (expected 'supervisor'): {unexpected_keys}"
                    )
                continue

            supervisor_data = event["supervisor"]
            if (
                not isinstance(supervisor_data, dict)
                or "messages" not in supervisor_data
            ):
                continue

            messages = supervisor_data["messages"]
            if not isinstance(messages, list):
                continue

            # Find the last AIMessage in the supervisor's messages
            for msg in reversed(messages):
                if (
                    isinstance(msg, AIMessage)
                    and hasattr(msg, "content")
                    and msg.content
                ):
                    content = self._extract_content_from_message(msg)
                    if content:
                        if stopped_at_length(getattr(msg, "response_metadata", None)):
                            content = _with_truncation_note(content)
                        text = (
                            content.get("text", "")
                            if isinstance(content, dict)
                            else content
                        )
                        return _with_note(content, self.reply_facts.correction(text))

        return "No response generated."

    def _extract_content_from_message(self, message: AIMessage) -> str | Dict[str, str]:
        """
        Extract text content from AIMessage using LangChain's normalized content_blocks.

        This method follows the DeepAgents pattern: leverage LangChain's abstraction
        layer to handle provider-specific formats uniformly. LangChain normalizes all
        provider outputs (Anthropic, Gemini, Bedrock, Ollama) into standardized blocks.

        Architecture:
            Raw Provider Output → LangChain AIMessage → content_blocks → Extraction
                ↓                      ↓                    ↓              ↓
            Different             Normalizes          Uniform        Simple
            Formats              Internally          Interface      Parsing

        Supported providers:
            - Anthropic: [{"type": "reasoning_content", ...}] → {"type": "reasoning"}
            - Gemini: [{"type": "thinking", ...}] → {"type": "reasoning"}
            - Bedrock: [{"type": "text", ...}] → {"type": "text"}
            - Ollama: String content → [{"type": "text"}]

        Args:
            message: LangChain AIMessage object with normalized content_blocks

        Returns:
            When reasoning is enabled and reasoning blocks present:
                Dict with {"reasoning": str, "text": str, "combined": str}
            Otherwise:
                Simple string with extracted text

        See:
            - DeepAgents execution.py:430-453 for pattern reference
            - https://github.com/deepagents/deepagents
        """
        # Try LangChain's content_blocks first (preferred method)
        if hasattr(message, "content_blocks"):
            try:
                return self._extract_from_content_blocks(message.content_blocks)
            except Exception as e:
                logger.warning(
                    f"Failed to extract from content_blocks: {e}, falling back to manual parsing"
                )

        # Fallback to legacy manual parsing for backward compatibility
        return self._extract_from_raw_content(message.content)

    def _extract_from_content_blocks(self, content_blocks) -> str | Dict[str, str]:
        """
        Extract text from LangChain's normalized content_blocks.

        This is the primary extraction method that works uniformly across all providers.
        LangChain normalizes provider-specific formats into standard block types:

        Standard block types:
            - {"type": "text", "text": "..."} - Main content
            - {"type": "reasoning", "reasoning": "..."} - Thinking/reasoning
            - {"type": "tool_call", "id": "...", "name": "...", "args": {...}} - Tool calls

        Args:
            content_blocks: List of normalized content block dictionaries

        Returns:
            When reasoning is enabled and reasoning blocks present:
                Dict with {"reasoning": str, "text": str, "combined": str}
                - "reasoning": extracted thinking text with [Thinking: ...] prefix
                - "text": main response text
                - "combined": full concatenated text (for backward compat)
            Otherwise:
                Simple string with extracted text

        Example:
            >>> blocks = [
            ...     {"type": "reasoning", "reasoning": "Let me analyze..."},
            ...     {"type": "text", "text": "Here's my response"}
            ... ]
            >>> result = self._extract_from_content_blocks(blocks)
            >>> # When reasoning enabled, returns dict:
            >>> # {"reasoning": "[Thinking: ...]", "text": "...", "combined": "..."}
        """
        text_parts = []
        reasoning_parts = []

        for block in content_blocks:
            if not isinstance(block, dict):
                logger.debug(f"Skipping non-dict content block: {type(block)}")
                continue

            block_type = block.get("type")

            # Text content (all providers)
            if block_type == "text":
                text = block.get("text", "")
                if text:
                    text_parts.append(text)

            # Reasoning/thinking (normalized by LangChain from provider-specific formats)
            elif block_type == "reasoning":
                if self.enable_reasoning:
                    reasoning = block.get("reasoning", "")
                    if reasoning:
                        reasoning_parts.append(f"[Thinking: {reasoning}]")

            # Tool calls - skip (handled separately by LangGraph)
            elif block_type in ("tool_call", "tool_call_chunk"):
                continue

            # Unknown block type - log for debugging
            elif block_type:
                logger.debug(
                    f"Unknown content block type '{block_type}' with keys: {list(block.keys())}"
                )

        # Return structured response when reasoning is enabled, allowing CLI to display separately
        if self.enable_reasoning and reasoning_parts:
            return {
                "reasoning": "\n\n".join(reasoning_parts).strip(),
                "text": "\n\n".join(text_parts).strip() if text_parts else "",
                "combined": "\n\n".join(reasoning_parts + text_parts).strip(),
            }

        # Combine parts for non-reasoning mode (backward compatible)
        result_parts = []
        if text_parts:
            result_parts.extend(text_parts)

        return "\n\n".join(result_parts).strip() if result_parts else ""

    def _extract_from_raw_content(self, content) -> str:
        """
        Legacy fallback: Extract text from raw content (manual parsing).

        This method handles edge cases where content_blocks is unavailable or fails.
        It manually parses provider-specific formats, which is less maintainable but
        provides backward compatibility.

        Supports:
            - String content (simple case)
            - List of dicts (Anthropic/Gemini raw format)
            - Mixed list (Gemini: [dict, string, dict])

        Args:
            content: Raw message content (str or list)

        Returns:
            Extracted text string

        Note:
            This is the fallback path. The preferred path is content_blocks extraction.
        """
        # Simple string content
        if isinstance(content, str):
            return content.strip()

        # List of content blocks (manual parsing)
        if isinstance(content, list):
            text_parts = []
            reasoning_parts = []

            for block in content:
                # Dict-based blocks
                if isinstance(block, dict):
                    block_type = block.get("type", "")

                    # Anthropic/Bedrock text blocks
                    if block_type == "text" and "text" in block:
                        text_parts.append(block["text"])

                    # Anthropic reasoning blocks (nested format)
                    elif block_type == "reasoning_content" and self.enable_reasoning:
                        if "reasoning_content" in block and isinstance(
                            block["reasoning_content"], dict
                        ):
                            reasoning_text = block["reasoning_content"].get("text", "")
                            if reasoning_text:
                                reasoning_parts.append(f"[Thinking: {reasoning_text}]")

                    # Gemini thinking blocks (direct format)
                    elif block_type == "thinking" and self.enable_reasoning:
                        thinking_text = block.get("thinking", "")
                        if thinking_text:
                            reasoning_parts.append(f"[Thinking: {thinking_text}]")

                    # Unknown block type
                    elif block_type:
                        logger.debug(
                            f"Unknown raw content block type '{block_type}' with keys: {list(block.keys())}"
                        )

                # Bare string (Gemini format)
                elif isinstance(block, str) and block.strip():
                    text_parts.append(block.strip())

            # Combine parts
            result_parts = []
            if reasoning_parts and self.enable_reasoning:
                result_parts.extend(reasoning_parts)
            if text_parts:
                result_parts.extend(text_parts)

            if result_parts:
                return "\n\n".join(result_parts).strip()
            return ""  # Reasoning/tool/media blocks are not a public text answer.

        # Ultimate fallback
        return str(content).strip() if content else ""

    def _extract_event_content(self, node_output: Dict) -> Optional[str]:
        """Extract displayable content from a node output."""
        if not isinstance(node_output, dict):
            return None

        # Check for messages - only return content from AI messages
        if "messages" in node_output and node_output["messages"]:
            # Look for the last AI message in this event
            for msg in reversed(node_output["messages"]):
                if (
                    isinstance(msg, AIMessage)
                    and hasattr(msg, "content")
                    and msg.content
                ):
                    extracted = self._extract_content_from_message(msg)
                    # Handle structured response (dict) when reasoning is enabled
                    if isinstance(extracted, dict):
                        return extracted.get("combined", "")
                    return extracted

        # Check for other relevant fields
        for key in ["analysis_results", "next", "data_context"]:
            if key in node_output and node_output[key]:
                return f"{key}: {node_output[key]}"

        return None

    def _extract_streaming_content_with_reasoning(
        self, node_output: Dict, node_name: str
    ) -> Optional[Dict[str, str]]:
        """
        Extract content from streaming event, separating reasoning from text.

        This method is specifically designed for streaming mode, where we want to
        emit reasoning and text as separate events for the frontend to render
        distinctly (e.g., reasoning in a collapsible panel).

        Args:
            node_output: The node output dictionary from graph streaming
            node_name: Name of the current agent/node for context

        Returns:
            Dict with optional keys:
                - "reasoning": Extracted thinking/reasoning text (without [Thinking: ] prefix)
                - "text": Main response text
            Returns None if no extractable content found.

        Note:
            Unlike _extract_content_from_message which returns combined text with
            [Thinking: ] markers, this method returns raw reasoning content to let
            the frontend handle presentation.
        """
        if not isinstance(node_output, dict):
            return None

        # Check for messages - extract from AI messages
        if "messages" in node_output and node_output["messages"]:
            for msg in reversed(node_output["messages"]):
                if (
                    isinstance(msg, AIMessage)
                    and hasattr(msg, "content")
                    and msg.content
                ):
                    return self._extract_reasoning_and_text_from_message(msg)

        return None

    def _extract_reasoning_and_text_from_message(
        self, message: AIMessage
    ) -> Optional[Dict[str, str]]:
        """
        Extract reasoning and text separately from an AIMessage.

        Uses LangChain's content_blocks for uniform handling across providers.
        Unlike _extract_from_content_blocks which combines content, this method
        keeps reasoning and text separate for streaming events.

        Args:
            message: LangChain AIMessage with content_blocks

        Returns:
            Dict with "reasoning" and/or "text" keys, or None if empty
        """
        reasoning_parts = []
        text_parts = []

        # Try content_blocks first (preferred - normalized by LangChain)
        if hasattr(message, "content_blocks"):
            try:
                for block in message.content_blocks:
                    if not isinstance(block, dict):
                        continue

                    block_type = block.get("type")

                    if block_type == "text":
                        text = block.get("text", "")
                        if text:
                            text_parts.append(text)

                    elif block_type == "reasoning" and self.enable_reasoning:
                        reasoning = block.get("reasoning", "")
                        if reasoning:
                            # Return raw reasoning without [Thinking: ] wrapper
                            reasoning_parts.append(reasoning)

            except Exception as e:
                logger.debug(f"Failed to extract from content_blocks: {e}")

        # Fallback to raw content parsing
        if not reasoning_parts and not text_parts:
            content = message.content

            if isinstance(content, str):
                text_parts.append(content)

            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict):
                        block_type = block.get("type", "")

                        if block_type == "text" and "text" in block:
                            text_parts.append(block["text"])

                        elif (
                            block_type == "reasoning_content" and self.enable_reasoning
                        ):
                            # Anthropic nested format
                            if "reasoning_content" in block:
                                reasoning_text = block["reasoning_content"].get(
                                    "text", ""
                                )
                                if reasoning_text:
                                    reasoning_parts.append(reasoning_text)

                        elif block_type == "thinking" and self.enable_reasoning:
                            # Gemini format
                            thinking_text = block.get("thinking", "")
                            if thinking_text:
                                reasoning_parts.append(thinking_text)

                    elif isinstance(block, str) and block.strip():
                        text_parts.append(block.strip())

        # Build result dict
        result = {}
        if reasoning_parts:
            result["reasoning"] = "\n\n".join(reasoning_parts).strip()
        if text_parts:
            result["text"] = "\n\n".join(text_parts).strip()

        return result if result else None

    # Enhanced file operations
    def detect_file_type(self, file_path: Path) -> Dict[str, Any]:
        """
        Detect file type with comprehensive format identification.

        Args:
            file_path: Path to the file

        Returns:
            Dictionary with file type information
        """
        import mimetypes

        # File extension mapping for bioinformatics and common formats
        extension_map = {
            # Bioinformatics data formats
            ".h5ad": {
                "category": "bioinformatics",
                "type": "single_cell_data",
                "description": "Single-cell RNA-seq data (H5AD format)",
                "binary": True,
            },
            ".h5mu": {
                "category": "bioinformatics",
                "type": "multimodal_data",
                "description": "Multi-modal omics data (H5MU format)",
                "binary": True,
            },
            ".loom": {
                "category": "bioinformatics",
                "type": "genomics_data",
                "description": "Genomics data (Loom format)",
                "binary": True,
            },
            ".h5": {
                "category": "bioinformatics",
                "type": "hdf5_data",
                "description": "HDF5 data file",
                "binary": True,
            },
            ".mtx": {
                "category": "bioinformatics",
                "type": "matrix_data",
                "description": "Matrix Market sparse matrix",
                "binary": False,
            },
            ".mex": {
                "category": "bioinformatics",
                "type": "matrix_data",
                "description": "Matrix Exchange format",
                "binary": False,
            },
            # Tabular data formats
            ".csv": {
                "category": "tabular",
                "type": "delimited_data",
                "description": "Comma-separated values",
                "binary": False,
            },
            ".tsv": {
                "category": "tabular",
                "type": "delimited_data",
                "description": "Tab-separated values",
                "binary": False,
            },
            ".txt": {
                "category": "tabular",
                "type": "delimited_data",
                "description": "Plain text data",
                "binary": False,
            },
            ".xlsx": {
                "category": "tabular",
                "type": "spreadsheet_data",
                "description": "Excel spreadsheet",
                "binary": True,
            },
            ".xls": {
                "category": "tabular",
                "type": "spreadsheet_data",
                "description": "Excel spreadsheet (legacy)",
                "binary": True,
            },
            # Configuration and metadata
            ".json": {
                "category": "metadata",
                "type": "structured_data",
                "description": "JSON metadata",
                "binary": False,
            },
            ".yaml": {
                "category": "metadata",
                "type": "structured_data",
                "description": "YAML configuration",
                "binary": False,
            },
            ".yml": {
                "category": "metadata",
                "type": "structured_data",
                "description": "YAML configuration",
                "binary": False,
            },
            ".xml": {
                "category": "metadata",
                "type": "structured_data",
                "description": "XML data",
                "binary": False,
            },
            # Code and scripts
            ".py": {
                "category": "code",
                "type": "python_script",
                "description": "Python script",
                "binary": False,
            },
            ".r": {
                "category": "code",
                "type": "r_script",
                "description": "R script",
                "binary": False,
            },
            ".sh": {
                "category": "code",
                "type": "shell_script",
                "description": "Shell script",
                "binary": False,
            },
            ".bash": {
                "category": "code",
                "type": "shell_script",
                "description": "Bash script",
                "binary": False,
            },
            # Documentation
            ".md": {
                "category": "documentation",
                "type": "markdown",
                "description": "Markdown document",
                "binary": False,
            },
            ".rst": {
                "category": "documentation",
                "type": "restructured_text",
                "description": "reStructuredText document",
                "binary": False,
            },
            # Archives
            ".gz": {
                "category": "archive",
                "type": "compressed",
                "description": "Gzip compressed file",
                "binary": True,
            },
            ".zip": {
                "category": "archive",
                "type": "compressed",
                "description": "ZIP archive",
                "binary": True,
            },
            ".tar": {
                "category": "archive",
                "type": "compressed",
                "description": "TAR archive",
                "binary": True,
            },
        }

        ext = file_path.suffix.lower()

        # Handle compound extensions like .csv.gz
        if file_path.name.endswith(".gz"):
            # Check the extension before .gz
            name_without_gz = file_path.name[:-3]  # Remove .gz
            inner_ext = Path(name_without_gz).suffix.lower()
            if inner_ext in extension_map:
                info = extension_map[inner_ext].copy()
                info["compressed"] = True
                info["description"] += " (gzip compressed)"
                return info
            ext = ".gz"

        # Direct extension match
        if ext in extension_map:
            return extension_map[ext].copy()

        # Fallback to MIME type detection
        mime_type, _ = mimetypes.guess_type(str(file_path))
        if mime_type:
            if mime_type.startswith("text/"):
                return {
                    "category": "text",
                    "type": "plain_text",
                    "description": f"Text file ({mime_type})",
                    "binary": False,
                }
            elif mime_type.startswith("image/"):
                return {
                    "category": "image",
                    "type": "image_file",
                    "description": f"Image file ({mime_type})",
                    "binary": True,
                }

        # Unknown file type
        return {
            "category": "unknown",
            "type": "unknown",
            "description": f"Unknown file type ({ext or 'no extension'})",
            "binary": True,  # Assume binary for safety
        }

    def locate_file(self, filename: str) -> Dict[str, Any]:
        """
        Locate file with comprehensive search and validation.

        Args:
            filename: Filename or path to search for

        Returns:
            Dictionary with file location and metadata
        """
        file_path = Path(filename)

        # If it's an absolute path, check directly
        if file_path.is_absolute():
            if file_path.exists():
                if file_path.is_file():
                    file_info = self.detect_file_type(file_path)
                    return {
                        "found": True,
                        "path": file_path,
                        "relative_to_workspace": (
                            file_path.relative_to(self.workspace_path)
                            if file_path.is_relative_to(self.workspace_path)
                            else None
                        ),
                        "size_bytes": file_path.stat().st_size,
                        "modified": datetime.fromtimestamp(file_path.stat().st_mtime),
                        "readable": os.access(file_path, os.R_OK),
                        **file_info,
                    }
                else:
                    return {
                        "found": False,
                        "error": f"Path exists but is not a file: {file_path}",
                    }
            else:
                return {"found": False, "error": f"File not found: {file_path}"}

        # For relative paths, search in workspace directories
        search_paths = [
            self.workspace_path / filename,
            self.workspace_path / "data" / filename,
            self.data_manager.data_dir / filename,
            self.data_manager.workspace_path / "plots" / filename,
            self.data_manager.exports_dir / filename,
            self.data_manager.cache_dir / filename,
            Path.cwd() / filename,  # Current working directory
        ]

        # Remove duplicates while preserving order
        unique_search_paths = []
        seen = set()
        for path in search_paths:
            resolved = path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                unique_search_paths.append(path)

        for search_path in unique_search_paths:
            if search_path.exists() and search_path.is_file():
                try:
                    file_info = self.detect_file_type(search_path)
                    return {
                        "found": True,
                        "path": search_path.resolve(),
                        "relative_to_workspace": (
                            search_path.relative_to(self.workspace_path)
                            if search_path.is_relative_to(self.workspace_path)
                            else None
                        ),
                        "size_bytes": search_path.stat().st_size,
                        "modified": datetime.fromtimestamp(search_path.stat().st_mtime),
                        "readable": os.access(search_path, os.R_OK),
                        "searched_paths": [str(p) for p in unique_search_paths],
                        **file_info,
                    }
                except (OSError, PermissionError):
                    continue

        return {
            "found": False,
            "error": f"File '{filename}' not found in any search location",
            "searched_paths": [str(p) for p in unique_search_paths],
        }

    def load_data_file(self, filename: str) -> Dict[str, Any]:
        """
        Smart data loading into DataManagerV2 based on file type.

        Args:
            filename: File to load

        Returns:
            Dictionary with loading results and metadata
        """
        # First, locate the file
        file_info = self.locate_file(filename)

        if not file_info["found"]:
            return {
                "success": False,
                "error": file_info["error"],
                "searched_paths": file_info.get("searched_paths", []),
            }

        file_path = file_info["path"]
        file_type = file_info["type"]

        # Check if file is readable
        if not file_info.get("readable", True):
            return {
                "success": False,
                "error": f"Permission denied: Cannot read {file_path}",
            }

        # Generate modality name from filename
        modality_name = file_path.stem  # Filename without extension

        try:
            # Check if this modality already exists
            if modality_name in self.data_manager.list_modalities():
                # Generate unique name
                counter = 1
                original_name = modality_name
                while modality_name in self.data_manager.list_modalities():
                    modality_name = f"{original_name}_{counter}"
                    counter += 1

            # Load based on file type
            if file_type in [
                "single_cell_data",
                "multimodal_data",
                "genomics_data",
                "hdf5_data",
            ]:
                # Use DataManager's load_modality method for bioinformatics formats
                # Try to auto-detect if it's single-cell or bulk based on file
                adapter_name = "transcriptomics_single_cell"  # Default assumption

                adata = self.data_manager.load_modality(
                    name=modality_name,
                    source=str(file_path),
                    adapter=adapter_name,
                    validate=False,  # Skip validation for now to be more permissive
                )

                return {
                    "success": True,
                    "modality_name": modality_name,
                    "file_path": str(file_path),
                    "file_type": file_info["description"],
                    "data_shape": (adata.n_obs, adata.n_vars),
                    "size_bytes": file_info["size_bytes"],
                    "message": f"Data loaded successfully as modality '{modality_name}'",
                }

            elif file_type in ["delimited_data", "spreadsheet_data"]:
                # For tabular data, load as DataFrame and convert using transcriptomics adapter
                try:
                    if file_path.suffix.lower() in [".csv"]:
                        import pandas as pd

                        df = pd.read_csv(file_path)
                    elif file_path.suffix.lower() in [".tsv", ".txt"]:
                        import pandas as pd

                        df = pd.read_csv(file_path, sep="\t")
                    elif file_path.suffix.lower() in [".xlsx", ".xls"]:
                        import pandas as pd

                        df = pd.read_excel(file_path)
                    else:
                        return {
                            "success": False,
                            "error": f"Unsupported tabular format: {file_path.suffix}",
                        }

                    # Use transcriptomics adapter for tabular data (genes x samples or samples x genes)
                    adapter_name = (
                        "transcriptomics_bulk"  # Bulk is more generic for tabular data
                    )

                    adata = self.data_manager.load_modality(
                        name=modality_name,
                        source=df,
                        adapter=adapter_name,
                        validate=False,  # Skip validation to be more permissive
                    )

                    return {
                        "success": True,
                        "modality_name": modality_name,
                        "file_path": str(file_path),
                        "file_type": file_info["description"],
                        "data_shape": (adata.n_obs, adata.n_vars),
                        "size_bytes": file_info["size_bytes"],
                        "message": f"Tabular data loaded successfully as modality '{modality_name}'",
                    }

                except Exception as e:
                    return {
                        "success": False,
                        "error": f"Failed to load tabular data: {str(e)}",
                    }

            else:
                return {
                    "success": False,
                    "error": f"File type '{file_info['description']}' is not a supported data format for loading into workspace",
                    "suggestion": "Use '/read' for text files or ensure file is in a supported bioinformatics format (.h5ad, .csv, .tsv, etc.)",
                }

        except Exception as e:
            return {
                "success": False,
                "error": f"Failed to load file: {str(e)}",
                "file_path": str(file_path),
                "file_type": file_info["description"],
            }

    def load_quantification_directory(
        self, directory_path: str, tool_type: str
    ) -> Dict[str, Any]:
        """
        Load Kallisto or Salmon quantification files from a directory.

        This method merges per-sample quantification files, creates a proper AnnData
        object with correct orientation (samples × genes), and stores it in the
        DataManagerV2 system.

        Args:
            directory_path: Path to directory containing per-sample subdirectories
                          with quantification files (abundance.tsv for Kallisto,
                          quant.sf for Salmon)
            tool_type: Quantification tool type ('kallisto' or 'salmon')

        Returns:
            Dictionary with loading results:
                - success: bool
                - modality_name: str (if successful)
                - file_path: str
                - data_shape: tuple (if successful)
                - message: str
                - error: str (if failed)
        """
        try:
            # Convert to Path object
            dir_path = Path(directory_path)

            # Validate directory exists
            if not dir_path.exists():
                return {
                    "success": False,
                    "error": f"Directory not found: {directory_path}",
                }

            if not dir_path.is_dir():
                return {
                    "success": False,
                    "error": f"Path is not a directory: {directory_path}",
                }

            # Generate modality name from directory name
            modality_name = dir_path.name
            if modality_name in self.data_manager.list_modalities():
                # Generate unique name
                counter = 1
                original_name = modality_name
                while modality_name in self.data_manager.list_modalities():
                    modality_name = f"{original_name}_{counter}"
                    counter += 1

            # Step 1: Merge quantification files using BulkRNASeqService
            from lobster.services.analysis.bulk_rnaseq_service import BulkRNASeqService

            bulk_service = BulkRNASeqService()

            logger.info(
                f"Merging {tool_type} quantification files from: {directory_path}"
            )

            df, metadata = bulk_service.load_from_quantification_files(
                quantification_dir=dir_path,
                tool=tool_type,
            )

            logger.info(
                f"Successfully merged {metadata['n_samples']} samples × {metadata['n_genes']} genes"
            )

            # Step 2: Create AnnData using TranscriptomicsAdapter
            from lobster.core.adapters.transcriptomics_adapter import (
                TranscriptomicsAdapter,
            )

            adapter = TranscriptomicsAdapter(data_type="bulk")
            adata = adapter.from_quantification_dataframe(
                df=df,
                data_type="bulk_rnaseq",
                metadata=metadata,
            )

            logger.info(
                f"Created AnnData: {adata.n_obs} samples × {adata.n_vars} genes"
            )

            # Step 3: Store in DataManagerV2
            self.data_manager.modalities[modality_name] = adata

            # Add quantification metadata to AnnData.uns
            adata.uns["quantification_metadata"] = {
                "tool": tool_type,
                "n_samples": metadata["n_samples"],
                "n_genes": metadata["n_genes"],
                "source_directory": str(directory_path),
                "data_type": "bulk_rnaseq",
            }

            # Step 4: Log operation for provenance
            self.data_manager.log_tool_usage(
                tool_name="load_quantification_directory",
                parameters={
                    "directory_path": str(directory_path),
                    "tool_type": tool_type,
                },
                description=f"Loaded {tool_type} quantification files from {directory_path}",
            )

            # Return formatted result
            return {
                "success": True,
                "modality_name": modality_name,
                "file_path": str(directory_path),
                "tool_type": tool_type,
                "data_shape": (adata.n_obs, adata.n_vars),
                "n_samples": metadata["n_samples"],
                "n_genes": metadata["n_genes"],
                "message": f"{tool_type.title()} quantification files loaded successfully as modality '{modality_name}'",
            }

        except Exception as e:
            logger.error(f"Failed to load quantification directory: {e}")
            return {
                "success": False,
                "error": f"Failed to load {tool_type} quantification files: {str(e)}",
                "directory_path": str(directory_path),
                "tool_type": tool_type,
            }

    def extract_and_load_archive(self, filename: str) -> Dict[str, Any]:
        """
        Extract and load local TAR/ZIP archive intelligently.

        Uses shared archive_utils for:
        - Secure extraction (path traversal protection)
        - Content type detection
        - Format-specific loading strategies

        Args:
            filename: Path to archive file (TAR, TAR.GZ, ZIP)

        Returns:
            Dictionary with loading results and metadata
        """
        # 1. Locate archive
        file_info = self.locate_file(filename)
        if not file_info["found"]:
            return {"success": False, "error": file_info["error"]}

        archive_path = file_info["path"]

        # 2. Inspect manifest (fast, no extraction)
        inspector = ArchiveInspector()
        manifest = inspector.inspect_manifest(archive_path)
        content_type = inspector.detect_content_type_from_manifest(manifest)

        logger.info(
            f"Archive inspection: {manifest['file_count']} files, "
            f"detected as {content_type.value}"
        )

        # 3. Extract safely with security checks
        extractor = ArchiveExtractor()
        try:
            extract_dir = extractor.extract_to_temp(
                archive_path=archive_path, prefix=f"lobster_local_{archive_path.stem}_"
            )

            # 4. Route based on detected content type
            if content_type == ArchiveContentType.KALLISTO_QUANT:
                result = self.load_quantification_directory(
                    str(extract_dir), "kallisto"
                )

            elif content_type == ArchiveContentType.SALMON_QUANT:
                result = self.load_quantification_directory(str(extract_dir), "salmon")

            elif content_type == ArchiveContentType.GEO_RAW:
                result = self._load_geo_raw_directory(extract_dir, archive_path.stem)

            elif content_type == ArchiveContentType.TEN_X_MTX:
                result = self._load_10x_from_directory(extract_dir, archive_path.stem)

            elif content_type == ArchiveContentType.GENERIC_EXPRESSION:
                result = self._load_generic_expression_from_directory(
                    extract_dir, archive_path.stem
                )

            else:
                result = {
                    "success": False,
                    "error": f"Unknown archive content type: {content_type.value}",
                    "manifest": manifest,
                    "suggestion": "Extract manually and load files individually",
                }

            return result

        finally:
            # Cleanup temporary extraction directory
            extractor.cleanup()

    def _load_geo_raw_directory(
        self, directory: Path, modality_base: str
    ) -> Dict[str, Any]:
        """Load GEO RAW files (GSM*.txt.gz) from extracted directory."""
        from lobster.services.data_management.concatenation_service import (
            ConcatenationService,
        )

        # Find GEO sample files
        geo_files = []
        for file_path in directory.rglob("GSM*"):
            if file_path.is_file() and any(
                ext in file_path.name for ext in [".txt", ".txt.gz", ".cel", ".CEL"]
            ):
                geo_files.append(file_path)

        if not geo_files:
            return {
                "success": False,
                "error": "No GEO sample files (GSM*.txt*) found in archive",
            }

        logger.info(f"Found {len(geo_files)} GEO sample files")

        try:
            # Use ConcatenationService for merging
            concat_service = ConcatenationService()
            merged_adata, stats = concat_service.concatenate_samples(
                file_paths=[str(f) for f in geo_files],
                axis="obs",  # Samples as observations
            )

            modality_name = f"{modality_base}_merged"
            self.data_manager.modalities[modality_name] = merged_adata

            self.data_manager.log_tool_usage(
                tool_name="load_geo_raw_archive",
                parameters={"n_samples": len(geo_files)},
                description=f"Loaded {len(geo_files)} GEO samples from {modality_base}",
            )

            return {
                "success": True,
                "modality_name": modality_name,
                "n_samples": len(geo_files),
                "data_shape": (merged_adata.n_obs, merged_adata.n_vars),
                "message": f"Successfully loaded {len(geo_files)} GEO RAW samples",
            }

        except Exception as e:
            return {
                "success": False,
                "error": f"Failed to merge GEO RAW files: {str(e)}",
            }

    def _load_10x_from_directory(
        self, directory: Path, modality_base: str
    ) -> Dict[str, Any]:
        """
        Load 10X Genomics MEX format from extracted directory.

        Uses two-tier loading strategy:
        1. Tier 1 (Primary): Scanpy's read_10x_mtx() - fast, standard approach
        2. Tier 2 (Fallback): Manual parsing with scipy/gzip - robust for nested/compressed archives

        Handles nested structures like:
            PDAC_TISSUE_1/
            └── filtered_feature_bc_matrix/
                ├── matrix.mtx.gz
                ├── features.tsv.gz
                └── barcodes.tsv.gz

        Args:
            directory: Extracted archive directory containing 10X data
            modality_base: Base name for modality (e.g., "GSM4710689_PDAC_TISSUE_1")

        Returns:
            Dictionary with success status, modality name, and data shape
        """
        try:
            import anndata
            import scanpy as sc

            # Find 10X matrix file (may be nested)
            mtx_dirs = list(directory.rglob("matrix.mtx*"))
            if not mtx_dirs:
                return {"success": False, "error": "No matrix.mtx file found"}

            # Use first valid 10X directory
            mtx_dir = mtx_dirs[0].parent
            logger.info(f"Loading 10X data from {mtx_dir}")

            # === TIER 1: Try scanpy first (fast, standard) ===
            loading_method = "scanpy"
            try:
                logger.info("Tier 1: Attempting scanpy loading...")
                adata = sc.read_10x_mtx(
                    mtx_dir,
                    var_names="gene_symbols",  # Use gene symbols as primary
                    make_unique=True,  # Handle duplicate gene names
                )

                # Validate scanpy result
                if adata.n_obs > 0 and adata.n_vars > 0:
                    logger.info(
                        f"✓ Scanpy loaded successfully: {adata.n_obs:,} cells × {adata.n_vars:,} genes"
                    )
                else:
                    raise ValueError(
                        f"Scanpy returned invalid shape: {adata.n_obs} obs × {adata.n_vars} vars"
                    )

            except Exception as scanpy_error:
                logger.warning(f"Scanpy loading failed: {scanpy_error}")
                logger.info("Tier 2: Falling back to manual parsing...")

                # === TIER 2: Manual parsing fallback (robust) ===
                loading_method = "manual_parsing"
                df = self._manual_parse_10x(directory, modality_base)

                if df is None or df.shape[0] == 0 or df.shape[1] == 0:
                    return {
                        "success": False,
                        "error": "Both scanpy and manual parsing failed to load 10X data",
                        "scanpy_error": str(scanpy_error),
                    }

                # Convert DataFrame to AnnData
                adata = anndata.AnnData(df)
                logger.info(
                    f"✓ Manual parsing loaded successfully: {adata.n_obs:,} cells × {adata.n_vars:,} genes"
                )

            # === Final validation ===
            if adata.n_obs == 0 or adata.n_vars == 0:
                return {
                    "success": False,
                    "error": f"Invalid data shape after loading: {adata.n_obs} obs × {adata.n_vars} vars (empty dataset)",
                }

            # Store modality
            modality_name = f"{modality_base}_10x"
            self.data_manager.modalities[modality_name] = adata

            # Log provenance
            self.data_manager.log_tool_usage(
                tool_name="load_10x_archive",
                parameters={
                    "source_dir": str(mtx_dir),
                    "loading_method": loading_method,
                },
                description=f"Loaded 10X Genomics data from {modality_base} using {loading_method}",
            )

            return {
                "success": True,
                "modality_name": modality_name,
                "data_shape": (adata.n_obs, adata.n_vars),
                "loading_method": loading_method,
                "message": f"Successfully loaded 10X Genomics data ({loading_method})",
            }

        except Exception as e:
            logger.error(f"Failed to load 10X data: {e}", exc_info=True)
            return {
                "success": False,
                "error": f"Failed to load 10X data: {str(e)}",
            }

    def _manual_parse_10x(
        self, directory: Path, sample_id: str
    ) -> Optional["pd.DataFrame"]:
        """
        Manually parse 10X Genomics MEX format with robust handling of nested structures.

        This method provides a fallback when scanpy's read_10x_mtx() fails. It handles:
        - Nested directory structures (e.g., SAMPLE/filtered_feature_bc_matrix/)
        - Compressed .gz files (matrix.mtx.gz, features.tsv.gz, barcodes.tsv.gz)
        - Missing or incomplete metadata files
        - Gene ID vs gene symbol handling

        Based on the working implementation from geo_parser.parse_10x_data().

        Args:
            directory: Root directory containing 10X data (may have nested structure)
            sample_id: Sample identifier for cell ID prefixing

        Returns:
            pandas DataFrame with cells as rows and genes as columns, or None if parsing fails
        """
        import gzip

        import numpy as np
        import pandas as pd

        try:
            logger.info(f"Manual parsing 10X data from {directory}")

            # === STEP 1: Recursively discover 10X files ===
            matrix_file = None
            barcodes_file = None
            features_file = None

            logger.debug("Searching for 10X files...")
            for file_path in directory.rglob("*"):
                if file_path.is_file():
                    name_lower = file_path.name.lower()

                    if "matrix.mtx" in name_lower:
                        matrix_file = file_path
                        logger.debug(f"Found matrix file: {file_path}")
                    elif "barcode" in name_lower or "barcodes" in name_lower:
                        barcodes_file = file_path
                        logger.debug(f"Found barcodes file: {file_path}")
                    elif "feature" in name_lower or "genes" in name_lower:
                        features_file = file_path
                        logger.debug(f"Found features file: {file_path}")

            # Validate required files found
            if not matrix_file:
                logger.error("Matrix file (matrix.mtx*) not found")
                return None

            logger.info(
                f"Files discovered: matrix={matrix_file.name}, "
                f"barcodes={barcodes_file.name if barcodes_file else 'None'}, "
                f"features={features_file.name if features_file else 'None'}"
            )

            # === STEP 2: Load sparse matrix ===
            logger.info("Loading sparse matrix...")
            import scipy.io as sio

            try:
                if matrix_file.name.endswith(".gz"):
                    with gzip.open(matrix_file, "rt") as f:
                        matrix = sio.mmread(f)
                else:
                    matrix = sio.mmread(matrix_file)

                # Convert to dense array
                if hasattr(matrix, "todense"):
                    matrix_dense = np.array(matrix.todense())
                else:
                    matrix_dense = np.array(matrix)

                # Transpose: 10X format is genes × cells, we want cells × genes
                matrix_dense = matrix_dense.T

                logger.info(
                    f"Matrix loaded: {matrix_dense.shape[0]:,} cells × {matrix_dense.shape[1]:,} genes (before validation)"
                )

            except Exception as e:
                logger.error(f"Failed to load matrix file: {e}")
                return None

            # === STEP 3: Load cell barcodes ===
            cell_ids = []
            if barcodes_file and barcodes_file.exists():
                logger.info("Loading cell barcodes...")
                try:
                    if barcodes_file.name.endswith(".gz"):
                        with gzip.open(barcodes_file, "rt") as f:
                            cell_ids = [line.strip() for line in f if line.strip()]
                    else:
                        with open(barcodes_file, "r") as f:
                            cell_ids = [line.strip() for line in f if line.strip()]

                    # Add sample prefix to cell IDs for multi-sample tracking
                    cell_ids = [f"{sample_id}_{cell_id}" for cell_id in cell_ids]

                    logger.info(f"Loaded {len(cell_ids):,} cell barcodes")

                except Exception as e:
                    logger.warning(
                        f"Failed to load barcodes: {e}, will generate generic IDs"
                    )

            # Validate or generate cell IDs
            if len(cell_ids) != matrix_dense.shape[0]:
                logger.warning(
                    f"Cell ID count mismatch: {len(cell_ids)} barcodes vs {matrix_dense.shape[0]} matrix rows. "
                    "Generating generic cell IDs."
                )
                cell_ids = [
                    f"{sample_id}_cell_{i}" for i in range(matrix_dense.shape[0])
                ]

            # === STEP 4: Load gene features ===
            gene_ids = []
            gene_names = []

            if features_file and features_file.exists():
                logger.info("Loading gene features...")
                try:
                    if features_file.name.endswith(".gz"):
                        with gzip.open(features_file, "rt") as f:
                            lines = f.readlines()
                    else:
                        with open(features_file, "r") as f:
                            lines = f.readlines()

                    # Parse TSV format: each line is "gene_id\tgene_name\tfeature_type"
                    for line in lines:
                        parts = line.strip().split("\t")
                        if len(parts) >= 2:
                            gene_ids.append(parts[0])
                            gene_names.append(parts[1])  # Use gene symbol (column 2)
                        elif len(parts) == 1:
                            # Only gene ID available
                            gene_ids.append(parts[0])
                            gene_names.append(parts[0])

                    logger.info(f"Loaded {len(gene_names):,} gene features")

                except Exception as e:
                    logger.warning(
                        f"Failed to load features: {e}, will generate generic gene IDs"
                    )

            # Validate or generate gene names
            if len(gene_names) != matrix_dense.shape[1]:
                logger.warning(
                    f"Gene name count mismatch: {len(gene_names)} features vs {matrix_dense.shape[1]} matrix columns. "
                    "Generating generic gene IDs."
                )
                gene_names = [f"Gene_{i}" for i in range(matrix_dense.shape[1])]

            # === STEP 5: Create DataFrame ===
            logger.info(
                f"Creating DataFrame: {len(cell_ids):,} cells × {len(gene_names):,} genes"
            )

            df = pd.DataFrame(
                matrix_dense,
                index=pd.Index(cell_ids, name="cell_id"),
                columns=pd.Index(gene_names, name="gene_name"),
            )

            # Make gene names unique if duplicates exist
            if df.columns.duplicated().any():
                logger.warning("Duplicate gene names detected, making unique...")
                df.columns = pd.Index(
                    [
                        f"{name}_{i}" if df.columns.tolist().count(name) > 1 else name
                        for i, name in enumerate(df.columns)
                    ],
                    name="gene_name",
                )

            logger.info(
                f"✓ Manual parsing complete: {df.shape[0]:,} cells × {df.shape[1]:,} genes"
            )

            return df

        except Exception as e:
            logger.error(f"Manual 10X parsing failed: {e}", exc_info=True)
            return None

    def _load_generic_expression_from_directory(
        self, directory: Path, modality_base: str
    ) -> Dict[str, Any]:
        """Load generic expression matrix from extracted directory."""
        # Find largest file (likely the main expression matrix)
        expression_files = []
        for file_path in directory.rglob("*"):
            if file_path.is_file() and any(
                ext in file_path.suffix for ext in [".csv", ".tsv", ".txt", ".h5ad"]
            ):
                if file_path.stat().st_size > 100000:  # > 100KB
                    expression_files.append(file_path)

        if not expression_files:
            return {"success": False, "error": "No expression files found"}

        # Sort by size, try largest first
        expression_files.sort(key=lambda x: x.stat().st_size, reverse=True)

        for file_path in expression_files[:3]:  # Try top 3
            try:
                logger.info(f"Attempting to load {file_path.name}")

                # Try loading as standard data file
                load_result = self.load_data_file(str(file_path))
                if load_result["success"]:
                    return load_result

            except Exception as e:
                logger.warning(f"Failed to load {file_path.name}: {e}")
                continue

        return {
            "success": False,
            "error": "Could not parse any expression files from archive",
        }

    def inspect_archive(self, filename: str) -> Dict[str, Any]:
        """
        Inspect archive without loading - enables selective loading workflow.

        This method detects nested archives (e.g., 10X samples in GEO RAW.tar)
        and caches the extraction for selective loading by pattern/condition.

        Args:
            filename: Archive file to inspect

        Returns:
            Dictionary with inspection results:
            - success: bool
            - type: "nested_archive" or "regular_archive"
            - nested_info: NestedArchiveInfo (if nested)
            - cache_id: str (if nested, for subsequent loading)
            - content_type: ArchiveContentType (if regular)
            - manifest: Dict (if regular)
            - error: str (if failed)
        """
        try:
            # 1. Locate archive file
            file_info = self.locate_file(filename)
            if not file_info["found"]:
                return {"success": False, "error": file_info["error"]}

            archive_path = file_info["path"]

            # 2. Fast manifest inspection (no extraction yet)
            inspector = ArchiveInspector()
            manifest = inspector.inspect_manifest(archive_path)

            # 3. Check for nested archives
            nested_info = inspector.detect_nested_archives(manifest, str(archive_path))

            if nested_info:
                # This is a nested archive - extract and cache for selective loading
                logger.info(
                    f"Detected nested archive with {nested_info.total_count} samples"
                )

                # Check if extraction cache is available (premium feature)
                ExtractionCacheManager = _get_extraction_cache_manager()
                if ExtractionCacheManager is None:
                    return {
                        "success": False,
                        "type": "nested_archive",
                        "nested_info": nested_info,
                        "error": "Nested archive caching requires premium features. "
                        "Use extract_and_load_archive() to load entire archive instead.",
                        "message": f"Detected nested archive with {nested_info.total_count} samples (caching unavailable)",
                    }

                extractor = ArchiveExtractor()
                extract_dir = extractor.extract_to_temp(
                    archive_path, prefix=f"lobster_nested_{archive_path.stem}_"
                )

                # Cache extraction for selective loading
                cache_manager = ExtractionCacheManager(self.workspace_path)
                cache_id = cache_manager.cache_extraction(
                    archive_path, extract_dir, nested_info
                )

                # Cleanup temporary extractor (cache manager took ownership)
                extractor.temp_dirs.clear()

                return {
                    "success": True,
                    "type": "nested_archive",
                    "nested_info": nested_info,
                    "cache_id": cache_id,
                    "message": f"Inspected nested archive: {nested_info.total_count} samples",
                }

            else:
                # Regular archive - can auto-load as before
                content_type = inspector.detect_content_type_from_manifest(manifest)
                return {
                    "success": True,
                    "type": "regular_archive",
                    "content_type": content_type.value,
                    "manifest": manifest,
                    "message": f"Detected {content_type.value} archive",
                }

        except Exception as e:
            logger.error(f"Failed to inspect archive: {e}")
            return {
                "success": False,
                "error": f"Archive inspection failed: {str(e)}",
            }

    @staticmethod
    def _clean_archive_name(file_path: Path) -> str:
        """
        Remove compound archive extensions from filename.

        Handles: .tar.gz, .tar.bz2, .tgz, .tar

        Args:
            file_path: Path to archive file

        Returns:
            Clean filename without archive extensions

        Example:
            GSM4710689_PDAC_TISSUE_1.tar.gz -> GSM4710689_PDAC_TISSUE_1
        """
        filename = file_path.name

        # Strip compound extensions in order of specificity
        for ext in [".tar.gz", ".tar.bz2", ".tgz", ".tar"]:
            if filename.endswith(ext):
                return filename[: -len(ext)]

        # Fallback to stem for other extensions
        return file_path.stem

    def load_from_cache(
        self,
        cache_id: str,
        pattern: str,
        limit: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Load specific samples from cached extraction by pattern.

        Args:
            cache_id: Cached extraction identifier
            pattern: GSM ID, condition name, or glob pattern
            limit: Maximum samples to load (None = no limit)

        Returns:
            Dictionary with loading results:
            - success: bool
            - loaded_count: int
            - modalities: List[str] (loaded modality names)
            - failed: List[str] (failed files)
            - message: str
            - error: str (if failed)
        """
        # Check if extraction cache is available (premium feature)
        ExtractionCacheManager = _get_extraction_cache_manager()
        if ExtractionCacheManager is None:
            return {
                "success": False,
                "error": "Cache loading requires premium features. "
                "Use extract_and_load_archive() to load entire archive instead.",
            }

        try:
            # 1. Get matching files from cache
            cache_manager = ExtractionCacheManager(self.workspace_path)
            matching_files = cache_manager.load_from_cache(cache_id, pattern, limit)

            if not matching_files:
                return {
                    "success": False,
                    "error": f"No files matched pattern '{pattern}'",
                    "suggestion": "Try /archive list to see available samples",
                }

            logger.info(f"Loading {len(matching_files)} samples matching '{pattern}'")

            # 2. Load each matching nested archive
            results = []
            failed = []

            for nested_archive in matching_files:
                try:
                    # Clean archive name (removes .tar.gz, .tar.bz2, etc.)
                    clean_name = self._clean_archive_name(nested_archive)

                    # Extract nested archive
                    extractor = ArchiveExtractor()
                    nested_extract = extractor.extract_to_temp(
                        nested_archive, prefix=f"lobster_sample_{clean_name}_"
                    )

                    # Detect content type and load appropriately
                    content_detector = ContentDetector()
                    content_type = content_detector.detect_content_type(nested_extract)

                    result = None
                    if content_type == ArchiveContentType.TEN_X_MTX:
                        result = self._load_10x_from_directory(
                            nested_extract, clean_name
                        )
                    elif content_type == ArchiveContentType.KALLISTO_QUANT:
                        result = self.load_quantification_directory(
                            str(nested_extract), "kallisto"
                        )
                    elif content_type == ArchiveContentType.SALMON_QUANT:
                        result = self.load_quantification_directory(
                            str(nested_extract), "salmon"
                        )
                    elif content_type == ArchiveContentType.GENERIC_EXPRESSION:
                        result = self._load_generic_expression_from_directory(
                            nested_extract, clean_name
                        )
                    else:
                        logger.warning(
                            f"Unknown content type in {nested_archive.name}: {content_type}"
                        )
                        failed.append(nested_archive.name)

                    if result and result.get("success"):
                        results.append(result)
                    else:
                        failed.append(nested_archive.name)

                    # Cleanup temp extraction
                    extractor.cleanup()

                except Exception as e:
                    logger.error(f"Failed to load {nested_archive.name}: {e}")
                    failed.append(nested_archive.name)

            # 3. Return summary
            loaded_modalities = [r["modality_name"] for r in results]

            # 4. Auto-concatenate if multiple samples loaded
            merged_modality = None
            if len(results) > 1:
                try:
                    from lobster.services.data_management.concatenation_service import (
                        ConcatenationService,
                    )

                    concat_service = ConcatenationService(self.data_manager)

                    # Generate merged modality name from pattern
                    # Extract base pattern (e.g., "TISSUE" from "PDAC_TISSUE" or "TISSUE")
                    pattern_parts = pattern.split("_")
                    # Use last part if multiple underscores (e.g., "TISSUE" from "PDAC_TISSUE")
                    pattern_base = (
                        pattern_parts[-1] if len(pattern_parts) > 1 else pattern
                    )
                    merged_modality = f"{cache_id}_{pattern_base}_merged"

                    logger.info(
                        f"Auto-concatenating {len(results)} samples into '{merged_modality}'"
                    )

                    # Concatenate using existing service
                    merged_adata, stats, ir = (
                        concat_service.concatenate_from_modalities(
                            modality_names=loaded_modalities,
                            output_name=merged_modality,
                            batch_key="sample_id",
                            use_intersecting_genes_only=True,
                        )
                    )

                    # Store merged result
                    self.data_manager.modalities[merged_modality] = merged_adata

                    # Log provenance for notebook export
                    self.data_manager.log_tool_usage(
                        tool_name="auto_concatenate_nested_archives",
                        parameters={
                            "pattern": pattern,
                            "n_samples": len(results),
                            "cache_id": cache_id,
                        },
                        description=f"Auto-concatenated {len(results)} samples matching '{pattern}'",
                        ir=ir,
                    )

                    logger.info(
                        f"✓ Merged {len(results)} samples: {merged_adata.n_obs} obs × {merged_adata.n_vars} vars"
                    )

                except Exception as e:
                    logger.warning(
                        f"Auto-concatenation failed: {e}, returning individual samples"
                    )
                    # Continue with individual samples if concatenation fails
                    merged_modality = None

            # Return summary with merged modality if available
            result_dict = {
                "success": len(results) > 0,
                "loaded_count": len(results),
                "modalities": loaded_modalities,
                "failed": failed,
            }

            if merged_modality:
                result_dict["merged_modality"] = merged_modality
                result_dict["message"] = (
                    f"Loaded and merged {len(results)} samples into '{merged_modality}'"
                )
            else:
                result_dict["message"] = (
                    f"Loaded {len(results)} of {len(matching_files)} samples matching '{pattern}'"
                )

            # Auto-save loaded modalities to workspace (consistent with GEO dataset behavior)
            try:
                saved_items = self.data_manager.auto_save_state()
                from lobster.core.runtime.data_manager import AUTOSAVE_NOT_SAVED_PREFIX

                not_saved = [
                    item
                    for item in (saved_items if isinstance(saved_items, list) else [])
                    if isinstance(item, str)
                    and item.startswith(AUTOSAVE_NOT_SAVED_PREFIX)
                ]
                if not_saved:  # some modalities were not saved: never "Auto-saved"
                    logger.warning("Auto-save incomplete: %s", not_saved[0])
                else:
                    logger.info(
                        f"Auto-saved {len(results)} loaded modalities to workspace"
                    )
            except Exception as e:
                logger.warning(f"Failed to auto-save modalities: {e}")

            return result_dict

        except Exception as e:
            logger.error(f"Failed to load from cache: {e}")
            return {
                "success": False,
                "error": f"Failed to load samples: {str(e)}",
            }

    # Workspace operations
    def list_workspace_files(self, pattern: str = "*") -> List[Dict[str, Any]]:
        """List files in the workspace."""
        files = []
        for path in self.workspace_path.glob(pattern):
            if path.is_file():
                files.append(
                    {
                        "name": path.name,
                        "path": str(path),
                        "size": path.stat().st_size,
                        "modified": datetime.fromtimestamp(
                            path.stat().st_mtime
                        ).isoformat(),
                    }
                )
        return files

    def read_file(self, filename: str) -> Optional[str]:
        """
        Read a file from the workspace or absolute path.

        Args:
            filename: Either a relative filename (searched in workspace) or absolute path

        Returns:
            File content as string, or None if not found
        """
        file_path = Path(filename)

        # If it's an absolute path, try to read directly
        if file_path.is_absolute():
            if file_path.exists() and file_path.is_file():
                try:
                    return file_path.read_text()
                except Exception as e:
                    return f"Error reading file {file_path}: {e}"
            else:
                return f"File not found: {file_path}"

        # For relative paths, search in workspace and data directories
        search_paths = [
            self.workspace_path / filename,
            self.data_manager.data_dir / filename,
            self.data_manager.workspace_path / "plots" / filename,
            self.data_manager.exports_dir / filename,
            self.data_manager.cache_dir / filename,
        ]

        for search_path in search_paths:
            if search_path.exists() and search_path.is_file():
                try:
                    return search_path.read_text()
                except Exception as e:
                    return f"Error reading file: {e}"

        return f"File not found in workspace: {filename}"

    def write_file(self, filename: str, content: str) -> bool:
        """Write a file to the workspace (never into the managed figure folder)."""
        try:
            from lobster.core.figures.paths import assert_not_managed

            file_path = self.workspace_path / filename
            assert_not_managed(self.workspace_path, file_path)  # raises -> False
            file_path.write_text(content)
            return True
        except Exception:
            return False

    # State management
    def get_conversation_history(self) -> List[Dict[str, str]]:
        """Get formatted conversation history."""
        history = []
        for msg in self.messages:
            if isinstance(msg, HumanMessage):
                role = "user"
            elif isinstance(msg, AIMessage):
                role = "assistant"
            else:
                role = "system"

            entry = {
                "role": role,
                "content": msg.content if hasattr(msg, "content") else str(msg),
            }
            context = self._session_context_by_id.get(getattr(msg, "id", None))
            if role == "user" and context:
                entry["session_context"] = context
            history.append(entry)
        return history

    def _check_redis_health(self) -> Dict[str, Any]:
        """
        Check Redis connection health for rate limiting.

        Returns:
            Dictionary with Redis status, metrics, and availability info
        """
        try:
            from lobster.tools.rate_limiter import get_redis_client

            client = get_redis_client()

            if client is None:
                return {
                    "status": "unavailable",
                    "message": "Redis connection failed - rate limiting disabled",
                    "critical": True,
                }

            try:
                # Get Redis server info
                info = client.info("stats")
                memory_info = client.info("memory")

                return {
                    "status": "healthy",
                    "connected": True,
                    "total_commands": info.get("total_commands_processed", 0),
                    "connected_clients": info.get("connected_clients", 0),
                    "uptime_seconds": info.get("uptime_in_seconds", 0),
                    "used_memory_human": memory_info.get(
                        "used_memory_human", "unknown"
                    ),
                    "critical": False,
                }
            except Exception as e:
                return {
                    "status": "error",
                    "message": f"Redis health check failed: {str(e)}",
                    "connected": False,
                    "critical": True,
                }

        except ImportError:
            return {
                "status": "not_configured",
                "message": "Redis rate limiter not imported",
                "critical": False,
            }
        except Exception as e:
            return {
                "status": "error",
                "message": f"Unexpected error checking Redis: {str(e)}",
                "critical": True,
            }

    def get_status(self) -> Dict[str, Any]:
        """Get current client status."""
        return {
            "session_id": self.session_id,
            "message_count": len(self.messages),
            "has_data": self.data_manager.has_data(),
            "data_summary": (
                self.data_manager.get_data_summary()
                if self.data_manager.has_data()
                else None
            ),
            "workspace": str(self.workspace_path),
            "reasoning_enabled": self.enable_reasoning,
            "callbacks_count": len(self.callbacks),
            "redis_health": self._check_redis_health(),
            "token_usage": self.get_token_usage(),
        }

    def get_agents_info(self) -> Dict[str, Any]:
        """Get information about available agents for this session.

        Returns metadata about the agent graph including:
        - All available agents (filtered by subscription tier)
        - Which agents are supervisor-accessible
        - Agent hierarchy (parent/child relationships)
        - Which agents were excluded due to tier

        Returns:
            Dictionary with agent metadata, serializable to JSON
        """
        if hasattr(self, "graph_metadata") and self.graph_metadata:
            return self.graph_metadata.to_dict()
        else:
            # Fallback: return basic info from registry
            from lobster.config.agent_registry import get_worker_agents

            agents = get_worker_agents()
            return {
                "subscription_tier": "unknown",
                "available_agents": [
                    {
                        "name": cfg.name,
                        "display_name": cfg.display_name,
                        "description": cfg.description,
                        "is_supervisor_accessible": cfg.supervisor_accessible
                        is not False,
                    }
                    for cfg in agents.values()
                ],
                "supervisor_accessible_agents": [],
                "filtered_out_agents": [],
                "agent_count": len(agents),
            }

    def get_token_usage(self) -> Dict[str, Any]:
        """
        Get comprehensive token usage and cost information for this session.

        Returns:
            Dictionary with session totals, per-agent breakdown, and invocation log
        """
        return self.token_tracker.get_usage_summary()

    def switch_model(self, model_name: str) -> None:
        """Rebuild the agent graph so the next turn uses ``model_name``.

        The conversation, data, store and checkpointer stay. If the graph cannot
        be built, the running graph and model stay and the error is raised.
        """
        if getattr(self, "_inference_context", None) is not None:
            raise InferenceRefused("context")
        self._rebuild_graph(
            provider_override=self.provider_override, model_override=model_name
        )
        self.model_override = model_name

    def _rebuild_graph(self, **changes: Any) -> None:
        """Build the graph from this client's options with ``changes``.

        Data, store, checkpointer, callbacks and the AQUADIF monitor carry over.
        Nothing changes unless the new graph is built.
        """
        options = {**self._graph_options, **changes}
        self.graph, self.graph_metadata = create_bioinformatics_graph(**options)
        self._graph_options = options

    def switch_provider(self, provider_name: str) -> Dict[str, Any]:
        """
        Switch LLM provider at runtime and recreate the agent graph.

        Args:
            provider_name: Provider to switch to ("bedrock", "anthropic", "ollama", "gemini")

        Returns:
            Dictionary with success status and message
        """
        if getattr(self, "_inference_context", None) is not None:
            raise InferenceRefused("context")
        from lobster.config.constants import VALID_PROVIDERS
        from lobster.config.llm_factory import LLMFactory

        try:
            # Validate provider
            if provider_name not in VALID_PROVIDERS:
                return {
                    "success": False,
                    "error": f"Invalid provider '{provider_name}'. Valid options: {', '.join(VALID_PROVIDERS)}",
                }

            # Check if provider is configured
            available_providers = LLMFactory.get_available_providers()
            if provider_name not in available_providers:
                return {
                    "success": False,
                    "error": f"Provider '{provider_name}' is not configured. Available: {', '.join(available_providers)}",
                    "hint": "Run 'lobster init' to configure providers",
                }

            # Store old provider for rollback
            old_provider = self.provider_override

            # Update provider override
            self.provider_override = provider_name

            # Load config for agent filtering
            agent_config = None
            if self.workspace_path:
                try:
                    agent_config = WorkspaceAgentConfig.load(self.workspace_path)
                except (
                    Exception
                ):  # nosec B110 # Missing optional workspace preferences use the documented defaults.
                    pass

            # Recreate graph with new provider. The previous model and manual
            # parameters belong to the previous provider.
            try:
                self._rebuild_graph(
                    provider_override=provider_name,
                    model_override=None,
                    manual_model_params=None,
                    config=agent_config,
                )
                self.model_override = None

                logger.info(f"Successfully switched to provider: {provider_name}")
                return {
                    "success": True,
                    "provider": provider_name,
                    "message": f"Switched to {provider_name} provider",
                }
            except Exception as e:
                # The running graph was never replaced; only the override goes back.
                self.provider_override = old_provider
                return {
                    "success": False,
                    "error": f"Failed to switch provider: {str(e)}",
                    "provider": old_provider,
                }

        except Exception as e:
            logger.error(f"Provider switch failed: {e}")
            return {
                "success": False,
                "error": f"Unexpected error: {str(e)}",
            }

    def _begin_catalog_run(self) -> None:
        """Attach the workspace catalog and start this session's run; never raises."""
        try:
            from lobster.core.catalog.factory import begin_session_run

            catalog = begin_session_run(
                self.data_manager,
                self.workspace_path,
                self.session_id,
                self.workspace_path / ".lobster" / "sessions" / self.session_id,
            )
        except Exception:
            logger.debug("Catalog: session run not started", exc_info=True)
            return
        try:
            from lobster.core.catalog.null import NullCatalog

            if not isinstance(catalog, NullCatalog):
                # Each tool call that saves or loads a recorded file: a child run.
                from lobster.core.catalog.steps import CatalogStepCallback

                if not any(isinstance(c, CatalogStepCallback) for c in self.callbacks):
                    self.callbacks.append(
                        CatalogStepCallback(lambda: self.data_manager.catalog)
                    )
        except Exception:
            logger.debug("Catalog: tool calls will not be recorded", exc_info=True)

    def reset(self):
        """Reset the conversation state; the model no longer sees earlier turns."""
        self.messages = []
        self._session_context_hash = None
        self._session_context_by_id = {}
        try:
            self._replace_thread_messages([])
        except Exception as exc:
            logger.warning(f"Could not clear the conversation thread: {exc}")
        self.metadata["reset_at"] = datetime.now().isoformat()

    def load_publication_list(
        self,
        file_path: str,
        priority: int = 5,
        schema_type: str = "general",
        extraction_level: str = "methods",
    ) -> Dict[str, Any]:
        """
        Load .ris publication list and create queue entries.

        Args:
            file_path: Path to .ris file
            priority: Processing priority (1-10, default: 5)
            schema_type: Schema type for validation (default: "general")
            extraction_level: Target extraction depth (default: "methods")

        Returns:
            Dict with added_count, entry_ids, skipped_count, and errors

        Raises:
            FileNotFoundError: If file does not exist
            ValueError: If file is not .ris format
            ImportError: If publication queue feature is not available
        """
        if self.publication_queue is None:
            raise ImportError(
                "Publication queue feature is not available. "
                "This is a premium feature not included in the open-source distribution."
            )

        try:
            from lobster.core.ris_parser import RISParser
        except ImportError:
            raise ImportError(
                "RIS parser not available. "
                "This is a premium feature not included in the open-source distribution."
            )

        file_path_obj = Path(file_path)

        # Validate file exists
        if not file_path_obj.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        # Validate file extension
        if file_path_obj.suffix.lower() not in [".ris", ".txt"]:
            raise ValueError(
                f"File must have .ris or .txt extension, got {file_path_obj.suffix}"
            )

        # Parse RIS file
        parser = RISParser()
        try:
            entries = parser.parse_file(file_path_obj, encoding="utf-8")
        except Exception as e:
            logger.error(f"Failed to parse RIS file: {e}")
            return {
                "added_count": 0,
                "entry_ids": [],
                "skipped_count": 0,
                "duplicate_count": 0,
                "errors": [str(e)],
            }

        # Phase 1: Deduplicate entries within the file (by entry_id)
        # RIS files often contain duplicate entries from reference managers
        seen_entry_ids: set = set()
        unique_entries = []
        file_duplicates = 0

        for entry in entries:
            if entry.entry_id in seen_entry_ids:
                file_duplicates += 1
                logger.debug(f"Skipping duplicate entry in file: {entry.entry_id}")
            else:
                seen_entry_ids.add(entry.entry_id)
                unique_entries.append(entry)

        if file_duplicates > 0:
            logger.info(
                f"Deduplicated {file_duplicates} duplicate entries within RIS file"
            )

        # Phase 2: Check for entries already in queue
        existing_ids = {e.entry_id for e in self.publication_queue.list_entries()}
        queue_duplicates = 0
        entries_to_add = []

        for entry in unique_entries:
            if entry.entry_id in existing_ids:
                queue_duplicates += 1
                logger.debug(f"Entry already in queue: {entry.entry_id}")
            else:
                entries_to_add.append(entry)

        if queue_duplicates > 0:
            logger.info(f"Skipped {queue_duplicates} entries already in queue")

        # Phase 3: Add unique entries to queue
        added_ids = []
        failed_entries = []

        for entry in entries_to_add:
            try:
                # Override priority, schema_type, extraction_level if provided
                if priority != 5:
                    entry.priority = priority
                if schema_type != "general":
                    entry.schema_type = schema_type
                if extraction_level != "methods":
                    try:
                        from lobster.core.schemas.publication_queue import (
                            ExtractionLevel,
                        )

                        entry.extraction_level = ExtractionLevel(
                            extraction_level.lower()
                        )
                    except ImportError:
                        logger.warning("ExtractionLevel not available, using default")

                entry_id = self.publication_queue.add_entry(entry)
                added_ids.append(entry_id)
            except Exception as e:
                # Only log actual failures (not duplicates - those are pre-filtered)
                failed_entries.append(str(e))
                logger.warning(f"Failed to add entry to queue: {e}")

        # Get parser statistics
        stats = parser.get_statistics()
        total_duplicates = file_duplicates + queue_duplicates

        result = {
            "added_count": len(added_ids),
            "entry_ids": added_ids,
            "skipped_count": stats.get("skipped", 0),
            "duplicate_count": total_duplicates,
            "file_duplicates": file_duplicates,
            "queue_duplicates": queue_duplicates,
            "errors": stats.get("errors", []) + failed_entries,
        }

        # Build informative log message
        log_parts = [f"Loaded {result['added_count']} publications from {file_path}"]
        if total_duplicates > 0:
            log_parts.append(f"deduplicated {total_duplicates}")
        if stats.get("skipped", 0) > 0:
            log_parts.append(f"malformed {stats.get('skipped', 0)}")

        logger.info(", ".join(log_parts))

        return result

    def export_session(self, export_path: Optional[Path] = None) -> Path:
        """Export the current session data."""
        # Save token usage to workspace
        self.token_tracker.save_to_workspace(self.data_manager.workspace_path)

        if self.data_manager.has_data():
            export_path = self.data_manager.create_data_package(
                output_dir=str(self.data_manager.exports_dir)
            )
            return Path(export_path)

        export_path = (
            export_path or self.workspace_path / f"session_{self.session_id}.json"
        )

        session_data = {
            "session_id": self.session_id,
            "metadata": self.metadata,
            "conversation": self.get_conversation_history(),
            "status": self.get_status(),
            "workspace_status": self.data_manager.get_workspace_status(),
            "token_usage": self.get_token_usage(),
            "exported_at": datetime.now().isoformat(),
        }

        with open(export_path, "w") as f:
            json.dump(session_data, f, indent=2, default=str)

        return export_path

    def load_session(self, session_path: Path) -> Dict[str, Any]:
        """
        Load conversation history from an exported session file.

        Restores the conversation messages to enable multi-turn conversations
        across separate process invocations (e.g., for `lobster query` continuity).

        Note: A file saved with LOBSTER_SESSION_TOOL_HISTORY=1 holds the graph
        thread (tool calls and results included), and the thread is restored
        from it. Otherwise only the conversation (questions
        and final answers) is restored, without the earlier tool calls and results.

        Args:
            session_path: Path to session JSON file

        Returns:
            Dict with load status and metadata:
                - success: bool
                - messages_loaded: int
                - original_session_id: str
                - created_at: str (if available)

        Raises:
            FileNotFoundError: If session file doesn't exist
            ValueError: If session file is corrupted or has invalid format
        """
        if not session_path.exists():
            raise FileNotFoundError(f"Session file not found: {session_path}")

        try:
            with open(session_path) as f:
                session_data = json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"Corrupted session file: {e}")

        # Validate session data structure
        if not isinstance(session_data, dict):
            raise ValueError("Invalid session file format: expected JSON object")

        # Restore conversation history
        conversation = session_data.get("conversation", [])
        if not isinstance(conversation, list):
            raise ValueError("Invalid session file format: conversation must be a list")

        self.messages = []
        self._session_context_by_id = {}
        # What the model received: a question sent with a <Session context>
        # block goes back into the thread with it.
        sent_messages: List[BaseMessage] = []
        last_context = None
        for msg in conversation:
            if not isinstance(msg, dict):
                continue

            role = msg.get("role", "")
            content = msg.get("content", "")

            # The thread gets the same ids, so sending these again merges them.
            if role == "user":
                message = HumanMessage(content=content, id=str(uuid.uuid4()))
                self.messages.append(message)
                context = msg.get("session_context")
                if isinstance(context, str) and context and isinstance(content, str):
                    self._session_context_by_id[message.id] = context
                    last_context = context
                    message = HumanMessage(
                        content=f"{context}\n\n{content}", id=message.id
                    )
                sent_messages.append(message)
            elif role == "assistant":
                message = AIMessage(content=content, id=str(uuid.uuid4()))
                self.messages.append(message)
                sent_messages.append(message)
            # Skip system messages or unknown roles

        # Update session_id to match loaded session for continuity
        # This ensures subsequent saves use the same session file
        loaded_session_id = session_data.get("session_id")
        if loaded_session_id:
            self.session_id = loaded_session_id
            # Restoring is the one sanctioned identity change for exports.
            bind_client_session(self.data_manager, self.session_id, replace=True)
            self._begin_catalog_run()

        self.reply_facts.restore(session_data.get("reply_facts"))

        # The model reads the conversation from the thread, and a command logged
        # there before the next question would otherwise hide this history. A
        # file saved with the tool history gives the thread exactly what the
        # model received, so the next request extends the earlier one.
        thread_messages = sent_messages
        self._session_context_hash = (
            _context_digest(last_context) if last_context else None
        )
        if "messages" in session_data:
            try:
                restored = messages_from_dict(session_data["messages"])
                tokens = _tool_history_tokens(restored)
                if tokens > SESSION_TOOL_HISTORY_MAX_TOKENS:
                    raise ValueError(
                        f"{tokens} estimated tokens, over the "
                        f"{SESSION_TOOL_HISTORY_MAX_TOKENS} cap"
                    )
                thread_messages = restored
                self._session_context_hash = session_data.get("session_context_hash")
            except Exception as exc:
                logger.warning(
                    f"Could not read the saved tool history, using the conversation: {exc}"
                )
        try:
            self._replace_thread_messages(thread_messages)
        except Exception as exc:
            self._session_context_hash = None  # the thread holds no block
            logger.warning(f"Could not restore the conversation thread: {exc}")

        # Update metadata with load info
        loaded_metadata = session_data.get("metadata", {})
        self.metadata["loaded_from"] = str(session_path)
        self.metadata["original_session_id"] = loaded_session_id
        self.metadata["original_created_at"] = loaded_metadata.get("created_at")
        self.metadata["message_count_loaded"] = len(self.messages)

        # Restore provenance from original session directory
        provenance_restored = 0
        if loaded_session_id and self.data_manager.provenance:
            original_session_dir = (
                self.workspace_path / ".lobster" / "sessions" / loaded_session_id
            )
            prov_file = original_session_dir / "provenance.jsonl"
            if prov_file.exists():
                try:
                    self.data_manager.provenance._load_from_disk(prov_file)
                    provenance_restored = len(self.data_manager.provenance.activities)
                    logger.debug(
                        f"Restored {provenance_restored} provenance activities "
                        f"from {prov_file}"
                    )
                except Exception as e:
                    logger.warning(f"Could not restore provenance: {e}")
                    # Continue - session is functional without provenance

        logger.info(
            f"Loaded session from {session_path} "
            f"({len(self.messages)} messages, {provenance_restored} provenance activities)"
        )

        return {
            "success": True,
            "messages_loaded": len(self.messages),
            "original_session_id": loaded_session_id,
            "created_at": loaded_metadata.get("created_at"),
            "provenance_restored": provenance_restored,
        }

    def _save_session_json(self) -> Optional[Path]:
        """
        Save session JSON for continuity (internal helper).

        Always saves conversation state as JSON, regardless of whether
        data packages exist. This enables session continuity for `lobster query`.

        Returns:
            Path to saved session file, or None if save failed
        """
        try:
            session_path = self.workspace_path / f"session_{self.session_id}.json"

            session_data = {
                "session_id": self.session_id,
                "metadata": self.metadata,
                "conversation": self.get_conversation_history(),
                "status": self.get_status(),
                "workspace_status": self.data_manager.get_workspace_status(),
                "token_usage": self.get_token_usage(),
                "exported_at": datetime.now().isoformat(),
                "lobster_version": self._get_version(),
                "provenance": {
                    "session_dir": (
                        str(self._session_dir) if self._session_dir else None
                    ),
                    "activity_count": (
                        len(self.data_manager.provenance.activities)
                        if self.data_manager.provenance
                        else 0
                    ),
                },
                "schema_version": "1.1",
                # What tools reported, so a later process can check a reply
                # that restates it (lobster.core.governance.reply_facts).
                "reply_facts": self.reply_facts.to_dict(),
            }
            # Opt-in: tool calls and results can hold data values, and the
            # conversation alone has none.
            if os.environ.get("LOBSTER_SESSION_TOOL_HISTORY") == "1":
                try:
                    thread = self.graph.get_state(
                        {"configurable": {"thread_id": self.session_id}}
                    )
                    thread_messages = thread.values.get("messages") or []
                    tokens = _tool_history_tokens(thread_messages)
                    if tokens > SESSION_TOOL_HISTORY_MAX_TOKENS:
                        raise ValueError(
                            f"{tokens} estimated tokens, over the "
                            f"{SESSION_TOOL_HISTORY_MAX_TOKENS} cap"
                        )
                    messages = messages_to_dict(thread_messages)
                    # No str() fallback here: a value JSON cannot hold (bytes of
                    # a redacted reasoning block) would come back as other text
                    # and change what the provider is sent.
                    json.dumps(messages)
                    session_data["messages"] = messages
                    session_data["session_context_hash"] = self._session_context_hash
                except Exception as exc:
                    # The conversation is still saved; the next turn falls back to it.
                    logger.warning(f"Could not save the tool history: {exc}")

            # Serialized before the file is opened, so a failure leaves the
            # earlier file whole.
            text = json.dumps(session_data, indent=2, default=str)
            with open(session_path, "w") as f:
                f.write(text)
            if "messages" in session_data:
                os.chmod(session_path, 0o600)  # tool results can hold data values

            logger.debug(f"Session saved to {session_path}")
            return session_path

        except Exception as e:
            logger.warning(f"Failed to save session JSON: {e}")
            return None

    def _get_version(self) -> str:
        """Get lobster version string."""
        try:
            import lobster

            return getattr(lobster, "__version__", "unknown")
        except Exception:
            return "unknown"
