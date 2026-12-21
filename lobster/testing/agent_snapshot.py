"""Snapshot of a built agent, to show a refactor leaves the agent unchanged.

A snapshot records what the model sees of an agent and the name it is built
under: the bound tool names in order, a sha256 of each tool's description and
argument JSON schema, a sha256 of the system prompt (ISO timestamps replaced by
``{current_date}``), the state class, the names passed to ``create_llm`` (the
names used for model settings), the graph name and the graph node names.

The model is an inert stand-in that is never called; the real
``create_react_agent`` builds the graph. Keys and digests follow one fixed
method, so snapshots taken at different times compare like with like.
"""

import hashlib
import importlib
import inspect
import json
import os
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Union
from unittest.mock import patch

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.outputs import ChatResult

TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?")
BUILDER_MODULE = "lobster.agents.expert_builder"


class _InertModel(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "inert-snapshot"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, *args, **kwargs) -> ChatResult:
        raise RuntimeError("a snapshot model cannot run")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _digest(value: Any) -> str:
    return _sha(json.dumps(value, sort_keys=True, separators=(",", ":")))


def _prompt_text(prompt: Any) -> str:
    if prompt is None:
        return ""
    if isinstance(prompt, str):
        return prompt
    content = getattr(prompt, "content", None)
    return content if isinstance(content, str) else str(prompt)


def _resolve(factory: Union[str, Callable]) -> Callable:
    if callable(factory):
        return factory
    module, _, name = factory.rpartition(".")
    return getattr(importlib.import_module(module), name)


@contextmanager
def _recording(factory: Callable) -> Iterator[Dict[str, Any]]:
    """Patch ``create_llm`` and ``create_react_agent`` where the factory and the
    expert builder look them up; record the model names and the graph arguments."""
    import langgraph.prebuilt as prebuilt

    record: Dict[str, Any] = {"create_llm_names": []}
    real_create = prebuilt.create_react_agent

    def fake_llm(agent_name, *args, **kwargs):
        record["create_llm_names"].append(agent_name)
        return _InertModel()

    def recording_create(*args, **kwargs):
        record["kwargs"] = kwargs
        return real_create(*args, **kwargs)

    modules = [inspect.getmodule(factory), importlib.import_module(BUILDER_MODULE)]
    patches = [
        patch.object(module, attribute, replacement)
        for module in dict.fromkeys(m for m in modules if m is not None)
        for attribute, replacement in (
            ("create_llm", fake_llm),
            ("create_react_agent", recording_create),
        )
        if hasattr(module, attribute)
    ]
    for p in patches:
        p.start()
    try:
        yield record
    finally:
        for p in reversed(patches):
            p.stop()


def snapshot_agent(factory: Union[str, Callable], **kwargs: Any) -> Dict[str, Any]:
    """Build the agent with ``factory(**kwargs)`` and return its snapshot.

    ``factory`` is the factory function or its dotted path.
    """
    factory = _resolve(factory)
    with _recording(factory) as record:
        graph = factory(**kwargs)
    if "kwargs" not in record:
        raise AssertionError(f"{factory.__name__} did not call create_react_agent")
    built = record["kwargs"]
    rows: List[Dict[str, str]] = []
    for tool in built["tools"]:
        schema = tool.args_schema
        if hasattr(schema, "model_json_schema"):
            schema = schema.model_json_schema()
        rows.append(
            {
                "name": tool.name,
                "description_sha256": _sha(tool.description or ""),
                "args_schema_sha256": _digest(schema),
            }
        )
    prompt = _prompt_text(built.get("prompt"))
    state = built.get("state_schema")
    return {
        "tool_names": [row["name"] for row in rows],
        "tools": rows,
        "prompt_sha256_normalized": _sha(TIMESTAMP.sub("{current_date}", prompt)),
        "state_class": f"{state.__module__}.{state.__qualname__}" if state else None,
        "create_llm_names": record["create_llm_names"],
        "graph_name": built.get("name"),
        "graph_nodes": sorted(graph.builder.nodes),
    }


@contextmanager
def _without_code_tool_switches() -> Iterator[None]:
    saved = {k: v for k, v in os.environ.items() if k.startswith("LOBSTER_CODE_TOOL")}
    for key in saved:
        del os.environ[key]
    try:
        yield
    finally:
        os.environ.update(saved)


def snapshot_like_cloud(
    factory: Union[str, Callable],
    agent_name: str,
    workspace: Optional[Path] = None,
) -> Dict[str, Any]:
    """Snapshot of the agent built the way the Cloud profile builds it.

    A new DataManagerV2 in a new workspace with no ``config.toml``,
    ``delegation_tools=None``, ``subscription_tier="enterprise"`` when the
    factory takes it, and no ``LOBSTER_CODE_TOOL*`` variables while it builds.
    """
    return _like_cloud(snapshot_agent, factory, agent_name, workspace)


def _measure_agent(factory: Callable, **kwargs: Any) -> Dict[str, int]:
    with _recording(factory) as record:
        factory(**kwargs)
    if "kwargs" not in record:
        raise AssertionError(f"{factory.__name__} did not call create_react_agent")
    built = record["kwargs"]
    return {
        "prompt": len(_prompt_text(built.get("prompt"))),
        "tool_descriptions": sum(len(t.description or "") for t in built["tools"]),
    }


def measure_like_cloud(
    factory: Union[str, Callable],
    agent_name: str,
    workspace: Optional[Path] = None,
) -> Dict[str, int]:
    """Characters the model receives on each call, with the agent built as
    ``snapshot_like_cloud`` builds it: ``prompt`` (the system prompt) and
    ``tool_descriptions`` (all bound tools' descriptions)."""
    return _like_cloud(_measure_agent, factory, agent_name, workspace)


def _like_cloud(
    build: Callable,
    factory: Union[str, Callable],
    agent_name: str,
    workspace: Optional[Path],
) -> Any:
    from lobster.core.runtime.data_manager import DataManagerV2

    factory = _resolve(factory)
    workspace = Path(workspace or tempfile.mkdtemp(prefix="agent-snapshot-"))
    with _without_code_tool_switches():
        dm = DataManagerV2(workspace_path=workspace)
        kwargs: Dict[str, Any] = {
            "data_manager": dm,
            "delegation_tools": None,
            "workspace_path": dm.workspace_path,
            "agent_name": agent_name,
        }
        if "subscription_tier" in inspect.signature(factory).parameters:
            kwargs["subscription_tier"] = "enterprise"
        return build(factory, **kwargs)
