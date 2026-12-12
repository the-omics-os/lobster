"""The build every expert factory shares.

A factory builds its own tools and prompt; :func:`build_expert` does the rest
in one place: the inference binding check, model creation from the agent's
model settings, callbacks, the switchable code tool, the state class and the
ReAct graph. The registry name is the one name used for model settings, the
code tool switch and the provenance the code tool records.
"""

import inspect
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence, Union

from langgraph.prebuilt import create_react_agent

from lobster.config.inference_context import validate_inference_binding
from lobster.config.inference_runtime import capture_inference_binding
from lobster.config.llm_factory import create_llm
from lobster.config.settings import get_settings


class _CodeToolSlot:
    def __repr__(self) -> str:
        return "CODE_TOOL"


CODE_TOOL = _CodeToolSlot()
"""Place this in a tool list where the code tool goes; without it the code tool
comes last, after the delegation tools."""


def tidy_tool_descriptions(tools: Sequence[Any]) -> List[Any]:
    """Dedent each tool's description in place, the way Python 3.13 compiles a
    docstring, and return the tools as a list.

    Python 3.12 keeps docstring indentation, and LangChain's dedent leaves it in
    when the docstring starts on its opening line, so without this the model
    would read a different description on 3.12 than on 3.13.
    """
    for tool in tools:
        if isinstance(getattr(tool, "description", None), str):
            tool.description = inspect.cleandoc(tool.description)
    return list(tools)


def build_expert(
    registry_name: str,
    data_manager: Any,
    tools: Union[Sequence[Any], Callable[[Any], Sequence[Any]]],
    prompt: str,
    *,
    agent_name: Optional[str] = None,
    state_schema: Any = None,
    callback_handler: Any = None,
    delegation_tools: Optional[Sequence[Any]] = None,
    workspace_path: Optional[Path] = None,
    provider_override: Optional[str] = None,
    model_override: Optional[str] = None,
    inference_context: Any = None,
    model_factory: Any = None,
    capture_binding: bool = False,
    store: Any = None,
    code_tool: bool = True,
    code_tool_default: bool = False,
    code_tool_post_processor: Optional[Callable] = None,
):
    """Build an expert's ReAct graph.

    Args:
        registry_name: The agent's registry name (``AGENT_CONFIG.name``): model
            settings, code tool switch and code tool provenance use it.
        data_manager: The session's DataManagerV2.
        tools: The agent's tools in order, or a function that takes the model
            and returns them. The function runs after the binding check and
            capture, so tools that call the model, or services that read the
            binding, are built only for an accepted binding. Put
            :data:`CODE_TOOL` where the code tool goes.
        prompt: The system prompt, final text.
        agent_name: The graph name; defaults to ``registry_name``.
        state_schema: The agent's state class; ``None`` keeps the default.
        callback_handler: One callback handler or a list of them.
        delegation_tools: Handoff tools, added after ``tools``.
        workspace_path: Workspace whose config the model settings read.
        provider_override: Explicit provider for this agent.
        model_override: Explicit model for this agent.
        inference_context: Bound inference context (strict binding), with
            ``model_factory``; both or neither.
        model_factory: Bound model factory (strict binding).
        capture_binding: Record the binding on the data manager for the
            agent's services (``capture_inference_binding``, ``inherit=False``).
        store: Optional graph store; omitted from graph construction when None.
        code_tool: Whether the agent has the switchable code tool at all.
        code_tool_default: The code tool's default when no switch is set.
        code_tool_post_processor: Post-processor passed to the code tool.

    Returns:
        The compiled ReAct graph.
    """
    strict = validate_inference_binding(inference_context, model_factory)
    if capture_binding:
        capture_inference_binding(
            data_manager, inference_context, model_factory, inherit=False
        )
    model_params = {} if strict else get_settings().get_agent_llm_params(registry_name)
    model = create_llm(
        registry_name,
        model_params,
        provider_override=provider_override,
        model_override=model_override,
        workspace_path=workspace_path,
        **(
            {"inference_context": inference_context, "model_factory": model_factory}
            if strict
            else {}
        ),
    )
    if callback_handler and hasattr(model, "with_config"):
        callbacks = (
            callback_handler
            if isinstance(callback_handler, list)
            else [callback_handler]
        )
        model = model.with_config(callbacks=callbacks)

    tool_list: List[Any] = list(tools(model) if callable(tools) else tools)
    code: List[Any] = []
    if code_tool:
        from lobster.tools.code_tool_switch import attach_code_tool

        code = attach_code_tool(
            [],
            data_manager,
            registry_name,
            default=code_tool_default,
            post_processor=code_tool_post_processor,
        )
    slot = next((i for i, t in enumerate(tool_list) if t is CODE_TOOL), None)
    handoffs = list(delegation_tools or [])
    if slot is None:
        tool_list = tool_list + handoffs + code
    else:
        tool_list = tool_list[:slot] + code + tool_list[slot + 1 :] + handoffs

    return create_react_agent(
        model=model,
        tools=tidy_tool_descriptions(tool_list),
        prompt=prompt,
        name=agent_name or registry_name,
        state_schema=state_schema,
        **({"store": store} if store is not None else {}),
    )
