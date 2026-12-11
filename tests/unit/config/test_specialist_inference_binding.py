"""Installed specialist factories pass supplied bindings to real model construction."""

import ast
import importlib
from pathlib import Path

import pytest

from lobster.agents import expert_builder
from lobster.config.agent_registry import (
    get_agent_registry_config,
    import_agent_factory,
)
from lobster.config.inference_context import INFERENCE_BINDING_VERSION, InferenceContext
from lobster.config.providers.bedrock_builder import build_bedrock_converse
from lobster.config.providers.gateway_bedrock_stub import StubBedrockControlClient
from lobster.core.runtime.data_manager import DataManagerV2
from tests.unit.config._native_inference_helpers import (
    OFFICIAL_AGENT_NAMES,
    official_agents,
)
from tests.unit.config._native_inference_helpers import (
    pytest_generate_tests as pytest_generate_tests,
)
from tests.unit.config._native_inference_helpers import require_agents, require_bedrock

pytestmark = pytest.mark.no_auto_config

# Source factories that take a model override, listed by hand. de_analysis_expert
# exists twice (transcriptomics and proteomics); feature_selection_expert stays as
# an importable alias after its registration was retired.
SOURCE_FACTORY_NAMES = (
    "annotation_expert",
    "biomarker_discovery_expert",
    "cheminformatics_expert",
    "data_expert",
    "de_analysis_expert",
    "de_analysis_expert",
    "drug_discovery_expert",
    "feature_selection_expert",
    "genomics_expert",
    "machine_learning_expert",
    "metabolomics_expert",
    "metadata_assistant",
    "peptide_expert",
    "protein_structure_visualization_expert",
    "proteomics_expert",
    "research_agent",
    "survival_analysis_expert",
    "transcriptomics_expert",
    "variant_analysis_expert",
    "visualization_expert",
)


class Runtime:
    def converse(self, **kwargs):
        raise AssertionError("Construction must not issue inference")

    def converse_stream(self, **kwargs):
        raise AssertionError("Construction must not issue inference")


class Factory:
    capability_version = INFERENCE_BINDING_VERSION

    def __init__(self):
        self.calls = []

    def create(self, *, component, context):
        self.calls.append((component, context))
        return build_bedrock_converse(
            model_id=context.model_id,
            max_tokens=context.max_output_tokens,
            client=Runtime(),
            bedrock_client=StubBedrockControlClient(),
            cache=False,
        )


def test_installed_factory_uses_supplied_binding_without_settings(
    name, tmp_path, monkeypatch
):
    require_bedrock()
    require_agents(name)
    config = get_agent_registry_config(name)
    assert config is not None, f"Installed official package {name} did not register"
    factory_function = import_agent_factory(config.factory_function)
    module = importlib.import_module(factory_function.__module__)

    def no_settings():
        raise AssertionError("Strict specialist consulted ambient settings")

    settings_owner = module if hasattr(module, "get_settings") else expert_builder
    assert hasattr(settings_owner, "get_settings")
    monkeypatch.setattr(settings_owner, "get_settings", no_settings)
    context = InferenceContext(
        provider="bedrock",
        model_id="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        binding_id="synthetic-binding",
        binding_version="version-a",
        context_window=200_000,
        max_output_tokens=4096,
    )
    bound = Factory()
    manager = DataManagerV2(workspace_path=tmp_path)
    agent = factory_function(
        data_manager=manager, inference_context=context, model_factory=bound
    )
    assert agent is not None
    assert len(bound.calls) == 1
    assert bound.calls[0][1] is context


# A factory reaches a model through create_llm directly or through build_expert.
_MODEL_PATHS = {"create_llm", "build_expert"}


def _called_names(function):
    names = set()
    for node in ast.walk(function):
        if isinstance(node, ast.Call):
            target = node.func
            if isinstance(target, ast.Attribute):
                names.add(target.attr)
            elif isinstance(target, ast.Name):
                names.add(target.id)
    return names


def test_all_repository_specialist_signatures_support_explicit_pair():
    root = Path(__file__).resolve().parents[3]
    found = []
    bypass = []
    for path in sorted((root / "packages").rglob("*.py")):
        if "tests" in path.parts:
            continue
        tree = ast.parse(path.read_text())
        for function in ast.walk(tree):
            if not isinstance(function, ast.FunctionDef):
                continue
            arguments = {
                arg.arg for arg in function.args.args + function.args.kwonlyargs
            }
            if (
                "provider_override" not in arguments
                or "model_override" not in arguments
            ):
                continue
            if not _called_names(function) & _MODEL_PATHS:
                bypass.append(f"{path}:{function.name}")
                continue
            assert {"inference_context", "model_factory"} <= arguments, str(path)
            found.append((path, function.name))
    # Every factory that takes a model override must reach a model through one of
    # the two paths above; a factory that bypasses both is reported here.
    assert bypass == []
    assert sorted(name for _, name in found) == sorted(SOURCE_FACTORY_NAMES)


def test_all_official_installed_factories_build_in_one_real_graph(
    tmp_path, monkeypatch
):
    require_bedrock()
    require_agents(*official_agents())
    from langgraph.store.memory import InMemoryStore

    from lobster.agents import graph
    from lobster.config.agent_registry import get_worker_agents

    configs = get_worker_agents()
    assert len(configs) == len(OFFICIAL_AGENT_NAMES)

    def no_settings():
        raise AssertionError("Strict graph consulted ambient generation settings")

    monkeypatch.setattr(graph, "get_settings", no_settings)
    for config in configs.values():
        function = import_agent_factory(config.factory_function)
        module = importlib.import_module(function.__module__)
        # A factory built by build_expert reads settings in expert_builder.
        settings_owner = module if hasattr(module, "get_settings") else expert_builder
        assert hasattr(settings_owner, "get_settings")
        monkeypatch.setattr(settings_owner, "get_settings", no_settings)
    context = InferenceContext(
        "bedrock",
        "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        "synthetic-binding",
        "version-a",
        200000,
        4096,
    )
    bound = Factory()
    compiled, metadata = graph.create_bioinformatics_graph(
        DataManagerV2(workspace_path=tmp_path),
        store=InMemoryStore(),
        subscription_tier="enterprise",
        enabled_agents=sorted(configs),
        inference_context=context,
        model_factory=bound,
    )
    assert compiled is not None
    assert metadata.agent_count == len(OFFICIAL_AGENT_NAMES)
    assert {component for component, _ in bound.calls} == {"supervisor", *configs}
    assert all(captured is context for _, captured in bound.calls)
