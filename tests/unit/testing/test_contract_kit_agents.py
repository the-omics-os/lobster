"""ToolContractTestMixin on toy agents: a compliant agent passes every kit test,
and each violation fails the test that owns it, naming the cause."""

import importlib.util
import inspect
import sys
import tempfile
import types
import urllib.request
from pathlib import Path

import anndata as ad
import numpy as np
import pytest
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from lobster.config import llm_factory
from lobster.config.agent_registry import AgentRegistryConfig
from lobster.core.provenance.analysis_ir import AnalysisStep
from lobster.core.tool_contract.errors import ToolRefusal, require_modality
from lobster.testing.contract_kit import (
    ChainCase,
    ChainStep,
    ParamEffectCase,
    RecordedResponse,
    RecordedResponseCase,
    Skip,
    SkipReason,
    ToolCase,
    ToolContractTestMixin,
    stores,
)

TABLE = RecordedResponse(r"toy\.example/table", b'{"rows": [[1, 2], [3, 4], [5, 6]]}')
TABLE_URL = "https://toy.example/table"


def _cells():
    return ad.AnnData(X=np.array([[1.0, 2.0], [10.0, 20.0], [5.0, 5.0]]))


def _ir(name):
    return AnalysisStep(
        operation="numpy.sum",
        tool_name=name,
        description="per-cell totals",
        library="numpy",
        code_template="totals = adata.X.sum(axis=1)",
        imports=["import numpy as np"],
        parameters={},
        parameter_schema={},
    )


def _tagged(t, category, provenance):
    t.metadata = {"categories": [category], "provenance": provenance}
    t.tags = [category]
    return t


def _good_tools(dm):
    @tool
    def import_toy_table(url: str) -> str:
        """Load a table of numbers from a URL."""
        import requests

        response = requests.get(url, timeout=5)
        response.raise_for_status()
        rows = response.json()["rows"]
        dm.store_modality("toy_import", ad.AnnData(X=np.asarray(rows, dtype=float)))
        dm.log_tool_usage("import_toy_table", {"url": url}, ir=_ir("import_toy_table"))
        return f"Imported {len(rows)} rows as 'toy_import'"

    @tool
    def assess_toy_quality(modality_name: str) -> str:
        """Add per-cell totals to a copy of the modality."""
        adata = require_modality(dm, modality_name)
        out = adata.copy()
        out.obs["total"] = np.asarray(out.X.sum(axis=1)).ravel()
        dm.store_modality(f"{modality_name}_qc", out, parent_name=modality_name)
        dm.log_tool_usage("assess_toy_quality", {}, ir=_ir("assess_toy_quality"))
        return f"Quality assessed: '{modality_name}_qc'"

    @tool
    def filter_toy_cells(modality_name: str, min_total: float = 0.0) -> str:
        """Keep the cells whose total is at least min_total."""
        adata = require_modality(dm, modality_name)
        totals = np.asarray(adata.X.sum(axis=1)).ravel()
        out = adata[totals >= min_total].copy()
        dm.store_modality(f"{modality_name}_filtered", out, parent_name=modality_name)
        dm.log_tool_usage("filter_toy_cells", {}, ir=_ir("filter_toy_cells"))
        return f"Kept {out.n_obs} of {adata.n_obs} cells"

    @tool
    def list_toy_modalities() -> str:
        """List the loaded modalities."""
        return ", ".join(dm.list_modalities()) or "none"

    return [
        _tagged(import_toy_table, "IMPORT", True),
        _tagged(assess_toy_quality, "QUALITY", True),
        _tagged(filter_toy_cells, "FILTER", True),
        _tagged(list_toy_modalities, "UTILITY", False),
    ]


def _bad_tools(dm):
    @tool
    def assess_toy_swallowing(modality_name: str) -> str:
        """Catch everything and return text."""
        try:
            dm.get_modality(modality_name)
        except Exception as error:
            return f"Error: {error}"
        return "ok"

    @tool
    def assess_toy_unguarded(modality_name: str) -> str:
        """Read the modality without a guard."""
        # get_modality refuses an unknown name by itself; the dict does not
        return str(dm.modalities[modality_name].shape)

    @tool
    def fetch_toy_remote() -> str:
        """Call a local service."""
        return urllib.request.urlopen("http://127.0.0.1:9/").read().decode()  # nosec B310 # fixed local address in a test tool

    @tool
    def ask_toy_model(question: str) -> str:
        """Ask the model."""
        return llm_factory.create_llm("toy", {}).invoke(question).content

    @tool
    def scale_toy_in_place(modality_name: str) -> str:
        """Double X in place."""
        adata = require_modality(dm, modality_name)
        adata.X = adata.X * 2
        dm.log_tool_usage("scale_toy_in_place", {}, ir=None)
        return "scaled"

    @tool
    def filter_toy_ignoring(modality_name: str, min_total: float = 0.0) -> str:
        """Pretend to filter."""
        adata = require_modality(dm, modality_name)
        dm.store_modality(f"{modality_name}_f", adata.copy(), parent_name=modality_name)
        dm.log_tool_usage("filter_toy_ignoring", {}, ir=_ir("filter_toy_ignoring"))
        return f"Kept {adata.n_obs} of {adata.n_obs} cells"

    @tool
    def import_toy_lenient(url: str) -> str:
        """Accept whatever comes back."""
        import requests

        try:
            rows = requests.get(url, timeout=5).json()["rows"]
        except Exception:
            rows = [[0.0]]
        dm.store_modality("toy_lenient", ad.AnnData(X=np.asarray(rows, dtype=float)))
        dm.log_tool_usage("import_toy_lenient", {}, ir=_ir("import_toy_lenient"))
        return "Imported"

    return [
        _tagged(assess_toy_swallowing, "UTILITY", False),
        _tagged(assess_toy_unguarded, "UTILITY", False),
        _tagged(fetch_toy_remote, "UTILITY", False),
        _tagged(ask_toy_model, "UTILITY", False),
        _tagged(scale_toy_in_place, "QUALITY", True),
        _tagged(filter_toy_ignoring, "FILTER", True),
        _tagged(import_toy_lenient, "IMPORT", True),
    ]


def _optional_tools(dm):
    @tool
    def export_toy_guarded(modality_name: str) -> str:
        """Export with an optional package; refuse while it is missing."""
        if importlib.util.find_spec("lobster_kit_no_such_module") is None:
            raise ToolRefusal(
                "cannot export the toy modality",
                "the optional package 'lobster_kit_no_such_module' is not installed.",
                "Install it with: pip install lobster_kit_no_such_module",
            )
        return "exported"

    @tool
    def export_toy_vague(modality_name: str) -> str:
        """Export with an optional package; refuse without saying which."""
        raise ToolRefusal(
            "cannot export the toy modality",
            "a package is missing.",
            "Install the export extras.",
        )

    @tool
    def export_toy_unguarded(modality_name: str) -> str:
        """Export with an optional package, without a guard."""
        import lobster_kit_no_such_module  # noqa: F401

        return "exported"

    return [
        _tagged(export_toy_guarded, "UTILITY", False),
        _tagged(export_toy_vague, "UTILITY", False),
        _tagged(export_toy_unguarded, "UTILITY", False),
    ]


GOOD_PROMPT = (
    "Use assess_toy_quality first, then filter_toy_cells or handoff_to_toy_child."
)
BAD_PROMPT = "Use run_missing_tool, then list_toy_modalities."


def _install(monkeypatch, name, build_tools, prompt, children=None):
    module = types.ModuleType(name)
    module.create_llm = llm_factory.create_llm
    module.create_react_agent = create_react_agent
    module.AGENT_CONFIG = AgentRegistryConfig(
        name=name,
        display_name=name,
        description="toy agent",
        factory_function=f"{name}.toy_expert",
        child_agents=children,
    )

    def toy_expert(
        data_manager,
        callback_handler=None,
        agent_name=name,
        delegation_tools=None,
        workspace_path=None,
    ):
        llm = module.create_llm(agent_name, {})
        tools = build_tools(data_manager) + list(delegation_tools or [])
        return module.create_react_agent(model=llm, tools=tools, prompt=prompt)

    module.toy_expert = toy_expert
    monkeypatch.setitem(sys.modules, name, module)


def _install_built(monkeypatch, name, prompt):
    """A toy agent whose factory builds through build_expert, so its module has
    no create_llm or create_react_agent of its own."""
    from lobster.agents.expert_builder import build_expert

    module = types.ModuleType(name)
    module.AGENT_CONFIG = AgentRegistryConfig(
        name=name,
        display_name=name,
        description="toy agent",
        factory_function=f"{name}.toy_expert",
        child_agents=["toy_child"],
    )

    def toy_expert(
        data_manager,
        callback_handler=None,
        agent_name=name,
        delegation_tools=None,
        workspace_path=None,
    ):
        return build_expert(
            name,
            data_manager,
            _good_tools(data_manager),
            prompt,
            agent_name=agent_name,
            delegation_tools=delegation_tools,
            code_tool=False,
        )

    module.toy_expert = toy_expert
    monkeypatch.setitem(sys.modules, name, module)


@pytest.fixture(autouse=True)
def toy_agents(monkeypatch):
    from lobster.core.component_registry import component_registry

    child = AgentRegistryConfig(
        name="toy_child",
        display_name="toy child",
        description="child",
        factory_function="x.y",
        handoff_tool_name="handoff_to_toy_child",
    )
    monkeypatch.setattr(component_registry, "list_agents", lambda: {"toy_child": child})
    _install(
        monkeypatch, "lobster_kit_toy_good", _good_tools, GOOD_PROMPT, ["toy_child"]
    )
    _install(monkeypatch, "lobster_kit_toy_alone", _good_tools, GOOD_PROMPT)
    _install(
        monkeypatch,
        "lobster_kit_toy_search",
        lambda dm: [t for t in _good_tools(dm) if t.name != "import_toy_table"],
        GOOD_PROMPT,
        ["toy_child"],
    )
    _install(
        monkeypatch,
        "lobster_kit_toy_optional",
        lambda dm: _good_tools(dm) + _optional_tools(dm),
        GOOD_PROMPT,
        ["toy_child"],
    )
    _install(
        monkeypatch,
        "lobster_kit_toy_bad",
        lambda dm: _good_tools(dm) + _bad_tools(dm),
        BAD_PROMPT,
    )


def _has(marker):
    def check(reply, dm):
        assert marker in str(reply), reply

    return check


def _filtered_rows(dm, reply):
    return dm.get_modality("cells_filtered").n_obs


GOOD_CASES = [
    ToolCase(
        "assess_toy_quality",
        {"modality_name": "cells"},
        stores("cells", _cells()),
        _has("_qc"),
    ),
    ToolCase(
        "filter_toy_cells",
        {"modality_name": "cells", "min_total": 5.0},
        stores("cells", _cells()),
        _has("Kept"),
    ),
    ToolCase("list_toy_modalities", {}, stores("cells", _cells()), _has("cells")),
]
GOOD_RECORDED = [
    RecordedResponseCase(
        "import_toy_table", {"url": TABLE_URL}, None, _has("3 rows"), [TABLE]
    )
]
GOOD_EFFECTS = [
    ParamEffectCase(
        "filter_toy_cells",
        {"modality_name": "cells"},
        "min_total",
        (0.0, 10.0),
        stores("cells", _cells()),
        _filtered_rows,
        lambda dm: (3, dm.get_modality("cells_filtered").n_obs),
    )
]
GOOD_CHAIN = ChainCase(
    "qc then filter",
    stores("cells", _cells()),
    [
        ChainStep("assess_toy_quality", {"modality_name": "cells"}),
        ChainStep("filter_toy_cells", {"modality_name": "cells_qc"}),
    ],
)


class GoodToy(ToolContractTestMixin):
    agent_module = "lobster_kit_toy_good"
    factory_name = "toy_expert"
    expected_tools = {
        "import_toy_table",
        "assess_toy_quality",
        "filter_toy_cells",
        "list_toy_modalities",
    }
    tool_contract_skips = {
        "import_toy_table": Skip(SkipReason.NETWORK, "reads a remote table"),
    }

    def tool_cases(self):
        return GOOD_CASES

    def recorded_response_cases(self):
        return GOOD_RECORDED

    def param_effect_cases(self):
        return GOOD_EFFECTS

    def chain_cases(self):
        return [GOOD_CHAIN]


class BadToy(GoodToy):
    agent_module = "lobster_kit_toy_bad"


def _run(kit, method, tmp_path):
    reports = {}
    fn = getattr(kit, method)
    tmp_path.mkdir(parents=True, exist_ok=True)
    workspace = Path(tempfile.mkdtemp(prefix=method, dir=tmp_path))
    kwargs = {"tmp_path": workspace}
    if "record_property" in inspect.signature(fn).parameters:
        kwargs["record_property"] = reports.__setitem__
    fn(**kwargs)
    return reports


def _failure(kit, method, tmp_path) -> str:
    with pytest.raises(AssertionError) as caught:
        _run(kit, method, tmp_path)
    return str(caught.value)


KIT_TESTS = [
    "test_figure_tool_cases_hold",
    "test_figure_contract_coverage",
    "test_tool_contract_coverage",
    "test_tool_inventory",
    "test_error_shape",
    "test_prompt_names_bound_tools",
    "test_parent_and_handoffs",
    "test_chain_cases",
    "test_param_effect_cases",
    "test_recorded_response_cases",
]


@pytest.mark.parametrize("method", KIT_TESTS)
def test_a_compliant_agent_passes(method, tmp_path):
    _run(GoodToy(), method, tmp_path)


def test_the_error_shape_names_a_swallowed_refusal_and_a_missing_guard(tmp_path):
    message = _failure(BadToy(), "test_error_shape", tmp_path)
    assert (
        "toy_expert · assess_toy_swallowing · error shape: returned a success reply: "
        "the tool body returns error text from a blanket except" in message
    )
    assert "assess_toy_unguarded · error shape: failed instead of refusing" in message
    assert "require_modality" in message
    assert "assess_toy_quality" not in message


class NetworkAndModel(GoodToy):
    agent_module = "lobster_kit_toy_bad"
    replies = ()

    def tool_cases(self):
        return [
            ToolCase("fetch_toy_remote", {}, None, _has("")),
            ToolCase(
                "ask_toy_model",
                {"question": "hi"},
                None,
                _has("yes"),
                model_replies=self.replies,
            ),
        ]


def test_a_case_that_reaches_the_network_or_the_model_fails(tmp_path):
    message = _failure(NetworkAndModel(), "test_figure_tool_cases_hold", tmp_path)
    assert "fetch_toy_remote · isolation: tried to reach the network" in message
    assert "127.0.0.1" in message
    assert (
        "ask_toy_model · isolation: called the model 1 time(s): give model_replies"
        in message
    )


def test_model_replies_must_match_the_calls(tmp_path):
    class Exact(NetworkAndModel):
        replies = ("yes",)

        def tool_cases(self):
            return super().tool_cases()[1:]

    _run(Exact(), "test_figure_tool_cases_hold", tmp_path / "exact")

    class TooMany(Exact):
        replies = ("yes", "unused")

    message = _failure(TooMany(), "test_figure_tool_cases_hold", tmp_path)
    assert "left 1 of 2 model_replies unused" in message


def test_category_and_provenance_rules_run_on_every_case(tmp_path):
    class Rules(BadToy):
        def tool_cases(self):
            return [
                ToolCase(
                    "scale_toy_in_place",
                    {"modality_name": "cells"},
                    stores("cells", _cells()),
                    _has("scaled"),
                )
            ]

    message = _failure(Rules(), "test_figure_tool_cases_hold", tmp_path)
    assert "scale_toy_in_place · category QUALITY: changed X of 'cells'" in message
    assert (
        "scale_toy_in_place · provenance: step 'scale_toy_in_place' has ir=None"
        in message
    )


def test_inventory_coverage_and_prompt_fail_on_the_bad_agent(tmp_path):
    inventory = _failure(BadToy(), "test_tool_inventory", tmp_path)
    assert "fetch_toy_remote · inventory: bound but not in expected_tools" in inventory
    coverage = _failure(BadToy(), "test_tool_contract_coverage", tmp_path)
    assert (
        "ask_toy_model · coverage: no ToolCase, no recorded case, no Skip" in coverage
    )
    prompt = _failure(BadToy(), "test_prompt_names_bound_tools", tmp_path)
    assert (
        "run_missing_tool · prompt: named in the prompt but not a bound tool" in prompt
    )


def test_the_prompt_of_an_agent_built_through_build_expert_is_checked(
    monkeypatch, tmp_path
):
    _install_built(monkeypatch, "lobster_kit_toy_built", GOOD_PROMPT)
    _install_built(monkeypatch, "lobster_kit_toy_built_bad", BAD_PROMPT)
    # imported by the module but not called: the builder's call is the one to see
    monkeypatch.setattr(
        sys.modules["lobster_kit_toy_built_bad"],
        "create_react_agent",
        create_react_agent,
        raising=False,
    )

    class Built(GoodToy):
        agent_module = "lobster_kit_toy_built"

    class BuiltBad(GoodToy):
        agent_module = "lobster_kit_toy_built_bad"

    _run(Built(), "test_prompt_names_bound_tools", tmp_path / "good")
    prompt = _failure(BuiltBad(), "test_prompt_names_bound_tools", tmp_path)
    assert (
        "run_missing_tool · prompt: named in the prompt but not a bound tool" in prompt
    )


def test_skips_are_typed_and_go_stale(tmp_path):
    class Skips(GoodToy):
        tool_contract_skips = {
            "import_toy_table": Skip(SkipReason.NETWORK, "remote"),
            "list_toy_modalities": Skip(
                SkipReason.OPTIONAL_DEPENDENCY, "needs json", dependency="json"
            ),
        }

        def recorded_response_cases(self):
            return []

        def tool_cases(self):
            return GOOD_CASES[:2]

    message = _failure(Skips(), "test_tool_contract_coverage", tmp_path)
    assert "a NETWORK skip needs a RecordedResponseCase for the tool" in message
    assert "stale skip: 'json' is installed" in message


def test_a_missing_optional_dependency_must_be_named_in_a_refusal(tmp_path):
    class Missing(GoodToy):
        tool_contract_skips = {
            **GoodToy.tool_contract_skips,
            "list_toy_modalities": Skip(
                SkipReason.OPTIONAL_DEPENDENCY,
                "needs a tool that is not installed",
                dependency="lobster_kit_no_such_module",
            ),
        }

        def tool_cases(self):
            return GOOD_CASES[:2]

    message = _failure(Missing(), "test_tool_contract_coverage", tmp_path)
    assert (
        "list_toy_modalities · skip: without 'lobster_kit_no_such_module' "
        "the tool must return the refused reply" in message
    )

    def needs():
        return Skip(
            SkipReason.OPTIONAL_DEPENDENCY,
            "needs an optional package",
            dependency="lobster_kit_no_such_module",
            args={"modality_name": "cells"},
        )

    class Optional(GoodToy):
        agent_module = "lobster_kit_toy_optional"
        expected_tools = GoodToy.expected_tools | {
            "export_toy_guarded",
            "export_toy_vague",
            "export_toy_unguarded",
        }
        tool_contract_skips = {
            **GoodToy.tool_contract_skips,
            "export_toy_guarded": needs(),
            "export_toy_vague": needs(),
            "export_toy_unguarded": needs(),
        }

    message = _failure(Optional(), "test_tool_contract_coverage", tmp_path)
    # A failed reply names the module (ModuleNotFoundError) but is not a refusal.
    assert (
        "export_toy_unguarded · skip: without 'lobster_kit_no_such_module' "
        "the tool must return the refused reply naming it; seen: Tool error (failed)"
        in message
    )
    # A refusal that does not name the dependency does not pass either.
    assert (
        "export_toy_vague · skip: without 'lobster_kit_no_such_module' "
        "the tool must return the refused reply naming it; seen: Tool error (refused)"
        in message
    )
    assert "export_toy_guarded" not in message


def test_parents_need_a_chain_and_the_minimum(tmp_path):
    class NoChain(GoodToy):
        def chain_cases(self):
            return []

    message = _failure(NoChain(), "test_chain_cases", tmp_path)
    assert "a parent agent needs at least one ChainCase" in message

    class OptionalLater(GoodToy):
        def chain_cases(self):
            step = ChainStep(
                "filter_toy_cells", {"modality_name": "cells_qc", "min_total": 1}
            )
            return [ChainCase("c", GOOD_CHAIN.setup, [GOOD_CHAIN.steps[0], step])]

    message = _failure(OptionalLater(), "test_chain_cases", tmp_path)
    assert "passes optional argument(s) ['min_total']" in message

    class Waived(GoodToy):
        parent_minimum_waiver = "search parent with no data of its own"

    reports = {}
    with pytest.raises(AssertionError) as caught:
        Waived().test_parent_and_handoffs(
            tmp_path=tmp_path / "waived", record_property=reports.__setitem__
        )
    assert "stale parent_minimum_waiver" in str(caught.value)
    assert reports == {}  # nothing missing: no waiver line

    class Search(GoodToy):
        agent_module = "lobster_kit_toy_search"
        parent_minimum_waiver = "search parent with no data of its own"

    reports = _run(Search(), "test_parent_and_handoffs", tmp_path / "search")
    assert reports["tool_contract"] == (
        "toy_expert: parent minimum waived (IMPORT missing): "
        "search parent with no data of its own"
    )

    class Alone(GoodToy):
        agent_module = "lobster_kit_toy_alone"

    _run(Alone(), "test_parent_and_handoffs", tmp_path / "alone")
    _run(Alone(), "test_chain_cases", tmp_path / "alone_chain")


@pytest.mark.parametrize(
    "mapped,installed,passes",
    [(True, False, True), (False, False, False), (True, True, False)],
    ids=["package-not-installed", "unknown-name", "installed-but-unregistered"],
)
def test_a_child_from_an_uninstalled_package_is_reported_not_failed(
    monkeypatch, tmp_path, mapped, installed, passes
):
    from lobster.core import component_registry as registry_module
    from lobster.testing import contract_kit

    _install(
        monkeypatch,
        "lobster_kit_toy_optchild",
        _good_tools,
        GOOD_PROMPT,
        ["toy_child", "toy_missing"],
    )
    if mapped:
        monkeypatch.setitem(
            registry_module.AGENT_TO_PACKAGE, "toy_missing", "lobster-toy-missing"
        )
    monkeypatch.setattr(contract_kit, "_distribution_installed", lambda _: installed)

    class OptionalChild(GoodToy):
        agent_module = "lobster_kit_toy_optchild"

    if passes:
        reports = _run(OptionalChild(), "test_parent_and_handoffs", tmp_path)
        assert reports["tool_contract"] == (
            "toy_expert: child toy_missing not checked: its package "
            "lobster-toy-missing is not installed"
        )
    else:
        message = _failure(OptionalChild(), "test_parent_and_handoffs", tmp_path)
        assert "child is not in the agent registry" in message


def test_a_parameter_that_changes_nothing_fails(tmp_path):
    class Ignoring(BadToy):
        def param_effect_cases(self):
            case = GOOD_EFFECTS[0]
            return [
                ParamEffectCase(
                    "filter_toy_ignoring",
                    case.args,
                    case.param,
                    case.values,
                    case.setup,
                    lambda dm, reply: dm.get_modality("cells_f").n_obs,
                )
            ]

    message = _failure(Ignoring(), "test_param_effect_cases", tmp_path)
    assert (
        "filter_toy_ignoring.min_total · param effect: both values give the same result"
        in (message)
    )
    assert (
        "filter_toy_cells · param effect: a Filter tool needs a ParamEffectCase"
        in message
    )


def test_a_tool_that_accepts_a_bad_reply_fails(tmp_path):
    class Lenient(BadToy):
        def recorded_response_cases(self):
            return [
                RecordedResponseCase(
                    "import_toy_lenient",
                    {"url": TABLE_URL},
                    None,
                    _has("Imported"),
                    [TABLE],
                )
            ]

    message = _failure(Lenient(), "test_recorded_response_cases", tmp_path)
    for variant in ("html", "cut", "rate_limited"):
        assert (
            f"import_toy_lenient ({variant}) · recorded: accepted a bad reply"
            in message
        )
    assert "modalities changed (added ['toy_lenient']" in message
    assert "(recorded)" not in message
