"""A module first imported while fake models are installed keeps working after
the install is undone."""

import importlib.util
import sys
from unittest.mock import MagicMock

import pytest

from lobster.config import llm_factory
from lobster.testing import contract_doubles
from lobster.testing.contract_doubles import KitChatModel, install_fake_models

pytestmark = pytest.mark.no_auto_config

# Taken at import, before any test's mock is in place.
REAL_CREATE_LLM = llm_factory.create_llm

SOURCE = "from lobster.config.llm_factory import create_llm\n"


def _fresh_module(tmp_path, name):
    path = tmp_path / f"{name}.py"
    path.write_text(SOURCE)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # as an import does
    spec.loader.exec_module(module)
    return module


def test_undone_fake_models_leave_no_mock_or_delegate_in_a_module(tmp_path):
    with pytest.MonkeyPatch.context() as mp:
        # what a conftest leaves in place while the test runs (from mocker,
        # which is undone before monkeypatch)
        module_level = MagicMock()
        mp.setattr(llm_factory, "create_llm", module_level)
        # a module that imported the name before the install
        early = _fresh_module(tmp_path, "lobster_kit_early")
        late = None
        with pytest.MonkeyPatch.context() as inner:
            install_fake_models(inner)
            assert early.create_llm("toy", {}).__class__ is KitChatModel
            late = _fresh_module(tmp_path, "lobster_kit_late")
            assert late.create_llm("toy", {}).__class__ is KitChatModel

        # the conftest's own restore finds no mock left to undo
        for module in (early, late):
            assert module.create_llm is contract_doubles._REAL_CREATE_LLM
            assert llm_factory.create_llm is contract_doubles._REAL_CREATE_LLM
    for name in ("lobster_kit_early", "lobster_kit_late"):
        sys.modules.pop(name, None)


def test_a_model_call_after_the_install_reaches_the_factory_with_its_arguments(
    tmp_path, monkeypatch
):
    calls = []
    binding = object()

    def record(cls, *args, **kwargs):
        calls.append((args, kwargs))
        return "model"

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(llm_factory, "create_llm", MagicMock())
        with pytest.MonkeyPatch.context() as inner:
            install_fake_models(inner)
            module = _fresh_module(tmp_path, "lobster_kit_before_a_real_call")
    sys.modules.pop("lobster_kit_before_a_real_call", None)
    monkeypatch.setattr(llm_factory.LLMFactory, "create_llm", classmethod(record))

    assert (
        module.create_llm("toy", {"temperature": 0.2}, inference_context=binding)
        == "model"
    )
    kwargs = calls[-1][1]
    assert kwargs["agent_name"] == "toy"
    assert kwargs["model_config"] == {"temperature": 0.2}
    assert kwargs["inference_context"] is binding
