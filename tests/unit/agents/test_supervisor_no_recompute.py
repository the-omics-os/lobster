"""After a specialist's result or refusal, the supervisor reports it and does not
recompute it in code (a leave-one-out score in custom code once replaced a
specialist's nested cross-validation)."""

from unittest.mock import MagicMock

import pytest

from lobster.agents import supervisor as sup
from lobster.config.supervisor_config import SupervisorConfig

RULE = (
    "A specialist's result or refusal is final for that analysis. Report its "
    "numbers and its reason as given; do not re-run, check or extend that analysis "
    "in execute_custom_code."
)


def _flat(text):
    return " ".join(text.split())


@pytest.mark.parametrize("interactive", [True, False])
def test_the_prompt_keeps_a_specialist_result_final(monkeypatch, interactive):
    monkeypatch.delenv("LOBSTER_RESPONSE_STYLE", raising=False)
    dm = MagicMock()
    dm.list_modalities.return_value = []
    dm.workspace_path = "/tmp/does-not-exist"  # nosec B108 # never created
    prompt = sup.create_supervisor_prompt(
        dm, config=SupervisorConfig(), active_agents=[], interactive=interactive
    )

    text = _flat(prompt)
    assert RULE in text
    assert "delegate that request to the specialist" in text
