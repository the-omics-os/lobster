"""The typed-questions setting: whether the supervisor asks with ask_user.

Kevin, 29 Nov: ask the user in the wizard whether they want the tool at all,
since it costs tokens on every request. On (the default, also when unset) is
today's behaviour. Off: no ask_user, get_dashboard_schema or
get_question_reference, and the supervisor asks in plain text in its reply.
"""

import json

import pytest

from lobster.config.typed_questions import ENV_VAR, typed_questions_on


def _workspace(tmp_path, value=None):
    ws = tmp_path / "ws"
    ws.mkdir()
    if value is not None:
        (ws / "provider_config.json").write_text(json.dumps({"typed_questions": value}))
    return ws


def _global(tmp_path, value):
    path = tmp_path / "providers.json"
    path.write_text(json.dumps({"typed_questions": value}))
    return path


def test_on_when_nothing_is_set(tmp_path):
    assert typed_questions_on(
        _workspace(tmp_path), environ={}, global_config_path=tmp_path / "none.json"
    )


@pytest.mark.parametrize(
    "env, workspace, global_, expected",
    [
        ("0", True, True, False),  # the environment wins
        ("1", False, False, True),
        (None, False, True, False),  # then the workspace
        (None, True, False, True),
        (None, None, False, False),  # then the global setting
        ("maybe", None, False, False),  # an unreadable value is skipped
    ],
)
def test_the_first_setting_found_wins(tmp_path, env, workspace, global_, expected):
    environ = {} if env is None else {ENV_VAR: env}
    ws = _workspace(tmp_path, workspace)
    assert (
        typed_questions_on(
            ws, environ=environ, global_config_path=_global(tmp_path, global_)
        )
        is expected
    )


def test_both_configs_keep_the_setting(tmp_path):
    from lobster.config.global_config import GlobalProviderConfig
    from lobster.config.workspace_config import WorkspaceProviderConfig

    ws = _workspace(tmp_path)
    config = WorkspaceProviderConfig.load(ws)
    assert config.typed_questions is None
    config.typed_questions = False
    config.save(ws)
    assert WorkspaceProviderConfig.load(ws).typed_questions is False
    assert GlobalProviderConfig(typed_questions=False).typed_questions is False
    assert GlobalProviderConfig().typed_questions is None


def test_a_setting_that_cannot_be_read_means_on():
    from lobster.config.typed_questions import typed_questions_on

    assert typed_questions_on(12345, environ={}) is True  # not a path
