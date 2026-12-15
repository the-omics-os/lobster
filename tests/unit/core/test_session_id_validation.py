"""Session folder ids are validated once, before filesystem use at every caller."""

import re

import pytest

from lobster.core import session_identity

# A fixed id, not uuid4(): parametrize ids must be equal in every xdist worker.
A_UUID = "0b8e2f4c-6d1a-4c3e-9f57-2a1b3c4d5e6f"
ERROR_EN = (
    "Session ID must be one folder name without path separators or control characters."
)
ERROR_ZH = "会话 ID 必须是单个文件夹名，不能包含路径分隔符或控制字符。"
INVALID_IDS = [
    "",
    ".",
    "..",
    "/absolute",
    "a/b",
    "a\\b",
    "\\rooted",
    "C:relative",
    "C:\\absolute",
    "C:/absolute",
    "\\\\server\\share",
    "//server/share",
    "bad\x00name",
    "bad\nname",
    "bad\rname",
    "bad\tname",
    "bad\x1bname",
    "bad\x7fname",
    "bad\x85name",
    "bad\u200bname",
]


@pytest.mark.parametrize("session_id", INVALID_IDS)
def test_invalid_session_ids_are_rejected_on_every_platform(session_id, monkeypatch):
    import lobster.i18n as i18n

    monkeypatch.setattr(i18n, "_LANG", "en")
    with pytest.raises(ValueError, match=re.escape(ERROR_EN)):
        session_identity.validate_session_id(session_id)


@pytest.mark.parametrize(
    "session_id",
    [A_UUID, "session_20261211_123456", "command", "project.alpha-1", "名字"],
)
def test_valid_session_ids_are_returned_unchanged(session_id):
    assert session_identity.validate_session_id(session_id) == session_id


@pytest.mark.parametrize("lang, message", [("en", ERROR_EN), ("zh", ERROR_ZH)])
def test_recorder_and_resume_use_the_same_localized_validation(
    tmp_path, monkeypatch, lang, message
):
    import lobster.i18n as i18n
    from lobster.cli_internal.commands.heavy.session_infra import (
        resolve_session_continuation,
    )
    from lobster.testing.tool_call_recorder import open_tool_call_log

    monkeypatch.setattr(i18n, "_LANG", lang)
    for operation in (
        lambda: session_identity.validate_session_id(".."),
        lambda: open_tool_call_log(tmp_path, ".."),
        lambda: resolve_session_continuation(tmp_path, ".."),
    ):
        with pytest.raises(ValueError) as caught:
            operation()
        assert str(caught.value) == message
    assert not (tmp_path / ".lobster").exists()


@pytest.mark.parametrize("session_id", INVALID_IDS)
def test_resume_refuses_invalid_ids_before_selecting_paths(tmp_path, session_id):
    from lobster.cli_internal.commands.heavy.session_infra import (
        resolve_session_continuation,
    )

    with pytest.raises(ValueError):
        resolve_session_continuation(tmp_path, session_id)
    assert not list(tmp_path.iterdir())


def test_latest_resume_refuses_a_crafted_legacy_filename(tmp_path):
    from lobster.cli_internal.commands.heavy.session_infra import (
        get_latest_session_id,
        resolve_session_continuation,
    )

    crafted = tmp_path / "session_...json"
    crafted.write_text("{}")
    assert crafted.stem.removeprefix("session_") == ".."
    for operation in (
        lambda: get_latest_session_id(tmp_path),
        lambda: resolve_session_continuation(tmp_path, "latest"),
    ):
        with pytest.raises(ValueError):
            operation()
    assert crafted.read_text() == "{}"


@pytest.fixture
def client_factory(monkeypatch):
    from lobster.core import client as client_module

    seen = []
    monkeypatch.setattr(
        client_module,
        "create_bioinformatics_graph",
        lambda **kwargs: (seen.append(kwargs) or object(), {}),
    )
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-not-a-key")
    monkeypatch.delenv("LOBSTER_TOOL_CALL_LOG", raising=False)
    return client_module.AgentClient, seen


@pytest.mark.parametrize("injected", [False, True])
@pytest.mark.parametrize(
    "bad_id", ["", "..", "a/b", "a\\b", "C:relative", "absolute", "bad\nname"]
)
def test_client_refuses_bad_ids_before_both_session_mkdir_paths(
    tmp_path, client_factory, injected, bad_id, monkeypatch
):
    import lobster.i18n as i18n
    from lobster.core.runtime.data_manager import DataManagerV2

    monkeypatch.setattr(i18n, "_LANG", "en")
    client, seen = client_factory
    workspace = tmp_path / "workspace"
    manager = DataManagerV2(workspace_path=workspace) if injected else None
    session_id = str(tmp_path / "outside") if bad_id == "absolute" else bad_id
    with pytest.raises(ValueError, match=re.escape(ERROR_EN)):
        client(
            workspace_path=workspace,
            data_manager=manager,
            session_id=session_id,
            provider_override="bedrock",
        )
    assert seen == []
    assert not (workspace / ".lobster" / "sessions").exists()
    assert not (tmp_path / "outside").exists()


@pytest.mark.parametrize("session_id", [None, "project.alpha-1", A_UUID])
def test_client_keeps_generated_and_valid_session_ids(
    tmp_path, client_factory, session_id
):
    client, _ = client_factory
    instance = client(
        workspace_path=tmp_path, session_id=session_id, provider_override="bedrock"
    )
    if session_id is None:
        assert re.fullmatch(r"session_\d{8}_\d{6}", instance.session_id)
    else:
        assert instance.session_id == session_id
    assert instance._session_dir.is_dir()


@pytest.mark.parametrize("injected", [False, True])
@pytest.mark.parametrize("link", ["session", "parent"])
def test_client_refuses_session_paths_linked_outside_before_use(
    tmp_path, client_factory, injected, link, monkeypatch
):
    from lobster.core import export_scope
    from lobster.core.runtime.data_manager import DataManagerV2

    monkeypatch.setattr(export_scope, "_EXPORT_ROOTS", ())
    client, seen = client_factory
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    manager = DataManagerV2(workspace_path=workspace) if injected else None
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "keep.txt"
    sentinel.write_text("unchanged")
    sessions = workspace / ".lobster" / "sessions"
    if link == "parent":
        sessions.parent.mkdir(parents=True, exist_ok=True)
        sessions.symlink_to(outside, target_is_directory=True)
    else:
        sessions.mkdir(parents=True, exist_ok=True)
        (sessions / "safe").symlink_to(outside, target_is_directory=True)
    with pytest.raises(export_scope.WorkspaceExportError):
        client(
            workspace_path=workspace,
            session_id="safe",
            data_manager=manager,
            provider_override="bedrock",
        )
    assert seen == []
    assert set(outside.iterdir()) == {sentinel}
    assert sentinel.read_text() == "unchanged"


@pytest.mark.parametrize("injected", [False, True])
@pytest.mark.parametrize("linked", [False, True])
def test_client_keeps_session_paths_inside_workspace_working(
    tmp_path, client_factory, injected, linked
):
    from lobster.core.runtime.data_manager import DataManagerV2

    client, _ = client_factory
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    manager = DataManagerV2(workspace_path=workspace) if injected else None
    if linked:
        target = workspace / "inside"
        target.mkdir()
        sessions = workspace / ".lobster" / "sessions"
        sessions.mkdir(parents=True, exist_ok=True)
        (sessions / "safe").symlink_to(target, target_is_directory=True)
    instance = client(
        workspace_path=workspace,
        session_id="safe",
        data_manager=manager,
        provider_override="bedrock",
    )
    assert instance._session_dir.is_dir()
