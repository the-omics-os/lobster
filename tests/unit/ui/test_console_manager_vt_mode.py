"""Both Rich consoles write ANSI once VT mode is on; otherwise Rich picks the Win32 path."""

from __future__ import annotations

import types

import pytest

import lobster.ui.console_manager as cm
from lobster.cli_internal import process_group as pg


@pytest.mark.parametrize("vt_on, legacy_windows", [(True, False), (False, None)])
def test_consoles_follow_the_vt_mode_result(monkeypatch, vt_on, legacy_windows):
    seen = []
    monkeypatch.setattr(pg, "enable_vt_output", lambda: vt_on)
    monkeypatch.setattr(cm, "HistoryConsole", lambda **kw: seen.append(kw))
    monkeypatch.setattr(cm, "Console", lambda **kw: seen.append(kw))

    cm.LobsterConsoleManager._setup_consoles(types.SimpleNamespace())

    assert [kw["legacy_windows"] for kw in seen] == [legacy_windows, legacy_windows]
