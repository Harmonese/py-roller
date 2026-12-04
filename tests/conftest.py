"""Tests never read or overwrite a user's saved CLI preferences."""

import pytest


@pytest.fixture(autouse=True)
def isolated_cli_preferences(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "settings"))
