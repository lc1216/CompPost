"""Settings persistence: validation, corrupt-file fallback and atomic save."""
import json

import Settingstools.manager as manager


def test_save_and_load_roundtrip(tmp_path, monkeypatch):
    path = tmp_path / "settings.json"
    monkeypatch.setattr(manager, "CONFIG_PATH", str(path))

    assert manager.ThemeManager.save_config(manager.DEFAULT_THEME, "Consolas", 12) is True
    assert manager.ThemeManager.last_error is None
    cfg = manager.ThemeManager.load_saved_config()
    assert cfg == {"theme": manager.DEFAULT_THEME, "font": "Consolas", "size": 12}


def test_load_corrupt_config_falls_back(tmp_path, monkeypatch):
    path = tmp_path / "settings.json"
    path.write_text("{not valid json", encoding="utf-8")
    monkeypatch.setattr(manager, "CONFIG_PATH", str(path))

    cfg = manager.ThemeManager.load_saved_config()
    assert cfg == {
        "theme": manager.DEFAULT_THEME,
        "font": manager.DEFAULT_FONT,
        "size": manager.DEFAULT_SIZE,
    }
    assert manager.ThemeManager.last_error


def test_load_invalid_values_are_ignored(tmp_path, monkeypatch):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"theme": "99. Bad", "font": "", "size": 999}), encoding="utf-8")
    monkeypatch.setattr(manager, "CONFIG_PATH", str(path))

    cfg = manager.ThemeManager.load_saved_config()
    assert cfg["theme"] == manager.DEFAULT_THEME
    assert cfg["font"] == manager.DEFAULT_FONT
    assert cfg["size"] == manager.DEFAULT_SIZE


def test_save_rejects_invalid_values(tmp_path, monkeypatch):
    path = tmp_path / "settings.json"
    monkeypatch.setattr(manager, "CONFIG_PATH", str(path))

    assert manager.ThemeManager.save_config("99. Bad", "Segoe UI", 10) is False
    assert manager.ThemeManager.last_error
    assert not path.exists()

    assert manager.ThemeManager.save_config(manager.DEFAULT_THEME, "Segoe UI", 999) is False
    assert not path.exists()
