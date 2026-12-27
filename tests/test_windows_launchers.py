"""Windows cmd launchers: dry-run detection and per-tool wrappers."""
import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows cmd launchers")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _run_cmd(command, env_extra=None):
    env = os.environ.copy()
    env.update({"COMPPOST_DRY_RUN": "1", "COMPPOST_NO_PAUSE": "1"})
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        ["cmd", "/c", command], cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        env=env, capture_output=True, text=True, timeout=120,
    )


def test_start_cmd_dry_run_selects_tool_and_python():
    result = _run_cmd("Start-CompPost.cmd aimd", {"COMPPOST_PYTHON": sys.executable})
    assert result.returncode == 0, result.stderr
    assert "Tool: AIMDtools" in result.stdout
    assert "AIMDtools\\main.py" in result.stdout


def test_per_tool_cmd_wrapper_dry_run():
    result = _run_cmd("Start-Settingstools.cmd", {"COMPPOST_PYTHON": sys.executable})
    assert result.returncode == 0, result.stderr
    assert "Tool: Settingstools" in result.stdout


def test_start_cmd_rejects_unknown_tool():
    result = _run_cmd("Start-CompPost.cmd not-a-tool", {"COMPPOST_PYTHON": sys.executable})
    assert result.returncode == 2
    assert "Unknown tool" in result.stdout


def test_shortcuts_exist_for_menu_and_all_tools():
    names = [
        "Start-CompPost.lnk",
        "Start-AIMDtools.lnk",
        "Start-Trajtools.lnk",
        "Start-Chgcartools.lnk",
        "Start-PDOStools.lnk",
        "Start-HopTracktools.lnk",
        "Start-PolyStraintools.lnk",
        "Start-Settingstools.lnk",
    ]
    for name in names:
        path = os.path.join(ROOT, name)
        assert os.path.isfile(path), name
        assert os.path.getsize(path) > 0, name
