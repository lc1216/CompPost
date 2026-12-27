"""Stdlib .pyw bootstrap launcher tests (no .cmd, no shortcuts)."""
import glob
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_boot_dry_run_reports_tool_and_python(monkeypatch, capsys):
    from comppost_boot import launch

    monkeypatch.setenv("COMPPOST_PYTHON", sys.executable)
    monkeypatch.setenv("COMPPOST_DRY_RUN", "1")
    assert launch("workspace") == 0
    out = capsys.readouterr().out
    assert "Tool: CompPost Suite" in out
    assert "comppost_workspace.py" in out
    assert "GUI Python:" in out


def test_boot_rejects_unknown_tool_without_gui_error(monkeypatch, capsys):
    from comppost_boot import launch

    monkeypatch.setenv("COMPPOST_PYTHON", sys.executable)
    monkeypatch.setenv("COMPPOST_DRY_RUN", "1")
    assert launch("not-a-tool", show_error=False) == 2
    out = capsys.readouterr().out
    assert "Unknown tool" in out


def _run_entry(script, *args):
    env = os.environ.copy()
    env.update({
        "COMPPOST_PYTHON": sys.executable,
        "COMPPOST_DRY_RUN": "1",
    })
    return subprocess.run(
        [sys.executable, os.path.join(ROOT, script), *args],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=120,
    )


def test_pyw_entry_opens_workspace_by_default():
    result = _run_entry("Start-CompPost.pyw")
    assert result.returncode == 0, result.stderr
    assert "Tool: CompPost Suite" in result.stdout
    assert "comppost_workspace.py" in result.stdout


def test_pyw_entry_accepts_tool_argument():
    result = _run_entry("Start-CompPost.pyw", "aimd")
    assert result.returncode == 0, result.stderr
    assert "Tool: AIMDtools" in result.stdout
    assert "AIMDtools\\main.py" in result.stdout


@pytest.mark.parametrize("name", [
    "Start-CompPost.pyw",
    "Start-Modules/Start-AIMDtools.pyw",
    "Start-Modules/Start-Trajtools.pyw",
    "Start-Modules/Start-Chgcartools.pyw",
    "Start-Modules/Start-PDOStools.pyw",
    "Start-Modules/Start-HopTracktools.pyw",
    "Start-Modules/Start-PolyStraintools.pyw",
    "Start-Modules/Start-Settingstools.pyw",
])
def test_every_pyw_launcher_entry_passes_dry_run(name):
    result = _run_entry(name)
    assert result.returncode == 0, result.stderr
    assert "[CompPost] Tool:" in result.stdout
    assert "[CompPost] Entry:" in result.stdout


def test_only_workspace_launcher_stays_at_root():
    root_launchers = sorted(
        os.path.basename(p)
        for p in glob.glob(os.path.join(ROOT, "Start-*.pyw"))
    )
    assert root_launchers == ["Start-CompPost.pyw"]
