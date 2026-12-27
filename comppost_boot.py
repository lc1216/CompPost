"""Stdlib-only bootstrap for CompPost ``Start-*.pyw`` double-click launchers.

Windows associates ``.pyw`` with the signed ``pyw.exe`` launcher, so opening a
``.pyw`` file does not invoke the ``.cmd`` unknown-publisher path and shows no
console window.  This module locates a Python environment that can import the
CompPost GUI dependencies and starts the real tool with ``pythonw.exe``.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

TOOL_SCRIPTS = {
    "workspace": ("CompPost Suite", "comppost_workspace.py"),
    "aimd": ("AIMDtools", "AIMDtools/main.py"),
    "traj": ("Trajtools", "Trajtools/main.py"),
    "chgcar": ("Chgcartools", "Chgcartools/main.py"),
    "pdos": ("PDOStools", "PDOStools/main.py"),
    "hoptrack": ("HopTracktools", "HopTracktools/main.py"),
    "polystrain": ("PolyStraintools", "PolyStraintools/main.py"),
    "settings": ("Settingstools", "Settingstools/main.py"),
}


def _say(text):
    """Print when a console/stdout exists; silently ignore under pythonw."""
    if sys.stdout is None:
        return
    try:
        print(text)
    except Exception:
        pass


def _show_error(message, title="CompPost"):
    _say(message)
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, message, title, 0x10)
        except Exception:
            pass


def _probe(python, python_args, root):
    import_line = (
        f"import sys; sys.path.insert(0, {str(root)!r}); "
        "import PyQt6.QtWidgets, numpy, scipy, matplotlib, pymatgen"
    )
    flags = 0
    if os.name == "nt":
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        result = subprocess.run(
            [str(python), *python_args, "-c", import_line],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, timeout=20, creationflags=flags,
        )
    except Exception:
        return False
    return result.returncode == 0


def _describe(python, python_args=(), gui=None, gui_args=None):
    python = Path(str(python)).expanduser()
    if not python.is_file():
        return None
    gui = Path(gui) if gui else python.with_name("pythonw.exe")
    if not gui.is_file():
        gui = python
    return {
        "python": python,
        "python_args": list(python_args),
        "gui": gui,
        "gui_args": list(python_args if gui_args is None else gui_args),
    }


def _candidate_paths(root, env):
    """Yield (python path, args, gui path or None, gui args or None)."""
    override = env.get("COMPPOST_PYTHON")
    if override:
        yield Path(os.path.expandvars(override)), (), None, None

    for rel in (".venv/Scripts/python.exe", "venv/Scripts/python.exe",
                "runtime/python.exe"):
        yield root / rel, (), None, None

    conda_env = env.get("COMPPOST_CONDA_ENV") or "ml"
    conda_roots = [
        Path(r"D:\anaconda"),
        Path(env.get("USERPROFILE", "")) / "anaconda3",
        Path(env.get("USERPROFILE", "")) / "miniconda3",
        Path(env.get("LOCALAPPDATA", "")) / "anaconda3",
        Path(env.get("LOCALAPPDATA", "")) / "miniconda3",
        Path(r"C:\ProgramData\anaconda3"),
        Path(r"C:\ProgramData\miniconda3"),
        Path(r"C:\anaconda3"),
    ]
    for base in conda_roots:
        if not str(base):
            continue
        yield base / "envs" / conda_env / "python.exe", (), None, None

    conda_prefix = env.get("CONDA_PREFIX")
    if conda_prefix:
        yield Path(conda_prefix) / "python.exe", (), None, None

    py = shutil.which("py")
    if py:
        pyw = Path(py).with_name("pyw.exe")
        yield Path(py), ("-3",), (pyw if pyw.is_file() else None), ("-3",)
    python = shutil.which("python")
    if python:
        yield Path(python), (), None, None


def find_python(root=None, env=None):
    """Return info for the first Python that can import CompPost GUI deps."""
    root = Path(root or Path(__file__).resolve().parent).resolve()
    env = os.environ if env is None else env
    seen = set()
    for python, python_args, gui, gui_args in _candidate_paths(root, env):
        try:
            key = (str(Path(python).resolve()), tuple(python_args))
        except OSError:
            key = (str(python), tuple(python_args))
        if key in seen:
            continue
        seen.add(key)
        info = _describe(python, python_args, gui, gui_args)
        if info is None:
            continue
        if _probe(info["python"], info["python_args"], root):
            return info
    return None


def launch(tool, root=None, env=None, show_error=True):
    """Launch one CompPost tool via pythonw; returns 0 on success."""
    root = Path(root or Path(__file__).resolve().parent).resolve()
    env = os.environ if env is None else env
    if tool not in TOOL_SCRIPTS:
        message = (
            f"[CompPost] Unknown tool: {tool!r}\n"
            "Valid tools: " + ", ".join(TOOL_SCRIPTS))
        if show_error:
            _show_error(message)
        else:
            _say(message)
        return 2

    tool_name, script = TOOL_SCRIPTS[tool]
    entry = root / script
    if not entry.is_file():
        message = f"[CompPost] Entry script not found: {entry}"
        if show_error:
            _show_error(message)
        else:
            _say(message)
        return 1

    info = find_python(root, env)
    if info is None:
        message = (
            f"[CompPost] No usable Python environment found for {tool_name}.\n\n"
            "Install the project dependencies:\n"
            f'  python -m pip install -e "{root}"\n\n'
            "Or set COMPPOST_PYTHON to a working python.exe, e.g.\n"
            "  set COMPPOST_PYTHON=D:\\anaconda\\envs\\ml\\python.exe\n"
            "Conda environments are searched for name "
            f"'{env.get('COMPPOST_CONDA_ENV') or 'ml'}'; override with COMPPOST_CONDA_ENV.")
        if show_error:
            _show_error(message)
        else:
            _say(message)
        return 1

    _say(f"[CompPost] Tool: {tool_name}")
    _say(f'[CompPost] Python: "{info["python"]}"')
    _say(f'[CompPost] GUI Python: "{info["gui"]}"')
    _say(f'[CompPost] Entry: "{entry}"')
    if env.get("COMPPOST_DRY_RUN"):
        return 0

    try:
        subprocess.Popen(
            [str(info["gui"]), *info["gui_args"], str(entry)],
            cwd=str(root), stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            close_fds=True,
            creationflags=(getattr(subprocess, "DETACHED_PROCESS", 0)
                           | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
            if os.name == "nt" else 0,
        )
    except Exception as exc:
        message = f"[CompPost] Failed to start {tool_name}: {exc}"
        if show_error:
            _show_error(message)
        else:
            _say(message)
        return 1
    return 0
