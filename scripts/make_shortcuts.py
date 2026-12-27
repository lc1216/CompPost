"""Create Windows .lnk shortcuts for double-click launch (avoids ShellExecute cmd warnings).

The shortcuts target the signed Microsoft ``cmd.exe`` and pass the matching
``Start-*.cmd`` script as an argument, so cmd.exe runs the batch file directly
instead of Windows ShellExecute executing a command script.  Re-run this script
from any Python after moving the repository to regenerate absolute paths.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path


TOOLS = (
    ("CompPost", "Start-CompPost.cmd"),
    ("AIMDtools", "Start-AIMDtools.cmd"),
    ("Trajtools", "Start-Trajtools.cmd"),
    ("Chgcartools", "Start-Chgcartools.cmd"),
    ("PDOStools", "Start-PDOStools.cmd"),
    ("HopTracktools", "Start-HopTracktools.cmd"),
    ("PolyStraintools", "Start-PolyStraintools.cmd"),
    ("Settingstools", "Start-Settingstools.cmd"),
)


def _ps_quote(path):
    return "'" + str(path).replace("'", "''") + "'"


def create_shortcuts(root=None):
    root = Path(root or Path(__file__).resolve().parents[1]).resolve()
    cmd_exe = os.environ.get("ComSpec") or r"C:\Windows\System32\cmd.exe"
    if not Path(cmd_exe).exists():
        raise FileNotFoundError(f"cmd.exe not found: {cmd_exe}")

    lines = ["$ErrorActionPreference = 'Stop'", "$ws = New-Object -ComObject WScript.Shell"]
    created = []
    for name, script_name in TOOLS:
        script_path = root / script_name
        if not script_path.exists():
            raise FileNotFoundError(f"launcher script not found: {script_path}")
        shortcut = root / f"Start-{name}.lnk" if name != "CompPost" else root / "Start-CompPost.lnk"
        args = f'/c ""{script_path}""'
        lines.extend([
            f"$sc = $ws.CreateShortcut({_ps_quote(shortcut)})",
            f"$sc.TargetPath = {_ps_quote(cmd_exe)}",
            f"$sc.Arguments = {_ps_quote(args)}",
            f"$sc.WorkingDirectory = {_ps_quote(root)}",
            "$sc.WindowStyle = 1",
            "$sc.Description = 'CompPost standalone launcher'",
            "$sc.Save()",
        ])
        created.append(shortcut)
    ps = shutil.which("powershell") or shutil.which("pwsh") or "powershell.exe"
    subprocess.run(
        [ps, "-NoProfile", "-NonInteractive", "-Command", "\n".join(lines)],
        check=True,
    )
    return created


def main():
    for shortcut in create_shortcuts():
        print(f"Created {shortcut.name}")


if __name__ == "__main__":
    main()
