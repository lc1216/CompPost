"""Command-line entry for the standalone Settingstools window."""
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)


def main(argv=None):
    from Settingstools.view import SettingsMainWidget
    from comppost_launch import run_tool

    return run_tool(
        "Settingstools", SettingsMainWidget,
        title="Settingstools - Modern UI & Theme Manager",
        size=(1100, 680), argv=argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
