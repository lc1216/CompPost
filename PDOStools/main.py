"""Command-line entry for the standalone PDOStools window."""
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)


def main(argv=None):
    from PDOStools.view import PDOSMainWidget
    from comppost_launch import run_tool

    return run_tool(
        "PDOStools", PDOSMainWidget,
        title="PDOStools - Projected Density of States & Catalytic Band Center Suite",
        size=(1380, 850), argv=argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
