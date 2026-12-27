"""Command-line entry for the standalone Trajtools window."""
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)


def main(argv=None):
    from Trajtools.view import TrajExtractWidget
    from comppost_launch import run_tool

    return run_tool(
        "Trajtools", TrajExtractWidget,
        title="Trajtools - Trajectory Slicing & Advanced Polyhedral Suite",
        size=(1360, 820), argv=argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
