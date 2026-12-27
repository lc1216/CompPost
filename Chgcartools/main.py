"""Command-line entry for the standalone Chgcartools window."""
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)


def main(argv=None):
    from Chgcartools.view import ChgcarMainWidget
    from comppost_launch import run_tool

    return run_tool(
        "Chgcartools", ChgcarMainWidget,
        title="Chgcartools - Planar Average, Work Function & Charge Transfer Suite",
        size=(1420, 880), argv=argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
