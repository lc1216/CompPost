"""Command-line entry for the standalone AIMDtools window."""
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)


def main(argv=None):
    from AIMDtools.view import AIMDMainWidget
    from comppost_launch import run_tool

    return run_tool(
        "AIMDtools", AIMDMainWidget,
        title="AIMDtools - Transport & Free Energy Landscape Suite",
        size=(1420, 860), argv=argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
