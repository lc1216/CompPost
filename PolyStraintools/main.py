"""Command-line entry for the standalone PolyStraintools window."""
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)


def main(argv=None):
    from PolyStraintools.view import PolyStrainMainWidget
    from comppost_launch import run_tool

    return run_tool(
        "PolyStraintools", PolyStrainMainWidget,
        title="PolyStraintools - Dynamic Polyhedral Strain & Lattice Breathing Suite",
        size=(1400, 840), argv=argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
