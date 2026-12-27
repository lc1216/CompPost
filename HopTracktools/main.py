"""Command-line entry for the standalone HopTracktools window."""
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)


def main(argv=None):
    from HopTracktools.view import HopTrackMainWidget
    from comppost_launch import run_tool

    return run_tool(
        "HopTracktools", HopTrackMainWidget,
        title="HopTracktools - Dynamic Ion Hopping & Voronoi Bottleneck Suite",
        size=(1380, 840), argv=argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
