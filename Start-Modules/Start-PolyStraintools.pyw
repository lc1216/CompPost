"""Start the standalone PolyStraintools GUI (no console, no .cmd)."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from comppost_boot import launch

raise SystemExit(launch("polystrain"))
