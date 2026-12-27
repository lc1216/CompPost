"""Start the unified CompPost workspace (no console, no .cmd)."""
import sys

from comppost_boot import launch

raise SystemExit(launch(sys.argv[1] if len(sys.argv) > 1 else "workspace"))
