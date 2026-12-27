# Micro-Toolchain Desktop Architecture

This skill guides the design, decoupling, and refactoring of scientific Python desktop applications (PyQt6/PySide6) into standalone micro-tools that can also plug into a unified master workspace.

## Core Architectural Rules

1. **Zero-Coupling Sub-Tools (domain layer)**: Every tool folder (e.g. `AIMDtools`, `Trajtools`) owns its **domain** logic: file parsers, physics kernels, plotting engines, UI view and standalone launcher (`main.py`). Never inline domain parsers into a shared package — see the "Shared Kernel" section below for the one sanctioned exception.
2. **Dual-Context Path Safety**: The `main.py` entry point inside every tool subfolder must resolve and inject the parent root directory into `sys.path` before local package imports. This guarantees direct execution from any directory without `ModuleNotFoundError`.
3. **Widget Contract Interface**: The primary UI class in `view.py` inherits from `QWidget` and takes `parent_widget=None` as its argument. This enables seamless embedding as a tab or stack page in the master application.
4. **Data Parser Migration (shared format layer)**: Generic trajectory/lattice formats (XYZ / `.cell` / CP2K `.out`) are parsed by the single shared implementation in `comppost_core.io`; tools keep a thin `*Parser` delegation class in their `utils.py` so existing call sites stay unchanged. Tool‑specific structure parsers (e.g. POSCAR/CIF) stay inside the tool.
5. **Decoupled Styling & Persistence**: Manage visual themes and preferences via a dedicated settings tool that persists configuration to disk (e.g. JSON in user home) and synchronizes both Qt stylesheets and Matplotlib runtime parameters.

## Shared Kernel (`comppost_core`) — sanctioned exception

Strict zero-coupling was creating pure duplication: `parseXYZSteps` / `parseCELLSteps` / `parseOUTSteps` were copied near-verbatim across `AIMDtools`, `PolyStraintools`, `HopTracktools` and `Trajtools` (12 function definitions), and four workers each re-declared the same Qt signal block — three of them accidentally shadowing `QThread.finished`.

**Decision (hybrid):** a single shared package, `comppost_core`, holds **infrastructure only**:

| Module | Contents | Not allowed here |
| --- | --- | --- |
| `worker.py` | `ComputeWorker` base class (`result` / `error` / `progress` signals, `stop()`, `publish_result()` contract check), `FunctionWorker`, `shutdown_worker()` lifecycle helper | any scientific computation |
| `cancellation.py` | Qt-free cooperative cancellation (`ComputeCancelled`, `check_cancel`) shared with pure kernels | any scientific computation |
| `results.py` | Result-payload dataclasses + field contracts (`validate_result`) | physics |
| `io.py` | Generic trajectory/lattice parsers: `parse_xyz_steps`, `parse_cell_steps`, `parse_out_steps` | physics, tool-specific structure formats |
| `pbc.py` | Trajectory preprocessing: triclinic-safe nearest image (`minimum_image_fractional`), adjacent-frame unwrapping (`unwrap_trajectory`) and COM drift removal (`remove_com_drift`) | physics analyses |
| `report.py` | PDF report assembly (figure collection + metrics tables) | physics |

Rules:

- Domain **physics kernels** stay per-tool. Tool-specific structure parsers stay in the tool's `utils.py`; only generic trajectory/lattice parsing lives in `comppost_core.io`.
- **PBC unwrapping** must go through `comppost_core.pbc.unwrap_trajectory` — never apply the minimum image to arbitrary (non-adjacent) frames. The helper searches the shortest Cartesian image for triclinic cells and reports steps close to half a box; it cannot detect true jumps larger than half a cell, so trajectory output must be dense enough.
- **COM drift correction** for trajectory analyses goes through `comppost_core.pbc.remove_com_drift`; tool UIs offer the shared modes `None`, `Fix Framework Drift`, and `Fix All Atoms Drift` and record the chosen mode in result metadata.
- Never name a worker's completion signal `finished` — it shadows `QThread.finished`. Subclass `ComputeWorker` and emit via `publish_result()` so the declared `result_contract` is enforced.
- Long-running loops must cooperate with cancellation: explicit workers check `isInterruptionRequested()`; pure kernels accept a `cancel_check=` callback and call `check_cancel()`. `closeEvent` calls `shutdown_worker()` (request interruption + wait) instead of deleting a running QThread. Widgets should not call `deleteLater()` on a still-running worker.
- Every tool's `main.py` already injects the repo root into `sys.path`, so `from comppost_core...` works in both standalone and aggregated contexts.

## Scientific Plotting Typography & Symbols

To ensure maximum cross-platform compatibility, prevent rendering artifacts, and maintain professional academic aesthetics in Matplotlib:

1. **Avoid LaTeX Escaping for Simple Math**: Do NOT use complex LaTeX wrapping (`\(...\)`, `\mathrm{}`, etc.) for simple labels. This often causes backslash leakage (e.g., `\(q_4\)` or `\(d_{\mathrm{M-M}}\)` appearing literally on axes).
2. **Use Plain Unicode**: Rely on plain text and standard Unicode characters for subscripts, superscripts, and scientific symbols.
* **Good**: `q₄`, `q₆`, `d(M-M)`, `Å`, `≥`, `P(τ)`, `Γ = 0.233 ps⁻¹`
* **Bad**: `\(q_4\)`, `\(d_{\mathrm{M-M}}\)`, `\(\mathrm{\AA}\)`, `P(\tau)`


3. **Disable Scientific Notation Offsets**: Highly symmetric systems (e.g., identical atomic volumes, narrow-variance distances) cause near-zero-variance distributions, triggering Matplotlib's default `useOffset=True` which adds unreadable `1e-6+...` or `+3.822e1` floating scientific artifacts at the edges of axes. Always explicitly disable this for numeric axes:
```python
from matplotlib.ticker import ScalarFormatter
ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
ax.xaxis.set_major_formatter(ScalarFormatter(useOffset=False))
```



## Standard Micro-Tool Structure

```text
tools/
├── __init__.py           # Exports primary ToolMainWidget
├── main.py               # Standalone desktop executable (with path protection)
├── view.py               # Main UI layout and interaction handlers
├── worker.py             # (Optional) QThread calculation workers
├── plots.py              # (Optional) Matplotlib scientific plotting classes
├── utils.py / core.py    # Self-contained format parsers and domain math solvers
└── requirements.txt      # Dependency specification
```

## Implementation Templates

### 1. Standalone Entry (`main.py`)

```python
import sys
import os
import warnings
warnings.filterwarnings("ignore")

# 4-line dynamic root resolution pattern
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from PyQt6.QtWidgets import QApplication, QMainWindow
from PyQt6.QtGui import QFont
from tools.view import MainWidget

class StandaloneWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Suite - Standalone")
        self.resize(1360, 820)
        self.setCentralWidget(MainWidget(self))

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = StandaloneWindow()
    win.show()
    sys.exit(app.exec())
```

### 2. Module Export (`__init__.py`)

```python
from tools.view import MainWidget

__all__ = ['MainWidget']
```

### 3. Master Aggregator Pattern (`MasterApp.py`)

```python
from PyQt6.QtWidgets import QMainWindow, QStackedWidget, QTabBar, QVBoxLayout, QWidget
from toolsA import MainWidgetA
from toolsB import MainWidgetB

class MasterWorkspaceApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.routes = [
            {"name": "Tool A", "class": MainWidgetA, "instance": None},
            {"name": "Tool B", "class": MainWidgetB, "instance": None},
        ]
        self.init_ui()

    def switch_module(self, index):
        self.stack.setCurrentIndex(index)
        route = self.routes[index]
        if route["instance"] is None:
            container = self.pages[index]
            lay = QVBoxLayout(container)
            instance = route["class"](container)
            lay.addWidget(instance)
            route["instance"] = instance
```

## Refactoring Workflow

1. Identify discrete functional domains from the monolithic codebase.
2. Create dedicated `tools/` package directories for each domain.
3. Migrate and encapsulate domain-specific file parsing functions into `tools/utils.py`.
4. Wrap the primary interface as a `MainWidget(QWidget)` inside `view.py`.
5. Add the 4-line path resolution template in `tools/main.py`.
6. Update the master application aggregator imports to reference the new decoupled packages.
7. Verify standalone execution of each tool before validating aggregated workspace integration.
