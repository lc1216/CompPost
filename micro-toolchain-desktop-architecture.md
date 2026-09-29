---

name: micro-toolchain-desktop-architecture
description: Architect, decouple, and refactor monolithic PyQt6/PySide scientific desktop applications into self-contained micro-tool suites. Each sub-tool operates independently with its own entry point and can be aggregated into a unified master workspace.

---

# Micro-Toolchain Desktop Architecture

This skill guides the design, decoupling, and refactoring of scientific Python desktop applications (PyQt6/PySide6) into standalone micro-tools that can also plug into a unified master workspace.

## Core Architectural Rules

1. **Zero-Coupling Sub-Tools**: Every tool folder (e.g. `AIMDtools`, `Trajtools`) must be completely self-contained. It contains its own file parsers, UI view, plotting engines, background workers, and standalone launcher (`main.py`). Never allow sub-tools to import from an external shared utility package.
2. **Dual-Context Path Safety**: The `main.py` entry point inside every tool subfolder must resolve and inject the parent root directory into `sys.path` before local package imports. This guarantees direct execution from any directory without `ModuleNotFoundError`.
3. **Widget Contract Interface**: The primary UI class in `view.py` inherits from `QWidget` and takes `parent_widget=None` as its argument. This enables seamless embedding as a tab or stack page in the master application.
4. **Data Parser Inward Migration**: Do not maintain a shared monolithic utility like `cv_utils.py`. Migrate and inline only the necessary format parsing routines directly into each tool's `utils.py` or `core.py`.
5. **Decoupled Styling & Persistence**: Manage visual themes and preferences via a dedicated settings tool that persists configuration to disk (e.g. JSON in user home) and synchronizes both Qt stylesheets and Matplotlib runtime parameters.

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
        self.setWindowTitle(" Suite - Standalone")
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
from tools import MainWidget
from tools import MainWidget

class MasterWorkspaceApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.routes = [
            {"name": "Tool A", "class": MainWidget, "instance": None},
            {"name": "Tool B", "class": MainWidget, "instance": None},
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
