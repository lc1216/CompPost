# Micro-Toolchain Desktop Architecture

This skill guides the design, decoupling, and refactoring of scientific Python desktop applications (PyQt6/PySide6) into standalone micro-tools launched from the command line.

## Core Architectural Rules

1. **Zero-Coupling Sub-Tools (domain layer)**: Every tool folder (e.g. `AIMDtools`, `Trajtools`) owns its **domain** logic: file parsers, physics kernels, plotting engines, UI view and standalone launcher (`main.py`). Never inline domain parsers into a shared package — see the "Shared Kernel" section below for the one sanctioned exception. Shared desktop startup lives in the top-level `comppost_launch.py` (QApplication, saved theme, per-tool PDF action and top-level worker cleanup), keeping each `main.py` a few lines long.
2. **Dual-Context Path Safety**: The `main.py` entry point inside every tool subfolder must resolve and inject the parent root directory into `sys.path` before local package imports. This guarantees direct execution from any directory without `ModuleNotFoundError`.
3. **Widget Contract Interface**: The primary UI class in `view.py` inherits from `QWidget` and takes `parent_widget=None` as its argument. This enables seamless embedding as a tab or stack page in the master application.
4. **Data Parser Migration (shared format layer)**: Generic trajectory/lattice formats (XYZ / `.cell` / CP2K `.out`) are parsed by the single shared implementation in `comppost_core.io`; tools keep a thin `*Parser` delegation class in their `utils.py` so existing call sites stay unchanged. Tool‑specific structure parsers (e.g. POSCAR/CIF) stay inside the tool.
5. **Decoupled Styling & Persistence**: Manage visual themes and preferences via a dedicated settings tool that persists configuration to disk (e.g. JSON in user home) and synchronizes both Qt stylesheets and Matplotlib runtime parameters.

## Shared Kernel (`comppost_core`) — sanctioned exception

Strict zero-coupling was creating pure duplication: `parseXYZSteps` / `parseCELLSteps` / `parseOUTSteps` were copied near-verbatim across `AIMDtools`, `PolyStraintools`, `HopTracktools` and `Trajtools` (12 function definitions), and four workers each re-declared the same Qt signal block — three of them accidentally shadowing `QThread.finished`.

**Decision (hybrid):** a single shared package, `comppost_core`, holds **infrastructure only**:

| Module | Contents | Not allowed here |
| --- | --- | --- |
| `worker.py` | `ComputeWorker` base class (`result` / `error` / `progress` signals, `stop()`, `publish_result()` contract check), `FunctionWorker`, `shutdown_worker()` / `shutdown_workers()` lifecycle helpers; finished workers auto-release via `deleteLater` | any scientific computation |
| `cancellation.py` | Qt-free cooperative cancellation (`ComputeCancelled`, `check_cancel`) shared with pure kernels | any scientific computation |
| `results.py` | Result-payload dataclasses + field contracts (`validate_result`) | physics |
| `io.py` | Generic trajectory/lattice parsers: `parse_xyz_steps`, `parse_cell_steps`, `parse_out_steps` | physics, tool-specific structure formats |
| `pbc.py` | Trajectory preprocessing: triclinic-safe nearest image (`minimum_image_fractional`), adjacent-frame unwrapping (`unwrap_trajectory`) and COM drift removal (`remove_com_drift`) | physics analyses |
| `report.py` | PDF report assembly (figure collection + metrics tables) | physics |

Rules:

- Domain **physics kernels** stay per-tool. Tool-specific structure parsers stay in the tool's `utils.py`; only generic trajectory/lattice parsing lives in `comppost_core.io`.
- **PBC unwrapping** must go through `comppost_core.pbc.unwrap_trajectory` — never apply the minimum image to arbitrary (non-adjacent) frames. The helper searches the shortest Cartesian image for triclinic cells and reports steps close to half a box; it cannot detect true jumps larger than half a cell, so trajectory output must be dense enough.
- **COM drift correction** for trajectory analyses goes through `comppost_core.pbc.remove_com_drift`; tool UIs offer the shared modes `None`, `Fix Framework Drift`, and `Fix All Atoms Drift` and record the chosen mode in result metadata.
- Large view files keep UI construction in `view.py`; cohesive action groups (exports, plot dispatch, rendering) live in per-tool mixin modules (`exports.py`, `plot_dispatch.py`, `plots.py`) and are composed into the widget class.
- Never name a worker's completion signal `finished` — it shadows `QThread.finished`. Subclass `ComputeWorker` and emit via `publish_result()` so the declared `result_contract` is enforced.
- Long-running loops must cooperate with cancellation: explicit workers check `isInterruptionRequested()`; pure kernels accept a `cancel_check=` callback and call `check_cancel()`. Top-level windows (`comppost_launch.ToolWindow` and `comppost_workspace.CompPostWorkspaceWindow`) call `shutdown_workers(self, timeout_ms=3000)` in `closeEvent`: after 3 s still-running workers trigger a warning dialog and the close path finishes waiting safely. Child widget `closeEvent` methods are **not** delivered when a top-level window closes. Widgets should not call `deleteLater()` on a still-running worker.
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
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)


def main(argv=None):
    from tools.view import MainWidget
    from comppost_launch import run_tool

    return run_tool(
        "tools", MainWidget,
        title="Suite - Standalone", size=(1360, 820), argv=argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
```

### 2. Module Export (`__init__.py`)

Keep package initialization Qt-free so pure kernels can be imported from command-line/headless code:

```python
__all__ = ['MainWidget']

def __getattr__(name):
    if name in __all__:
        from tools import view
        return getattr(view, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
```

### 3. Shared Launcher and Console Scripts

`comppost_launch.py` owns `QApplication` creation, saved-theme application, the
per-tool PDF report action, and top-level worker shutdown. Add a console-script
entry for each tool in `pyproject.toml`:

```toml
[project.scripts]
tool = "tools.main:main"
```

The default `Start-CompPost.pyw` opens the optional tabbed workspace
(`comppost_workspace.py`), while `Start-CompPost.pyw <tool>` and the per-tool
`main.py` / console scripts still launch one tool per process.

For Windows users, root-level `Start-CompPost.pyw` (workspace by default, or
`Start-CompPost.pyw aimd`) and the per-tool `Start-Modules\Start-<Tool>.pyw`
wrappers use the stdlib-only `comppost_boot.py`. Windows executes `.pyw` files with the signed
`pyw.exe` (avoiding `.cmd` unknown-publisher prompts and console windows);
`comppost_boot.py` probes Python environments for the GUI dependencies and
launches the GUI via `pythonw.exe`. It honors `COMPPOST_PYTHON`,
`COMPPOST_CONDA_ENV`, and `COMPPOST_DRY_RUN`.

## Refactoring Workflow

1. Identify discrete functional domains from the monolithic codebase.
2. Create dedicated `tools/` package directories for each domain.
3. Migrate and encapsulate domain-specific file parsing functions into `tools/utils.py`.
4. Wrap the primary interface as a `MainWidget(QWidget)` inside `view.py`.
5. Add the minimal path-resolution + `main(argv=None)` template in `tools/main.py`.
6. Add the console-script entry in `pyproject.toml` and expose the tool through
   the shared `comppost_launch.run_tool` bootstrap.
7. Verify each tool launches and shuts down cleanly (including running workers)
   from the command line; keep pure kernels importable without Qt.
