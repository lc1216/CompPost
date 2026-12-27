"""架构守卫：纯计算内核必须与 Qt widget 分离。

这些测试锁定 2026-12 的重构决定：

* ``Trajtools.analysis`` 是纯计算模块，**不得** import PyQt/PySide；
* 各 tab 的 widget 类里不得再出现 ``_compute_*`` 计算函数（它们属于 analysis）。
"""
import ast
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_analysis_module_is_qt_free():
    source = (ROOT / "Trajtools" / "analysis.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            assert not module.startswith(("PyQt", "PySide")), f"analysis.py imports {module}"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(("PyQt", "PySide")), (
                    f"analysis.py imports {alias.name}")


def test_traj_tabs_do_not_define_compute_methods():
    offenders = []
    for py in sorted((ROOT / "Trajtools").glob("tab_*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for cls in [n for n in tree.body if isinstance(n, ast.ClassDef)]:
            for fn in [n for n in cls.body if isinstance(n, ast.FunctionDef)]:
                if fn.name.startswith("_compute_"):
                    offenders.append(f"{py.name}:{cls.name}.{fn.name}")
    assert not offenders, offenders


def test_analysis_functions_are_importable_without_qt():
    """不依赖 Qt 即可完成 import（本测试进程可能已加载 Qt，这里检查模块本身）。"""
    import Trajtools.analysis as analysis

    for name in (
        "compute_rdf",
        "compute_voronoi",
        "compute_coordination",
        "compute_strain",
        "compute_connectivity",
        "compute_local_steinhardt",
        "compute_order_evolution",
        "compute_frame_series",
        "extract_polyhedra",
    ):
        assert hasattr(analysis, name), name


def test_tool_utils_do_not_reimplement_parsers():
    """各工具的 parseXYZSteps / parseCELLSteps / parseOUTSteps 必须只是委托。

    一旦有人在 ``utils.py`` 里重新写出实现，这里会失败——共享解析器只允许有
    一份（``comppost_core.io``）。
    """
    names = {"parseXYZSteps", "parseCELLSteps", "parseOUTSteps"}
    offenders = []
    for py in ROOT.rglob("utils.py"):
        if "__pycache__" in py.parts:
            continue
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for cls in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]:
            for fn in [n for n in cls.body if isinstance(n, ast.FunctionDef)]:
                if fn.name not in names:
                    continue
                body = [
                    n for n in fn.body
                    if not (isinstance(n, ast.Expr)
                            and isinstance(n.value, ast.Constant)
                            and isinstance(n.value.value, str))
                ]
                if not (len(body) == 1 and isinstance(body[0], ast.Return)):
                    offenders.append(f"{py.name}:{cls.name}.{fn.name}")
    assert not offenders, offenders


def test_importing_analysis_does_not_pull_in_qt():
    """在全新解释器中导入 analysis 不得加载 PyQt6（验证包初始化是惰性的）。"""
    import subprocess
    import sys

    code = (
        "import sys; "
        f"sys.path.insert(0, r'{ROOT}'); "
        "import Trajtools.analysis; "
        "assert 'PyQt6' not in sys.modules, 'PyQt6 was imported'; "
        "print('ok')"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout


def test_other_pure_modules_import_without_qt():
    """其他工具的纯计算内核也不应被包 __init__ 连带拉入 PyQt。"""
    import subprocess
    import sys

    code = (
        "import sys; "
        f"sys.path.insert(0, r'{ROOT}'); "
        "import AIMDtools.physics, Chgcartools.core, PDOStools.core, Trajtools.analysis; "
        "assert 'PyQt6' not in sys.modules, 'PyQt6 was imported'; "
        "print('ok')"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout
