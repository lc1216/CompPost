"""GUI 与绘图路径回归测试（覆盖崩溃类与警告类缺陷）。"""
import pathlib
import warnings

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# 缺陷 4：PDOStools.view 调用 trapezoid 却未导入 -> NameError 崩溃
# ---------------------------------------------------------------------------
def test_pdostools_view_exposes_trapezoid():
    import PDOStools.view as v

    assert hasattr(v, "trapezoid"), "PDOStools.view 必须导入 trapezoid（ICOHP 计算依赖）"


# ---------------------------------------------------------------------------
# 缺陷 5：PDOS 下拉框程序化重建时信号重入，sel_el='' -> ValueError
# ---------------------------------------------------------------------------
def _make_pdos_plot_data(n=41):
    n = 41
    zeros = lambda: {"s": np.zeros(n), "p": np.zeros(n), "d": np.zeros(n), "tot": np.zeros(n)}
    orb = lambda: {"UP_interp": zeros(), "DW_interp": zeros()}
    return {
        "E_common": np.linspace(-10.0, 10.0, n),
        "Names": ["Fe", "O"],
        "SubOrbitals": ["s", "p", "d"],
        "GlobalTotal": orb(),
        "Orbitals": [orb(), orb()],
    }


def _configured_pdos_widget():
    from PDOStools.view import PDOSMainWidget

    w = PDOSMainWidget()
    w.plot_data = _make_pdos_plot_data()
    # 进入可渲染状态（等价于一次成功的文件夹载入）
    w.drop_element.blockSignals(True)
    w.drop_element.clear()
    w.drop_element.addItems(["Fe", "O", "Total System (Sum)", "All Elements + Total"])
    w.drop_element.setCurrentText("All Elements + Total")
    w.drop_element.blockSignals(False)
    w.rebuild_main_l_dropdown("All Elements + Total")
    return w


def test_pdos_dropdown_clear_does_not_crash(qapp):
    w = _configured_pdos_widget()
    # 曾被 load_pdos_folder 触发：clear() 发出中间态信号 -> render_pdos_plot(sel_el='')
    w.drop_element.clear()
    # 重建到合法状态后仍应可用
    w.drop_element.addItems(["Fe", "O", "Total System (Sum)", "All Elements + Total"])
    w.drop_element.setCurrentText("All Elements + Total")
    assert w.drop_element.currentText() == "All Elements + Total"


def test_pdos_render_emits_no_tight_layout_warning(qapp):
    w = _configured_pdos_widget()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        w.render_pdos_plot()
    bad = [str(x.message) for x in caught if "tight_layout" in str(x.message)]
    assert not bad, bad


# ---------------------------------------------------------------------------
# 缺陷 7：set_xticklabels 前未固定刻度数量
# ---------------------------------------------------------------------------
def test_cage_lifetimes_no_ticklabel_warning():
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from AIMDtools.plots import AIMDPlotter

    cage = {
        "state_names": ["Site #1", "Site #2", "Site #3"],
        "mean_lifetimes": {"Site #1": 1.2, "Site #2": 0.8, "Site #3": 2.4},
    }
    fig = Figure(figsize=(4, 3), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        AIMDPlotter.plot_cage_lifetimes(fig, ax, cage)
        fig.canvas.draw()

    bad = [str(x.message) for x in caught if "fixed number of ticks" in str(x.message)]
    assert not bad, bad


# ---------------------------------------------------------------------------
# 缺陷 8：标题使用 U+27E8/U+27E9，Times New Roman / Segoe UI 均缺字形
# ---------------------------------------------------------------------------
def test_cage_lifetimes_no_missing_glyph():
    import matplotlib
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from AIMDtools.plots import AIMDPlotter

    cage = {
        "state_names": ["Site #1", "Site #2"],
        "mean_lifetimes": {"Site #1": 1.2, "Site #2": 0.8},
    }

    with matplotlib.rc_context({"font.family": "Times New Roman"}):
        fig = Figure(figsize=(4, 3), dpi=100)
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            AIMDPlotter.plot_cage_lifetimes(fig, ax, cage)
            fig.canvas.draw()

    bad = [str(x.message) for x in caught if "missing from font" in str(x.message)]
    assert not bad, bad


def test_no_mathematical_angle_brackets_in_source():
    """静态守卫：绘图代码中不得再出现 U+27E8/U+27E9（两端字体均缺该字形）。"""
    root = pathlib.Path(__file__).resolve().parents[1]
    offenders = []
    for py in root.rglob("*.py"):
        if "__pycache__" in py.parts:
            continue
        text = py.read_text(encoding="utf-8", errors="ignore")
        if "\u27e8" in text or "\u27e9" in text:
            offenders.append(str(py.relative_to(root)))
    assert not offenders, offenders


def test_app_builds_first_module_on_startup(qapp):
    """回归：QTabBar 默认 index 为 0，setCurrentIndex(0) 不发信号。

    若不显式 switch_module(0)，启动后首屏会是空白。
    """
    from CompPost_app import CompPostApp

    window = CompPostApp()
    try:
        assert window.routes[0]["instance"] is not None, "启动时未构建首个模块"
        assert window.main_stack.currentIndex() == 0
    finally:
        window.deleteLater()


def test_fel_1d_profile_annotates_migration_barrier():
    """Phase 3：1D 自由能曲线应标注 ΔG‡，且字体下无缺字形。"""
    import matplotlib
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from AIMDtools.plots import AIMDPlotter

    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(-1.0, 0.15, 200), rng.normal(1.0, 0.15, 200)])

    with matplotlib.rc_context({"font.family": "Times New Roman"}):
        fig = Figure(figsize=(5, 4), dpi=100)
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            AIMDPlotter.plot_1d_profile_fel(fig, ax, x, "d (Å)", T=300)
            fig.canvas.draw()

    bad = [str(m.message) for m in caught if "missing from font" in str(m.message)]
    assert not bad, bad

    texts = [t.get_text() for t in ax.texts]
    assert any("ΔG" in t for t in texts), texts


def test_no_latex_wrapping_in_source():
    """静态守卫：绘图标签不得再用反斜杠-括号包裹数学式。

    matplotlib mathtext 只认 ``$...$``，LaTeX 风格的括号转义会原样泄漏到
    坐标轴上（架构文档「Scientific Plotting Typography」已明确禁止）。

    探针用字符串拼接构造，避免本文件自身命中该模式。
    """
    root = pathlib.Path(__file__).resolve().parents[1]
    open_needle = "\\" + "("
    close_needle = "\\" + ")"
    offenders = []
    for py in root.rglob("*.py"):
        if "__pycache__" in py.parts:
            continue
        text = py.read_text(encoding="utf-8", errors="ignore")
        if open_needle in text or close_needle in text:
            offenders.append(str(py.relative_to(root)))
    assert not offenders, offenders


# ---------------------------------------------------------------------------
# 渲染验收：新标签必须在实际字体下不产生缺字形警告
# ---------------------------------------------------------------------------
def _draw_and_collect(fig):
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    FigureCanvasAgg(fig)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig.canvas.draw()
    return [str(w.message) for w in caught]


def _poly_res(n=40):
    t = np.linspace(0.0, 10.0, n)
    vol = 20.0 + 0.5 * np.sin(t)
    dist = np.linspace(0.0, 1.5, n)
    return {
        "time_ps": t,
        "targetElem": "Ti",
        "ligandElem": "O",
        "vol_time_all": vol.reshape(-1, 1),
        "dist_time_all": dist.reshape(-1, 1),
        "all_dist_flat": dist,
        "all_vol_flat": vol,
        "slope_dv_dd": 0.42,
        "r_corr_dv": 0.9,
        "site_v0": np.array([20.0]),
        "mean_vol_t": vol,
        "std_vol_t": np.full(n, 0.1),
        "vol_strain_t": np.zeros(n),
        "shear_strain_t": np.zeros(n),
        "freq_cm": np.linspace(0.0, 500.0, 60),
        "breathing_fft": np.abs(np.sin(np.linspace(0.0, 3.0, 60))),
    }


def test_polystrain_plot_labels_have_no_missing_glyphs():
    import matplotlib
    from matplotlib.figure import Figure

    from PolyStraintools.plots import PolyStrainPlotter

    res = _poly_res()
    bad = []
    with matplotlib.rc_context({"font.family": "Times New Roman"}):
        for site in (0, 1):
            fig = Figure(figsize=(5, 4), dpi=100)
            ax = fig.add_subplot(111)
            PolyStrainPlotter.plot_dist_vs_vol_scatter(fig, ax, res, site)
            bad += [m for m in _draw_and_collect(fig) if "missing from font" in m]

        fig = Figure(figsize=(5, 4), dpi=100)
        ax = fig.add_subplot(111)
        PolyStrainPlotter.plot_binned_mean_profile(fig, ax, res)
        bad += [m for m in _draw_and_collect(fig) if "missing from font" in m]

        fig = Figure(figsize=(5, 5), dpi=100)
        ax_top = fig.add_subplot(211)
        ax_bot = fig.add_subplot(212)
        PolyStrainPlotter.plot_time_evolution_and_strains(fig, ax_top, ax_bot, res, 0)
        bad += [m for m in _draw_and_collect(fig) if "missing from font" in m]

        fig = Figure(figsize=(5, 4), dpi=100)
        ax = fig.add_subplot(111)
        PolyStrainPlotter.plot_breathing_fft(fig, ax, res)
        bad += [m for m in _draw_and_collect(fig) if "missing from font" in m]

    assert not bad, bad


def test_aimd_plot_labels_have_no_missing_glyphs():
    import matplotlib
    from matplotlib.figure import Figure

    from AIMDtools.plots import AIMDPlotter

    t = np.linspace(0.0, 10.0, 60)
    msd = 0.5 * t
    bad = []
    with matplotlib.rc_context({"font.family": "Times New Roman"}):
        fig = Figure(figsize=(5, 4), dpi=100)
        ax = fig.add_subplot(111)
        AIMDPlotter.plot_haven_comparison(fig, ax, t, msd, msd * 1.1, msd, msd * 1.1, 0.9, "Li")
        bad += [m for m in _draw_and_collect(fig) if "missing from font" in m]

        fig = Figure(figsize=(5, 4), dpi=100)
        ax = fig.add_subplot(111)
        AIMDPlotter.plot_vacf(fig, ax, t, np.exp(-t), "Li")
        bad += [m for m in _draw_and_collect(fig) if "missing from font" in m]

        fig = Figure(figsize=(5, 4), dpi=100)
        ax = fig.add_subplot(111)
        AIMDPlotter.plot_vdos(fig, ax, np.linspace(0.0, 500.0, 60), np.abs(np.sin(t)), "Li")
        bad += [m for m in _draw_and_collect(fig) if "missing from font" in m]

    assert not bad, bad


def test_aimd_msd_mode_selector(qapp):
    """MSD 模式下拉框：默认单时间原点，第二项为 TAMSD。"""
    from AIMDtools.view import AIMDMainWidget

    w = AIMDMainWidget()
    try:
        assert w.cb_msd.count() == 2
        assert w.cb_msd.currentIndex() == 0
        assert "TAMSD" in w.cb_msd.itemText(1)
        w.cb_msd.setCurrentIndex(1)
        assert "TAMSD" in w.cb_msd.currentText()
    finally:
        w.deleteLater()


def test_aimd_rmsd_plots_switch_to_tarmsd(qapp):
    """多点模式下 Full / Eq RMSD 图应显示 TARMSD = sqrt(TAMSD) 对 lag 时间。"""
    from AIMDtools.view import AIMDMainWidget

    w = AIMDMainWidget()
    try:
        n = 6
        x = np.arange(n, dtype=float)
        pd = {
            "msd_mode": "tamsd",
            "time_ps_full": x, "time_ps_trunc": x,
            "rmsd_full": x, "rmsd_a_full": x, "rmsd_b_full": x, "rmsd_c_full": x,
            "rmsd_trunc": x, "rmsd_a_trunc": x, "rmsd_b_trunc": x, "rmsd_c_trunc": x,
            "tamsd_time": x * 0.01, "tamsd_total": x ** 2, "tamsd_a": x ** 2,
            "tamsd_b": x ** 2, "tamsd_c": x ** 2,
            "tamsd_full_time": x * 0.01, "tamsd_full_total": x ** 2,
            "tamsd_full_a": x ** 2, "tamsd_full_b": x ** 2, "tamsd_full_c": x ** 2,
        }
        w.plot_data = pd

        w.switch_plot("Full RMSD")
        ax = w.fig_bot.axes[0]
        assert "Time-Averaged" in ax.get_title()
        assert np.allclose(ax.get_lines()[0].get_ydata(), np.sqrt(pd["tamsd_full_total"]))

        w.switch_plot("Eq. RMSD")
        ax = w.fig_bot.axes[0]
        assert "Time-Averaged" in ax.get_title()
        assert np.allclose(ax.get_lines()[0].get_ydata(), np.sqrt(pd["tamsd_total"]))
    finally:
        w.deleteLater()


def test_aimd_fit_diagnostics_controls_and_plots(qapp):
    from AIMDtools.view import AIMDMainWidget

    w = AIMDMainWidget()
    try:
        from PyQt6.QtWidgets import QScrollArea

        assert len(w.findChildren(QScrollArea)) >= 2  # 参数与指标面板可滚动
        assert w.spin_fit_lo.value() == 0.0
        assert w.spin_fit_hi.value() == 100.0
        assert w.cb_space.currentText() == "3D (xyz)"
        assert w.spin_blocks.value() == 4

        n = 6
        t = np.arange(n) * 0.1
        diag = {
            "msd_mode": "single",
            "analysis_time_ps": t,
            "analysis_msd": t ** 2,
            "derivative": 2 * t,
            "fit_window_time_ps": (0.1, 0.4),
            "fit_upper_pct": np.array([20.0, 60.0, 100.0]),
            "fit_upper_r2": np.array([1.0, 0.99, 0.95]),
            "fit_hi_pct": 40.0,
            "block_msd_curves": np.vstack([t ** 2, t ** 2 * 1.1]),
            "block_time_ps": t,
            "block_note": None,
            "block_count_requested": 4,
            "block_count_used": 2,
            "block_D_rsd": 0.1,
            "diffusion_space": "3D (xyz)",
        }
        w.plot_data = {"time_ps_full": t, "fit_diagnostics": diag}

        w.switch_plot("MSD Local Derivative (dMSD/dt)")
        assert len(w.fig_bot.axes) == 2

        w.switch_plot("Fit Quality R² vs Upper Limit")
        assert len(w.fig_bot.axes) == 1

        w.switch_plot("Segment MSD (blocks)")
        ax = w.fig_bot.axes[0]
        assert len(ax.lines) == 2
        assert any("auto-reduced" in t.get_text() for t in ax.texts)
    finally:
        w.deleteLater()
