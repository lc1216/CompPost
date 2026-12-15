"""Phase 3：一键 PDF 报告（figure 收集 + 指标表格 + 多页导出）。"""
import io

import pytest
from matplotlib.figure import Figure

from comppost_core.report import (
    collect_figures,
    collect_metrics,
    collect_provenance,
    parse_metric_lines,
    save_figures_pdf,
)


def _figure():
    fig = Figure(figsize=(4, 3), dpi=100)
    ax = fig.add_subplot(111)
    ax.plot([0.0, 1.0], [0.0, 1.0])
    return fig


class _Holder:
    """模拟一个持有若干 Figure 属性的工具控件。"""

    def __init__(self):
        self.fig_a = _figure()
        self.fig_b = _figure()
        self.empty_fig = Figure()      # 没有任何 Axes -> 应被跳过
        self.not_a_fig = "hello"       # 非 Figure -> 应被跳过


# ---------------------------------------------------------------------------
# 指标解析 / 收集
# ---------------------------------------------------------------------------
def test_parse_metric_lines_tolerates_spacing():
    text = "Mean Volume  : 20.123 Å³\nTotal Hops       : 5 events\n一堆没有冒号的描述"
    assert parse_metric_lines(text) == {
        "Mean Volume": "20.123 Å³",
        "Total Hops": "5 events",
    }


def test_parse_metric_lines_keeps_empty_value():
    assert parse_metric_lines("Peak : ") == {"Peak": ""}


def test_collect_metrics_reads_label_and_lineedits():
    class _Label:
        def text(self):
            return "q4 : 0.76\nq6 : 0.35"

    class _Edit:
        def text(self):
            return "1.2e-6"

    class _Obj:
        lbl_metrics = _Label()
        metric_edits = {"D_total (cm²/s):": _Edit()}

    metrics = collect_metrics(_Obj())
    assert metrics["q4"] == "0.76"
    assert metrics["q6"] == "0.35"
    assert metrics["D_total (cm²/s)"] == "1.2e-6"


def test_collect_metrics_on_plain_object_is_empty():
    assert collect_metrics(object()) == {}


def test_collect_provenance_skips_placeholders():
    class _Label:
        def __init__(self, text):
            self._text = text

        def text(self):
            return self._text

    class _Obj:
        lbl_xyz = _Label("run.xyz (10 frames)")
        lbl_cell = _Label("Not Loaded")
        lbl_folder = _Label("No PDOS loaded...")
        lbl_file = _Label("Fe.cfl [text fallback]")
        lbl_cohp = _Label("-")

    prov = collect_provenance(_Obj())
    assert prov == {
        "Input XYZ": "run.xyz (10 frames)",
        "Input File": "Fe.cfl [text fallback]",
    }


# ---------------------------------------------------------------------------
# Figure 收集
# ---------------------------------------------------------------------------
def test_collect_figures_skips_empty_and_prefixes():
    entries = collect_figures(_Holder(), prefix="Tool")
    names = [name for name, _ in entries]

    assert names == ["Tool · fig_a", "Tool · fig_b"], names
    assert all(isinstance(fig, Figure) for _, fig in entries)


def test_collect_figures_without_prefix():
    names = [name for name, _ in collect_figures(_Holder())]
    assert names == ["fig_a", "fig_b"], names


# ---------------------------------------------------------------------------
# PDF 导出
# ---------------------------------------------------------------------------
def test_save_pdf_figures_only():
    entries = collect_figures(_Holder())
    buf = io.BytesIO()

    summary = save_figures_pdf(buf, entries)

    assert summary["figures"] == 2
    assert summary["metrics_pages"] == 0
    assert summary["total_pages"] == 3          # 封面 + 2 图
    data = buf.getvalue()
    assert data.startswith(b"%PDF")
    assert len(data) > 1000


def test_save_pdf_with_metrics_adds_table_pages():
    entries = collect_figures(_Holder())
    buf = io.BytesIO()

    summary = save_figures_pdf(
        buf, entries,
        metrics=[("AIMD", {"Haven Ratio": "0.92", "σ_NE (S/cm)": "1.3e-3"})],
    )

    assert summary["figures"] == 2
    assert summary["metrics_pages"] == 1
    assert summary["total_pages"] == 4
    assert buf.getvalue().startswith(b"%PDF")


def test_save_pdf_metrics_only_is_allowed():
    buf = io.BytesIO()
    summary = save_figures_pdf(buf, [], metrics=[("Tool", {"a": "1"})])
    assert summary["figures"] == 0
    assert summary["metrics_pages"] == 1
    assert buf.getvalue().startswith(b"%PDF")


def test_save_pdf_rejects_empty_everything():
    with pytest.raises(ValueError):
        save_figures_pdf(io.BytesIO(), [], metrics=[])
    with pytest.raises(ValueError):
        save_figures_pdf(io.BytesIO(), [], metrics=[("Tool", {})])


def test_save_pdf_paginates_long_metric_tables():
    """超过每页行数上限时应续页。"""
    big = {f"key_{i:03d}": str(i) for i in range(80)}
    buf = io.BytesIO()
    summary = save_figures_pdf(buf, [], metrics=[("Big", big)])
    assert summary["metrics_pages"] >= 3, summary
