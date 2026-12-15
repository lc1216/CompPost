"""把各工具的结果汇总导出为单个 PDF 报告（图 + 指标表格）。

设计要点：

* **只读不改**：导出的图沿用工具里当前显示的内容，不修改用户的 Figure。
* **空图跳过**：没有 Axes 的 Figure（从未绘过图）不计入报告。
* **不依赖 Qt**：指标收集通过鸭子类型（``.text()``）完成，本模块不 import PyQt。
* **可测**：``save_figures_pdf`` 接受任意可写文件对象，测试里用 ``BytesIO``
  即可验证，无需触碰文件系统。
"""
import re
import time

from matplotlib.figure import Figure

#: 每页指标行数上限（超出则续页）
METRICS_ROWS_PER_PAGE = 34

_METRIC_LINE = re.compile(r"^\s*(.+?)\s*:\s*(.*)$")


def parse_metric_lines(text):
    """把 ``"Key : Value"`` 形式的多行文本解析成 dict。

    容忍键值之间任意数量的空格，空值也会保留。无法匹配的行被忽略。
    """
    metrics = {}
    for line in str(text or "").splitlines():
        match = _METRIC_LINE.match(line)
        if match:
            key = match.group(1).strip()
            if key:
                metrics[key] = match.group(2).strip()
    return metrics


#: 报告 provenance 中使用的“标签属性 -> 人类可读名称”映射
PROVENANCE_LABELS = (
    ("lbl_xyz", "Input XYZ"),
    ("lbl_cell", "Input Lattice"),
    ("lbl_out", "Output Path"),
    ("lbl_out_old", "Old Output"),
    ("lbl_out_new", "New Output"),
    ("lbl_file", "Input File"),
    ("lbl_folder", "PDOS Folder"),
    ("lbl_cohp", "COHP File"),
    ("lbl_ab", "Difference: AB"),
    ("lbl_a", "Difference: A"),
    ("lbl_b", "Difference: B"),
    ("lbl_grid_info", "Grid / Atoms"),
    ("lbl_bader_info", "Bader Info"),
    ("lbl_dir_path", "Output Folder"),
    ("lbl_status", "Status"),
)


def collect_provenance(obj):
    """Collect loaded-file / status label texts as a lightweight provenance dict.

    The labels are matched only on the known attribute names in
    :data:`PROVENANCE_LABELS`; placeholder texts are skipped.  Qt is not
    imported here — any object exposing ``.text()`` works.
    """
    result = {}
    for attr, label in PROVENANCE_LABELS:
        widget = getattr(obj, attr, None)
        if widget is None or not hasattr(widget, "text"):
            continue
        try:
            text = str(widget.text()).strip()
        except Exception:
            continue
        if not text:
            continue
        low = text.lower()
        if low.startswith("not loaded") or low.startswith("no "):
            continue
        if text in {"-", "- wait -", "- none -"}:
            continue
        result[label] = text
    return result


def collect_metrics(obj):
    """从控件上收集可展示的指标。

    约定（都可缺失）：

    * ``obj.metric_edits`` —— ``{label: QLineEdit}`` 映射（AIMD 的指标面板）
    * ``obj.lbl_metrics``  —— 形如 ``"Key : Value"`` 的多行 QLabel

    返回 ``{key: value_string}``。
    """
    metrics = {}

    edits = getattr(obj, "metric_edits", None)
    if isinstance(edits, dict):
        for key, widget in edits.items():
            value = widget.text() if hasattr(widget, "text") else str(widget)
            name = str(key).rstrip(":").strip()
            if name:
                metrics[name] = value

    label = getattr(obj, "lbl_metrics", None)
    if label is not None and hasattr(label, "text"):
        metrics.update(parse_metric_lines(label.text()))

    return metrics


def collect_figures(obj, prefix="", min_axes=1):
    """收集 ``obj`` 上的 Matplotlib Figure 属性。

    返回 ``[(title, figure), ...]``，按属性名排序以保证报告页序稳定。
    """
    entries = []
    for name in sorted(vars(obj)):
        value = getattr(obj, name)
        if isinstance(value, Figure) and len(value.axes) >= min_axes:
            title = f"{prefix} · {name}" if prefix else name
            entries.append((title, value))
    return entries


def _draw_metrics_pages(pdf, metrics, title):
    """把 ``{section: {key: value}}`` 渲染成若干页表格。"""
    rows = []
    for section, values in metrics:
        values = dict(values)
        if not values:
            continue
        rows.append(("__section__", section, ""))
        for key, value in values.items():
            rows.append(("row", key, str(value)))

    if not rows:
        return 0

    page_count = 0
    for start in range(0, len(rows), METRICS_ROWS_PER_PAGE):
        chunk = rows[start:start + METRICS_ROWS_PER_PAGE]
        fig = Figure(figsize=(8.27, 11.69))       # A4 竖版
        ax = fig.add_subplot(111)
        ax.axis("off")

        heading = "Key Results"
        if page_count:
            heading += " (cont.)"
        ax.text(0.08, 0.955, heading, fontsize=15, fontweight="bold",
                transform=ax.transAxes, va="top")
        ax.text(0.08, 0.925, title, fontsize=9, color="#475569",
                transform=ax.transAxes, va="top")

        y = 0.885
        for kind, key, value in chunk:
            if kind == "__section__":
                y -= 0.006
                ax.text(0.08, y, key, fontsize=10.5, fontweight="bold",
                        color="#0f172a", transform=ax.transAxes, va="top")
                ax.plot([0.08, 0.92], [y - 0.012, y - 0.012],
                        color="#cbd5e1", lw=0.8, transform=ax.transAxes, clip_on=False)
                y -= 0.030
            else:
                ax.text(0.10, y, key, fontsize=8.8, color="#334155",
                        transform=ax.transAxes, va="top")
                ax.text(0.62, y, value, fontsize=8.8, family="monospace",
                        color="#0f172a", transform=ax.transAxes, va="top")
                y -= 0.024

        pdf.savefig(fig)
        page_count += 1

    return page_count


def save_figures_pdf(target, entries, metrics=None, title="CompPost Suite Pro — Analysis Report"):
    """把封面、指标表格与 ``entries`` 逐页写入 PDF。

    Parameters
    ----------
    target : str | os.PathLike | file-like
        PDF 输出路径或可写二进制文件对象。
    entries : sequence of (title, Figure)
        来自 :func:`collect_figures` 的条目。
    metrics : sequence of (section, {key: value}), optional
        指标分组；为空则只输出封面与图页。
    title : str
        封面标题。

    Returns
    -------
    dict
        ``{"figures": n, "metrics_pages": m, "total_pages": n + m + 1}``。
    """
    from matplotlib.backends.backend_pdf import PdfPages

    entries = list(entries)
    metrics = list(metrics or [])
    if not entries and not any(dict(v) for _s, v in metrics):
        raise ValueError("没有可导出的内容：请先运行至少一个分析")

    with PdfPages(target) as pdf:
        # 封面：标题 + 时间 + 图目录
        cover = Figure(figsize=(8.27, 11.69))
        ax = cover.add_subplot(111)
        ax.axis("off")
        ax.text(0.5, 0.80, title, ha="center", va="center", fontsize=18, fontweight="bold")
        ax.text(0.5, 0.735, time.strftime("%Y-%m-%d %H:%M"), ha="center", va="center", fontsize=10)

        index_rows = [name for name, _fig in entries]
        if index_rows:
            ax.text(0.10, 0.66, "Figures", fontsize=11, fontweight="bold",
                    transform=ax.transAxes, va="top")
            for i, name in enumerate(index_rows, start=1):
                ax.text(0.10, 0.63 - i * 0.030, f"{i}. {name}", fontsize=9,
                        transform=ax.transAxes, va="top")
        pdf.savefig(cover)

        metrics_pages = _draw_metrics_pages(pdf, metrics, title)

        for _name, fig in entries:
            pdf.savefig(fig, bbox_inches="tight")

    return {
        "figures": len(entries),
        "metrics_pages": metrics_pages,
        "total_pages": len(entries) + metrics_pages + 1,
    }
