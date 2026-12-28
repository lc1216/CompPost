"""Shared desktop bootstrap for the standalone CompPost tools.

Each tool's ``main.py`` only declares its title, size and root widget; this
module owns QApplication setup, saved-theme application, the PDF report action,
and top-level worker cleanup.  Tools are invoked one per process from the
command line.
"""
from __future__ import annotations

import sys

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QApplication,
    QFileDialog,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QToolBar,
)

from comppost_core.report import (
    collect_figures,
    collect_metrics,
    collect_provenance,
    save_figures_pdf,
)
from comppost_core.worker import shutdown_workers
from Settingstools.manager import ThemeManager


class ToolWindow(QMainWindow):
    """Top-level window for one standalone CompPost tool."""

    def __init__(self, tool_name, widget_cls, title, size=(1400, 860), parent=None):
        super().__init__(parent)
        self.tool_name = tool_name
        self.setWindowTitle(title)
        self.resize(*size)
        self.tool_widget = widget_cls(self)
        self.setCentralWidget(self.tool_widget)

        toolbar = QToolBar("Report", self)
        toolbar.setMovable(False)
        toolbar.setFloatable(False)
        self.btn_pdf = QPushButton("📄 PDF Report")
        self.btn_pdf.setObjectName("btnPrimary")
        self.btn_pdf.setToolTip("把当前模块已渲染的图和指标导出为单个 PDF 报告")
        self.btn_pdf.clicked.connect(self.export_pdf_report)
        toolbar.addWidget(self.btn_pdf)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, toolbar)

    def export_pdf_report(self):
        entries = collect_figures(self.tool_widget, prefix=self.tool_name)
        metrics = []
        values = collect_metrics(self.tool_widget)
        # 输入文件/状态标签作为 provenance 写入指标表；已有指标优先
        for key, value in collect_provenance(self.tool_widget).items():
            values.setdefault(key, value)
        if values:
            metrics.append((self.tool_name, values))

        if not entries and not metrics:
            QMessageBox.information(
                self, "PDF Report",
                "当前还没有可导出的内容。\n请先载入数据并运行至少一个分析。")
            return

        default_name = f"{self.tool_name}_Report.pdf"
        fname, _ = QFileDialog.getSaveFileName(
            self, "Export PDF Report", default_name, "PDF Files (*.pdf)")
        if not fname:
            return

        try:
            summary = save_figures_pdf(
                fname, entries, metrics=metrics,
                title=f"{self.tool_name} — CompPost Analysis Report")
        except Exception as exc:
            QMessageBox.critical(self, "PDF Report", f"导出失败：{exc}")
            return

        QMessageBox.information(
            self, "PDF Report",
            f"已导出 {summary['figures']} 张图、{summary['metrics_pages']} 页指标表格\n"
            f"（含封面共 {summary['total_pages']} 页）。")

    def closeEvent(self, event):
        # QMainWindow 是顶层窗口；其子控件的 closeEvent 不会自动触发，
        # 因此必须在这里统一停止所有后代 QThread。
        remaining = shutdown_workers(self, timeout_ms=3000)
        if remaining:
            QMessageBox.warning(
                self, "Background Tasks",
                "后台任务尚未结束，正在等待其安全退出以避免崩溃。")
            shutdown_workers(self)
        super().closeEvent(event)


def create_application(argv=None):
    """Return the shared QApplication with the saved Qt/Matplotlib theme applied."""
    app = QApplication.instance()
    if app is None:
        args = list(sys.argv if argv is None else argv)
        app = QApplication(args)
        app.setStyle("Fusion")
    cfg = ThemeManager.load_saved_config()
    ThemeManager.apply_theme(
        cfg["theme"], cfg["font"], cfg["size"], update_mpl=True, persist=False)
    return app


def run_tool(tool_name, widget_cls, *, title, size=(1400, 860), argv=None):
    """Create and run one standalone tool window; returns the Qt exit code."""
    app = create_application(argv)
    window = ToolWindow(tool_name, widget_cls, title, size=size)
    app.aboutToQuit.connect(lambda: shutdown_workers(window))
    window.show()
    return app.exec()
