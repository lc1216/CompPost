"""Unified CompPost workspace window opened by ``Start-CompPost.pyw``.

The micro-tools remain independently launchable via their own ``main.py`` /
``Start-<Tool>.pyw`` launchers and console scripts.  This module is the optional
tabbed workspace used as the default for the general Start-CompPost launcher.
"""
from __future__ import annotations

import matplotlib
matplotlib.use('qtagg')

from PyQt6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QTabBar,
    QVBoxLayout,
    QWidget,
)

from comppost_core.report import (
    collect_figures,
    collect_metrics,
    collect_provenance,
    save_figures_pdf,
)
from comppost_core.worker import shutdown_workers

# 7 个独立微工具链模块（通过各包惰性入口加载）
from Trajtools import TrajExtractWidget as Mod2_TrajExtract
from Chgcartools import ChgcarMainWidget as Mod3_Chgcar
from AIMDtools import AIMDMainWidget as Mod6_AIMD
from PDOStools import PDOSMainWidget as Mod8_PDOS
from HopTracktools import HopTrackMainWidget as Mod9_HopTrack
from PolyStraintools import PolyStrainMainWidget as Mod10_PolyStrain
from Settingstools import SettingsMainWidget as Mod7_Settings


class CompPostWorkspaceWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("CompPost Suite Pro (Ultra Wide Workspace)")
        self.resize(1560, 920)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(6)

        # 顶部横向 Ribbon 导航栏
        header_bar = QFrame()
        header_bar.setObjectName("topHeader")
        header_bar.setStyleSheet("""
            QFrame#topHeader {
                background-color: rgba(255, 255, 255, 0.03);
                border: 1px solid rgba(255, 255, 255, 0.08);
                border-radius: 8px;
                padding: 2px 8px;
            }
        """)
        lay_header = QHBoxLayout(header_bar)
        lay_header.setContentsMargins(4, 2, 4, 2)
        lay_header.setSpacing(12)

        lbl_logo = QLabel("⚡ CompPost")
        lbl_logo.setStyleSheet(
            "font-size: 13pt; font-weight: bold; color: #38bdf8; padding-right: 8px;")
        lay_header.addWidget(lbl_logo)

        # 横向 Tab 切换器
        self.tab_bar = QTabBar()
        self.tab_bar.setDrawBase(False)
        self.tab_bar.setStyleSheet("""
            QTabBar::tab {
                height: 34px;
                padding: 0 16px;
                margin-right: 4px;
                border-radius: 6px;
                font-weight: bold;
                color: #94a3b8;
                background-color: transparent;
            }
            QTabBar::tab:selected {
                background-color: #0284c7;
                color: #ffffff;
            }
            QTabBar::tab:hover:!selected {
                background-color: rgba(255, 255, 255, 0.08);
                color: #e2e8f0;
            }
        """)

        self.routes = [
            {"name": "1. Trajectory & Structures", "class": Mod2_TrajExtract, "instance": None},
            {"name": "2. Charge Density (CHGCAR)", "class": Mod3_Chgcar, "instance": None},
            {"name": "3. AIMD Transport", "class": Mod6_AIMD, "instance": None},
            {"name": "4. Quantum PDOS", "class": Mod8_PDOS, "instance": None},
            {"name": "5. Ion Hopping", "class": Mod9_HopTrack, "instance": None},
            {"name": "6. Polyhedral Strain", "class": Mod10_PolyStrain, "instance": None},
            {"name": "7. Settings & Themes", "class": Mod7_Settings, "instance": None},
        ]

        for route in self.routes:
            self.tab_bar.addTab(route["name"])

        lay_header.addWidget(self.tab_bar, 1)

        self.btn_pdf = QPushButton("📄 PDF Report")
        self.btn_pdf.setToolTip("把各模块当前已渲染的图汇总导出为单个 PDF")
        self.btn_pdf.setFixedHeight(30)
        self.btn_pdf.clicked.connect(self.export_pdf_report)
        lay_header.addWidget(self.btn_pdf)

        main_layout.addWidget(header_bar)

        # 宽幅主工作区堆叠容器
        self.main_stack = QStackedWidget()
        main_layout.addWidget(self.main_stack, 1)

        self.pages = []
        for _ in self.routes:
            page = QWidget()
            self.main_stack.addWidget(page)
            self.pages.append(page)

        self.tab_bar.currentChanged.connect(self.switch_module)

        # QTabBar 默认 currentIndex 已是 0，setCurrentIndex(0) 不发信号，
        # 必须显式构建首页，否则启动时首屏是空白的。
        self.tab_bar.setCurrentIndex(0)
        self.switch_module(0)

    def closeEvent(self, event):
        # 顶层窗口关闭时子控件不会收到 closeEvent，统一从这里停止所有 worker。
        remaining = shutdown_workers(self, timeout_ms=3000)
        if remaining:
            QMessageBox.warning(
                self, "Background Tasks",
                "后台任务尚未结束，正在等待其安全退出以避免崩溃。")
            shutdown_workers(self)
        super().closeEvent(event)

    def switch_module(self, index):
        self.main_stack.setCurrentIndex(index)
        route = self.routes[index]
        if route["instance"] is None:
            container = self.pages[index]
            lay = QVBoxLayout(container)
            lay.setContentsMargins(0, 0, 0, 0)
            instance = route["class"](container)
            lay.addWidget(instance)
            route["instance"] = instance
        self._prebuild_next(index)

    def _prebuild_next(self, current_index):
        """预构建下一个尚未初始化的模块，让后续 tab 切换瞬时响应。"""
        for offset in range(1, len(self.routes)):
            ni = (current_index + offset) % len(self.routes)
            route = self.routes[ni]
            if route["instance"] is None:
                container = self.pages[ni]
                lay = QVBoxLayout(container)
                lay.setContentsMargins(0, 0, 0, 0)
                route["instance"] = route["class"](container)
                lay.addWidget(route["instance"])
                break

    def export_pdf_report(self):
        """把各模块当前已渲染的图与指标汇总导出为单个 PDF。"""
        entries = []
        metrics = []
        for route in self.routes:
            instance = route["instance"]
            if instance is None:
                continue
            entries.extend(collect_figures(instance, prefix=route["name"]))
            values = collect_metrics(instance)
            for key, value in collect_provenance(instance).items():
                values.setdefault(key, value)
            if values:
                metrics.append((route["name"], values))

        if not entries and not metrics:
            QMessageBox.information(
                self, "PDF Report",
                "当前还没有可导出的内容。\n请先载入数据并运行至少一个分析。")
            return

        fname, _ = QFileDialog.getSaveFileName(
            self, "Export PDF Report", "CompPost_Report.pdf", "PDF Files (*.pdf)")
        if not fname:
            return

        try:
            summary = save_figures_pdf(fname, entries, metrics=metrics)
        except Exception as exc:
            QMessageBox.critical(self, "PDF Report", f"导出失败：{exc}")
            return

        QMessageBox.information(
            self, "PDF Report",
            f"已导出 {summary['figures']} 张图、{summary['metrics_pages']} 页指标表格\n"
            f"（含封面共 {summary['total_pages']} 页）。")


# 兼容可能仍在使用的旧类名
CompPostApp = CompPostWorkspaceWindow


def main(argv=None):
    from comppost_launch import create_application

    app = create_application(argv)
    window = CompPostWorkspaceWindow()
    app.aboutToQuit.connect(lambda: shutdown_workers(window))
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
