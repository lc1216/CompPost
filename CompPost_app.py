import warnings
warnings.filterwarnings("ignore", category=FutureWarning, module="ase.*")
warnings.filterwarnings("ignore", category=UserWarning, module="ase.io.cif") 
warnings.filterwarnings("ignore", category=UserWarning, module="MDAnalysis.*")

import sys
import matplotlib
matplotlib.use('qtagg')

from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QHBoxLayout, 
                             QVBoxLayout, QStackedWidget, QTabBar, QLabel, QFrame,
                             QPushButton, QFileDialog, QMessageBox)

from comppost_core.report import (
    collect_figures,
    collect_metrics,
    collect_provenance,
    save_figures_pdf,
)
from PyQt6.QtGui import QFont
from PyQt6.QtCore import Qt

# 📦 导入 8 大解耦微工具链套件模块
from Trajtools import TrajExtractWidget as Mod2_TrajExtract
from Chgcartools import ChgcarMainWidget as Mod3_Chgcar
from BVELtools import BVELMainWidget as Mod5_BVEL
from AIMDtools import AIMDMainWidget as Mod6_AIMD
from PDOStools import PDOSMainWidget as Mod8_PDOS
from HopTracktools import HopTrackMainWidget as Mod9_HopTrack
from PolyStraintools import PolyStrainMainWidget as Mod10_PolyStrain
from Settingstools import SettingsMainWidget as Mod7_Settings, ThemeManager

class CompPostApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("CompPost Suite Pro (Ultra Wide Workspace)")
        self.resize(1560, 920)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(6)

        # ================= 🌟 顶部横向 Ribbon 导航栏 =================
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
        lbl_logo.setStyleSheet("font-size: 13pt; font-weight: bold; color: #38bdf8; padding-right: 8px;")
        lay_header.addWidget(lbl_logo)

        # 现代胶囊横向 Tab 切换器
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

        # 路由定义表 (已同步更新 Tab 2 为全新 CHGCAR 电荷密度分析工具)
        self.routes = [
            {"name": "1. Trajectory & Structures", "class": Mod2_TrajExtract, "instance": None},
            {"name": "2. Charge Density (CHGCAR)", "class": Mod3_Chgcar, "instance": None},
            {"name": "3. BVEL Landscape", "class": Mod5_BVEL, "instance": None},
            {"name": "4. AIMD Transport", "class": Mod6_AIMD, "instance": None},
            {"name": "5. Quantum PDOS", "class": Mod8_PDOS, "instance": None},
            {"name": "6. Ion Hopping", "class": Mod9_HopTrack, "instance": None},
            {"name": "7. Polyhedral Strain", "class": Mod10_PolyStrain, "instance": None},
            {"name": "8. Settings & Themes", "class": Mod7_Settings, "instance": None}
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

        # ================= 宽幅主工作区堆叠容器 =================
        self.main_stack = QStackedWidget()
        main_layout.addWidget(self.main_stack, 1)

        self.pages = []
        for _ in self.routes:
            page = QWidget()
            self.main_stack.addWidget(page)
            self.pages.append(page)

        self.tab_bar.currentChanged.connect(self.switch_module)

        # 启动时读取持久化主题配置并刷新视窗
        cfg = ThemeManager.load_saved_config()
        Mod7_Settings.apply_settings(cfg["theme"], cfg["font"], cfg["size"], show_msg=False, parent_window=self)
        # 注意：QTabBar 默认 currentIndex 已是 0，setCurrentIndex(0) 不会发出
        # currentChanged，因此必须显式构建首页，否则启动时首屏是空白的。
        self.tab_bar.setCurrentIndex(0)
        self.switch_module(0)

    def switch_module(self, index):
        self.main_stack.setCurrentIndex(index)
        route = self.routes[index]
        # 懒加载初始化，节省启动开销
        if route["instance"] is None:
            container = self.pages[index]
            lay = QVBoxLayout(container)
            lay.setContentsMargins(0, 0, 0, 0)
            instance = route["class"](container)
            lay.addWidget(instance)
            route["instance"] = instance
        # 预构建下一个未初始化的模块，使后续切换即时响应（避免切换到下一个 tab 时卡顿）
        self._prebuild_next(index)

    def _prebuild_next(self, current_index):
        """在当前 tab 已显示后，顺带构建下一个尚未初始化的模块实例。

        原理：把下一次切换所需的构件（控件树 + 模块导入）提前到用户正在本次使用其他
        tab 时完成，从而让“下一次切换”瞬时完成，减少可见卡顿。仅预构建最近一个未建模块，
        不一次性构建全部，以保留懒加载带来的启动开销优势。
        """
        for offset in range(1, len(self.routes)):
            ni = (current_index + offset) % len(self.routes)
            r = self.routes[ni]
            if r["instance"] is None:
                container = self.pages[ni]
                lay = QVBoxLayout(container)
                lay.setContentsMargins(0, 0, 0, 0)
                r["instance"] = r["class"](container)
                lay.addWidget(r["instance"])
                break

    def export_pdf_report(self):
        """把各模块当前已渲染的图汇总成一个 PDF 报告。"""
        entries = []
        metrics = []
        for route in self.routes:
            instance = route["instance"]
            if instance is None:
                continue          # 尚未打开过的模块没有结果
            entries.extend(collect_figures(instance, prefix=route["name"]))
            values = collect_metrics(instance)
            # 输入文件/状态标签作为 provenance 写入指标表；已有指标优先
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

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setFont(QFont("Segoe UI", 10))
    
    window = CompPostApp()
    window.show()
    sys.exit(app.exec())