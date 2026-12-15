from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, 
                             QPushButton, QLabel, QGroupBox, QComboBox, QSpinBox, 
                             QLineEdit, QTextEdit, QMessageBox)
from PyQt6.QtCore import Qt, pyqtSignal

from Settingstools.manager import ThemeManager

class SettingsMainWidget(QWidget):
    """学术视窗主题与视觉规范管理器"""
    theme_applied = pyqtSignal(str, str, int)

    def __init__(self, parent_widget=None):
        super().__init__(parent_widget)
        cfg = ThemeManager.load_saved_config()
        self.current_theme = cfg["theme"]
        self.current_font = cfg["font"]
        self.current_size = cfg["size"]
        self.init_ui()

    def init_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(15, 15, 15, 15)
        main_layout.setSpacing(15)

        # 左侧控制器面板
        panel_left = QWidget()
        panel_left.setFixedWidth(400)
        lay_left = QVBoxLayout(panel_left)
        lay_left.setSpacing(12)

        gb_theme = QGroupBox("1. 全局学术视窗风格 (7 Styles)")
        lay_theme = QVBoxLayout(gb_theme)
        lay_theme.addWidget(QLabel("选择专为材料与物理计算定制的视窗主题:"))
        
        self.cb_theme = QComboBox()
        self.cb_theme.addItems([
            "1. Academic Clean (学术极简白)", 
            "2. Ocean Breeze (清爽海洋蓝)", 
            "3. Sage Forest (清雅鼠尾草绿)",
            "4. Morandi Gray (高雅莫兰迪暗调)",
            "5. Nord (北欧极光冷蓝)",
            "6. Ivory Cream (柔和象牙暖杏)",
            "7. Midnight Dusk (深邃暮色蓝紫)"
        ])
        self.cb_theme.setCurrentText(self.current_theme)
        lay_theme.addWidget(self.cb_theme)
        lay_left.addWidget(gb_theme)

        gb_font = QGroupBox("2. 全局字体与字号引擎")
        lay_font = QGridLayout(gb_font)
        lay_font.addWidget(QLabel("界面西文字体:"), 0, 0)
        self.cb_font = QComboBox()
        self.cb_font.addItems(["Segoe UI", "Arial", "Microsoft YaHei", "Times New Roman", "Consolas"])
        self.cb_font.setCurrentText(self.current_font)
        lay_font.addWidget(self.cb_font, 0, 1)

        lay_font.addWidget(QLabel("全局基准字号:"), 1, 0)
        self.spin_size = QSpinBox()
        self.spin_size.setRange(8, 22)
        self.spin_size.setValue(self.current_size)
        lay_font.addWidget(self.spin_size, 1, 1)
        lay_left.addWidget(gb_font)

        self.btn_apply = QPushButton("✨ 立即刷新并保存全局风格")
        self.btn_apply.setObjectName("btnPrimary")
        self.btn_apply.setFixedHeight(42)
        self.btn_apply.clicked.connect(self._on_apply_clicked)
        lay_left.addWidget(self.btn_apply)
        lay_left.addStretch()

        # 右侧即时渲染沙盒面板
        gb_preview = QGroupBox("3. 控件渲染即时沙盒 (Live Preview Sandbox)")
        lay_sandbox = QVBoxLayout(gb_preview)
        lay_sandbox.setSpacing(10)

        lay_sandbox.addWidget(QLabel("当前主题控件渲染效果实时预览:"))

        lay_demo_btns = QHBoxLayout()
        btn_p = QPushButton("Primary Action")
        btn_p.setObjectName("btnPrimary")
        btn_s = QPushButton("Success Action")
        btn_s.setObjectName("btnSuccess")
        btn_w = QPushButton("Warning Action")
        btn_w.setObjectName("btnWarning")
        lay_demo_btns.addWidget(btn_p)
        lay_demo_btns.addWidget(btn_s)
        lay_demo_btns.addWidget(btn_w)
        lay_sandbox.addLayout(lay_demo_btns)

        lay_demo_inputs = QHBoxLayout()
        ed_demo = QLineEdit("Focused Input Field")
        cb_demo = QComboBox()
        cb_demo.addItems(["Sample Dropdown Item A", "Item B"])
        lay_demo_inputs.addWidget(ed_demo)
        lay_demo_inputs.addWidget(cb_demo)
        lay_sandbox.addLayout(lay_demo_inputs)

        txt_demo = QTextEdit()
        txt_demo.setObjectName("codePreview")
        txt_demo.setPlainText(
            "# [Preview Console] Material Science Simulation Flow\n"
            "VASP_JOB: Relaxation completed in 42 steps\n"
            "Band_Center (d-band): -1.842 eV | Haven_Ratio: 0.925\n"
            "Lattice Volume: 324.51 A^3 | Total Energy: -482.11 eV"
        )
        txt_demo.setFixedHeight(120)
        lay_sandbox.addWidget(txt_demo)
        lay_sandbox.addStretch()

        main_layout.addWidget(panel_left)
        main_layout.addWidget(gb_preview, 1)

    def _on_apply_clicked(self):
        self.current_theme = self.cb_theme.currentText()
        self.current_font = self.cb_font.currentText()
        self.current_size = self.spin_size.value()
        ok = ThemeManager.apply_theme(self.current_theme, self.current_font, self.current_size)
        self.theme_applied.emit(self.current_theme, self.current_font, self.current_size)
        if ok:
            QMessageBox.information(self.window(), "Success", f"主题 [{self.current_theme}] 已成功应用并持久化保存！")
        else:
            QMessageBox.warning(
                self.window(), "Settings Not Saved",
                f"Theme was applied, but settings could not be saved:\n{ThemeManager.last_error}")

    @staticmethod
    def apply_settings(theme_name, font_family, font_size, show_msg=False, parent_window=None):
        ok = ThemeManager.apply_theme(theme_name, font_family, font_size)
        if show_msg and parent_window:
            if ok:
                QMessageBox.information(parent_window, "Success", f"Theme [{theme_name}] applied successfully!")
            else:
                QMessageBox.warning(
                    parent_window, "Settings Not Saved",
                    f"Theme was applied, but settings could not be saved:\n{ThemeManager.last_error}")
        return ok