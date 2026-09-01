from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, 
                             QPushButton, QLabel, QGroupBox, QComboBox, QSpinBox, 
                             QApplication, QMessageBox)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QFont

class Mod7_Settings(QWidget):
    """
    Module 8: Scientific UI & Modern Theme Manager
    """
    theme_applied = pyqtSignal(str, str, int)

    def __init__(self, parent_widget=None):
        super().__init__(parent_widget)
        self.current_theme = "5. Nord (北欧极光冷蓝)"
        self.current_font = "Arial"
        self.current_size = 11
        self.init_ui()

    def init_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(20)

        # 左侧控制器面板
        panel_left = QWidget()
        panel_left.setFixedWidth(420)
        lay_left = QVBoxLayout(panel_left)
        lay_left.setSpacing(16)

        gb_theme = QGroupBox("1. 全局学术视窗风格 (7 Premium Window Styles)")
        lay_theme = QVBoxLayout(gb_theme)
        lay_theme.addWidget(QLabel("选择专为高强度计算材料学定制的现代视窗界面:"))
        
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

        gb_font = QGroupBox("2. 全局字体与字号设置")
        lay_font = QGridLayout(gb_font)
        lay_font.addWidget(QLabel("界面英文字体:"), 0, 0)
        self.cb_font = QComboBox()
        self.cb_font.addItems(["Arial", "Segoe UI", "Microsoft YaHei", "Times New Roman", "Consolas"])
        self.cb_font.setCurrentText(self.current_font)
        lay_font.addWidget(self.cb_font, 0, 1)

        lay_font.addWidget(QLabel("全局基础字号:"), 1, 0)
        self.spin_size = QSpinBox()
        self.spin_size.setRange(9, 20)
        self.spin_size.setValue(self.current_size)
        lay_font.addWidget(self.spin_size, 1, 1)
        lay_left.addWidget(gb_font)

        self.btn_apply = QPushButton("✨ 立即刷新全局面板风格")
        self.btn_apply.setObjectName("btnPrimary")
        self.btn_apply.setFixedHeight(48)
        self.btn_apply.clicked.connect(self._on_apply_clicked)
        lay_left.addWidget(self.btn_apply)
        lay_left.addStretch()

        # 右侧信息卡片面板
        gb_info = QGroupBox("现代科研视窗引擎技术说明")
        lay_info = QVBoxLayout(gb_info)
        info_text = QLabel(
            "<h3>CompPost Suite v7.5 现代化控制面板架构</h3>"
            "<p>全面移除了原生 Qt 原生灰白拼色的割裂外观，重构了全组件的视觉深度：</p>"
            "<ul>"
            "  <li><b>全自适应 Card 容器</b>：每个功能区块均包装为具备呼吸边框的微圆角（8px）面板。</li>"
            "  <li><b>聚焦高亮微光呼吸感</b>：输入框获得焦点时会自动呈现当前主题的专属光环。</li>"
            "  <li><b>隐形扁平化滚动条</b>：深度定制了 QScrollBar，无缝融合至现代数据列表。</li>"
            "  <li><b>一体化侧边导航栏</b>：取代传统单一模块下拉框，提供直观的指引。</li>"
            "</ul>"
        )
        info_text.setWordWrap(True)
        info_text.setTextFormat(Qt.TextFormat.RichText)
        lay_info.addWidget(info_text)
        lay_info.addStretch()

        main_layout.addWidget(panel_left)
        main_layout.addWidget(gb_info, 1)

    def _on_apply_clicked(self):
        self.current_theme = self.cb_theme.currentText()
        self.current_font = self.cb_font.currentText()
        self.current_size = self.spin_size.value()
        self.apply_settings(self.current_theme, self.current_font, self.current_size, show_msg=True, parent_window=self.window())
        self.theme_applied.emit(self.current_theme, self.current_font, self.current_size)

    @staticmethod
    def apply_settings(theme_name, font_family, font_size, show_msg=False, parent_window=None):
        app = QApplication.instance()
        if not app: return
        app.setFont(QFont(font_family, font_size))

        palettes = {
            "1": ["#FAFBFD", "#2C3e50", "#FFFFFF", "#34495E", "#E2E8F0", "#EDF2F7", "#2C3e50", "#D0D3D4", "#3182CE"],
            "2": ["#F0F4F8", "#102A43", "#FFFFFF", "#102A43", "#D9E2EC", "#BCCCDC", "#102A43", "#9FB3C8", "#0284C7"],
            "3": ["#F4F7F5", "#2A3439", "#FFFFFF", "#2A3439", "#E2E9E5", "#DCEDE6", "#1C2826", "#C6E2DA", "#0D9488"],
            "4": ["#373C3F", "#E2E5E7", "#2A2E31", "#FFFFFF", "#4C5356", "#4E565A", "#FFFFFF", "#5C6469", "#A3B899"],
            "5": ["#2e3440", "#d8dee9", "#3b4252", "#eceff4", "#4c566a", "#434c5e", "#eceff4", "#4c566a", "#88c0d0"],
            "6": ["#FAF6EE", "#4A3E3D", "#FFFFFF", "#2D2221", "#E6DFD5", "#F3EDE2", "#4A3E3D", "#DDD5C7", "#C05F53"],
            "7": ["#1E1E2E", "#CDD6F4", "#252538", "#CDD6F4", "#313244", "#45475A", "#CDD6F4", "#585B70", "#B4BEFE"]
        }
        
        try:
            idx = theme_name.split(".")[0]
            c = palettes.get(idx, palettes["5"])
        except Exception:
            c = palettes["5"]

        qss = f"""
        QWidget {{ background-color: {c[0]}; color: {c[1]}; font-family: '{font_family}'; font-size: {font_size}pt; }}
        
        QListWidget#navSidebar {{
            background-color: {c[2]}; border: 1px solid {c[4]}; border-radius: 8px; outline: none; padding: 6px;
        }}
        QListWidget#navSidebar::item {{
            height: 46px; padding-left: 12px; border-radius: 6px; font-weight: bold; margin-bottom: 4px;
        }}
        QListWidget#navSidebar::item:selected {{
            background-color: {c[8]}; color: #ffffff;
        }}
        QListWidget#navSidebar::item:hover:!selected {{
            background-color: {c[5]}; color: {c[6]};
        }}
        
        QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QTableWidget {{
            background-color: {c[2]}; color: {c[3]}; border: 1px solid {c[4]}; padding: 6px 10px; border-radius: 6px; min-height: 28px;
        }}
        QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
            border: 1.5px solid {c[8]};
        }}
        
        QPushButton {{
            background-color: {c[5]}; color: {c[6]}; font-weight: bold; border: 1px solid {c[4]}; padding: 7px 16px; border-radius: 6px; min-height: 28px;
        }}
        QPushButton:hover {{ background-color: {c[7]}; border: 1px solid {c[8]}; }}
        
        QGroupBox {{
            border: 1px solid {c[4]}; border-radius: 8px; margin-top: 16px; padding-top: 14px; font-weight: bold; background-color: {c[0]};
        }}
        QGroupBox::title {{
            subcontrol-origin: margin; subcontrol-position: top left; padding: 0 6px; left: 14px; color: {c[8]};
        }}
        
        QTextEdit#codePreview {{
            background-color: {c[2]}; color: {c[3]}; border: 1px solid {c[4]}; padding: 8px; border-radius: 6px;
            font-family: 'Consolas', monospace !important; font-size: {font_size + 1}pt !important;
        }}
        
        QPushButton#btnPrimary {{ background-color: {c[8]}; color: #ffffff; border: none; }}
        QPushButton#btnPrimary:hover {{ background-color: {c[2]}; color: {c[8]}; border: 1.5px solid {c[8]}; }}
        QPushButton#btnSuccess {{ background-color: #10b981; color: #ffffff; border: none; }}
        QPushButton#btnSuccess:hover {{ background-color: #059669; }}
        QPushButton#btnWarning {{ background-color: #f59e0b; color: #ffffff; border: none; }}
        QPushButton#btnWarning:hover {{ background-color: #d97706; }}
        
        QScrollBar:vertical {{ border: none; background: transparent; width: 6px; }}
        QScrollBar::handle:vertical {{ background: {c[4]}; border-radius: 3px; min-height: 20px; }}
        QScrollBar::handle:vertical:hover {{ background: {c[8]}; }}
        """
        app.setStyleSheet(qss)
        if show_msg and parent_window:
            QMessageBox.information(parent_window, "Success", f"Theme [{theme_name}] applied successfully!")