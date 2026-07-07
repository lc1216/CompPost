from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, 
                             QPushButton, QLabel, QGroupBox, QComboBox, QSpinBox, 
                             QApplication, QMessageBox, QTextEdit)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QFont

class Mod7_Settings(QWidget):
    """
    Module 7: Settings & Appearance
    [Premium Editorial Window Edition] - 7大高科研质感清新窗口界面渲染引擎
    """
    theme_applied = pyqtSignal(str, str, int)

    def __init__(self, tab_left: QWidget, tab_right: QWidget):
        super().__init__()
        
        # 🌟 默认状态自适应初始化：打开后默认加载用户最爱的 5. Nord (北欧极光冷蓝)，字号默认 12
        self.current_theme = "5. Nord (北欧极光冷蓝)"
        self.current_font = "Arial"
        self.current_size = 12
        
        self.init_ui(tab_left, tab_right)

    def init_ui(self, tab_left, tab_right):
        # ================= 左侧控制面板布局 =================
        layout_left = QVBoxLayout(tab_left)
        layout_left.setSpacing(15)
        
        # --- 1. 扩充并重组后的 7 种高阶清新窗口主题 ---
        gb_theme = QGroupBox("1. 全局窗口风格 (7 Premium Window Styles)")
        lay_theme = QVBoxLayout()
        lay_theme.addWidget(QLabel("选择专为高强度科研定制的视窗界面:"))
        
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
        gb_theme.setLayout(lay_theme)
        
        # --- 2. 字体与字号设置 ---
        gb_font = QGroupBox("2. 界面字体设置")
        lay_font = QGridLayout()
        
        lay_font.addWidget(QLabel("界面字体:"), 0, 0)
        self.cb_font = QComboBox()
        self.cb_font.addItems([
            "Arial", "Segoe UI", "Microsoft YaHei", "KaiTi", 
            "Times New Roman", "Georgia", "Consolas"
        ])
        self.cb_font.setCurrentText(self.current_font)
        lay_font.addWidget(self.cb_font, 0, 1)
        
        lay_font.addWidget(QLabel("基础字号:"), 1, 0)
        self.spin_size = QSpinBox()
        self.spin_size.setRange(8, 24) 
        self.spin_size.setValue(self.current_size)
        lay_font.addWidget(self.spin_size, 1, 1)
        gb_font.setLayout(lay_font)
        
        # --- 应用执行按钮 ---
        self.btn_apply = QPushButton("✨ 立即刷新全局面板风格")
        self.btn_apply.setObjectName("btnPrimary") 
        self.btn_apply.setFixedHeight(45)
        self.btn_apply.clicked.connect(self._on_apply_clicked)

        layout_left.addWidget(gb_theme)
        layout_left.addWidget(gb_font)
        layout_left.addStretch()
        layout_left.addWidget(self.btn_apply)

        # ================= 右侧说明面板布局 =================
        layout_right = QVBoxLayout(tab_right)
        gb_info = QGroupBox("界面样式引擎重构报告")
        lay_info = QVBoxLayout()
        
        info_text = QLabel(
            "<h3>Academic UI Window Render v7.0</h3>"
            "<p>已为您保留 4 种清新美学风格，并完美迎回 <b>Nord 北欧极光冷蓝</b>，同时新增<b>象牙暖杏</b>与<b>暮色蓝紫</b>两款专业级视窗外观。</p>"
            "<p><b>精构视觉美化特性：</b></p>"
            "<ul>"
            "  <li><b>聚焦微光呼吸感</b>：所有输入框与下拉滑块在点击激活时，均会自动流转为当前主题的专属强调色外边框。</li>"
            "  <li><b>一体化扁平滑块</b>：全面重构了 QScrollBar 属性，未滑动时自动淡化隐形，杜绝原生灰白拼色滚动条的割裂感。</li>"
            "  <li><b>全界面 5px 圆角消棱</b>：消除尖锐外框拼接，大幅平滑了多视窗并排联动时的图形气场。</li>"
            "</ul>"
        )
        info_text.setWordWrap(True)
        info_text.setTextFormat(Qt.TextFormat.RichText)
        lay_info.addWidget(info_text)
        lay_info.addStretch()
        gb_info.setLayout(lay_info)
        layout_right.addWidget(gb_info)

    def _on_apply_clicked(self):
        self.current_theme = self.cb_theme.currentText()
        self.current_font = self.cb_font.currentText()
        self.current_size = self.spin_size.value()
        
        self.apply_settings(
            self.current_theme, 
            self.current_font, 
            self.current_size, 
            show_msg=True, 
            parent_window=self.window()
        )
        self.theme_applied.emit(self.current_theme, self.current_font, self.current_size)

    @staticmethod
    def apply_settings(theme_name, font_family, font_size, show_msg=True, parent_window=None):
        app = QApplication.instance()
        if not app: return

        app.setFont(QFont(font_family, font_size))
        
        # 💎 重新精确调配的 7 种黄金学术清新窗口调色盘（每组 9 列色彩物理矩阵）
        palettes = {
            "1": ["#FAFBFD", "#2C3e50", "#FFFFFF", "#34495E", "#E2E8F0", "#EDF2F7", "#2C3e50", "#D0D3D4", "#3182CE"], # Academic Clean
            "2": ["#F0F4F8", "#102A43", "#FFFFFF", "#102A43", "#D9E2EC", "#BCCCDC", "#102A43", "#9FB3C8", "#0284C7"], # Ocean Breeze
            "3": ["#F4F7F5", "#2A3439", "#FFFFFF", "#2A3439", "#E2E9E5", "#DCEDE6", "#1C2826", "#C6E2DA", "#0D9488"], # Sage Forest
            "4": ["#373C3F", "#E2E5E7", "#2A2E31", "#FFFFFF", "#4C5356", "#4E565A", "#FFFFFF", "#5C6469", "#A3B899"], # Morandi Gray
            "5": ["#2e3440", "#d8dee9", "#3b4252", "#eceff4", "#4c566a", "#434c5e", "#eceff4", "#4c566a", "#88c0d0"], # Nord
            "6": ["#FAF6EE", "#4A3E3D", "#FFFFFF", "#2D2221", "#E6DFD5", "#F3EDE2", "#4A3E3D", "#DDD5C7", "#C05F53"], # Ivory Cream
            "7": ["#1E1E2E", "#CDD6F4", "#252538", "#CDD6F4", "#313244", "#45475A", "#CDD6F4", "#585B70", "#B4BEFE"]  # Midnight Dusk
        }
        
        try:
            idx = theme_name.split(".")[0]
            c = palettes.get(idx, palettes["5"]) # 缺省默认退回到 Nord
        except:
            c = palettes["5"]
        
        # 注入高阶自适应 Qt 窗口级现代 QSS 样式表
        qss = f"""
        QWidget {{ background-color: {c[0]}; color: {c[1]}; font-family: '{font_family}'; font-size: {font_size}pt; }}
        
        QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QListWidget {{
            background-color: {c[2]}; color: {c[3]}; border: 1px solid {c[4]}; padding: 5px 10px; border-radius: 5px; min-height: 28px;
        }}
        QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QListWidget:focus {{
            border: 1.5px solid {c[8]};
        }}
        
        QComboBox#globalModuleSelector {{
            font-weight: bold; padding: 8px 14px; border: 1.5px solid {c[8]}; border-radius: 6px; background-color: {c[2]}; color: {c[3]};
        }}
        
        QComboBox::drop-down {{ border: none; padding-right: 10px; }}
        QComboBox QAbstractItemView {{ 
            background-color: {c[2]}; color: {c[3]}; selection-background-color: {c[5]}; selection-color: {c[6]}; border: 1px solid {c[4]}; outline: none; border-radius: 4px;
        }}
        
        QPushButton {{ background-color: {c[5]}; color: {c[6]}; font-weight: bold; border: 1px solid {c[4]}; padding: 7px 18px; border-radius: 5px; }}
        QPushButton:hover {{ background-color: {c[7]}; border: 1px solid {c[8]}; }}
        
        QGroupBox {{ border: 1px solid {c[4]}; border-radius: 6px; margin-top: 18px; padding-top: 18px; font-weight: bold; background-color: {c[0]}; }}
        QGroupBox::title {{ subcontrol-origin: margin; subcontrol-position: top left; padding: 0 5px; left: 12px; color: {c[8]}; }}
        
        QTextEdit#codePreview {{
            background-color: {c[2]}; color: {c[3]}; border: 1px solid {c[4]}; padding: 10px; border-radius: 5px;
            font-family: 'Consolas', 'Courier New', monospace !important; font-size: {font_size + 1}pt !important;
        }}
        
        QPushButton#btnPrimary {{ background-color: {c[8]}; color: #ffffff; border: none; }}
        QPushButton#btnPrimary:hover {{ background-color: {c[2]}; color: {c[8]}; border: 1px solid {c[8]}; }}
        QPushButton#btnSuccess {{ background-color: #2e8b57; color: #ffffff; border: none; }}
        QPushButton#btnSuccess:hover {{ background-color: #3cb371; border: 1px solid #3cb371; }}
        QPushButton#btnWarning {{ background-color: #d08770; color: #ffffff; border: none; }}
        QPushButton#btnWarning:hover {{ background-color: #e59880; border: 1px solid #e59880; }}
        
        QScrollBar:vertical {{ border: none; background-color: transparent; width: 8px; margin: 2px; }}
        QScrollBar::handle:vertical {{ background-color: {c[4]}; min-height: 24px; border-radius: 4px; }}
        QScrollBar::handle:vertical:hover {{ background-color: {c[8]}; }}
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ border: none; background: none; height: 0px; }}
        QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: none; }}
        QScrollBar:horizontal {{ border: none; background-color: transparent; height: 8px; margin: 2px; }}
        QScrollBar::handle:horizontal {{ background-color: {c[4]}; min-width: 24px; border-radius: 4px; }}
        QScrollBar::handle:horizontal:hover {{ background-color: {c[8]}; }}
        QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ border: none; background: none; width: 0px; }}
        """
        app.setStyleSheet(qss)
        
        if show_msg and parent_window:
            QMessageBox.information(parent_window, "Success", f"Theme [{theme_name}] and Font applied successfully!")