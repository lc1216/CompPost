from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, 
                             QPushButton, QLabel, QGroupBox, QComboBox, QSpinBox, 
                             QApplication, QMessageBox, QTextEdit)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QFont

class Mod7_Settings(QWidget):
    """
    Module 7: Settings & Appearance
    [PRO Edition] - 核心主题引擎，支持 15 种风格与 10 种内置字体切换。
    """
    
    # 定义主题应用信号
    theme_applied = pyqtSignal(str, str, int)

    def __init__(self, tab_left: QWidget, tab_right: QWidget):
        super().__init__()
        
        # 1. 默认状态初始化：保留你最常用的 Arial
        self.current_theme = "4. Nord (北欧极光冷蓝)"
        self.current_font = "Arial"
        self.current_size = 10
        
        # 2. 渲染 UI 布局
        self.init_ui(tab_left, tab_right)

    def init_ui(self, tab_left, tab_right):
        # ================= 左侧控制面板 =================
        layout_left = QVBoxLayout(tab_left)
        layout_left.setSpacing(15)
        
        # --- 1. 主题选择方案 ---
        gb_theme = QGroupBox("1. 全局视觉风格 (15 Styles)")
        lay_theme = QVBoxLayout()
        lay_theme.addWidget(QLabel("选择预设渲染风格:"))
        
        self.cb_theme = QComboBox()
        self.cb_theme.addItems([
            "1. Dark Mode (深空暗灰)", 
            "2. Eye Care Green (护眼豆沙绿)", 
            "3. Soft Light (柔和明亮)",
            "4. Nord (北欧极光冷蓝)",
            "5. Solarized Dark (极客暗青)",
            "6. Solarized Light (极客暖白)",
            "7. Dracula (德古拉暗黑紫)",
            "8. Monokai (莫诺凯代码风)",
            "9. Cyberpunk (赛博朋克霓虹)",
            "10. High Contrast (高对比无障碍)",
            "11. GitHub Light (极客纯白)",
            "12. GitHub Dark (极客暗黑)",
            "13. Rosé Pine (玫瑰松木)",
            "14. Tokyo Night (东京之夜)",
            "15. Gruvbox (复古格鲁夫)"
        ])
        self.cb_theme.setCurrentText(self.current_theme)
        lay_theme.addWidget(self.cb_theme)
        gb_theme.setLayout(lay_theme)
        
        # --- 2. 字体与字号设置 ---
        gb_font = QGroupBox("2. 界面字体设置")
        lay_font = QGridLayout()
        
        lay_font.addWidget(QLabel("界面字体:"), 0, 0)
        self.cb_font = QComboBox()
        # 加入并保留 Arial，同时提供其他风格差异巨大的内置方案
        self.cb_font.addItems([
            "Arial",            # 标准学术无衬线 (默认)
            "Segoe UI",         # 现代系统 UI
            "Microsoft YaHei",  # 微软雅黑
            "KaiTi",            # 楷体 (传统书法感)
            "Comic Sans MS",    # 卡通手写感
            "Times New Roman",  # 经典论文衬线体
            "Georgia",          # 优雅复古衬线体
            "Consolas",         # 程序员等宽
            "Courier New",      # 复古打字机
            "Impact"            # 粗犷加粗体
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
        self.btn_apply = QPushButton("✨ 立即应用渲染配置")
        self.btn_apply.setObjectName("btnPrimary") 
        self.btn_apply.setFixedHeight(45)
        self.btn_apply.clicked.connect(self._on_apply_clicked)

        layout_left.addWidget(gb_theme)
        layout_left.addWidget(gb_font)
        layout_left.addStretch()
        layout_left.addWidget(self.btn_apply)

        # ================= 右侧说明面板 =================
        layout_right = QVBoxLayout(tab_right)
        gb_info = QGroupBox("渲染引擎说明")
        lay_info = QVBoxLayout()
        
        info_text = QLabel(
            "<h3>CSS 主题渲染引擎 v6.0</h3>"
            "<p>已为您保留 <b>Arial</b> 作为标准科研字体选项。此字体在 figures 标注和论文撰写中具有极佳的兼容性。</p>"
            "<p><b>字体热加载：</b>无需重启，点击下方按钮即可一键切换。系统会自动锁定代码预览区为等宽字体方案（Consolas/Monospace）以保证数据对齐。</p>"
            "<p><i>提示：</i>为了确保您的软件在汇报或演示时视觉风格迥异，我们提供的备选方案（如 Times New Roman, KaiTi）均为系统原生自带。</p>"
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

        # 1. 注入全局基础字体
        app.setFont(QFont(font_family, font_size))
        
        # 2. 调色板定义
        palettes = {
            "1": ["#2b2b2b", "#dfdfdf", "#1e1e1e", "#ffffff", "#555555", "#444444", "#ffffff", "#5a5a5a", "#66b3ff"],
            "2": ["#C7EDCC", "#222222", "#E4F6E6", "#111111", "#99C79F", "#A4D3A8", "#111111", "#8CC290", "#2b7a3b"],
            "3": ["#f5f5f5", "#2c3e50", "#ffffff", "#111111", "#bdc3c7", "#e0e6ed", "#2c3e50", "#d0d3d4", "#2980b9"],
            "4": ["#2e3440", "#d8dee9", "#3b4252", "#eceff4", "#4c566a", "#434c5e", "#eceff4", "#4c566a", "#88c0d0"],
            "5": ["#002b36", "#839496", "#073642", "#93a1a1", "#586e75", "#073642", "#2aa198", "#586e75", "#b58900"],
            "6": ["#fdf6e3", "#657b83", "#eee8d5", "#586e75", "#93a1a1", "#eee8d5", "#2aa198", "#93a1a1", "#cb4b16"],
            "7": ["#282a36", "#f8f8f2", "#44475a", "#f8f8f2", "#6272a4", "#6272a4", "#f8f8f2", "#7183c6", "#ff79c6"],
            "8": ["#272822", "#f8f8f2", "#3e3d32", "#f8f8f2", "#75715e", "#75715e", "#f8f8f2", "#8f8b76", "#a6e22e"],
            "9": ["#0b0b1a", "#00ffcc", "#1a1a3a", "#00ffcc", "#ff00ff", "#ff00ff", "#0b0b1a", "#cc00cc", "#00ffcc"],
            "10":["#000000", "#ffffff", "#000000", "#ffffff", "#ffffff", "#ffffff", "#000000", "#cccccc", "#ffffff"],
            "11":["#ffffff", "#24292f", "#f6f8fa", "#24292f", "#d0d7de", "#f3f4f6", "#24292f", "#ebecf0", "#0969da"],
            "12":["#0d1117", "#c9d1d9", "#161b22", "#c9d1d9", "#30363d", "#21262d", "#c9d1d9", "#30363d", "#58a6ff"],
            "13":["#191724", "#e0def4", "#1f1d2e", "#e0def4", "#26233a", "#26233a", "#e0def4", "#44415a", "#c4a7e7"],
            "14":["#1a1b26", "#a9b1d6", "#16161e", "#c0caf5", "#292e42", "#2f3549", "#a9b1d6", "#414868", "#7aa2f7"],
            "15":["#282828", "#ebdbb2", "#1d2021", "#fbf1c7", "#3c3836", "#504945", "#ebdbb2", "#665c54", "#fe8019"]
        }
        
        try:
            idx = theme_name.split(".")[0]
            c = palettes.get(idx, palettes["4"])
        except:
            c = palettes["4"]
        
        # 3. 构造全局 QSS 样式表
        qss = f"""
        QWidget {{ background-color: {c[0]}; color: {c[1]}; font-family: '{font_family}'; font-size: {font_size}pt; }}
        QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QListWidget {{
            background-color: {c[2]}; color: {c[3]}; border: 1px solid {c[4]}; padding: 4px 8px; border-radius: 3px; min-height: 26px;
        }}
        QComboBox::drop-down {{ border: none; }}
        QComboBox QAbstractItemView {{ background-color: {c[2]}; color: {c[3]}; selection-background-color: {c[5]}; border: 1px solid {c[4]}; outline: none; }}
        QPushButton {{ background-color: {c[5]}; color: {c[6]}; font-weight: bold; border: 1px solid {c[4]}; padding: 6px 15px; border-radius: 4px; }}
        QPushButton:hover {{ background-color: {c[7]}; }}
        QGroupBox {{ border: 1.5px solid {c[4]}; border-radius: 6px; margin-top: 20px; padding-top: 15px; font-weight: bold; }}
        QGroupBox::title {{ subcontrol-origin: margin; subcontrol-position: top left; padding: 0 10px; left: 10px; color: {c[8]}; }}
        
        QTextEdit#codePreview {{
            background-color: {c[2]}; color: {c[3]}; border: 1px solid {c[4]}; padding: 10px;
            font-family: 'Consolas', 'Courier New', monospace !important;
            font-size: {font_size + 1}pt !important;
        }}
        QPushButton#btnPrimary {{ background-color: {c[8]}; color: #ffffff; border: none; }}
        QPushButton#btnPrimary:hover {{ background-color: {c[2]}; color: {c[8]}; border: 1px solid {c[8]}; }}
        QPushButton#btnSuccess {{ background-color: #2e8b57; color: #ffffff; border: none; }}
        QPushButton#btnSuccess:hover {{ background-color: #3cb371; }}
        QPushButton#btnWarning {{ background-color: #d08770; color: #ffffff; border: none; }}
        """
        
        app.setStyleSheet(qss)
        
        if show_msg and parent_window:
            QMessageBox.information(parent_window, "Success", f"Theme [{theme_name}] and Font applied successfully!")