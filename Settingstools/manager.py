import os
import json
import tempfile
import matplotlib
import matplotlib.pyplot as plt
from PyQt6.QtWidgets import QApplication
from PyQt6.QtGui import QFont

CONFIG_PATH = os.path.join(os.path.expanduser("~"), ".comppost_settings.json")
DEFAULT_THEME = "5. Nord (北欧极光冷蓝)"
DEFAULT_FONT = "Segoe UI"
DEFAULT_SIZE = 10

# 调色板定义: [window_bg, text_color, card_bg, card_text, border, hover_bg, hover_text, active_border, accent]
PALETTES = {
    "1": ["#FAFBFD", "#2C3E50", "#FFFFFF", "#34495E", "#E2E8F0", "#EDF2F7", "#2C3E50", "#D0D3D4", "#3182CE"],
    "2": ["#F0F4F8", "#102A43", "#FFFFFF", "#102A43", "#D9E2EC", "#BCCCDC", "#102A43", "#9FB3C8", "#0284C7"],
    "3": ["#F4F7F5", "#2A3439", "#FFFFFF", "#2A3439", "#E2E9E5", "#DCEDE6", "#1C2826", "#C6E2DA", "#0D9488"],
    "4": ["#373C3F", "#E2E5E7", "#2A2E31", "#E2E5E7", "#4C5356", "#4E565A", "#FFFFFF", "#5C6469", "#A3B899"],
    "5": ["#2E3440", "#D8DEE9", "#3B4252", "#ECEFF4", "#4C566A", "#434C5E", "#ECEFF4", "#4C566A", "#88C0D0"],
    "6": ["#FAF6EE", "#4A3E3D", "#FFFFFF", "#2D2221", "#E6DFD5", "#F3EDE2", "#4A3E3D", "#DDD5C7", "#C05F53"],
    "7": ["#1E1E2E", "#CDD6F4", "#252538", "#CDD6F4", "#313244", "#45475A", "#CDD6F4", "#585B70", "#B4BEFE"]
}

class ThemeManager:
    """主题配置、QSS 生成与 Matplotlib 联动管理器"""

    last_error = None

    @staticmethod
    def _valid_theme_name(name):
        return isinstance(name, str) and name.split(".")[0].strip() in PALETTES

    @staticmethod
    def load_saved_config():
        """读取本地持久化设置；无效/损坏的配置会回退默认值并通过 last_error 说明原因。"""
        defaults = {"theme": DEFAULT_THEME, "font": DEFAULT_FONT, "size": DEFAULT_SIZE}
        if not os.path.exists(CONFIG_PATH):
            return defaults
        try:
            with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
                cfg = json.load(f)
            if not isinstance(cfg, dict):
                raise ValueError("settings root must be a JSON object")
            theme = cfg.get("theme")
            if ThemeManager._valid_theme_name(theme):
                defaults["theme"] = theme
            font = cfg.get("font")
            if isinstance(font, str) and font.strip():
                defaults["font"] = font.strip()
            size = cfg.get("size")
            if isinstance(size, (int, float)) and not isinstance(size, bool):
                if 6 <= size <= 72:
                    defaults["size"] = int(size)
            ThemeManager.last_error = None
        except Exception as exc:
            ThemeManager.last_error = f"load config failed: {exc}"
        return defaults

    @staticmethod
    def save_config(theme_name, font_family, font_size):
        """Validate settings and save atomically; returns True on success."""
        try:
            if not ThemeManager._valid_theme_name(theme_name):
                raise ValueError(f"unknown theme: {theme_name!r}")
            if not isinstance(font_family, str) or not font_family.strip():
                raise ValueError("font family must be a non-empty string")
            try:
                size_int = int(font_size)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid font size: {font_size!r}") from exc
            if not 6 <= size_int <= 72:
                raise ValueError(f"font size out of range (6-72): {size_int}")
            cfg = {"theme": theme_name, "font": font_family.strip(), "size": size_int}
            directory = os.path.dirname(CONFIG_PATH) or "."
            fd, tmp_path = tempfile.mkstemp(
                prefix=".comppost_settings_", suffix=".tmp", dir=directory)
            try:
                with os.fdopen(fd, 'w', encoding='utf-8') as f:
                    json.dump(cfg, f, indent=4)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp_path, CONFIG_PATH)
            except Exception:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                raise
            ThemeManager.last_error = None
            return True
        except Exception as exc:
            ThemeManager.last_error = f"save config failed: {exc}"
            return False

    @staticmethod
    def apply_theme(theme_name, font_family, font_size, update_mpl=True, persist=True):
        """同时刷新 Qt 界面风格与 Matplotlib 绘图参数；返回配置是否成功持久化。

        ``persist=False`` 用于启动时应用已保存配置，避免每次启动重复写盘。
        """
        app = QApplication.instance()
        if not app:
            return False
        if not ThemeManager._valid_theme_name(theme_name):
            theme_name = DEFAULT_THEME
        if not isinstance(font_family, str) or not font_family.strip():
            font_family = DEFAULT_FONT
        font_family = font_family.strip()
        try:
            font_size = int(font_size)
        except (TypeError, ValueError):
            font_size = DEFAULT_SIZE
        if not 6 <= font_size <= 72:
            font_size = DEFAULT_SIZE

        app.setFont(QFont(font_family, font_size))
        idx = theme_name.split(".")[0].strip()
        c = PALETTES.get(idx, PALETTES["5"])
        is_dark = idx in ["4", "5", "7"]

        qss = f"""
        QWidget {{ 
            background-color: {c[0]}; 
            color: {c[1]}; 
            font-family: '{font_family}'; 
            font-size: {font_size}pt; 
        }}
        
        QTabBar::tab {{
            background: transparent;
            color: {c[1]};
            padding: 8px 16px;
            font-weight: bold;
            border-radius: 6px;
            margin-right: 4px;
        }}
        QTabBar::tab:selected {{
            background-color: {c[8]};
            color: #ffffff;
        }}
        QTabBar::tab:hover:!selected {{
            background-color: {c[5]};
        }}

        QGroupBox {{
            border: 1px solid {c[4]}; 
            border-radius: 8px; 
            margin-top: 14px; 
            padding-top: 14px; 
            font-weight: bold; 
            background-color: {c[0]};
        }}
        QGroupBox::title {{
            subcontrol-origin: margin; 
            subcontrol-position: top left; 
            padding: 0 6px; 
            left: 12px; 
            color: {c[8]};
        }}

        QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QTableWidget {{
            background-color: {c[2]}; 
            color: {c[3]}; 
            border: 1px solid {c[4]}; 
            padding: 5px 8px; 
            border-radius: 6px; 
            min-height: 26px;
        }}
        QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
            border: 1.5px solid {c[8]};
        }}

        QPushButton {{
            background-color: {c[5]}; 
            color: {c[6]}; 
            font-weight: bold; 
            border: 1px solid {c[4]}; 
            padding: 6px 14px; 
            border-radius: 6px; 
            min-height: 26px;
        }}
        QPushButton:hover {{ 
            background-color: {c[7]}; 
            border: 1px solid {c[8]}; 
        }}
        
        QPushButton#btnPrimary, QPushButton[objectName="btnPrimary"] {{ 
            background-color: {c[8]}; 
            color: #ffffff; 
            border: none; 
        }}
        QPushButton#btnPrimary:hover, QPushButton[objectName="btnPrimary"]:hover {{ 
            background-color: {c[2]}; 
            color: {c[8]}; 
            border: 1.5px solid {c[8]}; 
        }}

        QPushButton#btnSuccess, QPushButton[objectName="btnSuccess"] {{ 
            background-color: #10b981; 
            color: #ffffff; 
            border: none; 
        }}
        QPushButton#btnSuccess:hover, QPushButton[objectName="btnSuccess"]:hover {{ 
            background-color: #059669; 
        }}

        QPushButton#btnWarning, QPushButton[objectName="btnWarning"] {{ 
            background-color: #f59e0b; 
            color: #ffffff; 
            border: none; 
        }}
        QPushButton#btnWarning:hover, QPushButton[objectName="btnWarning"]:hover {{ 
            background-color: #d97706; 
        }}

        QTextEdit#codePreview {{
            background-color: {c[2]}; 
            color: {c[3]}; 
            border: 1px solid {c[4]}; 
            padding: 8px; 
            border-radius: 6px;
            font-family: 'Consolas', monospace !important; 
            font-size: {font_size + 1}pt !important;
        }}

        QScrollBar:vertical {{ 
            border: none; 
            background: transparent; 
            width: 6px; 
        }}
        QScrollBar::handle:vertical {{ 
            background: {c[4]}; 
            border-radius: 3px; 
            min-height: 20px; 
        }}
        QScrollBar::handle:vertical:hover {{ 
            background: {c[8]}; 
        }}
        """
        app.setStyleSheet(qss)

        # 🌟 联动设置 Matplotlib 默认样式
        if update_mpl:
            plt.rcParams.update({
                'figure.facecolor': c[0],
                'axes.facecolor': c[2] if is_dark else '#ffffff',
                'axes.edgecolor': c[4],
                'axes.labelcolor': c[1],
                'xtick.color': c[1],
                'ytick.color': c[1],
                'grid.color': c[4],
                'grid.alpha': 0.4,
                'font.family': font_family,
                'text.color': c[1]
            })

        if not persist:
            return True
        return ThemeManager.save_config(theme_name, font_family, font_size)