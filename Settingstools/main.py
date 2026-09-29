import sys
import os
import warnings
warnings.filterwarnings("ignore")

# 🌟 自动将项目上级目录加入环境变量，彻底防止包寻址失败
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from PyQt6.QtWidgets import QApplication, QMainWindow
from Settingstools.view import SettingsMainWidget
from Settingstools.manager import ThemeManager

class SettingsStandaloneWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Settingstools - Modern UI & Theme Manager")
        self.resize(1100, 680)
        self.setCentralWidget(SettingsMainWidget(self))

if __name__ == "__main__":
    app = QApplication(sys.argv)
    
    # 启动时读取并应用本地保存的配置
    cfg = ThemeManager.load_saved_config()
    ThemeManager.apply_theme(cfg["theme"], cfg["font"], cfg["size"], update_mpl=True)

    win = SettingsStandaloneWindow()
    win.show()
    sys.exit(app.exec())