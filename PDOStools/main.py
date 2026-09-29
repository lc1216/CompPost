import sys
import os
import warnings
warnings.filterwarnings("ignore")

# 🌟 自动将项目上级目录加入环境变量，彻底防止包寻址失败
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from PyQt6.QtWidgets import QApplication, QMainWindow
from PyQt6.QtGui import QFont
from PDOStools.view import PDOSMainWidget

class PDOSStandaloneWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PDOStools - Projected Density of States & Catalytic Band Center Suite")
        self.resize(1380, 850)
        self.setCentralWidget(PDOSMainWidget(self))

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setFont(QFont("Segoe UI", 9))

    # 注入现代极简浅色主题
    app.setStyleSheet("""
        QMainWindow { background-color: #f8fafc; }
        QGroupBox { 
            font-weight: bold; 
            border: 1px solid #cbd5e1; 
            border-radius: 6px; 
            margin-top: 8px; 
            padding-top: 14px; 
            background: #ffffff;
        }
        QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; color: #1e293b; }
        QPushButton { 
            background-color: #f1f5f9; 
            border: 1px solid #cbd5e1; 
            border-radius: 4px; 
            padding: 5px 12px; 
            font-weight: 500;
        }
        QPushButton:hover { background-color: #e2e8f0; }
        QPushButton#btnPrimary, QPushButton[objectName="btnPrimary"] {
            background-color: #0284c7; 
            color: #ffffff; 
            border: none; 
            font-weight: bold;
        }
        QPushButton#btnPrimary:hover, QPushButton[objectName="btnPrimary"]:hover { background-color: #0369a1; }
        QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
            border: 1px solid #cbd5e1; 
            border-radius: 4px; 
            padding: 3px 6px; 
            background: #ffffff;
        }
    """)

    win = PDOSStandaloneWindow()
    win.show()
    sys.exit(app.exec())