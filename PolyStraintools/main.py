import sys
import os
import warnings
warnings.filterwarnings("ignore")

# 🌟 自动探测并插入搜索路径，彻底避免直接右键/命令行运行抛出 ModuleNotFoundError
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from PyQt6.QtWidgets import QApplication, QMainWindow
from PyQt6.QtGui import QFont
from PolyStraintools.view import PolyStrainMainWidget

class PolyStrainStandaloneWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PolyStraintools - Dynamic Polyhedral Strain & Lattice Breathing Suite")
        self.resize(1400, 840)
        self.setCentralWidget(PolyStrainMainWidget(self))

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setFont(QFont("Segoe UI", 9))

    # 注入现代极简高对比度风格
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
        QPushButton#btnSuccess, QPushButton[objectName="btnSuccess"] {
            background-color: #10b981; 
            color: #ffffff; 
            border: none; 
            font-weight: bold;
        }
        QPushButton#btnSuccess:hover, QPushButton[objectName="btnSuccess"]:hover { background-color: #059669; }
        QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTableWidget {
            border: 1px solid #cbd5e1; 
            border-radius: 4px; 
            padding: 3px 6px; 
            background: #ffffff;
        }
    """)

    win = PolyStrainStandaloneWindow()
    win.show()
    sys.exit(app.exec())