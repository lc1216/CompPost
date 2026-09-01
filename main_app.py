import warnings
warnings.filterwarnings("ignore", category=FutureWarning, module="ase.*")
warnings.filterwarnings("ignore", category=UserWarning, module="ase.io.cif") 
warnings.filterwarnings("ignore", category=UserWarning, module="MDAnalysis.*")

import sys
import matplotlib
matplotlib.use('qtagg') 

from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QHBoxLayout, 
                             QVBoxLayout, QComboBox, QStackedWidget)
from PyQt6.QtGui import QFont 

# 📦 从 views 包导入全部 8 大独立业务模块
from views import (
    Mod2_TrajExtract,
    Mod3_Freeze,
    Mod5_BVEL,
    Mod6_AIMD,
    Mod8_PDOS,
    Mod9_HopTrack,
    Mod10_PolyStrain,
    Mod7_Settings
)

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("CP2K ↔ VASP Toolkit Pro (Comprehensive Edition)")
        self.resize(1520, 920)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        # ================= 左右布局划分 =================
        left_panel = QWidget()
        left_panel.setMinimumWidth(380)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0) 
        
        self.module_selector = QComboBox()
        self.module_selector.setObjectName("globalModuleSelector") 
        left_layout.addWidget(self.module_selector)
        
        self.left_stack = QStackedWidget()
        left_layout.addWidget(self.left_stack)
        self.right_stack = QStackedWidget()

        main_layout.addWidget(left_panel, 1)
        main_layout.addWidget(self.right_stack, 3)

        # ================= 懒加载路由表 =================
        self.routes = [
            {"name": "1. CP2K ↔ POSCAR (Trajectory & Structures)", "class": Mod2_TrajExtract, "instance": None},
            {"name": "2. Spatial Freeze, Supercell & Defect Studio", "class": Mod3_Freeze, "instance": None},
            {"name": "3. BVEL Energy Landscape Setup", "class": Mod5_BVEL, "instance": None},
            {"name": "4. AIMD Dynamics Analysis (MSD/RMSD/VDOS/Haven)", "class": Mod6_AIMD, "instance": None},
            {"name": "5. SpinLab Quantum PDOS & Band Center", "class": Mod8_PDOS, "instance": None},
            {"name": "6. Ion Hopping & Site Network Tracker", "class": Mod9_HopTrack, "instance": None},
            {"name": "7. Dynamic Polyhedral Volume & Strain Tensor", "class": Mod10_PolyStrain, "instance": None},
            {"name": "8. Settings & Appearance (Themes & Fonts)", "class": Mod7_Settings, "instance": None}
        ]

        self.pages_l = []
        self.pages_r = []

        for route in self.routes:
            self.module_selector.addItem(route["name"])
            w_l, w_r = QWidget(), QWidget()
            self.left_stack.addWidget(w_l)
            self.right_stack.addWidget(w_r)
            self.pages_l.append(w_l)
            self.pages_r.append(w_r)

        self.module_selector.currentIndexChanged.connect(self.switch_module)

        # 初始化 Nord 窗口主题
        Mod7_Settings.apply_settings("5. Nord (北欧极光冷蓝)", "Arial", 12, show_msg=False, parent_window=self)
        self.switch_module(0)

    def switch_module(self, index):
        self.left_stack.setCurrentIndex(index)
        self.right_stack.setCurrentIndex(index)
        
        route = self.routes[index]
        if route["instance"] is None:
            route["instance"] = route["class"](self.pages_l[index], self.pages_r[index])

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion") 
    app.setFont(QFont("Arial", 12))
    
    window = MainWindow()
    window.show()
    sys.exit(app.exec())