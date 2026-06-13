import warnings
warnings.filterwarnings("ignore", category=FutureWarning, module="ase.*")
warnings.filterwarnings("ignore", category=UserWarning, module="ase.io.cif") # 静默过滤三斜晶系P1空间群免责警告

import sys
import matplotlib
matplotlib.use('Qt5Agg') # <--- 必须放在所有其他库加载之前！

from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QHBoxLayout, 
                             QVBoxLayout, QComboBox, QStackedWidget)
from PyQt5.QtGui import QFont 

# 导入各业务组件类（全面更新为新语义化文件名）
from view_trajectory import Mod2_TrajExtract
from view_freeze_defect import Mod3_Freeze
from view_bvel import Mod5_BVEL
from view_aimd import Mod6_AIMD
from view_pdos import Mod8_PDOS
from view_settings import Mod7_Settings

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("CP2K ↔ VASP Toolkit v6 (Pro Component Edition)")
        self.resize(1450, 850)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        # ================= 左右布局划分 =================
        left_panel = QWidget()
        left_panel.setMinimumWidth(400)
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
        # 移除历史冗余模块，对剩余的 6 个核心视图重新进行整洁排序
        self.routes = [
            {"name": "1. CP2K ↔ POSCAR (Trajectory Extraction)", "class": Mod2_TrajExtract, "instance": None},
            {"name": "2. Spatial Freeze & Defect Generation", "class": Mod3_Freeze, "instance": None},
            {"name": "3. BVEL Energy Landscape Setup", "class": Mod5_BVEL, "instance": None},
            {"name": "4. AIMD Dynamics Analysis (MSD/RMSD)", "class": Mod6_AIMD, "instance": None},
            {"name": "5. SpinLab Quantum PDOS Analysis", "class": Mod8_PDOS, "instance": None},
            {"name": "6. Settings & Appearance (Themes & Fonts)", "class": Mod7_Settings, "instance": None}
        ]

        self.pages_l = []
        self.pages_r = []

        # 仅预分配空白的 QWidget 占位符
        for route in self.routes:
            self.module_selector.addItem(route["name"])
            w_l, w_r = QWidget(), QWidget()
            self.left_stack.addWidget(w_l)
            self.right_stack.addWidget(w_r)
            self.pages_l.append(w_l)
            self.pages_r.append(w_r)

        # 绑定路由切换插槽
        self.module_selector.currentIndexChanged.connect(self.switch_module)

        # 全局主题静默加载
        Mod7_Settings.apply_settings("4. Nord (北欧极光冷蓝)", "Arial", 10, show_msg=False, parent_window=self)

        # 触发初始化加载第一个模块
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
    app.setFont(QFont("Arial", 10))
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())