import numpy as np
import os
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QPushButton, 
                             QLabel, QFileDialog, QMessageBox, QGroupBox, 
                             QComboBox, QDoubleSpinBox, QTableWidget,
                             QTableWidgetItem, QHeaderView, QLineEdit, QSplitter)
from PyQt6.QtCore import Qt
import matplotlib
matplotlib.use('qtagg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from matplotlib.ticker import ScalarFormatter

try:
    from scipy.spatial import ConvexHull
    HAS_HULL = True
except ImportError:
    HAS_HULL = False

COMMON_ANIONS = {'O', 'S', 'Se', 'F', 'Cl', 'Br', 'I', 'N'}

from Trajtools.compute_worker import FunctionWorker


class Tab4_Strain(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.cell, self.elements, self.coords, self.atom_labels = None, None, None, None
        self.poly_data = []
        self._worker = None
        self._strain_context = ("", "")
        self.init_ui()

    def closeEvent(self, event):
        """关闭时终止仍在运行的凸包计算线程。"""
        w = getattr(self, '_worker', None)
        if w is not None and w.isRunning():
            w.requestInterruption()
            w.wait(3000)
            w.deleteLater()
            self._worker = None
        super().closeEvent(event)

    def init_ui(self):
        lay_tab = QHBoxLayout(self)
        panel_left = QWidget(); panel_left.setFixedWidth(380)
        lay_left = QVBoxLayout(panel_left)
        lay_left.setSpacing(8)
        
        gb_setup = QGroupBox("1. Polyhedral Hull Engine Setup")
        grid = QGridLayout(gb_setup)
        grid.setSpacing(6)

        grid.addWidget(QLabel("Center Cation (TM/Alkali):"), 0, 0)
        self.cb_center = QComboBox(); self.cb_center.addItem("- Waiting for data -")
        grid.addWidget(self.cb_center, 0, 1)

        grid.addWidget(QLabel("Coordinating Ligand (O/F/S):"), 1, 0)
        self.cb_ligand = QComboBox(); self.cb_ligand.addItem("- Waiting for data -")
        grid.addWidget(self.cb_ligand, 1, 1)

        grid.addWidget(QLabel("Min Cutoff r_min (Å):"), 2, 0)
        self.spin_rmin = QDoubleSpinBox()
        self.spin_rmin.setRange(0.0, 5.0); self.spin_rmin.setValue(0.5); self.spin_rmin.setSingleStep(0.1)
        grid.addWidget(self.spin_rmin, 2, 1)

        grid.addWidget(QLabel("Max Cutoff r_max (Å):"), 3, 0)
        self.spin_cutoff = QDoubleSpinBox()
        self.spin_cutoff.setRange(0.5, 15.0); self.spin_cutoff.setValue(3.2); self.spin_cutoff.setSingleStep(0.1)
        grid.addWidget(self.spin_cutoff, 3, 1)

        self.btn_calc = QPushButton("⚡ Solve Polyhedral Volumes & Shapes")
        self.btn_calc.setObjectName("btnPrimary")
        self.btn_calc.setFixedHeight(40)
        self.btn_calc.setEnabled(False)
        self.btn_calc.clicked.connect(self.calculate_strain)
        grid.addWidget(self.btn_calc, 4, 0, 1, 2)
        lay_left.addWidget(gb_setup)

        gb_metrics = QGroupBox("2. Ensemble Polyhedral Metrics")
        lay_m = QVBoxLayout(gb_metrics)
        self.lbl_metrics = QLabel(
            "Mean Volume  : -\n"
            "Vol. Dispersion : -\n"
            "Mean Sphericity : -\n"
            "Mean Surface A  : -\n"
            "Analyzed Sites  : -"
        )
        self.lbl_metrics.setStyleSheet("font-family: 'Consolas', monospace; font-weight: bold; color: #4da6ff; font-size: 11px;")
        lay_m.addWidget(self.lbl_metrics)
        lay_left.addWidget(gb_metrics)
        lay_left.addStretch()

        lay_exp = QHBoxLayout()
        self.edit_exp = QLineEdit("Polyhedral_Static_Report.txt")
        self.edit_exp.setMinimumWidth(220)
        self.btn_exp = QPushButton("💾 Export Report")
        self.btn_exp.clicked.connect(self.export_report)
        lay_exp.addWidget(self.edit_exp)
        lay_exp.addWidget(self.btn_exp)
        lay_left.addLayout(lay_exp)

        panel_right = QWidget()
        lay_right = QVBoxLayout(panel_right)
        splitter = QSplitter(Qt.Orientation.Vertical)
        
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Center Atom", "Coord. CN", "Volume (Å³)", "Area (Å²)", "Sphericity (Ψ)"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        splitter.addWidget(self.table)
        
        w_plot = QWidget()
        lay_p = QVBoxLayout(w_plot)
        lay_p.setContentsMargins(0, 0, 0, 0)
        self.fig = Figure(figsize=(6, 4.2), dpi=100)
        self.canvas = FigureCanvas(self.fig)
        self.toolbar = NavigationToolbar(self.canvas, w_plot)
        lay_p.addWidget(self.toolbar)
        lay_p.addWidget(self.canvas)
        splitter.addWidget(w_plot)
        splitter.setSizes([360, 440])
        
        lay_right.addWidget(splitter)
        lay_tab.addWidget(panel_left); lay_tab.addWidget(panel_right)

    def _style_ax(self, ax, title, xlabel, ylabel):
        ax.set_facecolor('#ffffff')
        ax.set_title(title, color='black', fontweight='bold', fontsize=10.5)
        ax.set_xlabel(xlabel, color='black', fontsize=9.5)
        ax.set_ylabel(ylabel, color='black', fontsize=9.5)
        ax.grid(True, linestyle='--', alpha=0.5, color='gray')

    def update_data(self, cell, elements, coords, atom_labels):
        self.cell, self.elements, self.coords, self.atom_labels = cell, elements, coords, atom_labels
        unique_elems = list(dict.fromkeys(self.elements))
        
        cations = [e for e in unique_elems if e not in COMMON_ANIONS]
        anions = [e for e in unique_elems if e in COMMON_ANIONS]
        if not cations: cations = unique_elems
        if not anions: anions = unique_elems

        self.cb_center.clear()
        self.cb_center.addItems(cations)
        
        self.cb_ligand.clear()
        self.cb_ligand.addItems(anions + ["All Elements"])
        
        # 默认自动选中阴离子（如 O）
        if "O" in anions:
            self.cb_ligand.setCurrentText("O")
        elif "S" in anions:
            self.cb_ligand.setCurrentText("S")
            
        self.btn_calc.setEnabled(True)

    def calculate_strain(self):
        if self.coords is None or not HAS_HULL:
            if not HAS_HULL: QMessageBox.critical(self, "Error", "Scipy is required to solve Convex Hull volumes.")
            return

        c_elem = self.cb_center.currentText()
        l_filter = self.cb_ligand.currentText()
        r_min = self.spin_rmin.value()
        r_max = self.spin_cutoff.value()

        center_indices = np.where(self.elements == c_elem)[0]
        if len(center_indices) == 0: return

        # 快照参数后交给后台线程：工作线程不得读取任何 Qt 控件
        coords, elements, cell = self.coords, self.elements, self.cell
        atom_labels = self.atom_labels
        self._strain_context = (c_elem, l_filter)

        self.btn_calc.setEnabled(False)
        self.btn_calc.setText("⏳ Solving Polyhedral Shape ...")
        self._worker = FunctionWorker(
            lambda: self._compute_strain(coords, elements, cell, atom_labels,
                                         center_indices, l_filter, r_min, r_max),
            parent=self,
        )
        self._worker.result.connect(self._on_strain_computed)
        self._worker.error.connect(self._on_strain_error)
        self._worker.start()

    @staticmethod
    def _compute_strain(coords, elements, cell, atom_labels, center_indices, l_filter, r_min, r_max):
        """纯计算：逐中心原子构建凸包，求体积、表面积与球形度。不访问 Qt 控件。"""
        inv_cell = np.linalg.inv(cell)
        poly_data = []

        for c_idx in center_indices:
            c_label = atom_labels[c_idx]
            c_pos = coords[c_idx]
            c_frac = c_pos @ inv_cell

            cluster_pts = []
            for j in range(len(elements)):
                if j == c_idx: continue
                if l_filter != "All Elements" and elements[j] != l_filter: continue

                delta_f = (coords[j] @ inv_cell) - c_frac
                delta_f -= np.round(delta_f)
                cart_vec = delta_f @ cell
                dist = np.linalg.norm(cart_vec)
                if r_min <= dist <= r_max:
                    cluster_pts.append(c_pos + cart_vec)

            cn = len(cluster_pts)
            if cn >= 4:
                try:
                    hull = ConvexHull(cluster_pts)
                    vol = hull.volume
                    area = hull.area
                    # 球形度 (Sphericity)
                    sphericity = (np.pi**(1/3)) * ((6.0 * vol)**(2/3)) / area if area > 1e-4 else 0.0
                    poly_data.append((c_label, cn, vol, area, sphericity))
                except Exception:
                    pass

        return {"poly_data": poly_data}

    def _reset_strain_button(self):
        self.btn_calc.setEnabled(True)
        self.btn_calc.setText("⚡ Solve Polyhedral Volumes & Shapes")

    def _on_strain_error(self, msg):
        self._reset_strain_button()
        QMessageBox.critical(self, "Polyhedral Error", msg)

    def _on_strain_computed(self, payload):
        self._reset_strain_button()
        self.poly_data = payload["poly_data"] if payload else []
        c_elem, l_filter = self._strain_context

        volumes = [p[2] for p in self.poly_data]
        areas = [p[3] for p in self.poly_data]
        sphericities = [p[4] for p in self.poly_data]

        self.table.setRowCount(len(self.poly_data))
        for r, (lbl, cn, v, a, s) in enumerate(self.poly_data):
            self.table.setItem(r, 0, QTableWidgetItem(lbl))
            self.table.setItem(r, 1, QTableWidgetItem(str(cn)))
            self.table.setItem(r, 2, QTableWidgetItem(f"{v:.4f}"))
            self.table.setItem(r, 3, QTableWidgetItem(f"{a:.4f}"))
            self.table.setItem(r, 4, QTableWidgetItem(f"{s:.4f}"))
            for c in range(5): self.table.item(r, c).setTextAlignment(Qt.AlignmentFlag.AlignCenter)

        self.fig.clf()
        ax = self.fig.add_subplot(111)

        if volumes:
            v_arr = np.array(volumes)
            v_mean = np.mean(v_arr)
            v_std = np.std(v_arr)
            s_mean = np.mean(sphericities)
            a_mean = np.mean(areas)

            self.lbl_metrics.setText(
                f"Mean Volume  : {v_mean:.4f} Å³\n"
                f"Vol. Dispersion : ±{v_std:.4f} Å³\n"
                f"Mean Sphericity : {s_mean:.4f}\n"
                f"Mean Surface A  : {a_mean:.4f} Å²\n"
                f"Analyzed Sites  : {len(volumes)} polyhedra"
            )

            self._style_ax(ax, f"Polyhedral Volume Distribution ({c_elem} Sites | Ligand: {l_filter})", "Volume (Å³)", "Frequency Count")

            # 核心防假死与消除科学计数法伪影逻辑：
            # 如果极差极小（对称晶格同态原子），主动扩展 X 轴边界，让它以常规浮点数展示出明确的单峰
            v_span = np.max(v_arr) - np.min(v_arr)
            if v_span < 0.05:
                margin = max(0.2, v_mean * 0.05)
                bins = np.linspace(v_mean - margin, v_mean + margin, 15)
                ax.hist(v_arr, bins=bins, color='#8b5cf6', edgecolor='black', alpha=0.75, rwidth=0.85)
                ax.set_xlim(v_mean - margin, v_mean + margin)
            else:
                ax.hist(v_arr, bins=15, color='#8b5cf6', edgecolor='black', alpha=0.75, rwidth=0.85)

            # 绘制均值参考线
            ax.axvline(v_mean, color='#dc2626', ls='--', lw=1.8, label=f'Mean: {v_mean:.3f} Å³')
            ax.legend(loc='upper right', fontsize=8.5)

            # 彻底关闭 X 轴与 Y 轴的浮点科学计数法偏移
            ax.xaxis.set_major_formatter(ScalarFormatter(useOffset=False))
            ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))

        self.fig.tight_layout()
        self.canvas.draw()
        QMessageBox.information(self, "Success", f"Polyhedral shape solved for {len(self.poly_data)} sites!")

    def export_report(self):
        if not self.poly_data: return
        fname, _ = QFileDialog.getSaveFileName(self, "Save Report", self.edit_exp.text(), "*.txt")
        if fname:
            with open(fname, 'w', encoding='utf-8') as f:
                f.write("=== Static Polyhedral Volume & Shape Analysis ===\n")
                f.write(self.lbl_metrics.text() + "\n\n")
                f.write(f"{'Site':<15}\t{'CN':<6}\t{'Volume(A^3)':<14}\t{'Area(A^2)':<14}\t{'Sphericity':<12}\n")
                f.write("-" * 65 + "\n")
                for lbl, cn, v, a, s in self.poly_data:
                    f.write(f"{lbl:<15}\t{cn:<6}\t{v:<14.5f}\t{a:<14.5f}\t{s:<12.5f}\n")
            QMessageBox.information(self, "Success", "Polyhedral shape report exported successfully!")