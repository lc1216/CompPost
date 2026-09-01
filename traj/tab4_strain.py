import numpy as np
import os
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton, 
                             QLabel, QFileDialog, QMessageBox, QGroupBox, 
                             QComboBox, QDoubleSpinBox, QTableWidget,
                             QTableWidgetItem, QHeaderView, QLineEdit, QSplitter)
from PyQt6.QtCore import Qt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

try:
    from scipy.spatial import ConvexHull
    HAS_HULL = True
except ImportError:
    HAS_HULL = False

class Tab4_Strain(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.cell = None
        self.elements = None
        self.coords = None
        self.atom_labels = None
        self.poly_data = []

        self.init_ui()

    def init_ui(self):
        lay_tab = QHBoxLayout(self)
        
        panel_left = QWidget()
        panel_left.setFixedWidth(340)
        lay_left = QVBoxLayout(panel_left)
        lay_left.setContentsMargins(0, 10, 10, 0)
        
        gb_setup = QGroupBox("1. Polyhedral Core Setup")
        lay_s = QVBoxLayout(gb_setup)
        lay_s.setSpacing(8)

        lay_s.addWidget(QLabel("Target Center Element (TM/Cation):"))
        self.cb_center = QComboBox()
        self.cb_center.addItem("- Waiting for data -")
        lay_s.addWidget(self.cb_center)

        lay_s.addWidget(QLabel("Coordinating Ligand Element (O/S/F):"))
        self.cb_ligand = QComboBox()
        self.cb_ligand.addItem("- Waiting for data -")
        lay_s.addWidget(self.cb_ligand)

        lay_s.addWidget(QLabel("Coordination Cutoff Radius (Å):"))
        self.spin_cutoff = QDoubleSpinBox()
        self.spin_cutoff.setRange(0.5, 15.0); self.spin_cutoff.setValue(3.2); self.spin_cutoff.setDecimals(2)
        lay_s.addWidget(self.spin_cutoff)

        self.btn_calc = QPushButton("⚡ Compute Volumes & Strains")
        self.btn_calc.setEnabled(False)
        self.btn_calc.setMinimumHeight(45)
        self.btn_calc.setStyleSheet("font-weight: bold;")
        self.btn_calc.clicked.connect(self.calculate_strain)
        lay_s.addWidget(self.btn_calc)
        lay_left.addWidget(gb_setup)

        gb_metrics = QGroupBox("✨ 2. Ensemble Polyhedral Metrics")
        lay_m = QVBoxLayout(gb_metrics)
        self.lbl_metrics = QLabel("Mean Volume <V> : -\nVol. Dispersion : -\nMean Sphericity : -\nEffective ECoN  : -")
        self.lbl_metrics.setStyleSheet("font-family: 'Consolas', monospace; font-weight: bold; color: #4da6ff;")
        lay_m.addWidget(self.lbl_metrics)
        lay_left.addWidget(gb_metrics)
        lay_left.addStretch()

        lay_exp = QHBoxLayout()
        self.edit_exp = QLineEdit("PolyhedralStrainReport.txt")
        self.btn_exp = QPushButton("💾 Export")
        self.btn_exp.clicked.connect(self.export_report)
        lay_exp.addWidget(self.edit_exp, 1); lay_exp.addWidget(self.btn_exp, 1)
        lay_left.addLayout(lay_exp)

        panel_right = QWidget()
        lay_right = QVBoxLayout(panel_right)
        lay_right.setContentsMargins(0, 10, 0, 0)
        
        splitter = QSplitter(Qt.Orientation.Vertical)
        
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Center Atom", "Coord. CN", "Volume (Å³)", "Area (Å²)", "Sphericity (Ψ)"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        splitter.addWidget(self.table)
        
        self.fig = Figure(figsize=(6, 4), dpi=100)
        self.canvas = FigureCanvas(self.fig)
        self.ax = self.fig.add_subplot(111)
        self._style_ax(self.ax, "Polyhedral Volume Distribution Profile", "Volume (Å³)", "Count")
        self.fig.tight_layout()
        splitter.addWidget(self.canvas)
        splitter.setSizes([350, 450])
        
        lay_right.addWidget(splitter)
        lay_tab.addWidget(panel_left)
        lay_tab.addWidget(panel_right)

    def _style_ax(self, ax, title, xlabel, ylabel):
        ax.set_facecolor('#ffffff')
        ax.set_title(title, color='black', fontweight='bold')
        ax.set_xlabel(xlabel, color='black'); ax.set_ylabel(ylabel, color='black')
        ax.grid(True, linestyle='--', alpha=0.5, color='gray')

    def update_data(self, cell, elements, coords, atom_labels):
        self.cell = cell; self.elements = elements; self.coords = coords; self.atom_labels = atom_labels
        unique_elems = list(dict.fromkeys(self.elements))
        self.cb_center.clear(); self.cb_center.addItems(unique_elems)
        self.cb_ligand.clear(); self.cb_ligand.addItems(["All Elements"] + unique_elems)
        self.btn_calc.setEnabled(True)

    def calculate_strain(self):
        if self.coords is None or not HAS_HULL:
            if not HAS_HULL:
                QMessageBox.critical(self, "Error", "Scipy is required to compute Convex Hull volumes.")
            return
            
        c_elem = self.cb_center.currentText()
        l_filter = self.cb_ligand.currentText()
        cutoff = self.spin_cutoff.value()
        
        center_indices = np.where(self.elements == c_elem)[0]
        if len(center_indices) == 0:
            QMessageBox.information(self, "Info", f"No center atoms found for {c_elem}.")
            return

        inv_cell = np.linalg.inv(self.cell)
        self.poly_data = []
        volumes, areas, sphericities = [], [], []

        for c_idx in center_indices:
            c_label = self.atom_labels[c_idx]
            c_pos = self.coords[c_idx]
            c_frac = c_pos @ inv_cell
            
            cluster_pts = []
            for j in range(len(self.elements)):
                if j == c_idx: continue
                if l_filter != "All Elements" and self.elements[j] != l_filter: continue
                
                delta_f = (self.coords[j] @ inv_cell) - c_frac
                delta_f -= np.round(delta_f)
                cart_vec = delta_f @ self.cell
                dist = np.linalg.norm(cart_vec)
                if dist <= cutoff:
                    cluster_pts.append(c_pos + cart_vec)
                    
            cn = len(cluster_pts)
            if cn >= 4:
                try:
                    hull = ConvexHull(cluster_pts)
                    vol = hull.volume
                    area = hull.area
                    # 球形度 (Sphericity: Psi = pi^(1/3) * (6V)^(2/3) / Area)
                    sphericity = (np.pi**(1/3)) * ((6.0 * vol)**(2/3)) / area if area > 1e-4 else 0.0
                    self.poly_data.append((c_label, cn, vol, area, sphericity))
                    volumes.append(vol); areas.append(area); sphericities.append(sphericity)
                except Exception:
                    pass

        # 刷新表格
        self.table.setRowCount(len(self.poly_data))
        for r, (lbl, cn, v, a, s) in enumerate(self.poly_data):
            self.table.setItem(r, 0, QTableWidgetItem(lbl))
            self.table.setItem(r, 1, QTableWidgetItem(str(cn)))
            self.table.setItem(r, 2, QTableWidgetItem(f"{v:.4f}"))
            self.table.setItem(r, 3, QTableWidgetItem(f"{a:.4f}"))
            self.table.setItem(r, 4, QTableWidgetItem(f"{s:.4f}"))
            for c in range(5):
                self.table.item(r, c).setTextAlignment(Qt.AlignmentFlag.AlignCenter)

        # 刷新指标
        if volumes:
            v_mean = np.mean(volumes)
            v_std = np.std(volumes)
            s_mean = np.mean(sphericities)
            self.lbl_metrics.setText(
                f"Mean Volume <V> : {v_mean:.4f} Å³\n"
                f"Vol. Dispersion : ±{v_std:.4f} Å³\n"
                f"Mean Sphericity : {s_mean:.4f}\n"
                f"Analyzed Sites  : {len(volumes)} polyhedra"
            )

        # 绘制体积分布直方图
        self.ax.clear()
        if volumes:
            self._style_ax(self.ax, f"Polyhedral Volume Distribution ({c_elem} Sites)", "Volume (Å³)", "Count")
            self.ax.hist(volumes, bins=15, color='#8b5cf6', edgecolor='black', alpha=0.75, rwidth=0.85)
        self.canvas.draw()

    def export_report(self):
        if not self.poly_data: return
        fname, _ = QFileDialog.getSaveFileName(self, "Save Report", self.edit_exp.text(), "*.txt")
        if fname:
            with open(fname, 'w', encoding='utf-8') as f:
                f.write("=== Polyhedral Volume & Strain Analysis Report ===\n")
                f.write(self.lbl_metrics.text() + "\n\n")
                f.write(f"{'Site':<15}\t{'CN':<6}\t{'Volume(A^3)':<14}\t{'Area(A^2)':<14}\t{'Sphericity':<12}\n")
                f.write("-" * 65 + "\n")
                for lbl, cn, v, a, s in self.poly_data:
                    f.write(f"{lbl:<15}\t{cn:<6}\t{v:<14.5f}\t{a:<14.5f}\t{s:<12.5f}\n")
            QMessageBox.information(self, "Success", "Report saved successfully!")