import numpy as np
import os
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QPushButton, 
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
        self.cell, self.elements, self.coords, self.atom_labels = None, None, None, None
        self.poly_data = []
        self.init_ui()

    def init_ui(self):
        lay_tab = QHBoxLayout(self)
        panel_left = QWidget(); panel_left.setFixedWidth(360)
        lay_left = QVBoxLayout(panel_left)
        lay_left.setSpacing(10)
        
        gb_setup = QGroupBox("1. Polyhedral Hull Engine Setup")
        grid = QGridLayout(gb_setup)
        grid.setSpacing(8)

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
        self.btn_calc.setFixedHeight(42)
        self.btn_calc.setEnabled(False)
        self.btn_calc.clicked.connect(self.calculate_strain)
        grid.addWidget(self.btn_calc, 4, 0, 1, 2)
        lay_left.addWidget(gb_setup)

        gb_metrics = QGroupBox("2. Ensemble Polyhedral Metrics")
        lay_m = QVBoxLayout(gb_metrics)
        self.lbl_metrics = QLabel(
            "Mean Volume <V> : -\n"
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
        self.btn_exp = QPushButton("💾 Export Report")
        self.btn_exp.clicked.connect(self.export_report)
        lay_exp.addWidget(self.edit_exp, 1); lay_exp.addWidget(self.btn_exp, 1)
        lay_left.addLayout(lay_exp)

        panel_right = QWidget()
        lay_right = QVBoxLayout(panel_right)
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
        splitter.addWidget(self.canvas)
        splitter.setSizes([380, 420])
        
        lay_right.addWidget(splitter)
        lay_tab.addWidget(panel_left); lay_tab.addWidget(panel_right)

    def _style_ax(self, ax, title, xlabel, ylabel):
        ax.set_facecolor('#ffffff')
        ax.set_title(title, color='black', fontweight='bold')
        ax.set_xlabel(xlabel, color='black'); ax.set_ylabel(ylabel, color='black')
        ax.grid(True, linestyle='--', alpha=0.5, color='gray')

    def update_data(self, cell, elements, coords, atom_labels):
        self.cell, self.elements, self.coords, self.atom_labels = cell, elements, coords, atom_labels
        unique_elems = list(dict.fromkeys(self.elements))
        self.cb_center.clear(); self.cb_center.addItems(unique_elems)
        self.cb_ligand.clear(); self.cb_ligand.addItems(["All Elements"] + unique_elems)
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
                    self.poly_data.append((c_label, cn, vol, area, sphericity))
                    volumes.append(vol); areas.append(area); sphericities.append(sphericity)
                except Exception: pass

        self.table.setRowCount(len(self.poly_data))
        for r, (lbl, cn, v, a, s) in enumerate(self.poly_data):
            self.table.setItem(r, 0, QTableWidgetItem(lbl))
            self.table.setItem(r, 1, QTableWidgetItem(str(cn)))
            self.table.setItem(r, 2, QTableWidgetItem(f"{v:.4f}"))
            self.table.setItem(r, 3, QTableWidgetItem(f"{a:.4f}"))
            self.table.setItem(r, 4, QTableWidgetItem(f"{s:.4f}"))
            for c in range(5): self.table.item(r, c).setTextAlignment(Qt.AlignmentFlag.AlignCenter)

        if volumes:
            v_mean = np.mean(volumes)
            v_std = np.std(volumes)
            s_mean = np.mean(sphericities)
            a_mean = np.mean(areas)
            self.lbl_metrics.setText(
                f"Mean Volume <V> : {v_mean:.4f} Å³\n"
                f"Vol. Dispersion : ±{v_std:.4f} Å³\n"
                f"Mean Sphericity : {s_mean:.4f}\n"
                f"Mean Surface A  : {a_mean:.4f} Å²\n"
                f"Analyzed Sites  : {len(volumes)} polyhedra"
            )

        self.ax.clear()
        if volumes:
            self._style_ax(self.ax, f"Polyhedral Volume Distribution ({c_elem} Sites)", "Volume (Å³)", "Count")
            self.ax.hist(volumes, bins=15, color='#8b5cf6', edgecolor='black', alpha=0.75, rwidth=0.85)
        self.fig.tight_layout()
        self.canvas.draw()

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