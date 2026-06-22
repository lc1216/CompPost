import numpy as np
import os
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton, 
                             QLabel, QFileDialog, QMessageBox, QGroupBox, 
                             QComboBox, QDoubleSpinBox, QTableWidget,
                             QTableWidgetItem, QHeaderView, QLineEdit)
from PyQt6.QtCore import Qt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

class Tab1_RDF(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.cell = None
        self.elements = None
        self.coords = None
        self.atom_labels = None
        
        self.init_ui()

    def init_ui(self):
        lay_tab = QHBoxLayout(self)
        panel_left = QWidget()
        panel_left.setFixedWidth(320)
        lay_left = QVBoxLayout(panel_left)
        lay_left.setContentsMargins(0, 10, 10, 0)
        
        gb_settings = QGroupBox("Analysis Settings")
        lay_settings = QVBoxLayout(gb_settings)
        lay_settings.setSpacing(12)

        lay_settings.addWidget(QLabel("1. Select Center Atom:"))
        self.cb_center = QComboBox()
        self.cb_center.addItem("- Waiting for data -")
        lay_settings.addWidget(self.cb_center)

        lay_settings.addWidget(QLabel("2. Select Target Element:"))
        self.cb_ligand = QComboBox()
        self.cb_ligand.addItem("- Waiting for data -")
        lay_settings.addWidget(self.cb_ligand)

        lay_settings.addWidget(QLabel("3. Max Cutoff Distance (Å):"))
        self.spin_cutoff1 = QDoubleSpinBox()
        self.spin_cutoff1.setRange(0.1, 20.0)
        self.spin_cutoff1.setValue(6.0)
        self.spin_cutoff1.setDecimals(2)
        lay_settings.addWidget(self.spin_cutoff1)

        self.btn_calc1 = QPushButton("⚡ Calculate Stats")
        self.btn_calc1.setEnabled(False)
        self.btn_calc1.setMinimumHeight(60)
        self.btn_calc1.setStyleSheet("font-weight: bold; padding: 10px;")
        self.btn_calc1.clicked.connect(self.calculate_single)
        lay_settings.addWidget(self.btn_calc1)  
        lay_left.addWidget(gb_settings)          
        lay_left.addStretch()

        lay_export = QHBoxLayout()
        self.edit_exp1 = QLineEdit("SingleStats.txt")
        self.btn_exp1 = QPushButton("💾 Export TXT")
        self.btn_exp1.setMinimumHeight(40)
        self.btn_exp1.setStyleSheet("font-weight: bold; padding: 8px;")
        self.btn_exp1.clicked.connect(self.export_single)
        lay_export.addWidget(self.edit_exp1, 1)
        lay_export.addWidget(self.btn_exp1, 1)
        lay_left.addLayout(lay_export)

        panel_right = QWidget()
        lay_right = QVBoxLayout(panel_right)
        lay_right.setContentsMargins(0, 10, 0, 0)

        self.table1 = QTableWidget(0, 3)
        self.table1.setHorizontalHeaderLabels(["Neighbor Shell", "Distance (Å)", "Atom Count"])
        self.table1.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table1.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        lay_right.addWidget(self.table1, 1)

        self.fig1 = Figure(figsize=(5, 3), dpi=100)
        self.fig1.patch.set_facecolor('#ffffff') 
        self.canvas1 = FigureCanvas(self.fig1)
        self.ax1 = self.fig1.add_subplot(111)
        self._style_ax(self.ax1, "Distance Distribution", "Distance (Å)", "Atom Count")
        self.fig1.tight_layout()
        lay_right.addWidget(self.canvas1, 1)

        lay_tab.addWidget(panel_left)
        lay_tab.addWidget(panel_right)

    def _style_ax(self, ax, title, xlabel, ylabel):
        ax.set_facecolor('#ffffff')
        ax.set_title(title, color='black', fontweight='bold')
        ax.set_xlabel(xlabel, color='black')
        ax.set_ylabel(ylabel, color='black')
        ax.tick_params(colors='black')
        ax.grid(True, linestyle='--', alpha=0.5, color='gray')
        for spine in ax.spines.values():
            spine.set_edgecolor('black')

    def update_data(self, cell, elements, coords, atom_labels):
        self.cell = cell
        self.elements = elements
        self.coords = coords
        self.atom_labels = atom_labels
        
        unique_elems = list(dict.fromkeys(self.elements))
        self.cb_center.clear()
        self.cb_center.addItems(self.atom_labels)
        self.cb_ligand.clear()
        self.cb_ligand.addItems(["All Elements"] + unique_elems)
        self.btn_calc1.setEnabled(True)

    def calculate_single(self):
        center_lbl = self.cb_center.currentText()
        target_group = self.cb_ligand.currentText()
        max_dist = self.spin_cutoff1.value()

        if center_lbl not in self.atom_labels: return
        center_idx = self.atom_labels.index(center_lbl)

        if "All" in target_group:
            valid_mask = np.ones(len(self.elements), dtype=bool)
        else:
            valid_mask = (self.elements == target_group)
        valid_mask[center_idx] = False 
        valid_indices = np.where(valid_mask)[0]

        if len(valid_indices) == 0:
            QMessageBox.information(self, "Info", "No target atoms found.")
            return

        inv_cell = np.linalg.inv(self.cell)
        center_frac = self.coords[center_idx] @ inv_cell
        targets_frac = self.coords[valid_indices] @ inv_cell

        delta_f = targets_frac - center_frac
        delta_f -= np.round(delta_f) 
        
        dist_array = np.linalg.norm(delta_f @ self.cell, axis=1)
        valid_dist = dist_array[dist_array <= max_dist]
        
        if len(valid_dist) == 0:
            self.table1.setRowCount(0)
            self.ax1.clear()
            self._style_ax(self.ax1, "No Valid Neighbors", "Distance (Å)", "Atom Count")
            self.canvas1.draw()
            QMessageBox.information(self, "Info", "No neighbors found within the specified cutoff.")
            return

        tol = 0.05
        grouped = np.round(valid_dist / tol) * tol
        u_dist, idx = np.unique(grouped, return_inverse=True)
        counts = np.bincount(idx)
        
        exact_dist = np.array([np.mean(valid_dist[idx == i]) for i in range(len(u_dist))])

        self.table1.setRowCount(len(exact_dist))
        for i in range(len(exact_dist)):
            self.table1.setItem(i, 0, QTableWidgetItem(f"Shell {i+1}"))
            self.table1.setItem(i, 1, QTableWidgetItem(f"{exact_dist[i]:.3f}"))
            self.table1.setItem(i, 2, QTableWidgetItem(str(counts[i])))
            for c in range(3): self.table1.item(i, c).setTextAlignment(Qt.AlignmentFlag.AlignCenter)

        self.ax1.clear()
        self._style_ax(self.ax1, f"Distance Distribution: [{center_lbl}] to [{target_group}]", "Distance (Å)", "Atom Count")
        self.ax1.plot(exact_dist, counts, '-o', linewidth=1.5, markersize=6, color='#3b82f6', markerfacecolor='#3b82f6')
        self.canvas1.draw()

    def export_single(self):
        if self.table1.rowCount() == 0: return
        fname, _ = QFileDialog.getSaveFileName(self, "Save Stats", self.edit_exp1.text(), "*.txt")
        if not fname: return
        with open(fname, 'w', encoding='utf-8') as f:
            f.write(f"Center Atom: {self.cb_center.currentText()} | Target: {self.cb_ligand.currentText()} | Cutoff: {self.spin_cutoff1.value():.2f} A\n")
            f.write("-" * 50 + "\n")
            f.write(f"{'Shell':<15} | {'Distance (A)':<15} | {'Count':<10}\n")
            f.write("-" * 50 + "\n")
            for r in range(self.table1.rowCount()):
                f.write(f"{self.table1.item(r,0).text():<15} | {self.table1.item(r,1).text():<15} | {self.table1.item(r,2).text():<10}\n")
        QMessageBox.information(self, "Success", "Export successful!")