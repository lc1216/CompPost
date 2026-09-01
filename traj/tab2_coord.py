import numpy as np
import os
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton, 
                             QLabel, QFileDialog, QMessageBox, QGroupBox, 
                             QComboBox, QDoubleSpinBox, QTableWidget,
                             QTableWidgetItem, QHeaderView, QLineEdit, QSplitter, QTabWidget)
from PyQt6.QtCore import Qt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

try:
    from scipy.stats import gaussian_kde
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

class Tab2_Coord(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.cell = None
        self.elements = None
        self.coords = None
        self.atom_labels = None
        
        self.last_bond_lengths = []
        self.last_bond_angles = []

        self.init_ui()

    def init_ui(self):
        lay_tab = QHBoxLayout(self)
        
        panel_left = QWidget()
        panel_left.setFixedWidth(340)
        lay_left = QVBoxLayout(panel_left)
        lay_left.setContentsMargins(0, 10, 10, 0)
        
        gb_struct = QGroupBox("1. Structure Matrix Setup")
        lay_struct = QVBoxLayout(gb_struct)
        lay_struct.setSpacing(8)

        lay_struct.addWidget(QLabel("Center Mode (Group A):"))
        self.cb_coord_mode = QComboBox()
        self.cb_coord_mode.addItems(["Single Atom Selection", "Single Element Type", "Multiple Elements (Comma Separated)"])
        self.cb_coord_mode.currentIndexChanged.connect(self._toggle_coord_inputs)
        lay_struct.addWidget(self.cb_coord_mode)

        self.lbl_coord_spec = QLabel("Choose Center Target:")
        self.cb_coord_spec = QComboBox()
        self.cb_coord_spec.addItem("- Waiting for data -")
        
        self.lbl_coord_multi = QLabel("Enter Elements (e.g. Na, O, V):")
        self.edit_coord_multi = QLineEdit()
        self.edit_coord_multi.setPlaceholderText("Na, O, V")
        
        lay_struct.addWidget(self.lbl_coord_spec)
        lay_struct.addWidget(self.cb_coord_spec)
        lay_struct.addWidget(self.lbl_coord_multi)
        lay_struct.addWidget(self.edit_coord_multi)
        self.lbl_coord_multi.hide()
        self.edit_coord_multi.hide()

        lay_struct.addWidget(QLabel("Target Ligand (Group B):"))
        self.cb_coord_ligand = QComboBox()
        self.cb_coord_ligand.addItem("- Waiting for data -")
        lay_struct.addWidget(self.cb_coord_ligand)

        lay_struct.addWidget(QLabel("Bonding Cutoff Radius (Å):"))
        self.spin_coord_cutoff = QDoubleSpinBox()
        self.spin_coord_cutoff.setRange(0.5, 20.0)
        self.spin_coord_cutoff.setValue(3.5)
        self.spin_coord_cutoff.setDecimals(2)
        lay_struct.addWidget(self.spin_coord_cutoff)

        self.btn_calc_coord = QPushButton("⚡ Run Structural Analysis")
        self.btn_calc_coord.setEnabled(False)
        self.btn_calc_coord.setMinimumHeight(45)
        self.btn_calc_coord.setStyleSheet("font-weight: bold;")
        self.btn_calc_coord.clicked.connect(self.calculate_coordination)
        lay_struct.addWidget(self.btn_calc_coord)
        lay_left.addWidget(gb_struct)

        # 🌟 多面体畸变指标定量展示面板
        gb_distortion = QGroupBox("✨ 2. Distortion Metrics")
        lay_distortion = QVBoxLayout(gb_distortion)
        self.lbl_dist_info = QLabel("Baur Distortion (D)  : -\nRobinson Var (σ²)    : -\nMean Bond Length (Å) : -")
        self.lbl_dist_info.setStyleSheet("font-family: 'Consolas', monospace; font-weight: bold; color: #4da6ff;")
        lay_distortion.addWidget(self.lbl_dist_info)
        lay_left.addWidget(gb_distortion)
        
        gb_vis = QGroupBox("3. Advanced Visual Plotting")
        lay_vis = QVBoxLayout(gb_vis)
        lay_vis.setSpacing(8)

        lay_vis.addWidget(QLabel("Plot Target Matrix:"))
        self.cb_plot_target = QComboBox()
        self.cb_plot_target.addItems(["Coordination Bond Lengths (M-L)", "Coordination Angles (L1-M-L2)"])
        self.cb_plot_target.currentIndexChanged.connect(self._update_default_bin_width)
        self.cb_plot_target.currentIndexChanged.connect(self.refresh_coord_plot)
        lay_vis.addWidget(self.cb_plot_target)

        lay_vis.addWidget(QLabel("Visual Chart Type:"))
        self.cb_plot_type = QComboBox()
        self.cb_plot_type.addItems(["Scatter Plot (Index vs Value)", "Distribution Histogram (Value Matrix)"])
        self.cb_plot_type.currentIndexChanged.connect(self.refresh_coord_plot)
        lay_vis.addWidget(self.cb_plot_type)

        self.lbl_bin_width = QLabel("Histogram Bin Width:")
        self.spin_bin_width = QDoubleSpinBox()
        self.spin_bin_width.setRange(0.01, 90.0)
        self.spin_bin_width.setValue(0.1)
        self.spin_bin_width.setDecimals(2)
        self.spin_bin_width.valueChanged.connect(self.refresh_coord_plot)
        lay_vis.addWidget(self.lbl_bin_width)
        lay_vis.addWidget(self.spin_bin_width)
        
        self.lbl_bin_width.hide()
        self.spin_bin_width.hide()
        lay_left.addWidget(gb_vis)
        
        lay_left.addStretch()

        lay_export = QHBoxLayout()
        self.edit_exp3 = QLineEdit("CoordinationReport.txt")
        self.btn_exp3 = QPushButton("💾 Export")
        self.btn_exp3.setMinimumHeight(40)
        self.btn_exp3.setStyleSheet("font-weight: bold; padding: 8px;")
        self.btn_exp3.clicked.connect(self.export_coordination)
        lay_export.addWidget(self.edit_exp3, 1)
        lay_export.addWidget(self.btn_exp3, 1)
        lay_left.addLayout(lay_export)

        panel_right = QWidget()
        lay_right = QVBoxLayout(panel_right)
        lay_right.setContentsMargins(0, 10, 0, 0)
        
        splitter = QSplitter(Qt.Orientation.Vertical)
        
        self.right_tabs = QTabWidget()
        self.table_lengths = QTableWidget(0, 3)
        self.table_lengths.setHorizontalHeaderLabels(["Center Atom (M)", "Coordinated Ligand (L)", "Bond Length (Å)"])
        self.table_lengths.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table_lengths.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        
        self.table_angles = QTableWidget(0, 3)
        self.table_angles.setHorizontalHeaderLabels(["Center Atom (M)", "Ligand Pair (L1 - M - L2)", "Bond Angle (°)"])
        self.table_angles.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table_angles.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        
        self.right_tabs.addTab(self.table_lengths, "🔗 Bond Length Matrix")
        self.right_tabs.addTab(self.table_angles, "📐 Bond Angle Matrix")
        
        splitter.addWidget(self.right_tabs)
        
        self.fig3 = Figure(figsize=(6, 4), dpi=100)
        self.fig3.patch.set_facecolor('#ffffff')
        self.canvas3 = FigureCanvas(self.fig3)
        self.ax3 = self.fig3.add_subplot(111)
        self._style_ax(self.ax3, "Real-time Property Visualization", "Index", "Value")
        self.fig3.tight_layout()
        
        splitter.addWidget(self.canvas3)
        splitter.setSizes([350, 500])
        
        lay_right.addWidget(splitter)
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
        self.cb_coord_ligand.clear()
        self.cb_coord_ligand.addItems(["All Elements"] + unique_elems)
        self._toggle_coord_inputs(self.cb_coord_mode.currentIndex())
        self.btn_calc_coord.setEnabled(True)

    def _toggle_coord_inputs(self, index):
        if index == 0: 
            self.lbl_coord_spec.show(); self.cb_coord_spec.show()
            self.lbl_coord_multi.hide(); self.edit_coord_multi.hide()
            self.cb_coord_spec.clear(); self.cb_coord_spec.addItems(self.atom_labels if self.atom_labels else [])
        elif index == 1: 
            self.lbl_coord_spec.show(); self.cb_coord_spec.show()
            self.lbl_coord_multi.hide(); self.edit_coord_multi.hide()
            unique_elems = list(dict.fromkeys(self.elements)) if self.elements is not None else []
            self.cb_coord_spec.clear(); self.cb_coord_spec.addItems(unique_elems)
        else: 
            self.lbl_coord_spec.hide(); self.cb_coord_spec.hide()
            self.lbl_coord_multi.show(); self.edit_coord_multi.show()

    def _update_default_bin_width(self, index):
        try: self.spin_bin_width.valueChanged.disconnect(self.refresh_coord_plot)
        except TypeError: pass
        
        if index == 0: 
            self.spin_bin_width.setRange(0.01, 5.0)
            self.spin_bin_width.setSingleStep(0.02)
            self.spin_bin_width.setValue(0.10)
        else: 
            self.spin_bin_width.setRange(0.1, 45.0)
            self.spin_bin_width.setSingleStep(1.0)
            self.spin_bin_width.setValue(5.0)
            
        self.spin_bin_width.valueChanged.connect(self.refresh_coord_plot)

    def calculate_coordination(self):
        if self.coords is None: return
        
        mode = self.cb_coord_mode.currentIndex()
        ligand_filter = self.cb_coord_ligand.currentText()
        cutoff = self.spin_coord_cutoff.value()
        
        center_indices = []
        if mode == 0: 
            tgt = self.cb_coord_spec.currentText()
            if tgt in self.atom_labels:
                center_indices.append(self.atom_labels.index(tgt))
        elif mode == 1: 
            tgt = self.cb_coord_spec.currentText()
            center_indices = list(np.where(self.elements == tgt)[0])
        else: 
            text = self.edit_coord_multi.text().replace('，', ',')
            raw_elems = [x.strip().upper() for x in text.split(',') if x.strip()]
            if not raw_elems:
                QMessageBox.warning(self, "Warning", "Please input valid elements separated by commas.")
                return
            for idx, el in enumerate(self.elements):
                if el.upper() in raw_elems:
                    center_indices.append(idx)
                    
        if not center_indices:
            QMessageBox.information(self, "Info", "No center atoms matched the criteria.")
            return

        inv_cell = np.linalg.inv(self.cell)
        bond_lengths_data = []
        bond_angles_data = []
        
        self.last_bond_lengths = []
        self.last_bond_angles = []

        for c_idx in center_indices:
            c_label = self.atom_labels[c_idx]
            c_frac = self.coords[c_idx] @ inv_cell
            
            ligand_indices = []
            for j in range(len(self.elements)):
                if j == c_idx: continue 
                if ligand_filter != "All Elements" and self.elements[j] != ligand_filter:
                    continue
                ligand_indices.append(j)
                
            if not ligand_indices: continue
            
            targets_frac = self.coords[ligand_indices] @ inv_cell
            delta_f = targets_frac - c_frac
            delta_f -= np.round(delta_f) 
            cart_vectors = delta_f @ self.cell
            distances = np.linalg.norm(cart_vectors, axis=1)
            
            shell_mask = distances <= cutoff
            valid_local_idx = np.where(shell_mask)[0]
            
            if len(valid_local_idx) == 0: continue
            
            coordinating_ligands = [] 
            for l_idx in valid_local_idx:
                g_idx = ligand_indices[l_idx]
                dist = distances[l_idx]
                l_label = self.atom_labels[g_idx]
                bond_lengths_data.append((c_label, l_label, dist))
                self.last_bond_lengths.append(dist)
                coordinating_ligands.append((l_label, cart_vectors[l_idx]))
                
            n_ligands = len(coordinating_ligands)
            if n_ligands >= 2:
                for i in range(n_ligands):
                    for j in range(i + 1, n_ligands):
                        lbl1, v1 = coordinating_ligands[i]
                        lbl2, v2 = coordinating_ligands[j]
                        
                        dot_prod = np.dot(v1, v2)
                        norm_v1 = np.linalg.norm(v1)
                        norm_v2 = np.linalg.norm(v2)
                        
                        if norm_v1 > 1e-4 and norm_v2 > 1e-4:
                            cos_theta = dot_prod / (norm_v1 * norm_v2)
                            cos_theta = np.clip(cos_theta, -1.0, 1.0) 
                            angle = np.degrees(np.arccos(cos_theta))
                            bond_angles_data.append((c_label, f"{lbl1} - {c_label} - {lbl2}", angle))
                            self.last_bond_angles.append(angle)

        # ⚡ 多面体畸变指标数学统计求解 (Baur Distortion & Robinson Variance)
        if self.last_bond_lengths:
            b_arr = np.array(self.last_bond_lengths)
            b_mean = np.mean(b_arr)
            baur_d = np.mean(np.abs(b_arr - b_mean)) / b_mean
            
            sigma_sq = 0.0
            if len(self.last_bond_angles) > 1:
                a_arr = np.array(self.last_bond_angles)
                ideal_ang = 90.0 if np.mean(a_arr) < 100.0 else 109.47
                sigma_sq = np.sum((a_arr - ideal_ang)**2) / (len(a_arr) - 1)
                
            self.lbl_dist_info.setText(
                f"Baur Distortion (D)  : {baur_d:.5f}\n"
                f"Robinson Var (σ²)    : {sigma_sq:.2f} deg²\n"
                f"Mean Bond Length (Å) : {b_mean:.4f} Å"
            )

        self.table_lengths.setRowCount(len(bond_lengths_data))
        for r_idx, (m, l, dist) in enumerate(bond_lengths_data):
            self.table_lengths.setItem(r_idx, 0, QTableWidgetItem(m))
            self.table_lengths.setItem(r_idx, 1, QTableWidgetItem(l))
            self.table_lengths.setItem(r_idx, 2, QTableWidgetItem(f"{dist:.4f}"))
            for col in range(3): self.table_lengths.item(r_idx, col).setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            
        self.table_angles.setRowCount(len(bond_angles_data))
        for r_idx, (m, pair_str, ang) in enumerate(bond_angles_data):
            self.table_angles.setItem(r_idx, 0, QTableWidgetItem(m))
            self.table_angles.setItem(r_idx, 1, QTableWidgetItem(pair_str))
            self.table_angles.setItem(r_idx, 2, QTableWidgetItem(f"{ang:.2f}"))
            for col in range(3): self.table_angles.item(r_idx, col).setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            
        self.refresh_coord_plot()

    def refresh_coord_plot(self):
        if not self.last_bond_lengths and not self.last_bond_angles:
            return
            
        target_mode = self.cb_plot_target.currentIndex() 
        plot_type = self.cb_plot_type.currentIndex()     
        bin_width = self.spin_bin_width.value()
        
        self.lbl_bin_width.setVisible(plot_type == 1)
        self.spin_bin_width.setVisible(plot_type == 1)
        
        self.ax3.clear()
        
        if target_mode == 0: 
            vals = np.array(self.last_bond_lengths)
            if len(vals) == 0:
                self._style_ax(self.ax3, "No Valid Bonds Inside Cutoff", "Index", "Distance (Å)")
                self.canvas3.draw(); return
                
            if plot_type == 0: 
                self._style_ax(self.ax3, "Coordination Bond Lengths Scatter Distribution", "Bond Index", "Distance (Å)")
                x = np.arange(1, len(vals) + 1)
                self.ax3.scatter(x, vals, color='#3b82f6', edgecolor='black', s=45, alpha=0.75, zorder=3)
            else: 
                self._style_ax(self.ax3, "Bond Length Matrix Profile Histogram", "Bond Length (Å)", "Ratio (%)")
                weights = np.ones_like(vals) * 100.0 / len(vals)
                b_start = np.floor(np.min(vals) / bin_width) * bin_width
                b_end = np.ceil(np.max(vals) / bin_width) * bin_width + bin_width
                custom_bins = np.arange(b_start, b_end, bin_width)
                if custom_bins[-1] <= np.max(vals): custom_bins = np.append(custom_bins, custom_bins[-1] + bin_width)
                
                counts, bins, _ = self.ax3.hist(vals, bins=custom_bins, weights=weights, color='#3b82f6', alpha=0.6, edgecolor='white', rwidth=0.9, zorder=2)
                
                if len(vals) > 1 and HAS_SCIPY:
                    x_eval = np.linspace(b_start, bins[-1], 200)
                    kde = gaussian_kde(vals)
                    y_eval = kde(x_eval) * 100.0 * bin_width
                    self.ax3.plot(x_eval, y_eval, color='#1d4ed8', linewidth=2.5, zorder=3)
                self.ax3.set_xlim(b_start - 0.05, bins[-1] + 0.05)
                
        else: 
            vals = np.array(self.last_bond_angles)
            if len(vals) == 0:
                self._style_ax(self.ax3, "No Valid Angles inside Polyhedral System", "Index", "Angle (°)")
                self.canvas3.draw(); return
                
            if plot_type == 0: 
                self._style_ax(self.ax3, "Polyhedral Coordinated Angles Scatter Matrix", "Angle Index", "Angle (°)")
                x = np.arange(1, len(vals) + 1)
                self.ax3.scatter(x, vals, color='#e67e22', edgecolor='black', s=45, alpha=0.75, zorder=3)
            else: 
                self._style_ax(self.ax3, "Coordinated Angle Distribution Profile Histogram", "Bond Angle (°)", "Ratio (%)")
                weights = np.ones_like(vals) * 100.0 / len(vals)
                b_start = np.floor(np.min(vals) / bin_width) * bin_width
                b_end = np.ceil(np.max(vals) / bin_width) * bin_width + bin_width
                custom_bins = np.arange(b_start, b_end, bin_width)
                if custom_bins[-1] <= np.max(vals): custom_bins = np.append(custom_bins, custom_bins[-1] + bin_width)
                
                counts, bins, _ = self.ax3.hist(vals, bins=custom_bins, weights=weights, color='#e67e22', alpha=0.6, edgecolor='white', rwidth=0.9, zorder=2)
                
                if len(vals) > 1 and HAS_SCIPY:
                    x_eval = np.linspace(b_start, bins[-1], 200)
                    kde = gaussian_kde(vals)
                    y_eval = kde(x_eval) * 100.0 * bin_width
                    self.ax3.plot(x_eval, y_eval, color='#d35400', linewidth=2.5, zorder=3)
                self.ax3.set_xlim(b_start - 1.0, bins[-1] + 1.0)
                
        self.canvas3.draw()

    def export_coordination(self):
        if self.table_lengths.rowCount() == 0 and self.table_angles.rowCount() == 0:
            QMessageBox.warning(self, "Warning", "No analyzed data to export.")
            return
            
        fname, _ = QFileDialog.getSaveFileName(self, "Save Coordination Report", self.edit_exp3.text(), "*.txt")
        if not fname: return
        
        with open(fname, 'w', encoding='utf-8') as f:
            f.write("=========================================================\n")
            f.write("      Coordination Polyhedral Analysis Report\n")
            f.write(f"      Center Mode Index: {self.cb_coord_mode.currentText()}\n")
            f.write(f"      Target Ligand: {self.cb_coord_ligand.currentText()}\n")
            f.write(f"      Cutoff Radius: {self.spin_coord_cutoff.value():.2f} A\n")
            f.write(f"      {self.lbl_dist_info.text().replace(chr(10), ' | ')}\n")
            f.write("=========================================================\n\n")
            
            f.write("[Section 1: Coordination Bond Lengths (M-L)]\n")
            f.write(f"{'Center (M)':<15} | {'Ligand (L)':<15} | {'Distance (A)':<12}\n")
            f.write("-" * 50 + "\n")
            for r in range(self.table_lengths.rowCount()):
                f.write(f"{self.table_lengths.item(r,0).text():<15} | {self.table_lengths.item(r,1).text():<15} | {self.table_lengths.item(r,2).text():<12}\n")
                
            f.write("\n\n[Section 2: Coordinated Angle Matrix (L1-M-L2)]\n")
            f.write(f"{'Center (M)':<15} | {'Ligand Pair (L1-M-L2)':<30} | {'Angle (deg)':<12}\n")
            f.write("-" * 65 + "\n")
            for r in range(self.table_angles.rowCount()):
                f.write(f"{self.table_angles.item(r,0).text():<15} | {self.table_angles.item(r,1).text():<30} | {self.table_angles.item(r,2).text():<12}\n")
                
        QMessageBox.information(self, "Success", f"Report saved successfully to {os.path.basename(fname)}!")