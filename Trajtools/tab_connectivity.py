import os
import numpy as np
from collections import defaultdict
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
from Trajtools.compute_worker import FunctionWorker

COMMON_ANIONS = {'O', 'S', 'Se', 'F', 'Cl', 'Br', 'I', 'N'}

class Tab_Connectivity(QWidget):
    """
    Polyhedral Framework Connectivity Engine: Corner-Sharing, Edge-Sharing & Face-Sharing
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.cell, self.elements, self.coords, self.atom_labels = None, None, None, None
        self.connectivity_records = []
        self._worker = None
        self.init_ui()

    def closeEvent(self, event):
        """关闭时终止仍在运行的 Connectivity 计算线程。"""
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

        gb_setup = QGroupBox("1. Polyhedral Connectivity Engine")
        grid = QGridLayout(gb_setup)
        grid.setSpacing(6)

        grid.addWidget(QLabel("Cation Center 1 (e.g. V/Fe):"), 0, 0)
        self.cb_center1 = QComboBox(); self.cb_center1.addItem("- Waiting -")
        grid.addWidget(self.cb_center1, 0, 1)

        grid.addWidget(QLabel("Cation Center 2 (e.g. P/V):"), 1, 0)
        self.cb_center2 = QComboBox(); self.cb_center2.addItem("- Waiting -")
        grid.addWidget(self.cb_center2, 1, 1)

        grid.addWidget(QLabel("Bridging Ligand (e.g. O):"), 2, 0)
        self.cb_anion = QComboBox(); self.cb_anion.addItem("- Waiting -")
        grid.addWidget(self.cb_anion, 2, 1)

        grid.addWidget(QLabel("Polyhedron Bond Cutoff (Å):"), 3, 0)
        self.spin_cutoff = QDoubleSpinBox()
        self.spin_cutoff.setRange(1.0, 10.0); self.spin_cutoff.setValue(2.8); self.spin_cutoff.setSingleStep(0.1)
        grid.addWidget(self.spin_cutoff, 3, 1)

        self.btn_calc = QPushButton("⚡ Extract Framework Connectivity Network")
        self.btn_calc.setObjectName("btnPrimary")
        self.btn_calc.setFixedHeight(40)
        self.btn_calc.setEnabled(False)
        self.btn_calc.clicked.connect(self.calculate_connectivity)
        grid.addWidget(self.btn_calc, 4, 0, 1, 2)
        lay_left.addWidget(gb_setup)

        gb_metrics = QGroupBox("2. Connectivity Distribution Statistics")
        lay_m = QVBoxLayout(gb_metrics)
        self.lbl_metrics = QLabel(
            "Corner-Sharing (CS) : -\n"
            "Edge-Sharing   (ES) : -\n"
            "Face-Sharing   (FS) : -\n"
            "Total Linked Pairs  : -\n"
            "Mean Cation Dist dMM: -"
        )
        self.lbl_metrics.setStyleSheet("font-family: 'Consolas', monospace; font-weight: bold; color: #4da6ff; font-size: 11px;")
        lay_m.addWidget(self.lbl_metrics)
        lay_left.addWidget(gb_metrics)
        lay_left.addStretch()

        lay_exp = QHBoxLayout()
        self.edit_exp = QLineEdit("Polyhedral_Connectivity_Network.txt")
        self.edit_exp.setMinimumWidth(220)
        self.btn_exp = QPushButton("💾 Export Report")
        self.btn_exp.clicked.connect(self.export_report)
        lay_exp.addWidget(self.edit_exp)
        lay_exp.addWidget(self.btn_exp)
        lay_left.addLayout(lay_exp)

        # 右侧表格与图表
        panel_right = QWidget()
        lay_right = QVBoxLayout(panel_right)
        splitter = QSplitter(Qt.Orientation.Vertical)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Center 1", "Center 2", "Connection Type", "Shared Anion Count", "Shared Anions", "Center-Center Dist (Å)"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        splitter.addWidget(self.table)

        w_plot = QWidget()
        lay_plot = QVBoxLayout(w_plot)
        lay_plot.setContentsMargins(0, 0, 0, 0)
        
        self.fig = Figure(figsize=(6, 4.2), dpi=100)
        self.canvas = FigureCanvas(self.fig)
        self.toolbar = NavigationToolbar(self.canvas, w_plot)
        lay_plot.addWidget(self.toolbar)
        lay_plot.addWidget(self.canvas)
        splitter.addWidget(w_plot)
        splitter.setSizes([360, 440])

        lay_right.addWidget(splitter)
        lay_tab.addWidget(panel_left); lay_tab.addWidget(panel_right)

    def update_data(self, cell, elements, coords, atom_labels):
        self.cell, self.elements, self.coords, self.atom_labels = cell, elements, coords, atom_labels
        unique_elems = list(dict.fromkeys(self.elements))
        
        anions = [e for e in unique_elems if e in COMMON_ANIONS]
        cations = [e for e in unique_elems if e not in COMMON_ANIONS]
        if not cations: cations = unique_elems
        if not anions: anions = unique_elems

        self.cb_center1.clear(); self.cb_center1.addItems(cations)
        self.cb_center2.clear(); self.cb_center2.addItems(["Same as Center 1"] + cations)
        self.cb_anion.clear(); self.cb_anion.addItems(anions)
        
        for preferred in ['V', 'Fe', 'Ti', 'Mn', 'Co', 'Ni']:
            if preferred in cations:
                self.cb_center1.setCurrentText(preferred)
                break
        if 'P' in cations:
            self.cb_center2.setCurrentText('P')

        self.btn_calc.setEnabled(True)

    def calculate_connectivity(self):
        if self.coords is None: return
        el1 = self.cb_center1.currentText()
        el2_choice = self.cb_center2.currentText()
        el2 = el1 if el2_choice == "Same as Center 1" else el2_choice
        anion_filter = self.cb_anion.currentText()
        r_cut = self.spin_cutoff.value()

        # 快照参数后交给后台线程：工作线程不得读取任何 Qt 控件
        coords, elements, cell = self.coords, self.elements, self.cell
        atom_labels = self.atom_labels

        self.btn_calc.setEnabled(False)
        self.btn_calc.setText("⏳ Extracting Connectivity ...")
        self._worker = FunctionWorker(
            lambda: self._compute_connectivity(coords, elements, cell, atom_labels,
                                               el1, el2, anion_filter, r_cut),
            parent=self,
        )
        self._worker.result.connect(self._on_connectivity_computed)
        self._worker.error.connect(self._on_connectivity_error)
        self._worker.start()

    @staticmethod
    def _compute_connectivity(coords, elements, cell, atom_labels, el1, el2, anion_filter, r_cut):
        """纯计算：按共享阴离子数判定顶点/棱/面连接，并统计 d(M-M)。不访问 Qt 控件。"""
        inv_cell = np.linalg.inv(cell)
        indices_1 = np.where(elements == el1)[0]
        indices_2 = np.where(elements == el2)[0]

        cage_dict = {}
        target_centers = sorted(list(set(np.concatenate([indices_1, indices_2]))))

        for c_idx in target_centers:
            c_frac = coords[c_idx] @ inv_cell
            coordinating_anions = []
            for a_idx, a_el in enumerate(elements):
                if a_idx == c_idx: continue
                if a_el != anion_filter: continue
                delta_f = (coords[a_idx] @ inv_cell) - c_frac
                delta_f -= np.round(delta_f)
                dist = np.linalg.norm(delta_f @ cell)
                if dist <= r_cut:
                    coordinating_anions.append(a_idx)
            cage_dict[c_idx] = set(coordinating_anions)

        connectivity_records = []
        counts_type = {"Corner-Sharing (CS)": 0, "Edge-Sharing (ES)": 0, "Face-Sharing (FS)": 0}
        distances_by_type = defaultdict(list)

        for i_pos, idx1 in enumerate(indices_1):
            start_j = (i_pos + 1) if el1 == el2 else 0
            for idx2 in indices_2[start_j:]:
                if idx1 == idx2: continue

                shared_anions = cage_dict[idx1].intersection(cage_dict[idx2])
                n_shared = len(shared_anions)
                if n_shared == 0: continue

                if n_shared == 1:
                    conn_type = "Corner-Sharing (CS)"
                elif n_shared == 2:
                    conn_type = "Edge-Sharing (ES)"
                else:
                    conn_type = "Face-Sharing (FS)"

                counts_type[conn_type] += 1

                delta_f = (coords[idx2] @ inv_cell) - (coords[idx1] @ inv_cell)
                delta_f -= np.round(delta_f)
                d_cc = np.linalg.norm(delta_f @ cell)
                distances_by_type[conn_type].append(d_cc)

                anion_str = ", ".join([atom_labels[a] for a in sorted(list(shared_anions))])
                connectivity_records.append((
                    atom_labels[idx1], atom_labels[idx2], conn_type, n_shared, anion_str, d_cc
                ))

        return {
            "connectivity_records": connectivity_records,
            "counts_type": counts_type,
            "distances_by_type": {k: list(v) for k, v in distances_by_type.items()},
        }

    def _reset_connectivity_button(self):
        self.btn_calc.setEnabled(True)
        self.btn_calc.setText("⚡ Extract Framework Connectivity Network")

    def _on_connectivity_error(self, msg):
        self._reset_connectivity_button()
        QMessageBox.critical(self, "Connectivity Error", msg)

    def _on_connectivity_computed(self, payload):
        self._reset_connectivity_button()
        if not payload:
            return

        self.connectivity_records = payload["connectivity_records"]
        counts_type = payload["counts_type"]
        distances_by_type = defaultdict(list, payload["distances_by_type"])

        el1 = self.cb_center1.currentText()
        el2_choice = self.cb_center2.currentText()
        el2 = el1 if el2_choice == "Same as Center 1" else el2_choice

        self.table.setRowCount(len(self.connectivity_records))
        for r, (c1, c2, ctype, n_s, astr, d) in enumerate(self.connectivity_records):
            self.table.setItem(r, 0, QTableWidgetItem(c1))
            self.table.setItem(r, 1, QTableWidgetItem(c2))
            self.table.setItem(r, 2, QTableWidgetItem(ctype))
            self.table.setItem(r, 3, QTableWidgetItem(str(n_s)))
            self.table.setItem(r, 4, QTableWidgetItem(astr))
            self.table.setItem(r, 5, QTableWidgetItem(f"{d:.3f}"))
            for col in range(6): self.table.item(r, col).setTextAlignment(Qt.AlignmentFlag.AlignCenter)

        tot_links = len(self.connectivity_records)
        all_dists = [x[5] for x in self.connectivity_records]
        mean_d = np.mean(all_dists) if all_dists else 0.0

        self.lbl_metrics.setText(
            f"Corner-Sharing (CS) : {counts_type['Corner-Sharing (CS)']}\n"
            f"Edge-Sharing   (ES) : {counts_type['Edge-Sharing (ES)']}\n"
            f"Face-Sharing   (FS) : {counts_type['Face-Sharing (FS)']}\n"
            f"Total Linked Pairs  : {tot_links}\n"
            f"Mean Cation Dist dMM: {mean_d:.3f} Å"
        )

        self.fig.clf()
        ax1 = self.fig.add_subplot(121)
        ax2 = self.fig.add_subplot(122)

        type_names = ["Corner-Sharing (CS)", "Edge-Sharing (ES)", "Face-Sharing (FS)"]
        counts_vals = [counts_type[k] for k in type_names]
        colors = ['#38bdf8', '#fbbf24', '#f87171']
        bars = ax1.bar(["CS (1-Bridge)", "ES (2-Bridge)", "FS (≥3-Bridge)"], counts_vals, color=colors, edgecolor='black', alpha=0.85)
        ax1.bar_label(bars, padding=2, fontsize=8.5, fontweight='bold')
        ax1.set_title(f"Connectivity ({el1} - {el2})", fontsize=10.5, fontweight='bold')
        ax1.set_ylabel("Linked Polyhedra Pair Count", fontsize=9.5)
        ax1.grid(True, linestyle='--', alpha=0.5, axis='y')

        if tot_links > 0:
            box_data = [distances_by_type[k] for k in type_names if len(distances_by_type[k]) > 0]
            box_labels = [k.split()[0] for k in type_names if len(distances_by_type[k]) > 0]
            if box_data:
                ax2.boxplot(box_data, labels=box_labels, patch_artist=True,
                            boxprops=dict(facecolor='#818cf8', alpha=0.7),
                            medianprops=dict(color='#dc2626', lw=1.8))

            # 彻底关闭 Y 轴科学计数法偏移量
            y_formatter = ScalarFormatter(useOffset=False)
            ax2.yaxis.set_major_formatter(y_formatter)

            ax2.set_title("Interaction Distance d(M-M) by Mode", fontsize=10.5, fontweight='bold')
            ax2.set_ylabel("Distance d(M-M) (Å)", fontsize=9.5)
            ax2.grid(True, linestyle='--', alpha=0.5)

        self.fig.tight_layout()
        self.canvas.draw()
        QMessageBox.information(self, "Success", f"Extracted {tot_links} polyhedral connectivity links!")

    def export_report(self):
        if not self.connectivity_records: return
        fname, _ = QFileDialog.getSaveFileName(self, "Save Connectivity Report", self.edit_exp.text(), "*.txt")
        if fname:
            with open(fname, 'w', encoding='utf-8') as f:
                f.write("=== Polyhedral Framework Connectivity Network Report ===\n")
                f.write(self.lbl_metrics.text() + "\n\n")
                f.write(f"{'Site_1':<10}\t{'Site_2':<10}\t{'Link_Type':<22}\t{'Shared_Count':<14}\t{'Distance(A)':<14}\t{'Shared_Ligands'}\n")
                for c1, c2, ctype, n_s, astr, d in self.connectivity_records:
                    f.write(f"{c1:<10}\t{c2:<10}\t{ctype:<22}\t{n_s:<14d}\t{d:<14.4f}\t{astr}\n")
            QMessageBox.information(self, "Success", "Connectivity report exported successfully!")