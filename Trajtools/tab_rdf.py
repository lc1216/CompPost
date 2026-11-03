import numpy as np
import os
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QPushButton, 
                             QLabel, QFileDialog, QMessageBox, QGroupBox, 
                             QComboBox, QDoubleSpinBox, QSpinBox, QTableWidget,
                             QTableWidgetItem, QHeaderView, QLineEdit, QCheckBox)
from PyQt6.QtCore import Qt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from Trajtools.compute_worker import FunctionWorker

class Tab1_RDF(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.cell, self.elements, self.coords, self.atom_labels = None, None, None, None
        self.r_grid = np.array([])
        self.gr = np.array([])
        self.nr = np.array([])
        self._worker = None
        self.init_ui()

    def closeEvent(self, event):
        """关闭时终止仍在运行的 RDF 计算线程。"""
        w = getattr(self, '_worker', None)
        if w is not None and w.isRunning():
            w.requestInterruption()
            w.wait(3000)
            w.deleteLater()
            self._worker = None
        super().closeEvent(event)

    def init_ui(self):
        lay_tab = QHBoxLayout(self)
        panel_left = QWidget()
        panel_left.setFixedWidth(360)
        lay_left = QVBoxLayout(panel_left)
        lay_left.setSpacing(10)
        
        gb_settings = QGroupBox("1. RDF Parameter Engine")
        grid = QGridLayout(gb_settings)
        grid.setSpacing(8)

        grid.addWidget(QLabel("Center Atom / Group:"), 0, 0)
        self.cb_center = QComboBox()
        self.cb_center.addItem("- Waiting for data -")
        grid.addWidget(self.cb_center, 0, 1)

        grid.addWidget(QLabel("Target Ligand Element:"), 1, 0)
        self.cb_ligand = QComboBox()
        self.cb_ligand.addItem("- Waiting for data -")
        grid.addWidget(self.cb_ligand, 1, 1)

        grid.addWidget(QLabel("Min Distance r_min (Å):"), 2, 0)
        self.spin_rmin = QDoubleSpinBox()
        self.spin_rmin.setRange(0.0, 10.0); self.spin_rmin.setValue(0.5); self.spin_rmin.setSingleStep(0.1)
        grid.addWidget(self.spin_rmin, 2, 1)

        grid.addWidget(QLabel("Max Cutoff r_max (Å):"), 3, 0)
        self.spin_rmax = QDoubleSpinBox()
        self.spin_rmax.setRange(1.0, 30.0); self.spin_rmax.setValue(8.0); self.spin_rmax.setSingleStep(0.5)
        grid.addWidget(self.spin_rmax, 3, 1)

        grid.addWidget(QLabel("Bin Step dr (Å):"), 4, 0)
        self.spin_dr = QDoubleSpinBox()
        self.spin_dr.setRange(0.005, 0.5); self.spin_dr.setValue(0.02); self.spin_dr.setDecimals(3)
        grid.addWidget(self.spin_dr, 4, 1)

        grid.addWidget(QLabel("Gaussian Sigma σ (Å):"), 5, 0)
        self.spin_sigma = QDoubleSpinBox()
        self.spin_sigma.setRange(0.0, 0.5); self.spin_sigma.setValue(0.04); self.spin_sigma.setSingleStep(0.01)
        grid.addWidget(self.spin_sigma, 5, 1)

        self.chk_integral = QCheckBox("Show Cumulative CN N(r)")
        self.chk_integral.setChecked(True)
        grid.addWidget(self.chk_integral, 6, 0, 1, 2)

        self.btn_calc1 = QPushButton("⚡ Execute High-Resolution RDF")
        self.btn_calc1.setObjectName("btnPrimary")
        self.btn_calc1.setEnabled(False)
        self.btn_calc1.setFixedHeight(40)
        self.btn_calc1.clicked.connect(self.calculate_rdf)
        grid.addWidget(self.btn_calc1, 7, 0, 1, 2)
        lay_left.addWidget(gb_settings)
        lay_left.addStretch()

        lay_export = QHBoxLayout()
        self.edit_exp1 = QLineEdit("RDF_Coordination_Profile.txt")
        self.btn_exp1 = QPushButton("💾 Export RDF")
        self.btn_exp1.clicked.connect(self.export_rdf)
        lay_export.addWidget(self.edit_exp1, 1); lay_export.addWidget(self.btn_exp1, 1)
        lay_left.addLayout(lay_export)

        # 右侧表格与谱图
        panel_right = QWidget()
        lay_right = QVBoxLayout(panel_right)
        self.table1 = QTableWidget(0, 4)
        self.table1.setHorizontalHeaderLabels(["Shell / Peak", "Distance r (Å)", "Intensity g(r)", "Coordination N(r)"])
        self.table1.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        lay_right.addWidget(self.table1, 1)

        self.fig1 = Figure(figsize=(5, 3.5), dpi=100)
        self.canvas1 = FigureCanvas(self.fig1)
        self.ax1 = self.fig1.add_subplot(111)
        self._ax2 = None  # 跟踪积分曲线 N(r) 使用的 twin 轴，供重算前清理
        self._style_ax(self.ax1, "Radial Distribution Function g(r)", "Distance r (Å)", "g(r)")
        lay_right.addWidget(self.canvas1, 1)

        lay_tab.addWidget(panel_left)
        lay_tab.addWidget(panel_right)

    def _style_ax(self, ax, title, xlabel, ylabel):
        ax.set_facecolor('#ffffff')
        ax.set_title(title, color='black', fontweight='bold')
        ax.set_xlabel(xlabel, color='black'); ax.set_ylabel(ylabel, color='black')
        ax.grid(True, linestyle='--', alpha=0.5, color='gray')

    def update_data(self, cell, elements, coords, atom_labels):
        self.cell, self.elements, self.coords, self.atom_labels = cell, elements, coords, atom_labels
        unique_elems = list(dict.fromkeys(self.elements))
        self.cb_center.clear()
        self.cb_center.addItems(["All Atoms"] + [f"Element: {e}" for e in unique_elems] + self.atom_labels)
        self.cb_ligand.clear()
        self.cb_ligand.addItems(["All Elements"] + unique_elems)
        self.btn_calc1.setEnabled(True)

    def calculate_rdf(self):
        if self.coords is None or self.cell is None: return
        center_text = self.cb_center.currentText()
        ligand_group = self.cb_ligand.currentText()
        r_min = self.spin_rmin.value()
        r_max = self.spin_rmax.value()
        dr = self.spin_dr.value()
        sigma = self.spin_sigma.value()

        # 确定中心原子索引集
        if center_text == "All Atoms":
            center_indices = list(range(len(self.elements)))
        elif center_text.startswith("Element: "):
            el = center_text.replace("Element: ", "").strip()
            center_indices = list(np.where(self.elements == el)[0])
        else:
            center_indices = [self.atom_labels.index(center_text)] if center_text in self.atom_labels else []

        if not center_indices: return

        # 确定配体原子索引集
        if ligand_group == "All Elements":
            target_mask = np.ones(len(self.elements), dtype=bool)
        else:
            target_mask = (self.elements == ligand_group)

        # 快照参数后交给后台线程：工作线程不得读取任何 Qt 控件
        coords, elements, cell = self.coords, self.elements, self.cell
        self._rdf_context = (center_text, ligand_group)

        self.btn_calc1.setEnabled(False)
        self.btn_calc1.setText("⏳ Computing RDF ...")
        self._worker = FunctionWorker(
            lambda: self._compute_rdf(coords, elements, cell, center_indices,
                                      target_mask, r_min, r_max, dr, sigma),
            parent=self,
        )
        self._worker.result.connect(self._on_rdf_computed)
        self._worker.error.connect(self._on_rdf_error)
        self._worker.start()

    @staticmethod
    def _compute_rdf(coords, elements, cell, center_indices, target_mask, r_min, r_max, dr, sigma):
        """纯计算：最小镜像法统计对间距，归一化为 g(r) 并给出积分 N(r)。

        不访问任何 Qt 控件。返回 None 表示截断范围内没有任何原子对。
        """
        inv_cell = np.linalg.inv(cell)
        vol = np.abs(np.linalg.det(cell))
        n_targets = np.sum(target_mask)
        rho = n_targets / vol if vol > 0 else 1.0

        bins = np.arange(r_min, r_max + dr, dr)
        r_grid = 0.5 * (bins[:-1] + bins[1:])

        all_dists = []
        for c_idx in center_indices:
            c_frac = coords[c_idx] @ inv_cell

            sub_mask = target_mask.copy()
            sub_mask[c_idx] = False
            sub_indices = np.where(sub_mask)[0]
            if len(sub_indices) == 0:
                continue

            delta_f = (coords[sub_indices] @ inv_cell) - c_frac
            delta_f -= np.round(delta_f)
            dists = np.linalg.norm(delta_f @ cell, axis=1)
            valid = (dists >= r_min) & (dists <= r_max)
            all_dists.extend(dists[valid])

        if not all_dists:
            return None

        counts, _ = np.histogram(all_dists, bins=bins)
        shell_vols = (4.0 / 3.0) * np.pi * (bins[1:] ** 3 - bins[:-1] ** 3)
        ideal_counts = rho * shell_vols * len(center_indices)
        gr = counts / ideal_counts if np.all(ideal_counts > 0) else counts.astype(float)

        if sigma > 0:
            from scipy.ndimage import gaussian_filter1d
            gr = gaussian_filter1d(gr, sigma=sigma / dr)

        nr = np.cumsum(counts) / float(len(center_indices))
        return {"r_grid": r_grid, "gr": gr, "nr": nr}

    def _reset_rdf_button(self):
        self.btn_calc1.setEnabled(True)
        self.btn_calc1.setText("⚡ Execute High-Resolution RDF")

    def _on_rdf_error(self, msg):
        self._reset_rdf_button()
        QMessageBox.critical(self, "RDF Error", msg)

    def _on_rdf_computed(self, payload):
        self._reset_rdf_button()
        if not payload:
            QMessageBox.information(self, "Info", "No atom pairs found within cutoff range.")
            return

        center_text, ligand_group = self._rdf_context
        self.r_grid = payload["r_grid"]
        self.gr = payload["gr"]
        self.nr = payload["nr"]

        # 刷新表格 (提取前 20 个特征步)
        step_stride = max(1, len(self.r_grid) // 25)
        sample_indices = np.arange(0, len(self.r_grid), step_stride)
        self.table1.setRowCount(len(sample_indices))
        for r_i, s_idx in enumerate(sample_indices):
            self.table1.setItem(r_i, 0, QTableWidgetItem(f"Pt #{r_i+1}"))
            self.table1.setItem(r_i, 1, QTableWidgetItem(f"{self.r_grid[s_idx]:.3f}"))
            self.table1.setItem(r_i, 2, QTableWidgetItem(f"{self.gr[s_idx]:.4f}"))
            self.table1.setItem(r_i, 3, QTableWidgetItem(f"{self.nr[s_idx]:.3f}"))
            for c in range(4): self.table1.item(r_i, c).setTextAlignment(Qt.AlignmentFlag.AlignCenter)

        # 绘制图表
        # 清理上一次残留的 N(r) 积分 twin 轴，避免重复运行时轴与红色曲线不断叠加
        if self._ax2 is not None:
            try:
                self.fig1.delaxes(self._ax2)
            except Exception:
                pass
            self._ax2 = None

        self.ax1.clear()
        self.ax1.plot(self.r_grid, self.gr, color='#0284c7', lw=2.0, label=r'Radial Dist. $g(r)$')
        self.ax1.fill_between(self.r_grid, 0, self.gr, color='#0284c7', alpha=0.2)

        if self.chk_integral.isChecked():
            self._ax2 = self.ax1.twinx()
            self._ax2.plot(self.r_grid, self.nr, color='#e11d48', lw=1.6, ls='--', label=r'Coordination $N(r)$')
            self._ax2.set_ylabel(r"Cumulative $N(r)$", color='#e11d48')
            self._ax2.tick_params(axis='y', labelcolor='#e11d48')

        self.ax1.set_title(f"Pair Distribution: [{center_text}] ↔ [{ligand_group}]")
        self.ax1.set_xlabel("Distance r (Å)")
        self.ax1.set_ylabel("g(r)")
        self.ax1.grid(True, linestyle='--', alpha=0.5)
        self.ax1.legend(loc='upper left', fontsize=8.5)
        self.fig1.tight_layout()
        self.canvas1.draw()

    def export_rdf(self):
        if len(self.r_grid) == 0: return
        fname, _ = QFileDialog.getSaveFileName(self, "Save RDF Data", self.edit_exp1.text(), "*.txt")
        if fname:
            with open(fname, 'w', encoding='utf-8') as f:
                f.write(f"=== High Resolution RDF & Coordination Profile ===\n")
                f.write(f"Center: {self.cb_center.currentText()} | Ligand: {self.cb_ligand.currentText()}\n")
                f.write(f"Distance_r(A)\tg(r)\tCumulative_N(r)\n")
                for r, g, n in zip(self.r_grid, self.gr, self.nr):
                    f.write(f"{r:.4f}\t{g:.6f}\t{n:.6f}\n")
            QMessageBox.information(self, "Success", "RDF spectrum exported successfully!")