import numpy as np
import os
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QPushButton, 
                             QLabel, QFileDialog, QMessageBox, QGroupBox, 
                             QComboBox, QDoubleSpinBox, QSpinBox, QTableWidget,
                             QTableWidgetItem, QHeaderView, QLineEdit, QSplitter, QTabWidget)
from PyQt6.QtCore import Qt
import matplotlib
matplotlib.use('qtagg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

try:
    from scipy.stats import gaussian_kde
    HAS_KDE = True
except ImportError:
    HAS_KDE = False

from Trajtools.compute_worker import FunctionWorker


class Tab2_Coord(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.cell, self.elements, self.coords, self.atom_labels = None, None, None, None
        self.last_bond_lengths = []
        self.last_bond_angles = []
        self.bond_lengths_data = []
        self.bond_angles_data = []
        self.site_correlations = []  # 存储 (center_lbl, length, angle)
        self._worker = None
        self.init_ui()

    def closeEvent(self, event):
        """关闭时终止仍在运行的配位分析线程。"""
        w = getattr(self, '_worker', None)
        if w is not None and w.isRunning():
            w.requestInterruption()
            w.wait(3000)
            w.deleteLater()
            self._worker = None
        super().closeEvent(event)

    def init_ui(self):
        lay_tab = QHBoxLayout(self)
        panel_left = QWidget(); panel_left.setFixedWidth(360)
        lay_left = QVBoxLayout(panel_left)
        lay_left.setSpacing(8)

        gb_struct = QGroupBox("1. Coordination Matrix Engine")
        grid = QGridLayout(gb_struct)
        grid.setSpacing(6)

        grid.addWidget(QLabel("Center Selection:"), 0, 0)
        self.cb_coord_mode = QComboBox()
        self.cb_coord_mode.addItems(["Single Atom Selection", "Single Element Type", "Multiple Elements / Range"])
        self.cb_coord_mode.currentIndexChanged.connect(self._toggle_coord_inputs)
        grid.addWidget(self.cb_coord_mode, 0, 1)

        self.cb_coord_spec = QComboBox(); self.cb_coord_spec.addItem("- Waiting for data -")
        self.edit_coord_multi = QLineEdit(); self.edit_coord_multi.setPlaceholderText("e.g. Na, V or 1-10, 15"); self.edit_coord_multi.hide()
        grid.addWidget(self.cb_coord_spec, 1, 0, 1, 2)
        grid.addWidget(self.edit_coord_multi, 1, 0, 1, 2)

        grid.addWidget(QLabel("Target Ligand:"), 2, 0)
        self.cb_coord_ligand = QComboBox(); self.cb_coord_ligand.addItem("- Waiting for data -")
        grid.addWidget(self.cb_coord_ligand, 2, 1)

        grid.addWidget(QLabel("Min Cutoff r_min (Å):"), 3, 0)
        self.spin_min_cutoff = QDoubleSpinBox()
        self.spin_min_cutoff.setRange(0.0, 10.0); self.spin_min_cutoff.setValue(0.5); self.spin_min_cutoff.setSingleStep(0.1)
        grid.addWidget(self.spin_min_cutoff, 3, 1)

        grid.addWidget(QLabel("Max Cutoff r_max (Å):"), 4, 0)
        self.spin_coord_cutoff = QDoubleSpinBox()
        self.spin_coord_cutoff.setRange(0.5, 20.0); self.spin_coord_cutoff.setValue(3.2); self.spin_coord_cutoff.setSingleStep(0.1)
        grid.addWidget(self.spin_coord_cutoff, 4, 1)

        grid.addWidget(QLabel("Ideal Angle Ref. (°):"), 5, 0)
        self.cb_ideal_angle = QComboBox()
        self.cb_ideal_angle.addItems(["Auto (90° Octahedral / 109.47° Tetrahedral)", "90.0° (Octahedral / Square)", "109.47° (Tetrahedral)", "120.0° (Trigonal)", "180.0° (Linear)"])
        grid.addWidget(self.cb_ideal_angle, 5, 1)

        # 🌟 划分间隔大小控制
        grid.addWidget(QLabel("Length Bin Width Δd (Å):"), 6, 0)
        self.spin_bin_width_d = QDoubleSpinBox()
        self.spin_bin_width_d.setRange(0.005, 0.5); self.spin_bin_width_d.setValue(0.03); self.spin_bin_width_d.setDecimals(3); self.spin_bin_width_d.setSingleStep(0.005)
        self.spin_bin_width_d.valueChanged.connect(self.refresh_plots)
        grid.addWidget(self.spin_bin_width_d, 6, 1)

        grid.addWidget(QLabel("Angle Bin Width Δθ (°):"), 7, 0)
        self.spin_bin_width_ang = QDoubleSpinBox()
        self.spin_bin_width_ang.setRange(0.2, 20.0); self.spin_bin_width_ang.setValue(2.0); self.spin_bin_width_ang.setSingleStep(0.5)
        self.spin_bin_width_ang.valueChanged.connect(self.refresh_plots)
        grid.addWidget(self.spin_bin_width_ang, 7, 1)

        self.btn_calc_coord = QPushButton("⚡ Run Full Coordination & Distortion Analysis")
        self.btn_calc_coord.setObjectName("btnPrimary")
        self.btn_calc_coord.setFixedHeight(40)
        self.btn_calc_coord.setEnabled(False)
        self.btn_calc_coord.clicked.connect(self.calculate_coordination)
        grid.addWidget(self.btn_calc_coord, 8, 0, 1, 2)
        lay_left.addWidget(gb_struct)

        gb_dist = QGroupBox("2. Crystallographic Distortion Metrics")
        lay_dist = QVBoxLayout(gb_dist)
        self.lbl_distortion = QLabel(
            "Baur Dist. (D) : -\n"
            "Angle Var (σ²): -\n"
            "Quad. Elong (λ): -\n"
            "Effective ECoN : -\n"
            "Mean Bond Len : -\n"
            "Mean Angle <θ>: -"
        )
        self.lbl_distortion.setStyleSheet("font-family: 'Consolas', monospace; font-weight: bold; color: #4da6ff; font-size: 11px;")
        lay_dist.addWidget(self.lbl_distortion)
        lay_left.addWidget(gb_dist)
        lay_left.addStretch()

        lay_export = QHBoxLayout()
        self.edit_exp3 = QLineEdit("Coordination_Distortion_Matrix.txt")
        self.btn_exp3 = QPushButton("💾 Export Report")
        self.btn_exp3.clicked.connect(self.export_coordination)
        lay_export.addWidget(self.edit_exp3, 1); lay_export.addWidget(self.btn_exp3, 1)
        lay_left.addLayout(lay_export)

        # ================= 右侧表格与多模式画布 =================
        panel_right = QWidget()
        lay_right = QVBoxLayout(panel_right)
        lay_right.setContentsMargins(0, 0, 0, 0)
        splitter = QSplitter(Qt.Orientation.Vertical)

        self.right_tabs = QTabWidget()
        self.table_lengths = QTableWidget(0, 4)
        self.table_lengths.setHorizontalHeaderLabels(["Center Atom (M)", "Ligand Atom (L)", "Bond Length d (Å)", "ECoN Weight (w_i)"])
        self.table_lengths.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        
        self.table_angles = QTableWidget(0, 4)
        self.table_angles.setHorizontalHeaderLabels(["Center Atom (M)", "Ligand Pair (L1-M-L2)", "Angle θ (°)", "|θ - θ_ideal| (°)"])
        self.table_angles.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        
        self.right_tabs.addTab(self.table_lengths, "🔗 Bond Length Matrix & ECoN")
        self.right_tabs.addTab(self.table_angles, "📐 Bond Angle Matrix & Variances")
        self.right_tabs.currentChanged.connect(self._on_table_tab_changed)
        splitter.addWidget(self.right_tabs)

        # 下方图表区域与视图模式切换器
        w_plot = QWidget()
        lay_plot = QVBoxLayout(w_plot)
        lay_plot.setContentsMargins(0, 0, 0, 0)

        lay_plot_ctrl = QHBoxLayout()
        lay_plot_ctrl.addWidget(QLabel("Visualization Mode:"))
        self.cb_plot_mode = QComboBox()
        self.cb_plot_mode.addItems([
            "1. Bond Length Distribution Profile (Hist + KDE)",
            "2. Bond Angle Distribution Profile (Hist + KDE)",
            "3. Bond Length vs Angle 2D Correlation Scatter",
            "4. Site-by-Site Discrete Scatter Matrix"
        ])
        self.cb_plot_mode.currentIndexChanged.connect(self.refresh_plots)
        lay_plot_ctrl.addWidget(self.cb_plot_mode)
        lay_plot_ctrl.addStretch()
        lay_plot.addLayout(lay_plot_ctrl)
        
        self.fig3 = Figure(figsize=(6, 4.2), dpi=100)
        self.canvas3 = FigureCanvas(self.fig3)
        self.toolbar = NavigationToolbar(self.canvas3, w_plot)
        lay_plot.addWidget(self.toolbar)
        lay_plot.addWidget(self.canvas3)
        
        splitter.addWidget(w_plot)
        splitter.setSizes([360, 440])
        lay_right.addWidget(splitter)
        
        lay_tab.addWidget(panel_left); lay_tab.addWidget(panel_right)

    def _toggle_coord_inputs(self, index):
        if index in [0, 1]:
            self.cb_coord_spec.show(); self.edit_coord_multi.hide()
            unique_elems = list(dict.fromkeys(self.elements)) if self.elements is not None else []
            self.cb_coord_spec.clear()
            self.cb_coord_spec.addItems(self.atom_labels if index == 0 else unique_elems)
        else:
            self.cb_coord_spec.hide(); self.edit_coord_multi.show()

    def _on_table_tab_changed(self, index):
        if index == 0:
            self.cb_plot_mode.setCurrentIndex(0)
        elif index == 1:
            self.cb_plot_mode.setCurrentIndex(1)

    def update_data(self, cell, elements, coords, atom_labels):
        self.cell, self.elements, self.coords, self.atom_labels = cell, elements, coords, atom_labels
        unique_elems = list(dict.fromkeys(self.elements))
        self.cb_coord_ligand.clear(); self.cb_coord_ligand.addItems(["All Elements"] + unique_elems)
        self._toggle_coord_inputs(self.cb_coord_mode.currentIndex())
        self.btn_calc_coord.setEnabled(True)

    def calculate_coordination(self):
        if self.coords is None or self.cell is None: return
        mode = self.cb_coord_mode.currentIndex()
        ligand_filter = self.cb_coord_ligand.currentText()
        r_min = self.spin_min_cutoff.value()
        r_max = self.spin_coord_cutoff.value()

        center_indices = []
        if mode == 0:
            tgt = self.cb_coord_spec.currentText()
            if tgt in self.atom_labels: center_indices.append(self.atom_labels.index(tgt))
        elif mode == 1:
            tgt = self.cb_coord_spec.currentText()
            center_indices = list(np.where(self.elements == tgt)[0])
        else:
            raw_input = self.edit_coord_multi.text().replace('，', ',').split(',')
            for item in raw_input:
                item = item.strip()
                if not item: continue
                if item.isalpha():
                    center_indices.extend(np.where(self.elements == item)[0])
                elif '-' in item:
                    try:
                        s, e = map(int, item.split('-'))
                        center_indices.extend(range(s-1, e))
                    except: pass
                elif item.isdigit():
                    center_indices.append(int(item) - 1)

        center_indices = sorted(list(set([i for i in center_indices if 0 <= i < len(self.elements)])))
        if not center_indices: return

        ref_mode = self.cb_ideal_angle.currentText()
        ideal_target = 90.0
        if "109.47" in ref_mode: ideal_target = 109.47
        elif "120.0" in ref_mode: ideal_target = 120.0
        elif "180.0" in ref_mode: ideal_target = 180.0

        # 快照参数后交给后台线程：工作线程不得读取任何 Qt 控件
        coords, elements, cell = self.coords, self.elements, self.cell
        atom_labels = self.atom_labels

        self.btn_calc_coord.setEnabled(False)
        self.btn_calc_coord.setText("⏳ Running Coordination Analysis ...")
        self._worker = FunctionWorker(
            lambda: self._compute_coordination(coords, elements, cell, atom_labels,
                                               center_indices, ligand_filter,
                                               r_min, r_max, ideal_target),
            parent=self,
        )
        self._worker.result.connect(self._on_coordination_computed)
        self._worker.error.connect(self._on_coordination_error)
        self._worker.start()

    @staticmethod
    def _compute_coordination(coords, elements, cell, atom_labels, center_indices,
                              ligand_filter, r_min, r_max, ideal_target):
        """纯计算：键长、键角、Hoppe ECoN 与 Robinson/Baur 畸变。不访问 Qt 控件。"""
        inv_cell = np.linalg.inv(cell)
        bond_lengths_data, bond_angles_data = [], []
        last_bond_lengths, last_bond_angles = [], []
        site_correlations = []
        econ_total_list = []

        for c_idx in center_indices:
            c_label = atom_labels[c_idx]
            c_frac = coords[c_idx] @ inv_cell
            coordinating_ligands = []
            site_bonds = []

            for j in range(len(elements)):
                if j == c_idx: continue
                if ligand_filter != "All Elements" and elements[j] != ligand_filter: continue
                delta_f = (coords[j] @ inv_cell) - c_frac
                delta_f -= np.round(delta_f)
                cart_vec = delta_f @ cell
                dist = np.linalg.norm(cart_vec)
                if r_min <= dist <= r_max:
                    site_bonds.append(dist)
                    coordinating_ligands.append((atom_labels[j], cart_vec, dist))

            # Hoppe 有效配位数 ECoN
            if site_bonds:
                arr = np.array(site_bonds)
                d_min = np.min(arr)
                d_av = np.sum(arr * np.exp(1.0 - (arr / d_min) ** 6)) / np.sum(np.exp(1.0 - (arr / d_min) ** 6))
                w_i = np.exp(1.0 - (arr / d_av) ** 6)
                econ_total_list.append(np.sum(w_i))

                for k, (l_lbl, c_vec, d_val) in enumerate(coordinating_ligands):
                    bond_lengths_data.append((c_label, l_lbl, d_val, w_i[k]))
                    last_bond_lengths.append(d_val)

            # 键角计算与畸变分析
            n_l = len(coordinating_ligands)
            if n_l >= 2:
                for i in range(n_l):
                    for j in range(i + 1, n_l):
                        v1, v2 = coordinating_ligands[i][1], coordinating_ligands[j][1]
                        cos_t = np.clip(np.dot(v1, v2) / (coordinating_ligands[i][2] * coordinating_ligands[j][2]), -1.0, 1.0)
                        ang = np.degrees(np.arccos(cos_t))
                        dev = np.abs(ang - ideal_target)
                        bond_angles_data.append((c_label, f"{coordinating_ligands[i][0]}-{c_label}-{coordinating_ligands[j][0]}", ang, dev))
                        last_bond_angles.append(ang)

                        avg_d = 0.5 * (coordinating_ligands[i][2] + coordinating_ligands[j][2])
                        site_correlations.append((c_label, avg_d, ang))

        return {
            "bond_lengths_data": bond_lengths_data,
            "bond_angles_data": bond_angles_data,
            "last_bond_lengths": last_bond_lengths,
            "last_bond_angles": last_bond_angles,
            "site_correlations": site_correlations,
            "econ_total_list": econ_total_list,
        }

    def _reset_coord_button(self):
        self.btn_calc_coord.setEnabled(True)
        self.btn_calc_coord.setText("⚡ Run Full Coordination & Distortion Analysis")

    def _on_coordination_error(self, msg):
        self._reset_coord_button()
        QMessageBox.critical(self, "Coordination Error", msg)

    def _on_coordination_computed(self, payload):
        self._reset_coord_button()
        if not payload:
            return

        self.bond_lengths_data = payload["bond_lengths_data"]
        self.bond_angles_data = payload["bond_angles_data"]
        self.last_bond_lengths = payload["last_bond_lengths"]
        self.last_bond_angles = payload["last_bond_angles"]
        self.site_correlations = payload["site_correlations"]
        econ_total_list = payload["econ_total_list"]

        # 统计畸变参数
        if self.last_bond_lengths:
            b_arr = np.array(self.last_bond_lengths)
            b_mean = np.mean(b_arr)
            baur_d = np.mean(np.abs(b_arr - b_mean)) / b_mean if b_mean > 1e-4 else 0.0

            sigma_sq, quad_elong, a_mean = 0.0, 1.0, 0.0
            if len(self.last_bond_angles) > 1:
                a_arr = np.array(self.last_bond_angles)
                a_mean = np.mean(a_arr)
                # Robinson 键角方差 σ² 应围绕实际键角均值计算，而非理想角
                sigma_sq = np.sum((a_arr - a_mean)**2) / (len(a_arr) - 1)
                quad_elong = np.mean((b_arr / b_mean)**2)

            econ_val = np.mean(econ_total_list) if econ_total_list else 0.0
            self.lbl_distortion.setText(
                f"Baur Dist. (D) : {baur_d:.5f}\n"
                f"Angle Var (σ²): {sigma_sq:.2f} deg²\n"
                f"Quad. Elong (λ): {quad_elong:.4f}\n"
                f"Effective ECoN : {econ_val:.3f}\n"
                f"Mean Bond Len : {b_mean:.4f} Å\n"
                f"Mean Angle <θ>: {a_mean:.2f}°"
            )

        # 刷新表格
        self.table_lengths.setRowCount(len(self.bond_lengths_data))
        for r, (m, l, d, w) in enumerate(self.bond_lengths_data):
            self.table_lengths.setItem(r, 0, QTableWidgetItem(m))
            self.table_lengths.setItem(r, 1, QTableWidgetItem(l))
            self.table_lengths.setItem(r, 2, QTableWidgetItem(f"{d:.4f}"))
            self.table_lengths.setItem(r, 3, QTableWidgetItem(f"{w:.4f}"))
            for c in range(4): self.table_lengths.item(r, c).setTextAlignment(Qt.AlignmentFlag.AlignCenter)

        self.table_angles.setRowCount(len(self.bond_angles_data))
        for r, (m, p, a, dev) in enumerate(self.bond_angles_data):
            self.table_angles.setItem(r, 0, QTableWidgetItem(m))
            self.table_angles.setItem(r, 1, QTableWidgetItem(p))
            self.table_angles.setItem(r, 2, QTableWidgetItem(f"{a:.2f}"))
            self.table_angles.setItem(r, 3, QTableWidgetItem(f"{dev:.2f}"))
            for c in range(4): self.table_angles.item(r, c).setTextAlignment(Qt.AlignmentFlag.AlignCenter)

        self.refresh_plots()

    def refresh_plots(self):
        if not self.last_bond_lengths: return
        self.fig3.clf()
        mode_idx = self.cb_plot_mode.currentIndex()

        if mode_idx == 0:
            # 🌟 1. 键长分布直方图与 KDE 曲线 (Bond Length Distribution)
            ax = self.fig3.add_subplot(111)
            b_arr = np.array(self.last_bond_lengths)
            bin_w = self.spin_bin_width_d.value()
            bins = np.arange(np.min(b_arr), np.max(b_arr) + bin_w, bin_w)
            if len(bins) < 2: bins = 15

            counts, edges, _ = ax.hist(b_arr, bins=bins, color='#0284c7', alpha=0.65, edgecolor='black', label='Bond Lengths')
            
            # 叠加连续 KDE 拟合平滑线
            if HAS_KDE and len(b_arr) > 5 and np.std(b_arr) > 1e-4:
                kde = gaussian_kde(b_arr, bw_method=0.15)
                x_eval = np.linspace(np.min(b_arr), np.max(b_arr), 200)
                kde_curve = kde(x_eval) * len(b_arr) * bin_w
                ax.plot(x_eval, kde_curve, color='#0369a1', lw=2.2, label='KDE Trend')

            ax.axvline(np.mean(b_arr), color='#e11d48', ls='--', lw=1.5, label=f'Mean: {np.mean(b_arr):.3f} Å')
            ax.set_title("Bond Length Distribution Profile")
            ax.set_xlabel("Bond Distance d (Å)")
            ax.set_ylabel("Frequency Count")
            ax.grid(True, linestyle='--', alpha=0.5)
            ax.legend(loc='upper right', fontsize=8.5)

        elif mode_idx == 1:
            # 🌟 2. 键角分布直方图与理想角度参考 (Bond Angle Distribution)
            ax = self.fig3.add_subplot(111)
            if not self.last_bond_angles:
                ax.set_title("No bond angles found (CN < 2).")
            else:
                a_arr = np.array(self.last_bond_angles)
                bin_w_ang = self.spin_bin_width_ang.value()
                bins = np.arange(np.min(a_arr), np.max(a_arr) + bin_w_ang, bin_w_ang)
                if len(bins) < 2: bins = 20

                counts, edges, _ = ax.hist(a_arr, bins=bins, color='#8b5cf6', alpha=0.65, edgecolor='black', label='Bond Angles')

                if HAS_KDE and len(a_arr) > 5 and np.std(a_arr) > 1e-4:
                    kde = gaussian_kde(a_arr, bw_method=0.15)
                    x_eval = np.linspace(np.min(a_arr), np.max(a_arr), 200)
                    kde_curve = kde(x_eval) * len(a_arr) * bin_w_ang
                    ax.plot(x_eval, kde_curve, color='#6d28d9', lw=2.2, label='KDE Trend')

                ax.axvline(np.mean(a_arr), color='#e11d48', ls='--', lw=1.5, label=f'Mean: {np.mean(a_arr):.2f}°')
                ax.set_title("Bond Angle Distribution Profile")
                ax.set_xlabel("Bond Angle θ (°)")
                ax.set_ylabel("Frequency Count")
                ax.grid(True, linestyle='--', alpha=0.5)
                ax.legend(loc='upper right', fontsize=8.5)

        elif mode_idx == 2:
            # 🌟 3. 键长 - 键角 2D 关联散点图 (Bond Length vs Angle Scatter)
            ax = self.fig3.add_subplot(111)
            if not self.site_correlations:
                ax.set_title("Insufficient data for length-angle scatter.")
            else:
                d_pts = np.array([x[1] for x in self.site_correlations])
                a_pts = np.array([x[2] for x in self.site_correlations])
                
                # 按局部密度/角度着色散点
                sc = ax.scatter(d_pts, a_pts, c=a_pts, cmap='coolwarm', alpha=0.75, s=28, edgecolor='black', linewidth=0.5)
                cb = self.fig3.colorbar(sc, ax=ax)
                cb.set_label("Bond Angle θ (°)", fontsize=8.5)

                if len(d_pts) > 2:
                    p = np.polyfit(d_pts, a_pts, 1)
                    x_line = np.linspace(np.min(d_pts), np.max(d_pts), 100)
                    ax.plot(x_line, np.polyval(p, x_line), color='#111827', ls='--', lw=1.8, label=f'Linear Fit (Slope: {p[0]:.2f} °/Å)')

                ax.set_title("Bond Length vs Bond Angle 2D Correlation")
                ax.set_xlabel("Pair Mean Bond Length d (Å)")
                ax.set_ylabel("Enclosed Bond Angle θ (°)")
                ax.grid(True, linestyle='--', alpha=0.5)
                ax.legend(loc='best', fontsize=8.5)

        else:
            # 🌟 4. 各原子位点离散点阵散点图 (Site-by-Site Discrete Scatter Matrix)
            ax = self.fig3.add_subplot(111)
            site_labels = list(dict.fromkeys([x[0] for x in self.bond_lengths_data]))
            site_indices = {lbl: i+1 for i, lbl in enumerate(site_labels)}

            x_indices = [site_indices[x[0]] for x in self.bond_lengths_data]
            y_lengths = [x[2] for x in self.bond_lengths_data]

            ax.scatter(x_indices, y_lengths, color='#0284c7', alpha=0.75, s=32, edgecolor='black', linewidth=0.6, label='Ligand Distances')
            
            # 绘制每个位点的平均键长横线
            site_means = {}
            for lbl, _, d, _ in self.bond_lengths_data:
                site_means.setdefault(lbl, []).append(d)
            
            for lbl, dists in site_means.items():
                idx_val = site_indices[lbl]
                ax.hlines(np.mean(dists), idx_val - 0.25, idx_val + 0.25, color='#e11d48', lw=2.0)

            ax.set_title("Atom-by-Atom Coordination Bond Length Dispersion")
            ax.set_xlabel("Center Atom Index")
            ax.set_ylabel("Bond Length d (Å)")
            ax.set_xticks(list(site_indices.values()))
            if len(site_labels) <= 25:
                ax.set_xticklabels(site_labels, rotation=45, ha='right', fontsize=8)
            ax.grid(True, linestyle='--', alpha=0.5)
            ax.plot([], [], color='#e11d48', lw=2.0, label='Site Mean')
            ax.legend(loc='upper right', fontsize=8.5)

        self.fig3.tight_layout()
        self.canvas3.draw()

    def export_coordination(self):
        fname, _ = QFileDialog.getSaveFileName(self, "Save Report", self.edit_exp3.text(), "*.txt")
        if fname:
            with open(fname, 'w', encoding='utf-8') as f:
                f.write("=== Crystallographic Coordination & Distortion Matrix ===\n")
                f.write(self.lbl_distortion.text() + "\n\n")
                f.write("--- Section 1: Bond Lengths & Hoppe Weights ---\n")
                f.write("Center\tLigand\tLength(A)\tECoN_Weight\n")
                for r in range(self.table_lengths.rowCount()):
                    f.write(f"{self.table_lengths.item(r,0).text()}\t{self.table_lengths.item(r,1).text()}\t{self.table_lengths.item(r,2).text()}\t{self.table_lengths.item(r,3).text()}\n")
                
                f.write("\n--- Section 2: Bond Angles & Deviations ---\n")
                f.write("Center\tPair\tAngle(deg)\tDeviation(deg)\n")
                for r in range(self.table_angles.rowCount()):
                    f.write(f"{self.table_angles.item(r,0).text()}\t{self.table_angles.item(r,1).text()}\t{self.table_angles.item(r,2).text()}\t{self.table_angles.item(r,3).text()}\n")
            QMessageBox.information(self, "Success", "Coordination matrix exported successfully!")