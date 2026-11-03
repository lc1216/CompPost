import os
import numpy as np
from collections import defaultdict
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QPushButton, 
                             QLabel, QFileDialog, QMessageBox, QGroupBox, 
                             QComboBox, QDoubleSpinBox, QTableWidget,
                             QTableWidgetItem, QHeaderView, QLineEdit, QSplitter)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
import matplotlib
matplotlib.use('qtagg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from matplotlib.ticker import ScalarFormatter

try:
    # SciPy >= 1.15：sph_harm_y(n, m, theta, phi)，theta=极角, phi=方位角（与物理记号一致）
    from scipy.special import sph_harm_y as _sph_harm_y
    _SPH_MODE = "y"
except ImportError:
    _sph_harm_y = None
    try:
        # SciPy < 1.15（现已 deprecated）：sph_harm(m, n, theta, phi)
        # 注意其约定为 theta=方位角, phi=极角，与物理记号相反。
        from scipy.special import sph_harm as _sph_harm_legacy
        _SPH_MODE = "legacy"
    except ImportError:
        _sph_harm_legacy = None
        _SPH_MODE = None

HAS_SCIPY = _SPH_MODE is not None


def _spherical_harmonic(m, l, theta, phi):
    """返回 Y_lm(theta, phi)，其中 ``theta`` 为极角(0..π)、``phi`` 为方位角(0..2π)。

    两个 SciPy API 的参数约定**不同**，混用会破坏 q_l 的旋转不变性：

    * ``sph_harm_y(n, m, theta, phi)``  —— theta=polar, phi=azimuthal
    * ``sph_harm(m, n, theta, phi)``    —— theta=**azimuthal**, phi=**polar**（相反！）

    因此旧 API 必须以 ``(m, l, phi, theta)`` 的顺序调用。
    """
    if _SPH_MODE == "y":
        return _sph_harm_y(l, m, theta, phi)
    return _sph_harm_legacy(m, l, phi, theta)

def compute_local_steinhardt(coords, elements, cell, center_indices, ligand_filter="All", r_max=3.5, l_list=(4, 6)):
    """针对配位阴离子壳层严格计算 Steinhardt 取向序参量 q_l"""
    inv_cell = np.linalg.inv(cell)
    results = {l: [] for l in l_list}
    cn_list = []

    for c_idx in center_indices:
        c_pos = coords[c_idx]
        c_frac = c_pos @ inv_cell
        
        neigh_vecs = []
        neigh_dists = []
        
        for j in range(len(elements)):
            if j == c_idx:
                continue
            if ligand_filter != "All" and elements[j] != ligand_filter:
                continue
                
            delta_f = (coords[j] @ inv_cell) - c_frac
            delta_f -= np.round(delta_f)
            cart_vec = delta_f @ cell
            d = np.linalg.norm(cart_vec)
            if 0.1 <= d <= r_max:
                neigh_vecs.append(cart_vec)
                neigh_dists.append(d)

        n_b = len(neigh_vecs)
        cn_list.append(n_b)

        if n_b < 2:
            for l in l_list: results[l].append(0.0)
            continue

        neigh_vecs = np.array(neigh_vecs)
        neigh_dists = np.array(neigh_dists)

        theta = np.arccos(np.clip(neigh_vecs[:, 2] / neigh_dists, -1.0, 1.0))
        phi = np.arctan2(neigh_vecs[:, 1], neigh_vecs[:, 0]) % (2 * np.pi)

        for l in l_list:
            q_m_sum = 0.0
            for m in range(-l, l + 1):
                y_lm = _spherical_harmonic(m, l, theta, phi)
                q_lm_bar = np.mean(y_lm)
                q_m_sum += np.abs(q_lm_bar)**2
            q_l = np.sqrt((4.0 * np.pi / (2 * l + 1)) * q_m_sum)
            results[l].append(q_l)

    return results, np.array(cn_list)


class _SteinhardtWorker(QThread):
    """后台执行最耗时的局部 Steinhardt 序参量计算，避免阻塞界面线程。"""

    # 自定义完成信号：传递 (q4, q6, cn, center_indices)。命名为 result 避免遮蔽 QThread.finished。
    result = pyqtSignal(object, object, object, object)
    error = pyqtSignal(str)

    def __init__(self, coords, elements, cell, center_indices, ligand_filter, r_max, parent=None):
        super().__init__(parent)
        self._args = (coords, elements, cell, center_indices, ligand_filter, r_max)

    def run(self):
        try:
            coords, elements, cell, center_indices, ligand_filter, r_max = self._args
            q_dict, cn_arr = compute_local_steinhardt(
                coords, elements, cell, center_indices,
                ligand_filter=ligand_filter, r_max=r_max, l_list=(4, 6)
            )
            q4_arr = np.array(q_dict[4])
            q6_arr = np.array(q_dict[6])
            self.result.emit(q4_arr, q6_arr, cn_arr, center_indices)
        except Exception as e:
            self.error.emit(str(e))


class Tab_Steinhardt(QWidget):
    """
    Steinhardt Order Parameters (q4, q6) & Coordination Polyhedral Order Classifier
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.cell, self.elements, self.coords, self.atom_labels = None, None, None, None
        self.results_data = []
        self._worker = None
        self.init_ui()

    def closeEvent(self, event):
        """控件关闭时优雅终止仍在运行的后台 Steinhardt 计算线程。"""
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

        gb_setup = QGroupBox("1. Steinhardt Order Engine (q4, q6)")
        grid = QGridLayout(gb_setup)
        grid.setSpacing(6)

        grid.addWidget(QLabel("Target Center Element:"), 0, 0)
        self.cb_center = QComboBox(); self.cb_center.addItem("- Waiting -")
        grid.addWidget(self.cb_center, 0, 1)

        grid.addWidget(QLabel("Coordinating Ligand:"), 1, 0)
        self.cb_ligand = QComboBox(); self.cb_ligand.addItem("All")
        grid.addWidget(self.cb_ligand, 1, 1)

        grid.addWidget(QLabel("Cutoff Radius r_max (Å):"), 2, 0)
        self.spin_cutoff = QDoubleSpinBox()
        self.spin_cutoff.setRange(1.0, 15.0); self.spin_cutoff.setValue(3.0); self.spin_cutoff.setSingleStep(0.1)
        grid.addWidget(self.spin_cutoff, 2, 1)

        self.btn_calc = QPushButton("⚡ Evaluate Steinhardt Order Parameters")
        self.btn_calc.setObjectName("btnPrimary")
        self.btn_calc.setFixedHeight(40)
        self.btn_calc.setEnabled(False)
        self.btn_calc.clicked.connect(self.calculate_steinhardt)
        grid.addWidget(self.btn_calc, 3, 0, 1, 2)
        lay_left.addWidget(gb_setup)

        gb_metrics = QGroupBox("2. Ensemble Phase Order Metrics")
        lay_m = QVBoxLayout(gb_metrics)
        self.lbl_metrics = QLabel(
            "Mean q₄ Order  : -\n"
            "Mean q₆ Order  : -\n"
            "Dominant Order : -\n"
            "Mean Coord CN  : -\n"
            "Evaluated Sites: -"
        )
        self.lbl_metrics.setStyleSheet("font-family: 'Consolas', monospace; font-weight: bold; color: #4da6ff; font-size: 11px;")
        lay_m.addWidget(self.lbl_metrics)
        lay_left.addWidget(gb_metrics)
        lay_left.addStretch()

        lay_exp = QHBoxLayout()
        self.edit_exp = QLineEdit("Steinhardt_q4_q6_Report.txt")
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

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Atom Label", "Coord CN", "Order q₄", "Order q₆", "Symmetry / Phase"])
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
        self.cb_center.clear()
        self.cb_center.addItems(["All Atoms"] + unique_elems)
        self.cb_ligand.clear()
        self.cb_ligand.addItems(["All"] + unique_elems)
        if "O" in unique_elems:
            self.cb_ligand.setCurrentText("O")
        elif "S" in unique_elems:
            self.cb_ligand.setCurrentText("S")
        self.btn_calc.setEnabled(True)

    def calculate_steinhardt(self):
        if self.coords is None or not HAS_SCIPY:
            if not HAS_SCIPY: QMessageBox.critical(self, "Error", "SciPy is required for Spherical Harmonics.")
            return

        c_choice = self.cb_center.currentText()
        l_choice = self.cb_ligand.currentText()
        r_max = self.spin_cutoff.value()

        if c_choice == "All Atoms":
            center_indices = list(range(len(self.elements)))
        else:
            center_indices = list(np.where(self.elements == c_choice)[0])

        if not center_indices: return

        # 记录本次选择供完成后回调使用
        self._s_center = c_choice
        self._s_ligand = l_choice

        # 后台线程执行最耗时的 q4/q6 计算，避免阻塞界面
        self.btn_calc.setEnabled(False)
        self.btn_calc.setText("⏳ Computing Steinhardt ...")
        self._worker = _SteinhardtWorker(
            self.coords, self.elements, self.cell, center_indices,
            ligand_filter=l_choice, r_max=r_max
        )
        self._worker.setParent(self)
        self._worker.result.connect(self._on_steinhardt_done)
        self._worker.error.connect(lambda e: (
            self.btn_calc.setEnabled(True),
            self.btn_calc.setText("⚡ Evaluate Steinhardt Order Parameters"),
            QMessageBox.critical(self, "Error", e)
        ))
        self._worker.start()

    def _on_steinhardt_done(self, q4_arr, q6_arr, cn_arr, center_indices):
        self.btn_calc.setEnabled(True)
        self.btn_calc.setText("⚡ Evaluate Steinhardt Order Parameters")
        c_choice = self._s_center
        l_choice = self._s_ligand

        self.results_data = []
        phase_tags = []

        for i, c_idx in enumerate(center_indices):
            lbl = self.atom_labels[c_idx]
            cn = cn_arr[i]
            q4 = q4_arr[i]
            q6 = q6_arr[i]

            if cn == 0:
                phase = "Isolated / No Ligand"
            elif q6 < 0.15:
                phase = "Disordered / Liquid"
            elif cn == 6:
                phase = "Octahedral (CN=6)" if q4 > 0.10 else "Distorted Octahedron"
            elif cn == 4:
                phase = "Tetrahedral (CN=4)"
            elif q4 > 0.16 and q6 > 0.45:
                phase = "Close-Packed Crystalline"
            else:
                phase = "Ordered Polyhedron"

            self.results_data.append((lbl, cn, q4, q6, phase))
            phase_tags.append(phase)

        # 刷新表格
        self.table.setRowCount(len(self.results_data))
        for r, (lbl, cn, q4, q6, ph) in enumerate(self.results_data):
            self.table.setItem(r, 0, QTableWidgetItem(lbl))
            self.table.setItem(r, 1, QTableWidgetItem(str(cn)))
            self.table.setItem(r, 2, QTableWidgetItem(f"{q4:.4f}"))
            self.table.setItem(r, 3, QTableWidgetItem(f"{q6:.4f}"))
            self.table.setItem(r, 4, QTableWidgetItem(ph))
            for c in range(5): self.table.item(r, c).setTextAlignment(Qt.AlignmentFlag.AlignCenter)

        mean_q4 = np.mean(q4_arr)
        mean_q6 = np.mean(q6_arr)
        mean_cn = np.mean(cn_arr)
        dominant_phase = max(set(phase_tags), key=phase_tags.count) if phase_tags else "-"

        self.lbl_metrics.setText(
            f"Mean q₄ Order  : {mean_q4:.4f}\n"
            f"Mean q₆ Order  : {mean_q6:.4f}\n"
            f"Dominant Order : {dominant_phase}\n"
            f"Mean Coord CN  : {mean_cn:.2f}\n"
            f"Evaluated Sites: {len(self.results_data)} atoms"
        )

        # 绘制 q4 vs q6 相空间分布图
        self.fig.clf()
        ax = self.fig.add_subplot(111)

        # 规范化颜色范围
        vmin_val = np.min(q6_arr) - 0.05
        vmax_val = np.max(q6_arr) + 0.05
        if abs(vmax_val - vmin_val) < 1e-4:
            vmin_val -= 0.1
            vmax_val += 0.1

        sc = ax.scatter(q4_arr, q6_arr, c=q6_arr, cmap='viridis', vmin=vmin_val, vmax=vmax_val,
                        alpha=0.85, s=55, edgecolor='black', lw=0.7, zorder=3)
        cb = self.fig.colorbar(sc, ax=ax)
        
        # 彻底关闭色标科学计数法小偏移
        cb_formatter = ScalarFormatter(useOffset=False)
        cb.ax.yaxis.set_major_formatter(cb_formatter)
        cb.set_label("Steinhardt q₆ Order", fontsize=9.5)

        # 典型参考基准点
        ref_points = {
            'FCC': (0.190, 0.575),
            'HCP': (0.097, 0.485),
            'BCC': (0.036, 0.510),
            'Ideal Oct': (0.190, 0.350),
            'Disordered': (0.02, 0.10)
        }
        for name, (ref_x, ref_y) in ref_points.items():
            ax.scatter(ref_x, ref_y, marker='*', s=140, color='#e11d48', edgecolors='black', lw=1.0, zorder=4)
            ax.text(ref_x + 0.006, ref_y + 0.006, name, fontsize=8.0, fontweight='bold', color='#e11d48', zorder=5)

        # 🌟 采用 Unicode 纯净字符
        ax.axhline(0.30, color='gray', ls='--', lw=1.0, alpha=0.7, label='Order Threshold (q₆ = 0.30)')
        ax.set_title(f"Steinhardt Order Parameter Map (q₄ vs q₆) | {c_choice} - {l_choice}", fontsize=11, fontweight='bold')
        ax.set_xlabel("Local Orientational Order q₄", fontsize=10)
        ax.set_ylabel("Local Orientational Order q₆", fontsize=10)
        
        # 关闭主轴的偏移量
        ax.xaxis.set_major_formatter(ScalarFormatter(useOffset=False))
        ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))

        ax.set_xlim(-0.02, max(0.35, float(np.max(q4_arr)) + 0.05))
        ax.set_ylim(-0.02, max(0.65, float(np.max(q6_arr)) + 0.05))
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.legend(loc='lower right', fontsize=8.0)

        self.fig.tight_layout()
        self.canvas.draw()
        QMessageBox.information(self, "Success", f"Steinhardt parameters evaluated for {len(self.results_data)} sites!")

    def export_report(self):
        if not self.results_data: return
        fname, _ = QFileDialog.getSaveFileName(self, "Save Steinhardt Report", self.edit_exp.text(), "*.txt")
        if fname:
            with open(fname, 'w', encoding='utf-8') as f:
                f.write("=== Local Steinhardt Order Parameters (q4, q6) & Phase Identification ===\n")
                f.write(self.lbl_metrics.text() + "\n\n")
                f.write(f"{'Atom':<12}\t{'CN':<6}\t{'q4':<12}\t{'q6':<12}\t{'Phase_State':<22}\n")
                for lbl, cn, q4, q6, ph in self.results_data:
                    f.write(f"{lbl:<12}\t{cn:<6d}\t{q4:<12.5f}\t{q6:<12.5f}\t{ph:<22}\n")
            QMessageBox.information(self, "Success", "Steinhardt report exported successfully!")