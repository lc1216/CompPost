"""逐帧 Steinhardt 序参量演化 tab。

把 Trajtools 原本「单帧静态」的 Steinhardt 分析扩展为**时间序列**：
借助 :class:`Trajtools.trajectory.TrajectoryFrames` 的逐帧访问，对每一帧求
q4 / q6 并对中心原子取平均与标准差，从而观察有序度的演化与涨落。
"""
import numpy as np

from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QPushButton,
                             QLabel, QMessageBox, QGroupBox, QComboBox, QDoubleSpinBox)
from PyQt6.QtCore import Qt
import matplotlib
matplotlib.use('qtagg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.ticker import ScalarFormatter

from Trajtools.compute_worker import FunctionWorker
from Trajtools.tab_steinhardt import compute_local_steinhardt, HAS_SCIPY


class Tab_OrderEvolution(QWidget):
    """逐帧 q4 / q6 演化：静态快照 -> 时间序列。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.trajectory = None
        self.series = None
        self._worker = None
        self.init_ui()

    def closeEvent(self, event):
        """关闭时终止仍在运行的演化计算线程。"""
        w = getattr(self, '_worker', None)
        if w is not None and w.isRunning():
            w.requestInterruption()
            w.wait(3000)
            w.deleteLater()
            self._worker = None
        super().closeEvent(event)

    # -- UI ---------------------------------------------------------------
    def init_ui(self):
        lay = QHBoxLayout(self)
        panel = QWidget(); panel.setFixedWidth(340)
        lay_left = QVBoxLayout(panel)

        gb = QGroupBox("1. Order Parameter Evolution")
        grid = QGridLayout(gb)
        grid.addWidget(QLabel("Center Species:"), 0, 0)
        self.cb_center = QComboBox(); self.cb_center.addItem("- Waiting for trajectory -")
        grid.addWidget(self.cb_center, 0, 1)

        grid.addWidget(QLabel("Ligand:"), 1, 0)
        self.cb_ligand = QComboBox(); self.cb_ligand.addItem("- Waiting for trajectory -")
        grid.addWidget(self.cb_ligand, 1, 1)

        grid.addWidget(QLabel("Cutoff R_max (Å):"), 2, 0)
        self.spin_rmax = QDoubleSpinBox()
        self.spin_rmax.setRange(1.0, 8.0); self.spin_rmax.setValue(3.5)
        self.spin_rmax.setSingleStep(0.1)
        grid.addWidget(self.spin_rmax, 2, 1)

        self.btn_calc = QPushButton("⚡ Run Per-Frame q4/q6 Evolution")
        self.btn_calc.setObjectName("btnPrimary")
        self.btn_calc.setFixedHeight(40)
        self.btn_calc.setEnabled(False)
        self.btn_calc.clicked.connect(self.calculate_evolution)
        grid.addWidget(self.btn_calc, 3, 0, 1, 2)
        lay_left.addWidget(gb)

        gb_m = QGroupBox("2. Metrics")
        lay_m = QVBoxLayout(gb_m)
        self.lbl_metrics = QLabel("No trajectory loaded.")
        self.lbl_metrics.setStyleSheet("font-family: Consolas; font-size: 11px;")
        self.lbl_metrics.setWordWrap(True)
        lay_m.addWidget(self.lbl_metrics)
        lay_left.addWidget(gb_m)
        lay_left.addStretch()

        right = QWidget()
        lay_r = QVBoxLayout(right)
        lay_r.setContentsMargins(0, 0, 0, 0)
        self.fig = Figure(figsize=(6, 4.4), dpi=100)
        self.canvas = FigureCanvas(self.fig)
        lay_r.addWidget(self.canvas)

        lay.addWidget(panel)
        lay.addWidget(right, 1)

    # -- 数据通道 ---------------------------------------------------------
    def set_trajectory(self, trajectory):
        """接收轨迹通道；``None`` 或空轨迹时禁用计算。"""
        self.trajectory = trajectory
        if trajectory is None or trajectory.n_frames == 0:
            self.btn_calc.setEnabled(False)
            self.lbl_metrics.setText("No aligned frames.\n请同时载入 XYZ 轨迹与 .cell/.out 晶格文件。")
            return

        elements, _labels = trajectory.symbols_and_labels()
        unique = list(dict.fromkeys(elements))
        self.cb_center.clear(); self.cb_center.addItems(unique)
        self.cb_ligand.clear(); self.cb_ligand.addItems(["All"] + unique)
        for guess in ("O", "S", "F", "Cl"):
            if guess in unique:
                self.cb_ligand.setCurrentText(guess)
                break
        self.btn_calc.setEnabled(True)
        self.lbl_metrics.setText(f"Trajectory: {trajectory.n_frames} aligned frames.")

    # -- 计算 -------------------------------------------------------------
    def calculate_evolution(self):
        if self.trajectory is None:
            QMessageBox.warning(self, "Warning", "请先载入 XYZ 轨迹与晶格文件。")
            return
        if not HAS_SCIPY:
            QMessageBox.critical(self, "Error", "SciPy is required for spherical harmonics.")
            return

        center = self.cb_center.currentText()
        ligand = self.cb_ligand.currentText()
        r_max = self.spin_rmax.value()
        traj = self.trajectory

        self.btn_calc.setEnabled(False)
        self.btn_calc.setText("⏳ Computing evolution ...")
        self._worker = FunctionWorker(
            lambda: self._compute_evolution(traj, center, ligand, r_max), parent=self)
        self._worker.result.connect(self._on_evolution_done)
        self._worker.error.connect(self._on_evolution_error)
        self._worker.start()

    @staticmethod
    def _compute_evolution(trajectory, center_elem, ligand_filter, r_max):
        """逐帧计算 q4/q6（对中心原子取平均与标准差）。不访问 Qt 控件。"""
        elements, _labels = trajectory.symbols_and_labels()
        center_indices = list(np.where(elements == center_elem)[0])
        if not center_indices:
            raise ValueError(f"轨迹中没有 {center_elem!r} 原子")

        q4_frames, q6_frames, cn_frames = [], [], []
        for _i, cell, _els, coords in trajectory.iter_frames():
            q, cn_arr = compute_local_steinhardt(
                coords, elements, cell, center_indices,
                ligand_filter=ligand_filter, r_max=r_max, l_list=(4, 6))
            q4_frames.append(np.asarray(q[4], dtype=float))
            q6_frames.append(np.asarray(q[6], dtype=float))
            cn_frames.append(float(np.mean(cn_arr)))

        q4_all = np.vstack(q4_frames)          # (n_frames, n_sites)
        q6_all = np.vstack(q6_frames)

        return {
            "q4_mean": q4_all.mean(axis=1),
            "q4_std": q4_all.std(axis=1),
            "q6_mean": q6_all.mean(axis=1),
            "q6_std": q6_all.std(axis=1),
            "cn_mean": np.asarray(cn_frames),
            "steps": list(trajectory.steps),
            "center": center_elem,
            "ligand": ligand_filter,
            "n_sites": len(center_indices),
        }

    def _reset_evolution_button(self):
        self.btn_calc.setEnabled(True)
        self.btn_calc.setText("⚡ Run Per-Frame q4/q6 Evolution")

    def _on_evolution_error(self, msg):
        self._reset_evolution_button()
        QMessageBox.critical(self, "Evolution Error", msg)

    def _on_evolution_done(self, payload):
        self._reset_evolution_button()
        if not payload:
            return

        self.series = payload
        q4, q4s = payload["q4_mean"], payload["q4_std"]
        q6, q6s = payload["q6_mean"], payload["q6_std"]
        x = np.arange(len(q4))

        self.lbl_metrics.setText(
            f"Frames      : {len(q4)}\n"
            f"Center      : {payload['center']} ({payload['n_sites']} sites)\n"
            f"Ligand      : {payload['ligand']}\n"
            f"q4 mean±std : {q4.mean():.4f} ± {q4.std():.4f}\n"
            f"q6 mean±std : {q6.mean():.4f} ± {q6.std():.4f}\n"
            f"Mean CN     : {payload['cn_mean'].mean():.2f}"
        )

        self.fig.clf()
        ax1 = self.fig.add_subplot(211)
        ax2 = self.fig.add_subplot(212)

        ax1.plot(x, q4, color='#0284c7', lw=1.8, label='q₄ (mean)')
        ax1.fill_between(x, q4 - q4s, q4 + q4s, color='#0284c7', alpha=0.18)
        ax1.set_ylabel("q₄")
        ax1.grid(True, ls='--', alpha=0.5)
        ax1.legend(loc='upper right', fontsize=8)
        ax1.set_title(
            f"Per-Frame Steinhardt Order Evolution ({payload['center']}-{payload['ligand']})",
            fontsize=10.5, fontweight='bold')

        ax2.plot(x, q6, color='#f59e0b', lw=1.8, label='q₆ (mean)')
        ax2.fill_between(x, q6 - q6s, q6 + q6s, color='#f59e0b', alpha=0.18)
        ax2.set_ylabel("q₆")
        ax2.set_xlabel("Aligned Frame Index")
        ax2.grid(True, ls='--', alpha=0.5)
        ax2.legend(loc='upper right', fontsize=8)

        for ax in (ax1, ax2):
            ax.xaxis.set_major_formatter(ScalarFormatter(useOffset=False))
            ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))

        self.fig.tight_layout()
        self.canvas.draw()
