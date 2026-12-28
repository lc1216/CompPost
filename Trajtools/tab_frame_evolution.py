"""逐帧 RDF / Voronoi 指标演化 tab。

纯计算内核位于 :mod:`Trajtools.analysis`（``compute_frame_series``），
借助 :class:`Trajtools.trajectory.TrajectoryFrames` 的逐帧访问，把静态分析扩展成
时间序列：

* ``RDF: Coordination N(r_cut)`` —— 截断半径内的累积配位数
* ``Voronoi: Mean Cell Volume`` —— 平均 Voronoi 胞体积
* ``Voronoi: Dominant-Index Fraction`` —— 该帧内最常见拓扑指数所占比例（均匀性）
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
from Trajtools.analysis import (
    METRICS,
    RDF_METRIC,
    NETWORK_CLUSTER_METRIC,
    VOR_FRAC_METRIC,
    VOR_VOL_METRIC,
    compute_frame_series,
)


class Tab_FrameEvolution(QWidget):
    """RDF / Voronoi 指标的逐帧演化。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.trajectory = None
        self.series = None
        self._worker = None
        self.init_ui()

    def closeEvent(self, event):
        """关闭时终止仍在运行的演化计算线程。"""
        from comppost_core.worker import shutdown_worker
        w = getattr(self, '_worker', None)
        shutdown_worker(w)
        if w is not None:
            w.deleteLater()
            self._worker = None
        super().closeEvent(event)

    # -- UI ---------------------------------------------------------------
    def init_ui(self):
        lay = QHBoxLayout(self)
        panel = QWidget(); panel.setFixedWidth(340)
        lay_left = QVBoxLayout(panel)

        gb = QGroupBox("1. Frame-wise RDF / Voronoi")
        grid = QGridLayout(gb)

        grid.addWidget(QLabel("Metric:"), 0, 0)
        self.cb_metric = QComboBox()
        grid.addWidget(self.cb_metric, 0, 1)

        grid.addWidget(QLabel("Center Species:"), 1, 0)
        self.cb_center = QComboBox(); self.cb_center.addItem("- Waiting -")
        grid.addWidget(self.cb_center, 1, 1)

        grid.addWidget(QLabel("Ligand:"), 2, 0)
        self.cb_ligand = QComboBox(); self.cb_ligand.addItem("- Waiting -")
        grid.addWidget(self.cb_ligand, 2, 1)

        grid.addWidget(QLabel("Cutoff R (Å):"), 3, 0)
        self.spin_rcut = QDoubleSpinBox()
        self.spin_rcut.setRange(1.0, 8.0); self.spin_rcut.setValue(3.0)
        self.spin_rcut.setSingleStep(0.1)
        grid.addWidget(self.spin_rcut, 3, 1)

        # 先建好全部控件再填充/连接，避免 addItems 触发回调时属性尚未定义
        self.cb_metric.addItems(METRICS)
        self.cb_metric.currentIndexChanged.connect(self._on_metric_changed)
        self._on_metric_changed(self.cb_metric.currentIndex())

        self.btn_calc = QPushButton("⚡ Run Frame-wise Analysis")
        self.btn_calc.setObjectName("btnPrimary")
        self.btn_calc.setFixedHeight(40)
        self.btn_calc.setEnabled(False)
        self.btn_calc.clicked.connect(self.calculate_evolution)
        grid.addWidget(self.btn_calc, 4, 0, 1, 2)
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
        self.fig = Figure(figsize=(6, 4.2), dpi=100)
        self.canvas = FigureCanvas(self.fig)
        lay_r.addWidget(self.canvas)

        lay.addWidget(panel)
        lay.addWidget(right, 1)

    def _on_metric_changed(self, _index):
        # RDF / 键长 / 配体交换都需要截断半径；仅 Voronoi 指标不需要
        self.spin_rcut.setEnabled(
            self.cb_metric.currentText() not in
            (VOR_VOL_METRIC, VOR_FRAC_METRIC, NETWORK_CLUSTER_METRIC))

    # -- 数据通道 ---------------------------------------------------------
    def set_trajectory(self, trajectory):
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

        traj = self.trajectory
        metric = self.cb_metric.currentText()
        center = self.cb_center.currentText()
        ligand = self.cb_ligand.currentText()
        r_cut = self.spin_rcut.value()

        self.btn_calc.setEnabled(False)
        self.btn_calc.setText("⏳ Computing frame series ...")
        self._worker = FunctionWorker(
            lambda: compute_frame_series(
                traj, metric, center, ligand, r_cut,
                cancel_check=lambda: self._worker is not None and self._worker.isInterruptionRequested()),
            required_fields=('y', 'metric', 'center', 'ligand', 'n_sites'), label='FrameSeries',
            parent=self)
        self._worker.result.connect(self._on_series_done)
        self._worker.error.connect(self._on_series_error)
        self._worker.start()

    def _reset_series_button(self):
        self.btn_calc.setEnabled(True)
        self.btn_calc.setText("⚡ Run Frame-wise Analysis")

    def _on_series_error(self, msg):
        self._reset_series_button()
        QMessageBox.critical(self, "Frame Evolution Error", msg)

    def _on_series_done(self, payload):
        self._reset_series_button()
        if not payload:
            return

        self.series = payload
        y = payload["y"]
        valid = np.isfinite(y)
        if not np.any(valid):
            self.lbl_metrics.setText("All frames produced no valid value.")
            return

        x = np.arange(len(y))
        mean_v = float(np.nanmean(y))
        std_v = float(np.nanstd(y))

        self.lbl_metrics.setText(
            f"Frames   : {len(y)}\n"
            f"Metric   : {payload['metric']}\n"
            f"Center   : {payload['center']} ({payload['n_sites']} sites)\n"
            f"Ligand   : {payload['ligand']}\n"
            f"Mean     : {mean_v:.4f}\n"
            f"Std      : {std_v:.4f}\n"
            f"Min/Max  : {np.nanmin(y):.4f} / {np.nanmax(y):.4f}"
        )

        self.fig.clf()
        ax = self.fig.add_subplot(111)
        ax.plot(x[valid], y[valid], '-o', color='#0284c7', lw=1.6, ms=3.5,
                label=payload['metric'])
        ax.axhline(mean_v, color='#e11d48', ls='--', lw=1.2, label=f'Mean: {mean_v:.4f}')
        ax.fill_between(x[valid], mean_v - std_v, mean_v + std_v,
                        color='#0284c7', alpha=0.10)
        ax.set_title(f"Frame-wise Evolution - {payload['metric']}",
                     fontsize=10.5, fontweight='bold')
        ax.set_xlabel("Aligned Frame Index")
        ax.set_ylabel(payload['metric'])
        ax.grid(True, ls='--', alpha=0.5)
        ax.legend(loc='best', fontsize=8)
        ax.xaxis.set_major_formatter(ScalarFormatter(useOffset=False))
        ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
        self.fig.tight_layout()
        self.canvas.draw()
