"""逐帧配位 / Voronoi / 键长 / 网络指标演化 tab。

纯计算内核位于 :mod:`Trajtools.analysis`（``compute_frame_series``），
借助 :class:`Trajtools.trajectory.TrajectoryFrames` 的逐帧访问，把静态分析扩展成
时间序列：

* ``RDF: Mean Coordination N(r_cut)`` —— 截断半径内的平均配位数
* ``Voronoi: Mean Cell Volume`` —— 平均 Voronoi 胞体积
* ``Voronoi: Dominant-Index Fraction`` —— 全邻居拓扑指数中最常见者所占比例
* ``Coordination: Mean Bond Length`` —— 第一配位层平均键长
* ``Bond Dynamics: Ligand Exchange per Site`` —— 每中心位点的壳层成员变化数
* ``Network: Largest Shared-Ligand Cluster Fraction`` —— 共享配体多面体网络的最大团簇占比
"""
import numpy as np

from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QPushButton,
                             QLabel, QMessageBox, QGroupBox, QComboBox, QDoubleSpinBox,
                             QSpinBox)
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
    VORONOI_METRICS,
    NETWORK_CLUSTER_METRIC,
    VOR_FRAC_METRIC,
    VOR_VOL_METRIC,
    BOND_LENGTH_METRIC,
    EXCHANGE_METRIC,
    compute_frame_series,
)

_MAX_DEFAULT_SAMPLES = 200
_METRIC_TIPS = {
    RDF_METRIC: (
        "Mean number of selected ligand atoms within R of each center. "
        "This is an integrated coordination number, not a full g(r) curve."),
    VOR_VOL_METRIC: (
        "Expensive per frame. Mean periodic Voronoi cell volume per center atom. "
        "Uses all neighboring atoms; useful for local density fluctuations."),
    VOR_FRAC_METRIC: (
        "Expensive per frame. Fraction of center atoms sharing the most common full-neighbor "
        "Voronoi index <n3,n4,n5,n6>. Measures local topology uniformity."),
    BOND_LENGTH_METRIC: (
        "Mean length of all center-ligand contacts within the cutoff. "
        "Sensitive to the chosen cutoff and first-shell definition."),
    EXCHANGE_METRIC: (
        "Mean number of first-shell membership changes per center and "
        "original stored-frame interval. Coarse: hidden recrossings are lost."),
    NETWORK_CLUSTER_METRIC: (
        "Nodes are center atoms; two nodes are connected when their cutoff "
        "coordination shells share at least one selected ligand. Reports the "
        "largest connected cluster size divided by the number of centers."),
}


class Tab_FrameEvolution(QWidget):
    """配位 / Voronoi / 键长 / 网络的逐帧演化。"""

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

        gb = QGroupBox("1. Frame-wise Structural Evolution")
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

        grid.addWidget(QLabel("Frame Stride:"), 4, 0)
        self.spin_stride = QSpinBox()
        self.spin_stride.setRange(1, 1)
        self.spin_stride.setValue(1)
        self.spin_stride.setToolTip(
            "Compute every Nth aligned frame (1 = all frames). "
            "Long trajectories default to about 200 samples; set 1 for full resolution.")
        self.spin_stride.valueChanged.connect(self._update_sampling_label)
        grid.addWidget(self.spin_stride, 4, 1)

        self.lbl_sampling = QLabel("Sampling: -")
        self.lbl_sampling.setStyleSheet("color: #0284c7; font-weight: bold;")
        self.lbl_sampling.setWordWrap(True)
        grid.addWidget(self.lbl_sampling, 5, 0, 1, 2)

        # 先建好全部控件再填充/连接，避免 addItems 触发回调时属性尚未定义
        self.cb_metric.addItems(METRICS)
        self.cb_metric.currentIndexChanged.connect(self._on_metric_changed)
        self._on_metric_changed(self.cb_metric.currentIndex())

        self.btn_calc = QPushButton("⚡ Run Frame-wise Analysis")
        self.btn_calc.setObjectName("btnPrimary")
        self.btn_calc.setFixedHeight(40)
        self.btn_calc.setEnabled(False)
        self.btn_calc.clicked.connect(self.calculate_evolution)
        grid.addWidget(self.btn_calc, 6, 0, 1, 2)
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
        metric = self.cb_metric.currentText()
        is_voronoi = metric in VORONOI_METRICS
        # Voronoi 体积与拓扑指数使用全部近邻，不受配体/截断半径选择影响。
        self.spin_rcut.setEnabled(not is_voronoi)
        self.cb_ligand.setEnabled(not is_voronoi)
        self.cb_metric.setToolTip(_METRIC_TIPS.get(metric, ""))

    def _update_sampling_label(self, *_args):
        trajectory = getattr(self, 'trajectory', None)
        if trajectory is None or trajectory.n_frames == 0:
            if hasattr(self, 'lbl_sampling'):
                self.lbl_sampling.setText("Sampling: -")
            return
        n_frames = trajectory.n_frames
        stride = self.spin_stride.value()
        n_sampled = len(range(0, n_frames, stride))
        self.lbl_sampling.setText(
            f"Sampling: {n_sampled} / {n_frames} frames (every {stride})")

    # -- 数据通道 ---------------------------------------------------------
    def set_trajectory(self, trajectory):
        self.trajectory = trajectory
        if trajectory is None or trajectory.n_frames == 0:
            self.spin_stride.setRange(1, 1)
            self.spin_stride.setValue(1)
            self.btn_calc.setEnabled(False)
            self.lbl_metrics.setText("No aligned frames.\n请同时载入 XYZ 轨迹与 .cell/.out 晶格文件。")
            self._update_sampling_label()
            return

        elements, _labels = trajectory.symbols_and_labels()
        unique = list(dict.fromkeys(elements))
        self.cb_center.clear(); self.cb_center.addItems(unique)
        self.cb_ligand.clear(); self.cb_ligand.addItems(["All"] + unique)
        for guess in ("O", "S", "F", "Cl"):
            if guess in unique:
                self.cb_ligand.setCurrentText(guess)
                break
        n_frames = trajectory.n_frames
        default_stride = max(
            1, int(np.ceil(n_frames / float(_MAX_DEFAULT_SAMPLES))))
        self.spin_stride.setRange(1, n_frames)
        self.spin_stride.setValue(default_stride)
        self._update_sampling_label()
        self.btn_calc.setEnabled(True)
        self.lbl_metrics.setText(
            f"Trajectory: {n_frames} aligned frames.\n"
            f"Default sampling: every {default_stride} frame(s); "
            "set Frame Stride = 1 for all frames.")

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
        frame_stride = self.spin_stride.value()

        self.btn_calc.setEnabled(False)
        self.btn_calc.setText("⏳ Computing frame series ...")
        self._worker = FunctionWorker(
            lambda: compute_frame_series(
                traj, metric, center, ligand, r_cut, frame_stride=frame_stride,
                cancel_check=lambda: self._worker is not None and self._worker.isInterruptionRequested()),
            required_fields=('y', 'metric', 'center', 'ligand', 'n_sites',
                             'frame_indices', 'steps', 'frame_stride',
                             'n_frames_total'),
            label='FrameSeries',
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
        x = np.asarray(payload.get("frame_indices", np.arange(len(y))), dtype=float)
        valid = np.isfinite(y)
        if not np.any(valid):
            self.lbl_metrics.setText(
                f"Sampled  : {len(y)} / {payload.get('n_frames_total', len(y))} frames\n"
                "All frames produced no valid value.")
            return

        mean_v = float(np.nanmean(y))
        std_v = float(np.nanstd(y))

        self.lbl_metrics.setText(
            f"Sampled  : {len(y)} / {payload.get('n_frames_total', len(y))} frames\n"
            f"Stride   : {payload.get('frame_stride', 1)}\n"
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
