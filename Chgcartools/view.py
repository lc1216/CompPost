import os
import numpy as np
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, 
                             QPushButton, QLabel, QFileDialog, QMessageBox, 
                             QGroupBox, QComboBox, QCheckBox, QDoubleSpinBox, 
                             QSpinBox, QTabWidget, QSlider, QScrollArea)
from PyQt6.QtCore import Qt, QTimer
import matplotlib
matplotlib.use('qtagg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
import matplotlib.colors as mcolors

from Chgcartools.core import ChgcarParser
from Chgcartools.worker import ChgcarLoadWorker
from Chgcartools.plots import ChgcarPlotMixin

class ChgcarMainWidget(ChgcarPlotMixin, QWidget):
    def __init__(self, parent_widget=None):
        super().__init__(parent_widget)
        self.structure = None
        self.total_grid = None
        self.diff_grid = None
        self.is_locpot = False
        self.current_curve_data = {}
        
        # Bader 电荷相关存储 (ZVAL-CHARGE 列)
        self.bader_elements = []
        self.bader_coords = None
        self.bader_net_charges = None
        
        self.diff_paths = {'ab': '', 'a': '', 'b': ''}
        self.worker = None
        self._slice_timer = QTimer(self)
        self._slice_timer.setSingleShot(True)
        self._slice_timer.setInterval(40)
        self._slice_timer.timeout.connect(self.render_2d_slice)
        self.init_ui()

    def closeEvent(self, event):
        """控件关闭时优雅终止仍在运行的后台文件解析/差分计算线程。"""
        from comppost_core.worker import shutdown_worker
        w = getattr(self, 'worker', None)
        shutdown_worker(w)
        if w is not None:
            w.deleteLater()
            self.worker = None
        super().closeEvent(event)

    def init_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(10)

        # ================= 左侧滚动控制面板 =================
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(440)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        
        panel_left = QWidget()
        lay_left = QVBoxLayout(panel_left)
        lay_left.setSpacing(10)
        lay_left.setContentsMargins(4, 4, 8, 4)

        # 1. 数据载入（单文件 / 三端差分电荷载入 Tab）
        gb_io = QGroupBox("1. File Input & Calculation Mode")
        lay_io = QVBoxLayout(gb_io)
        self.tab_io = QTabWidget()

        w_single = QWidget()
        lay_single = QVBoxLayout(w_single)
        self.btn_load_single = QPushButton("📂 Load CHGCAR / LOCPOT")
        self.btn_load_single.setFixedHeight(32)
        self.btn_load_single.clicked.connect(self.load_single_file)
        self.lbl_file = QLabel("No file loaded...")
        self.lbl_file.setStyleSheet("color: #64748b; font-size: 11px;")
        lay_single.addWidget(self.btn_load_single)
        lay_single.addWidget(self.lbl_file)
        self.tab_io.addTab(w_single, "Single File")

        w_diff = QWidget()
        lay_diff = QGridLayout(w_diff)
        self.btn_ab = QPushButton("AB (Complex)")
        self.btn_a = QPushButton("A (Host)")
        self.btn_b = QPushButton("B (Adsorbate)")
        self.lbl_ab = QLabel("None"); self.lbl_ab.setStyleSheet("font-size: 10px; color: gray;")
        self.lbl_a = QLabel("None"); self.lbl_a.setStyleSheet("font-size: 10px; color: gray;")
        self.lbl_b = QLabel("None"); self.lbl_b.setStyleSheet("font-size: 10px; color: gray;")
        
        self.btn_ab.clicked.connect(lambda: self.select_diff_file('ab', self.lbl_ab))
        self.btn_a.clicked.connect(lambda: self.select_diff_file('a', self.lbl_a))
        self.btn_b.clicked.connect(lambda: self.select_diff_file('b', self.lbl_b))
        
        lay_diff.addWidget(self.btn_ab, 0, 0); lay_diff.addWidget(self.lbl_ab, 0, 1)
        lay_diff.addWidget(self.btn_a, 1, 0); lay_diff.addWidget(self.lbl_a, 1, 1)
        lay_diff.addWidget(self.btn_b, 2, 0); lay_diff.addWidget(self.lbl_b, 2, 1)
        
        self.btn_exec_diff = QPushButton("⚡ Execute Difference (AB - A - B)")
        self.btn_exec_diff.setObjectName("btnPrimary")
        self.btn_exec_diff.clicked.connect(self.load_diff_files)
        lay_diff.addWidget(self.btn_exec_diff, 3, 0, 1, 2)
        self.tab_io.addTab(w_diff, "Δρ (AB - A - B)")

        lay_io.addWidget(self.tab_io)
        self.lbl_grid_info = QLabel("Grid: N/A | Lattice: N/A")
        self.lbl_grid_info.setStyleSheet("color: #0284c7; font-weight: bold; font-size: 11px;")
        lay_io.addWidget(self.lbl_grid_info)
        lay_left.addWidget(gb_io)

        # 🌟 2. Bader 电荷 (支持 .out, .dat, .txt)
        gb_bader = QGroupBox("2. Bader Charge (ZVAL-CHARGE Column)")
        lay_bader = QGridLayout(gb_bader)
        self.btn_load_bader = QPushButton("📂 Load Bader File (*.out / *.dat)")
        self.btn_load_bader.clicked.connect(self.load_bader_acf)
        self.lbl_bader_info = QLabel("Bader: Not Loaded")
        self.lbl_bader_info.setStyleSheet("font-size: 11px; color: #64748b;")
        lay_bader.addWidget(self.btn_load_bader, 0, 0, 1, 3)
        lay_bader.addWidget(self.lbl_bader_info, 1, 0, 1, 3)

        self.chk_show_bader = QCheckBox("Overlay Net Charge Bubbles")
        self.chk_show_bader.setChecked(False)
        self.chk_show_bader.toggled.connect(self.render_2d_slice)
        lay_bader.addWidget(self.chk_show_bader, 2, 0)

        lay_bader.addWidget(QLabel("Cut Tol. (Å):"), 2, 1)
        self.spin_bader_tol = QDoubleSpinBox()
        self.spin_bader_tol.setRange(0.2, 5.0); self.spin_bader_tol.setValue(1.5); self.spin_bader_tol.setSingleStep(0.2)
        self.spin_bader_tol.valueChanged.connect(self.render_2d_slice)
        lay_bader.addWidget(self.spin_bader_tol, 2, 2)
        lay_left.addWidget(gb_bader)

        # 3. 1D 积分投影与界面偶极/带阶分析
        gb_axis = QGroupBox("3. 1D Profile & Band Alignment")
        lay_axis = QGridLayout(gb_axis)
        
        lay_axis.addWidget(QLabel("Projection Axis:"), 0, 0)
        self.cb_axis = QComboBox()
        self.cb_axis.addItems(["c-axis (沿 z 截面)", "a-axis (沿 x 截面)", "b-axis (沿 y 截面)"])
        self.cb_axis.currentIndexChanged.connect(self.calculate_profile)
        lay_axis.addWidget(self.cb_axis, 0, 1)

        lay_axis.addWidget(QLabel("Channel / Component:"), 1, 0)
        self.cb_channel = QComboBox()
        self.cb_channel.addItems(["Total Charge / Potential", "Spin Density (ρ_up - ρ_dw)"])
        self.cb_channel.currentIndexChanged.connect(self.calculate_profile)
        lay_axis.addWidget(self.cb_channel, 1, 1)

        lay_axis.addWidget(QLabel("Macro Avg. Width L (Å):"), 2, 0)
        self.spin_macro_w = QDoubleSpinBox()
        self.spin_macro_w.setRange(0.0, 15.0); self.spin_macro_w.setValue(0.0); self.spin_macro_w.setSingleStep(0.2)
        self.spin_macro_w.setSpecialValueText("0.0 (Off)")
        self.spin_macro_w.valueChanged.connect(self.calculate_profile)
        lay_axis.addWidget(self.spin_macro_w, 2, 1)

        lay_axis.addWidget(QLabel("Fermi Level E_F (eV):"), 3, 0)
        self.spin_fermi = QDoubleSpinBox()
        self.spin_fermi.setRange(-50.0, 50.0); self.spin_fermi.setValue(0.0); self.spin_fermi.setSingleStep(0.1)
        self.spin_fermi.valueChanged.connect(self.update_metrics_panel)
        lay_axis.addWidget(self.spin_fermi, 3, 1)

        self.chk_cum_electrons = QCheckBox("Show Cumulative / Transfer Integral")
        self.chk_cum_electrons.setChecked(False)
        self.chk_cum_electrons.toggled.connect(self.render_1d_plot)
        lay_axis.addWidget(self.chk_cum_electrons, 4, 0, 1, 2)
        lay_left.addWidget(gb_axis)

        # 4. 2D 切片几何与晶面指数控制中心
        gb_2d = QGroupBox("4. 2D Cross-Section Controls (切面控制)")
        lay_2d = QGridLayout(gb_2d)

        lay_2d.addWidget(QLabel("Slice Orientation:"), 0, 0)
        self.cb_slice_mode = QComboBox()
        self.cb_slice_mode.addItems(["Principal Axis (a/b/c 晶轴切面)", "Miller Index (h k l 任意晶面)"])
        self.cb_slice_mode.currentIndexChanged.connect(self._on_slice_mode_changed)
        lay_2d.addWidget(self.cb_slice_mode, 0, 1)

        lay_hkl = QHBoxLayout()
        self.spin_h = QSpinBox(); self.spin_h.setRange(-20, 20); self.spin_h.setValue(1)
        self.spin_k = QSpinBox(); self.spin_k.setRange(-20, 20); self.spin_k.setValue(1)
        self.spin_l = QSpinBox(); self.spin_l.setRange(-20, 20); self.spin_l.setValue(0)
        lay_hkl.addWidget(QLabel("h:")); lay_hkl.addWidget(self.spin_h)
        lay_hkl.addWidget(QLabel("k:")); lay_hkl.addWidget(self.spin_k)
        lay_hkl.addWidget(QLabel("l:")); lay_hkl.addWidget(self.spin_l)
        
        self.w_hkl_container = QWidget()
        self.w_hkl_container.setLayout(lay_hkl)
        self.w_hkl_container.setVisible(False)
        lay_2d.addWidget(QLabel("Miller Indices:"), 1, 0)
        lay_2d.addWidget(self.w_hkl_container, 1, 1)

        self.spin_h.valueChanged.connect(self.render_2d_slice)
        self.spin_k.valueChanged.connect(self.render_2d_slice)
        self.spin_l.valueChanged.connect(self.render_2d_slice)

        lay_2d.addWidget(QLabel("Slice Position (Frac):"), 2, 0)
        lay_pos_input = QHBoxLayout()
        self.spin_slice_pos = QDoubleSpinBox()
        self.spin_slice_pos.setRange(0.000, 1.000)
        self.spin_slice_pos.setDecimals(3)
        self.spin_slice_pos.setSingleStep(0.005)
        self.spin_slice_pos.setValue(0.500)
        self.spin_slice_pos.valueChanged.connect(self._on_spin_slice_changed)
        lay_pos_input.addWidget(self.spin_slice_pos)
        lay_2d.addLayout(lay_pos_input, 2, 1)

        self.slider_slice = QSlider(Qt.Orientation.Horizontal)
        self.slider_slice.setRange(0, 1000); self.slider_slice.setValue(500)
        self.slider_slice.valueChanged.connect(self._on_slider_moved)
        lay_2d.addWidget(self.slider_slice, 3, 0, 1, 2)
        lay_left.addWidget(gb_2d)

        # 5. 顶刊论文级渲染与美化配色引擎
        gb_style = QGroupBox("5. Journal Art Style & Colormap Rendering")
        lay_style = QGridLayout(gb_style)

        lay_style.addWidget(QLabel("Colormap Palette:"), 0, 0)
        self.cb_cmap = QComboBox()
        self.cb_cmap.addItems([
            "RdBu_r (Nature Reviews Diverging)",
            "bwr (Classic Polarization Red-Blue)",
            "coolwarm (Advanced Materials Thermal)",
            "viridis (Science High-Dynamic Uniform)",
            "plasma (High-Contrast Perceptual)",
            "inferno (Vibrant Flame Glow)",
            "turbo (Google High-Resolution Spectral)",
            "jet (Legacy Multi-Color Gradient)"
        ])
        self.cb_cmap.currentIndexChanged.connect(self.render_2d_slice)
        lay_style.addWidget(self.cb_cmap, 0, 1)

        self.chk_center_zero = QCheckBox("Symmetric Zero Balance (Center at 0)")
        self.chk_center_zero.setChecked(True)
        self.chk_center_zero.toggled.connect(self.render_2d_slice)
        lay_style.addWidget(self.chk_center_zero, 1, 0, 1, 2)

        lay_style.addWidget(QLabel("Contour Levels:"), 2, 0)
        self.spin_contour_lv = QSpinBox()
        self.spin_contour_lv.setRange(0, 40); self.spin_contour_lv.setValue(14)
        self.spin_contour_lv.valueChanged.connect(self.render_2d_slice)
        lay_style.addWidget(self.spin_contour_lv, 2, 1)

        self.chk_contour_label = QCheckBox("Show Contour Value Inline Labels")
        self.chk_contour_label.setChecked(False)
        self.chk_contour_label.toggled.connect(self.render_2d_slice)
        lay_style.addWidget(self.chk_contour_label, 3, 0, 1, 2)
        lay_left.addWidget(gb_style)

        # 6. 物理指标与界面偶极矩/带隙偏移面板
        gb_metrics = QGroupBox("6. Physical Metrics & Interface Dipole")
        lay_m = QVBoxLayout(gb_metrics)
        self.lbl_metrics = QLabel(
            "Proj. Height h   : -\n"
            "Total Electrons  : -\n"
            "Vacuum Level     : -\n"
            "Work Function Φ  : -\n"
            "Potential Step ΔV: -\n"
            "Dipole Moment μ  : -"
        )
        self.lbl_metrics.setStyleSheet("font-family: 'Consolas', monospace; font-weight: bold; color: #4da6ff; font-size: 11px;")
        lay_m.addWidget(self.lbl_metrics)
        lay_left.addWidget(gb_metrics)
        lay_left.addStretch()

        # 7. 导出
        lay_exp = QHBoxLayout()
        self.btn_export_data = QPushButton("💾 Export Profile (.txt)")
        self.btn_export_data.setObjectName("btnSuccess")
        self.btn_export_data.clicked.connect(self.export_curve_data)
        self.btn_export_fig = QPushButton("🖼️️ Export Vector SVG")
        self.btn_export_fig.clicked.connect(self.export_figure)
        lay_exp.addWidget(self.btn_export_data)
        lay_exp.addWidget(self.btn_export_fig)
        lay_left.addLayout(lay_exp)

        scroll.setWidget(panel_left)
        main_layout.addWidget(scroll)

        # ================= 右侧纯净图表视窗 =================
        panel_right = QWidget()
        lay_right = QVBoxLayout(panel_right)
        lay_right.setContentsMargins(0, 0, 0, 0)
        
        self.right_tabs = QTabWidget()

        # Tab R1: 1D 平面平均剖面图
        w_plot_1d = QWidget()
        lay_p1 = QVBoxLayout(w_plot_1d)
        lay_p1.setContentsMargins(0, 0, 0, 0)
        self.fig_1d = Figure(figsize=(7, 6), dpi=100)
        self.canvas_1d = FigureCanvas(self.fig_1d)
        self.toolbar_1d = NavigationToolbar(self.canvas_1d, w_plot_1d)
        lay_p1.addWidget(self.toolbar_1d)
        lay_p1.addWidget(self.canvas_1d)
        self.right_tabs.addTab(w_plot_1d, "📈 1D Planar Average Profile")

        # Tab R2: 2D 晶面截面云图
        w_plot_2d = QWidget()
        lay_p2 = QVBoxLayout(w_plot_2d)
        lay_p2.setContentsMargins(0, 0, 0, 0)
        self.fig_2d = Figure(figsize=(7, 6), dpi=100)
        self.canvas_2d = FigureCanvas(self.fig_2d)
        self.toolbar_2d = NavigationToolbar(self.canvas_2d, w_plot_2d)
        lay_p2.addWidget(self.toolbar_2d)
        lay_p2.addWidget(self.canvas_2d)
        self.right_tabs.addTab(w_plot_2d, "🗺️ 2D Unit-Cell / Miller Slice Heatmap")

        lay_right.addWidget(self.right_tabs)
        main_layout.addWidget(panel_right, 1)

    def _on_slice_mode_changed(self):
        is_miller = (self.cb_slice_mode.currentIndex() == 1)
        self.w_hkl_container.setVisible(is_miller)
        self.render_2d_slice()

    def _on_slider_moved(self, val):
        frac = val / 1000.0
        self.spin_slice_pos.blockSignals(True)
        self.spin_slice_pos.setValue(frac)
        self.spin_slice_pos.blockSignals(False)
        self._slice_timer.start()

    def _on_spin_slice_changed(self, val):
        self.slider_slice.blockSignals(True)
        self.slider_slice.setValue(int(val * 1000))
        self.slider_slice.blockSignals(False)
        self._slice_timer.start()

    # ================= 异步载入与 Bader 读取 =================
    def load_single_file(self):
        fname, _ = QFileDialog.getOpenFileName(self, "Select VASP CHGCAR or LOCPOT", "", "VASP Files (CHGCAR* LOCPOT* *.vasp);;All Files (*)")
        if not fname: return
        self.btn_load_single.setEnabled(False)
        self.worker = ChgcarLoadWorker("single", fname)
        self.worker.setParent(self)  # 由本控件管理 worker，避免运行中关窗导致悬空线程对象
        self.worker.progress.connect(lambda msg: self.lbl_file.setText(msg))
        self.worker.error.connect(self._on_worker_error)
        self.worker.result.connect(lambda res: self._on_worker_finished(res, os.path.basename(fname)))
        self.worker.start()

    def select_diff_file(self, key, label_widget):
        fname, _ = QFileDialog.getOpenFileName(self, f"Select Component {key.upper()}", "", "CHGCAR Files (CHGCAR* *.vasp);;All Files (*)")
        if fname:
            self.diff_paths[key] = fname
            label_widget.setText(os.path.basename(fname))

    def load_diff_files(self):
        if not all(self.diff_paths.values()):
            QMessageBox.warning(self, "Warning", "Please select all 3 structures (AB, A, B) first.")
            return
        self.btn_exec_diff.setEnabled(False)
        self.worker = ChgcarLoadWorker("diff", self.diff_paths)
        self.worker.setParent(self)  # 由本控件管理 worker，避免运行中关窗导致悬空线程对象
        self.worker.progress.connect(lambda msg: self.lbl_file.setText(msg))
        self.worker.error.connect(self._on_worker_error)
        self.worker.result.connect(lambda res: self._on_worker_finished(res, "Δρ (AB - A - B)"))
        self.worker.start()

    def load_bader_acf(self):
        """🌟 既支持 .out，也支持 .dat 或 .txt"""
        fname, _ = QFileDialog.getOpenFileName(
            self, "Select Bader Output (*.out / *.dat)", "", 
            "Bader Files (*.out *.dat *.txt);;Out Files (*.out);;Dat Files (*.dat);;All Files (*)"
        )
        if not fname: return
        res = ChgcarParser.parse_bader_acf(fname)
        if res is None:
            QMessageBox.warning(self, "Error", "Failed to parse Bader file. Please ensure it contains 'ZVAL-CHARGE' column.")
            return
        elems, coords, net_charges = res
        self.bader_elements = elems
        self.bader_coords = coords
        self.bader_net_charges = net_charges
        
        self.chk_show_bader.setChecked(True)
        self.lbl_bader_info.setText(f"Loaded: {os.path.basename(fname)} ({len(net_charges)} atoms, ZVAL-CHARGE ready)")
        QMessageBox.information(
            self, "Success", 
            f"Successfully parsed {len(net_charges)} atoms with ZVAL-CHARGE net charges!\n"
            f"Range: [{np.min(net_charges):+.2f} e ~ {np.max(net_charges):+.2f} e]"
        )
        self.render_2d_slice()

    def _on_worker_error(self, err):
        self.btn_load_single.setEnabled(True)
        self.btn_exec_diff.setEnabled(True)
        QMessageBox.critical(self, "Error", f"Failed to load/compute:\n{err}")

    def _on_worker_finished(self, res, name_tag):
        self.btn_load_single.setEnabled(True)
        self.btn_exec_diff.setEnabled(True)
        self.structure = res['structure']
        self.total_grid = res['total_grid']
        self.diff_grid = res['diff_grid']
        self.is_locpot = res['is_locpot']

        nx, ny, nz = self.total_grid.shape
        self.lbl_file.setText(f"Active: {name_tag}")
        self.lbl_grid_info.setText(f"Grid: {nx}x{ny}x{nz} | Atoms: {len(self.structure)}")

        if self.diff_grid is None:
            self.cb_channel.setCurrentIndex(0)
            self.cb_channel.setEnabled(False)
        else:
            self.cb_channel.setEnabled(True)

        self.calculate_profile()
        diag = res.get('diff_diagnostics')
        msg = f"Data parsed successfully!\nGrid resolution: {nx}x{ny}x{nz}"
        if diag:
            msg += (
                f"\nIntegral Δρ / Integral AB: {diag['diff_over_ab']:.3e}\n"
                "For a neutral combined system this ratio should be close to 0; "
                "charged systems may differ.")
            if not diag.get('is_neutral', True):
                QMessageBox.warning(
                    self, "Charge Difference Warning",
                    f"Integral Δρ / Integral AB = {diag['diff_over_ab']:.3e}.\n"
                    "If AB, A and B are not charge-balanced, this can be physical; "
                    "otherwise check lattice, atom order and grid consistency.")
        QMessageBox.information(self, "Success", msg)

    def _get_axis_index(self):
        idx_map = {0: 2, 1: 0, 2: 1}  # c=2, a=0, b=1
        return idx_map[self.cb_axis.currentIndex()]





    def export_curve_data(self):
        if not self.current_curve_data: return
        fname, _ = QFileDialog.getSaveFileName(self, "Export Curve Data", "Planar_Average_Profile.txt", "Text Files (*.txt);;Data (*.dat)")
        if fname:
            d = self.current_curve_data['dist_axis']
            p = self.current_curve_data['profile']
            cum = self.current_curve_data['cumulative']
            macro = self.current_curve_data.get('macro_profile')
            axis_name = ["a", "b", "c"][self.current_curve_data['axis_index']]

            with open(fname, 'w', encoding='utf-8') as f:
                f.write(f"# Planar Average Profile along {axis_name}-axis\n")
                if macro is not None:
                    f.write(f"# Distance(A)\tPlanar_Average\tMacroscopic_Average\tCumulative_Integral\n")
                    for dist, raw_val, m_val, c_val in zip(d, p, macro, cum):
                        f.write(f"{dist:.6f}\t{raw_val:.8e}\t{m_val:.8e}\t{c_val:.6f}\n")
                else:
                    f.write(f"# Distance(A)\tPlanar_Average\tCumulative_Integral\n")
                    for dist, raw_val, c_val in zip(d, p, cum):
                        f.write(f"{dist:.6f}\t{raw_val:.8e}\t{c_val:.6f}\n")
            QMessageBox.information(self, "Success", f"Data exported successfully to:\n{os.path.basename(fname)}")

    def export_figure(self):
        active_fig = self.fig_1d if self.right_tabs.currentIndex() == 0 else self.fig_2d
        fname, _ = QFileDialog.getSaveFileName(self, "Export Figure", "Charge_Density_Figure.svg", "Scalable Vector Graphics (*.svg);;PDF (*.pdf);;PNG (*.png)")
        if fname:
            active_fig.savefig(fname, dpi=600, bbox_inches='tight')
            QMessageBox.information(self, "Success", f"Figure exported to {os.path.basename(fname)} successfully!")
