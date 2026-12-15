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

class ChgcarMainWidget(QWidget):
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

    def calculate_profile(self):
        if self.structure is None or self.total_grid is None: return
        axis = self._get_axis_index()
        is_spin = (self.cb_channel.currentIndex() == 1) and (self.diff_grid is not None)
        active_grid = self.diff_grid if is_spin else self.total_grid

        lattice_matrix = self.structure.lattice.matrix
        dist_axis, profile, cumulative, h_proj, cross_area = ChgcarParser.calculate_planar_average(
            active_grid, lattice_matrix, axis=axis, is_locpot=self.is_locpot
        )

        macro_w = self.spin_macro_w.value()
        macro_profile = None
        if macro_w > 0:
            macro_profile = ChgcarParser.macroscopic_average(profile, dist_axis, macro_w)

        self.current_curve_data = {
            'dist_axis': dist_axis,
            'profile': profile,
            'macro_profile': macro_profile,
            'cumulative': cumulative,
            'h_proj': h_proj,
            'cross_area': cross_area,
            'axis_index': axis,
            'active_grid': active_grid
        }

        self.update_metrics_panel()
        self.render_1d_plot()
        self.render_2d_slice()

    def update_metrics_panel(self):
        if not self.current_curve_data: return
        p = self.current_curve_data['profile']
        h_proj = self.current_curve_data['h_proj']
        cross_area = self.current_curve_data['cross_area']
        macro_p = self.current_curve_data.get('macro_profile')
        
        if self.is_locpot:
            e_vac = np.max(p)
            e_f = self.spin_fermi.value()
            phi = e_vac - e_f
            
            if macro_p is not None:
                delta_v, v_l, v_r, dipole_mu = ChgcarParser.calculate_interface_dipole(macro_p, self.current_curve_data['dist_axis'], cross_area)
                self.lbl_metrics.setText(
                    f"Proj. Height h   : {h_proj:.3f} Å\n"
                    f"Vacuum Level     : {e_vac:.3f} eV\n"
                    f"Work Function Φ  : {phi:.3f} eV\n"
                    f"Potential Step ΔV: {delta_v:+.3f} V\n"
                    f"Dipole Moment μ  : {dipole_mu:+.3e} Debye/Å²\n"
                    f"Band Alignment   : VL={v_l:.2f}V, VR={v_r:.2f}V"
                )
            else:
                self.lbl_metrics.setText(
                    f"Proj. Height h   : {h_proj:.3f} Å\n"
                    f"Vacuum Level     : {e_vac:.3f} eV\n"
                    f"Work Function Φ  : {phi:.3f} eV\n"
                    f"Potential Span   : {np.max(p) - np.min(p):.3f} eV\n"
                    f"Tip: Set L > 0 to compute Interface Dipole ΔV"
                )
        else:
            total_elec = self.current_curve_data['cumulative'][-1]
            self.lbl_metrics.setText(
                f"Proj. Height h   : {h_proj:.3f} Å\n"
                f"Cross Section A  : {cross_area:.2f} Å²\n"
                f"Total Electrons  : {total_elec:.2f} e\n"
                f"Max Linear Dens  : {np.max(p):.4f} e/Å\n"
                f"Min Linear Dens  : {np.min(p):.4f} e/Å\n"
                f"Peak-to-Valley   : {np.max(p) - np.min(p):.4f}"
            )

    def render_1d_plot(self):
        if not self.current_curve_data: return
        self.fig_1d.clf()
        ax = self.fig_1d.add_subplot(111)

        d = self.current_curve_data['dist_axis']
        p = self.current_curve_data['profile']
        h_proj = self.current_curve_data['h_proj']
        macro_p = self.current_curve_data.get('macro_profile')
        axis_name = ["a", "b", "c"][self.current_curve_data['axis_index']]

        line_color = '#0284c7' if not self.is_locpot else '#7c3aed'
        label_raw = "Planar Average V̄(z)" if self.is_locpot else "Planar Density ρ̄(z)"
        ax.plot(d, p, color=line_color, lw=1.5, alpha=0.35 if macro_p is not None else 1.0, label=label_raw)
        
        if macro_p is not None:
            macro_w = self.spin_macro_w.value()
            ax.plot(d, macro_p, color='#dc2626', lw=2.2, label=f'Macroscopic Average (L = {macro_w:.1f} Å)')

        if not self.is_locpot:
            ax.fill_between(d, 0, p, color=line_color, alpha=0.15)

        if self.chk_cum_electrons.isChecked() and not self.is_locpot:
            ax_cum = ax.twinx()
            ax_cum.plot(d, self.current_curve_data['cumulative'], color='#10b981', lw=1.6, ls='--', label='Cumulative Integral Δq(z)')
            ax_cum.set_ylabel(r"Cumulative Electron Integral (e)", color='#10b981')
            ax_cum.tick_params(axis='y', labelcolor='#10b981')

        ax.set_title(f"Planar Average Profile along {axis_name}-axis (Normal Proj. Height)", fontsize=11, fontweight='bold')
        ax.set_xlabel(f"Projection Distance h({axis_name}) (Å)", fontsize=10)
        ax.set_ylabel("Electrostatic Potential (eV)" if self.is_locpot else "Linear Density ρ̄ (e/Å)", fontsize=10)
        ax.set_xlim(0, h_proj)
        ax.grid(True, linestyle='--', alpha=0.4)
        ax.legend(loc='upper right', fontsize=8.5, frameon=True)

        self.fig_1d.tight_layout()
        self.canvas_1d.draw()

    def render_2d_slice(self):
        """2D 晶面截面渲染引擎 (支持 Miller 截交、顶刊级配色以及 Bader ZVAL-CHARGE 气泡叠加)"""
        if not self.current_curve_data or self.structure is None: 
            return
        grid = self.current_curve_data['active_grid']
        frac = self.spin_slice_pos.value()
        lattice = self.structure.lattice.matrix

        cmap_name = self.cb_cmap.currentText().split()[0].strip()

        self.fig_2d.clf()
        ax = self.fig_2d.add_subplot(111)

        is_miller = (self.cb_slice_mode.currentIndex() == 1)
        levels = self.spin_contour_lv.value()
        show_bader = self.chk_show_bader.isChecked() and (self.bader_net_charges is not None)
        bader_tol = self.spin_bader_tol.value()

        if is_miller:
            h, k, l = self.spin_h.value(), self.spin_k.value(), self.spin_l.value()
            res = ChgcarParser.slice_arbitrary_plane(grid, lattice, hkl=(h, k, l), frac_pos=frac, n_pts=220)
            
            # 安全判断：若切面在单胞外，直接优雅提示并退出
            if res is None or res[0] is None:
                ax.text(0.5, 0.5, "Cut plane is outside the unit cell.\nAdjust position slider.", 
                        ha='center', va='center', transform=ax.transAxes, color='#94a3b8', fontsize=12)
                self.canvas_2d.draw()
                return

            X, Y, masked_slice, poly_2d, center_cart, (u_vec, v_vec), d_plane, n_unit = res

            valid_data = masked_slice[~np.isnan(masked_slice)]
            if len(valid_data) == 0:
                # 切平面内无有效数值点：绘制提示信息而非留空，避免误导。
                ax.text(0.5, 0.5, "No valid data on this cut plane.\nAdjust position slider.", 
                        ha='center', va='center', transform=ax.transAxes, color='#94a3b8', fontsize=12)
                self.canvas_2d.draw()
                return

            if self.chk_center_zero.isChecked():
                max_abs = np.max(np.abs(valid_data)) if np.max(np.abs(valid_data)) > 0 else 1.0
                norm = mcolors.TwoSlopeNorm(vmin=-max_abs, vcenter=0.0, vmax=max_abs)
            else:
                norm = mcolors.Normalize(vmin=np.min(valid_data), vmax=np.max(valid_data))

            mesh = ax.pcolormesh(X, Y, masked_slice, cmap=cmap_name, norm=norm, shading='auto')
            
            if levels > 0:
                cs = ax.contour(X, Y, masked_slice, levels=levels, colors='black', alpha=0.35, linewidths=0.6)
                if self.chk_contour_label.isChecked():
                    ax.clabel(cs, inline=True, fontsize=7.5, fmt='%.1f')

            # 真实单胞多边形闭合虚线
            poly_closed = np.vstack([poly_2d, poly_2d[0]])
            ax.plot(poly_closed[:, 0], poly_closed[:, 1], color='#0284c7', ls='--', lw=2.0)

            # 🌟 叠加 Bader 原子电荷气泡 (ZVAL-CHARGE: 负值为得电子红色，正值为失电子蓝色)
            if show_bader:
                for idx_atom, site in enumerate(self.structure.sites):
                    atom_cart = site.coords
                    dist_to_plane = np.dot(atom_cart, n_unit) - d_plane
                    if abs(dist_to_plane) <= bader_tol:
                        rel_v = atom_cart - center_cart
                        u_pos = np.dot(rel_v, u_vec)
                        v_pos = np.dot(rel_v, v_vec)
                        
                        # 防止原子个数不匹配
                        if idx_atom < len(self.bader_net_charges):
                            q_val = self.bader_net_charges[idx_atom]
                        else:
                            continue
                        
                        bubble_c = '#e11d48' if q_val < 0 else '#2563eb'
                        b_size = min(380, max(45, abs(q_val) * 80))
                        ax.scatter(u_pos, v_pos, s=b_size, color=bubble_c, alpha=0.75, edgecolors='black', lw=1.2, zorder=5)
                        ax.text(u_pos, v_pos, f"{site.specie.symbol}\n{q_val:+.2f}", color='white', 
                                fontsize=7.5, fontweight='bold', ha='center', va='center', zorder=6)

            ax.set_aspect('equal')
            ax.set_xlim(np.min(poly_2d[:, 0]) - 0.5, np.max(poly_2d[:, 0]) + 0.5)
            ax.set_ylim(np.min(poly_2d[:, 1]) - 0.5, np.max(poly_2d[:, 1]) + 0.5)

            cb = self.fig_2d.colorbar(mesh, ax=ax, label="Local Amplitude (e/Å³ or eV)", fraction=0.046, pad=0.04)
            cb.ax.tick_params(labelsize=8.5)
            ax.set_title(f"2D Miller Slice ({h} {k} {l}) Polygon at Normal Frac = {frac:.3f}", fontsize=11, fontweight='bold')
            ax.set_xlabel("In-plane Vector u (Å)", fontsize=10)
            ax.set_ylabel("In-plane Vector v (Å)", fontsize=10)

        else:
            # 晶轴主轴截面
            axis = self.current_curve_data['axis_index']
            ngrid = grid.shape[axis]
            idx = int(np.clip(frac * ngrid, 0, ngrid - 1))

            if axis == 0:
                slice_data = grid[idx, :, :]
                v1, v2 = lattice[1], lattice[2]; name1, name2 = "b", "c"
            elif axis == 1:
                slice_data = grid[:, idx, :]
                v1, v2 = lattice[0], lattice[2]; name1, name2 = "a", "c"
            else:
                slice_data = grid[:, :, idx]
                v1, v2 = lattice[0], lattice[1]; name1, name2 = "a", "b"

            n1, n2 = slice_data.shape
            u = np.linspace(0, 1, n1); v = np.linspace(0, 1, n2)
            U, V = np.meshgrid(u, v, indexing='ij')

            len_v1 = np.linalg.norm(v1)
            e1 = v1 / len_v1
            v2_x = np.dot(v2, e1)
            e2_cand = v2 - v2_x * e1
            v2_y = np.linalg.norm(e2_cand)

            X_cart = U * len_v1 + V * v2_x
            Y_cart = V * v2_y

            if self.chk_center_zero.isChecked():
                max_abs = np.max(np.abs(slice_data)) if np.max(np.abs(slice_data)) > 0 else 1.0
                norm = mcolors.TwoSlopeNorm(vmin=-max_abs, vcenter=0.0, vmax=max_abs)
            else:
                norm = mcolors.Normalize(vmin=np.min(slice_data), vmax=np.max(slice_data))

            mesh = ax.pcolormesh(X_cart, Y_cart, slice_data, cmap=cmap_name, norm=norm, shading='auto')
            
            if levels > 0:
                cs = ax.contour(X_cart, Y_cart, slice_data, levels=levels, colors='black', alpha=0.35, linewidths=0.6)
                if self.chk_contour_label.isChecked():
                    ax.clabel(cs, inline=True, fontsize=7.5, fmt='%.1f')
            
            corners_x = [0, len_v1, len_v1 + v2_x, v2_x, 0]
            corners_y = [0, 0, v2_y, v2_y, 0]
            ax.plot(corners_x, corners_y, color='#0284c7', ls='--', lw=1.8)

            # 🌟 叠加主轴截面的 Bader ZVAL-CHARGE 气泡
            if show_bader:
                h_proj = self.current_curve_data['h_proj']
                cut_dist = frac * h_proj
                other_idx1, other_idx2 = [i for i in range(3) if i != axis]
                
                for idx_atom, site in enumerate(self.structure.sites):
                    atom_h = (site.frac_coords[axis] % 1.0) * h_proj
                    if abs(atom_h - cut_dist) <= bader_tol:
                        f1 = site.frac_coords[other_idx1] % 1.0
                        f2 = site.frac_coords[other_idx2] % 1.0
                        x_pos = f1 * len_v1 + f2 * v2_x
                        y_pos = f2 * v2_y
                        
                        if idx_atom < len(self.bader_net_charges):
                            q_val = self.bader_net_charges[idx_atom]
                        else:
                            continue
                        
                        bubble_c = '#e11d48' if q_val < 0 else '#2563eb'
                        b_size = min(380, max(45, abs(q_val) * 80))
                        ax.scatter(x_pos, y_pos, s=b_size, color=bubble_c, alpha=0.75, edgecolors='black', lw=1.2, zorder=5)
                        ax.text(x_pos, y_pos, f"{site.specie.symbol}\n{q_val:+.2f}", color='white', 
                                fontsize=7.5, fontweight='bold', ha='center', va='center', zorder=6)

            ax.set_aspect('equal')
            ax.set_xlim(min(0, v2_x) - 0.5, max(len_v1, len_v1 + v2_x) + 0.5)
            ax.set_ylim(-0.5, v2_y + 0.5)

            cb = self.fig_2d.colorbar(mesh, ax=ax, label="Local Amplitude (e/Å³ or eV)", fraction=0.046, pad=0.04)
            cb.ax.tick_params(labelsize=8.5)

            norm_axis_name = ["a", "b", "c"][axis]
            ax.set_title(f"2D Oblique Cell Slice at Fractional {norm_axis_name} = {frac:.3f}", fontsize=11, fontweight='bold')
            ax.set_xlabel(f"In-plane Distance along {name1} (Å)", fontsize=10)
            ax.set_ylabel(f"Perpendicular Height to {name1} in ({name1}-{name2}) Plane (Å)", fontsize=10)

        self.fig_2d.tight_layout()
        self.canvas_2d.draw()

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