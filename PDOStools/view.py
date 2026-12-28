import os
import numpy as np
from scipy.integrate import cumulative_trapezoid, trapezoid

from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton, 
                             QLabel, QComboBox, QDoubleSpinBox, QFileDialog, 
                             QMessageBox, QCheckBox, QGroupBox, QGridLayout, 
                             QScrollArea, QTabWidget)
from PyQt6.QtCore import Qt

import matplotlib
matplotlib.use('qtagg') 
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

from PDOStools.core import (THEMES, ORBITAL_GROUPS, scan_and_parse_dat_folder, 
                            calc_band_moments, detect_band_gap, parse_cohpcar_lobster)
from PDOStools.worker import COHPWorker, PDOSFolderWorker
from PDOStools.plots import PDOSPlotMixin
from PDOStools.exports import PDOSExportsMixin

class PDOSMainWidget(PDOSPlotMixin, PDOSExportsMixin, QWidget):
    def __init__(self, parent_widget=None):
        super().__init__(parent_widget)
        self.plot_data = None
        self.cohp_data = None  # LOBSTER COHP 存储
        self._worker = None
        self._pdos_folder_name = ""
        self.bc_active = False  
        
        # 能带中心悬浮框交互参数
        self.bc_box_fontsize = 8.5
        self.bc_box_pos = [0.98, 0.95]
        self.bc_interaction_mode = None  
        self.bc_press_xy = None
        self.bc_start_fontsize = 8.5
        self.bc_start_pos = [0.98, 0.95]
        self.bc_text_obj = None

        self.init_ui()

    def closeEvent(self, event):
        """Stop parsing threads before the widget/QThread children are destroyed."""
        from comppost_core.worker import shutdown_worker
        w = getattr(self, '_worker', None)
        shutdown_worker(w)
        if w is not None:
            w.deleteLater()
            self._worker = None
        super().closeEvent(event)

    def _on_worker_error(self, kind, msg):
        self.btn_load_folder.setEnabled(True)
        self.btn_load_cohp.setEnabled(True)
        if kind == "PDOS":
            self.lbl_folder.setText("PDOS load failed")
        else:
            self.lbl_cohp.setText("COHP load failed")
        QMessageBox.critical(self, "Error", f"{kind} parsing failed!\n{msg}")

    def init_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(10)

        # ================= 左侧滚动控制面板 =================
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(430)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        panel_left = QWidget()
        lay_left = QVBoxLayout(panel_left)
        lay_left.setSpacing(10)
        lay_left.setContentsMargins(4, 4, 8, 4)
        
        # 1. 数据来源 (PDOS 目录 / LOBSTER COHPCAR)
        gb_io = QGroupBox("1. Data Source & Crystal Orbital Overlap")
        lay_io = QVBoxLayout(gb_io)
        self.tab_io = QTabWidget()

        # Tab 1a: PDOS 目录
        w_pdos = QWidget()
        lay_p_io = QVBoxLayout(w_pdos)
        self.btn_load_folder = QPushButton("📂 Load PDOS Folder (CP2K/VASP)")
        self.btn_load_folder.setFixedHeight(32)
        self.btn_load_folder.clicked.connect(self.load_pdos_folder)
        self.lbl_folder = QLabel("No PDOS loaded...")
        self.lbl_folder.setStyleSheet("color: #64748b; font-size: 11px;")
        lay_p_io.addWidget(self.btn_load_folder)
        lay_p_io.addWidget(self.lbl_folder)
        self.tab_io.addTab(w_pdos, "PDOS Folder")

        # Tab 1b: LOBSTER COHPCAR / COOPCAR
        w_cohp = QWidget()
        lay_c_io = QVBoxLayout(w_cohp)
        self.btn_load_cohp = QPushButton("📂 Load COHPCAR.lobster")
        self.btn_load_cohp.setFixedHeight(32)
        self.btn_load_cohp.clicked.connect(self.load_cohp_file)
        self.lbl_cohp = QLabel("No COHPCAR loaded...")
        self.lbl_cohp.setStyleSheet("color: #64748b; font-size: 11px;")
        lay_c_io.addWidget(self.btn_load_cohp)
        lay_c_io.addWidget(self.lbl_cohp)
        self.tab_io.addTab(w_cohp, "LOBSTER COHP")

        lay_io.addWidget(self.tab_io)

        lay_fermi = QHBoxLayout()
        self.chk_fermi = QCheckBox("Shift E - E_F = 0 (eV):")
        self.chk_fermi.setChecked(True)
        self.chk_fermi.toggled.connect(self.refresh_current_view)
        self.spin_fermi = QDoubleSpinBox()
        self.spin_fermi.setRange(-500.0, 500.0); self.spin_fermi.setValue(0.0); self.spin_fermi.setSingleStep(0.1)
        self.spin_fermi.valueChanged.connect(self.refresh_current_view)
        lay_fermi.addWidget(self.chk_fermi); lay_fermi.addWidget(self.spin_fermi)
        lay_io.addLayout(lay_fermi)
        lay_left.addWidget(gb_io)

        # 2. 投影与化学键选择器
        gb_filter = QGroupBox("2. Projections & Bond Pairs Selection")
        lay_f = QVBoxLayout(gb_filter)
        
        # PDOS 轨道分量下拉
        self.lbl_pdos_sel = QLabel("PDOS Target Filter:")
        lay_f.addWidget(self.lbl_pdos_sel)
        hbox_filters = QHBoxLayout()
        self.drop_element = QComboBox(); self.drop_element.addItem("Element..."); self.drop_element.setEnabled(False)
        self.drop_element.currentIndexChanged.connect(self.single_element_changed)
        self.drop_main_l = QComboBox(); self.drop_main_l.addItem("Main (l)..."); self.drop_main_l.setEnabled(False)
        self.drop_main_l.currentIndexChanged.connect(self.single_main_l_changed)
        self.drop_sub_m = QComboBox(); self.drop_sub_m.addItem("Sub (m)..."); self.drop_sub_m.setEnabled(False)
        self.drop_sub_m.currentIndexChanged.connect(self.single_dropdown_changed)
        hbox_filters.addWidget(self.drop_element); hbox_filters.addWidget(self.drop_main_l); hbox_filters.addWidget(self.drop_sub_m)
        lay_f.addLayout(hbox_filters)

        # COHP 键对下拉
        self.lbl_cohp_sel = QLabel("COHP Bond Interaction:")
        lay_f.addWidget(self.lbl_cohp_sel)
        self.drop_cohp_bond = QComboBox()
        self.drop_cohp_bond.addItem("Load COHP first...")
        self.drop_cohp_bond.setEnabled(False)
        self.drop_cohp_bond.currentIndexChanged.connect(self.refresh_current_view)
        lay_f.addWidget(self.drop_cohp_bond)

        # 阴影填充与色彩主题
        lay_shading = QHBoxLayout()
        self.chk_fill = QCheckBox("Fill Shading")
        self.chk_fill.setChecked(True)
        self.chk_fill.toggled.connect(self.refresh_current_view)
        self.spin_alpha = QDoubleSpinBox()
        self.spin_alpha.setRange(0.05, 0.95); self.spin_alpha.setValue(0.25); self.spin_alpha.setSingleStep(0.05)
        self.spin_alpha.setPrefix("Alpha: ")
        self.spin_alpha.valueChanged.connect(self.refresh_current_view)
        lay_shading.addWidget(self.chk_fill); lay_shading.addWidget(self.spin_alpha)
        lay_f.addLayout(lay_shading)

        lay_f.addWidget(QLabel("Palette Style:"))
        self.drop_theme = QComboBox()
        self.drop_theme.addItems(["Follow Global Theme"] + list(THEMES.keys()))
        self.drop_theme.setCurrentText("1. Nature (NPG)"); self.drop_theme.setEnabled(False)
        self.drop_theme.setToolTip(
            "PDOS plot color palette. 'Follow Global Theme' maps the saved "
            "Settingstools palette to the plot colors.")
        self.drop_theme.currentIndexChanged.connect(self.refresh_current_view)
        lay_f.addWidget(self.drop_theme)
        lay_left.addWidget(gb_filter)

        # 3. 视窗坐标缩放
        gb_view = QGroupBox("3. Viewport Zoom & Scaling")
        lay_v = QGridLayout(gb_view)
        lay_v.addWidget(QLabel("Energy Range (eV):"), 0, 0)
        self.edit_min_e = QDoubleSpinBox(); self.edit_min_e.setRange(-500, 500); self.edit_min_e.setValue(-10)
        self.edit_max_e = QDoubleSpinBox(); self.edit_max_e.setRange(-500, 500); self.edit_max_e.setValue(10)
        self.edit_min_e.valueChanged.connect(self.update_axes_limits)
        self.edit_max_e.valueChanged.connect(self.update_axes_limits)
        lay_v.addWidget(self.edit_min_e, 0, 1); lay_v.addWidget(self.edit_max_e, 0, 2)

        lay_v.addWidget(QLabel("DOS / COHP Range:"), 1, 0)
        self.edit_min_y = QDoubleSpinBox(); self.edit_min_y.setRange(-5000, 5000); self.edit_min_y.setValue(-40)
        self.edit_max_y = QDoubleSpinBox(); self.edit_max_y.setRange(-5000, 5000); self.edit_max_y.setValue(40)
        self.edit_min_y.valueChanged.connect(self.update_axes_limits)
        self.edit_max_y.valueChanged.connect(self.update_axes_limits)
        lay_v.addWidget(self.edit_min_y, 1, 1); lay_v.addWidget(self.edit_max_y, 1, 2)
        lay_left.addWidget(gb_view)

        # 🌟 4. 前沿催化/电池轨道描述符 (能带中心、p-d 杂化差、带隙、ICOHP)
        gb_desc = QGroupBox("4. Frontier Orbital Descriptors (p-d & Band Gap)")
        lay_d = QGridLayout(gb_desc)

        lay_d.addWidget(QLabel("Integration [Emin, Emax] eV:"), 0, 0, 1, 2)
        self.edit_bc_min = QDoubleSpinBox(); self.edit_bc_min.setRange(-500, 500); self.edit_bc_min.setValue(-10)
        self.edit_bc_max = QDoubleSpinBox(); self.edit_bc_max.setRange(-500, 500); self.edit_bc_max.setValue(0)
        lay_d.addWidget(self.edit_bc_min, 1, 0); lay_d.addWidget(self.edit_bc_max, 1, 1)

        lay_d.addWidget(QLabel("TM d-Orbital Element:"), 2, 0)
        self.cb_tm = QComboBox(); self.cb_tm.addItem("- None -")
        lay_d.addWidget(self.cb_tm, 2, 1)

        lay_d.addWidget(QLabel("Ligand p-Orbital Element:"), 3, 0)
        self.cb_ligand = QComboBox(); self.cb_ligand.addItem("- None -")
        lay_d.addWidget(self.cb_ligand, 3, 1)

        lay_d.addWidget(QLabel("Metal DOS threshold at E_F:"), 4, 0)
        self.spin_gap_thr = QDoubleSpinBox()
        self.spin_gap_thr.setRange(1e-6, 1.0)
        self.spin_gap_thr.setDecimals(6)
        self.spin_gap_thr.setValue(1e-3)
        self.spin_gap_thr.setSingleStep(1e-4)
        self.spin_gap_thr.setToolTip(
            "DOS(E_F) above this threshold is classified as metallic. "
            "The absolute DOS scale depends on broadening and grid; adjust for your data.")
        lay_d.addWidget(self.spin_gap_thr, 4, 1)

        self.btn_calc_all = QPushButton("⚡ Evaluate All Frontier Descriptors")
        self.btn_calc_all.setObjectName("btnPrimary")
        self.btn_calc_all.setEnabled(False)
        self.btn_calc_all.clicked.connect(self.compute_frontier_descriptors)
        lay_d.addWidget(self.btn_calc_all, 5, 0, 1, 2)

        self.lbl_desc_results = QLabel(
            "Band Gap Eg    : -\n"
            "VBM / CBM      : - / -\n"
            "TM d-Center εd : -\n"
            "Ligand p-Center: -\n"
            "p-d Energy Gap : -\n"
            "ICOHP Bonding  : -"
        )
        self.lbl_desc_results.setStyleSheet("font-family: 'Consolas', monospace; font-weight: bold; color: #4da6ff; font-size: 11px;")
        lay_d.addWidget(self.lbl_desc_results, 6, 0, 1, 2)
        lay_left.addWidget(gb_desc)
        lay_left.addStretch()

        # 5. 导出按钮
        lay_exp = QHBoxLayout()
        self.btn_export_data = QPushButton("💾 Export Origin Data")
        self.btn_export_data.setObjectName("btnPrimary")
        self.btn_export_data.clicked.connect(self.export_origin_data)
        self.btn_export_fig = QPushButton("🖼️ Export Vector SVG")
        self.btn_export_fig.clicked.connect(self.export_vector_figure)
        lay_exp.addWidget(self.btn_export_data)
        lay_exp.addWidget(self.btn_export_fig)
        lay_left.addLayout(lay_exp)

        scroll.setWidget(panel_left)
        main_layout.addWidget(scroll)

        # ================= 右侧图表视窗 =================
        panel_right = QWidget()
        vbox_r = QVBoxLayout(panel_right)
        vbox_r.setContentsMargins(0, 0, 0, 0)
        
        hbox_top_ctrl = QHBoxLayout()
        self.drop_active_chart = QComboBox()
        self.drop_active_chart.addItems([
            "1. Projected Density of States (PDOS)",
            "2. Crystal Orbital Hamilton Population (-COHP)",
            "3. Spin Property Analysis (Density/Polarization)",
            "4. Cumulative Net Spin Electrons (ΔN)"
        ])
        self.drop_active_chart.setEnabled(False)
        self.drop_active_chart.currentIndexChanged.connect(self.single_dropdown_changed)
        hbox_top_ctrl.addWidget(self.drop_active_chart)
        
        self.drop_spin_channel = QComboBox()
        self.drop_spin_channel.addItems(["Spin Comparison (Both Up & Down)", "Spin Up Only", "Spin Down Only"])
        self.drop_spin_channel.setEnabled(False)
        self.drop_spin_channel.currentIndexChanged.connect(self.single_dropdown_changed)
        hbox_top_ctrl.addWidget(self.drop_spin_channel)
        
        self.drop_mid_mode = QComboBox()
        self.drop_mid_mode.addItems(["Spin Density (Up - Down)", "Spin Polarization (Ratio)"])
        self.drop_mid_mode.setEnabled(False)
        self.drop_mid_mode.currentIndexChanged.connect(self.single_dropdown_changed)
        hbox_top_ctrl.addWidget(self.drop_mid_mode)
        hbox_top_ctrl.addStretch()
        vbox_r.addLayout(hbox_top_ctrl)
        
        self.fig = Figure(figsize=(8, 9), dpi=100)
        self.canvas = FigureCanvas(self.fig)
        self.toolbar = NavigationToolbar(self.canvas, panel_right)
        vbox_r.addWidget(self.toolbar)
        vbox_r.addWidget(self.canvas)
        
        self.ax_main = self.fig.add_axes([0.12, 0.12, 0.68, 0.76])

        # 注册能带中心框鼠标拖拽与缩放事件
        self.canvas.mpl_connect('button_press_event', self.on_bc_box_press)
        self.canvas.mpl_connect('motion_notify_event', self.on_bc_box_motion)
        self.canvas.mpl_connect('button_release_event', self.on_bc_box_release)
        self.canvas.mpl_connect('scroll_event', self.on_bc_box_scroll)

        main_layout.addWidget(panel_right, 1)

    # ================= 交互事件与数据载入 =================
    def on_bc_box_press(self, event):
        if not self.bc_active or self.bc_text_obj is None or event.inaxes != self.ax_main: return
        renderer = self.canvas.get_renderer()
        bbox = self.bc_text_obj.get_window_extent(renderer)
        if bbox.contains(event.x, event.y):
            self.bc_interaction_mode = 'move' if event.button == 1 else 'resize'
            self.bc_press_xy = (event.x, event.y)
            self.bc_start_fontsize = self.bc_box_fontsize
            self.bc_start_pos = list(self.bc_box_pos)
            event.canvas.grab_mouse(self.ax_main) 

    def on_bc_box_motion(self, event):
        if self.bc_interaction_mode is None or event.x is None or event.y is None: return
        if self.bc_interaction_mode == 'move':
            inv = self.ax_main.transAxes.inverted()
            press_ax = inv.transform(self.bc_press_xy)
            curr_ax = inv.transform((event.x, event.y))
            delta = curr_ax - press_ax
            self.bc_box_pos = [self.bc_start_pos[0] + delta[0], self.bc_start_pos[1] + delta[1]]
            self.bc_text_obj.set_position(self.bc_box_pos)
            self.canvas.draw_idle()
        elif self.bc_interaction_mode == 'resize':
            dx, dy = event.x - self.bc_press_xy[0], event.y - self.bc_press_xy[1]
            scale_delta = (dx + dy) * 0.08 
            self.bc_box_fontsize = max(5.0, min(45.0, self.bc_start_fontsize + scale_delta))
            self.bc_text_obj.set_fontsize(self.bc_box_fontsize)
            self.canvas.draw_idle()

    def on_bc_box_release(self, event):
        if self.bc_interaction_mode is not None:
            self.bc_interaction_mode = None
            self.bc_press_xy = None
            event.canvas.release_mouse(self.ax_main)

    def on_bc_box_scroll(self, event):
        if not self.bc_active or self.bc_text_obj is None or event.inaxes != self.ax_main: return
        renderer = self.canvas.get_renderer()
        bbox = self.bc_text_obj.get_window_extent(renderer)
        if bbox.contains(event.x, event.y):
            self.bc_box_fontsize = min(45.0, self.bc_box_fontsize + 0.5) if event.step > 0 else max(5.0, self.bc_box_fontsize - 0.5)
            self.bc_text_obj.set_fontsize(self.bc_box_fontsize)
            self.canvas.draw_idle()

    def load_pdos_folder(self):
        folder_path = QFileDialog.getExistingDirectory(self, "Select Folder Containing PDOS .dat Files")
        if not folder_path: return
        self._pdos_folder_name = os.path.basename(folder_path)
        self.btn_load_folder.setEnabled(False)
        self.btn_load_cohp.setEnabled(False)
        self.lbl_folder.setText(f"Loading {self._pdos_folder_name} ...")
        self._worker = PDOSFolderWorker(folder_path, parent=self)
        self._worker.result.connect(self._on_pdos_loaded)
        self._worker.error.connect(lambda e: self._on_worker_error("PDOS", e))
        self._worker.start()

    def _on_pdos_loaded(self, plot_data):
        self.btn_load_folder.setEnabled(True)
        self.btn_load_cohp.setEnabled(True)
        try:
            self.plot_data = plot_data
            self.lbl_folder.setText(self._pdos_folder_name)
            e_common = self.plot_data['E_common']
            self.edit_min_e.setValue(float(np.floor(e_common.min())))
            self.edit_max_e.setValue(float(np.ceil(e_common.max())))
            
            names = self.plot_data['Names']

            # 重建下拉框期间屏蔽信号：clear()/addItems() 会产生空的中间态并发出
            # currentIndexChanged，若不屏蔽会重入 render_pdos_plot 并在元素名为空时崩溃。
            self.drop_element.blockSignals(True)
            try:
                self.drop_element.clear()
                self.drop_element.addItems(names + ['Total System (Sum)', 'All Elements + Total'])
                self.drop_element.setCurrentText('All Elements + Total')
            finally:
                self.drop_element.blockSignals(False)

            # 填充 TM 与配体下拉框
            for _combo in (self.cb_tm, self.cb_ligand):
                _combo.blockSignals(True)
                try:
                    _combo.clear()
                    _combo.addItems(["- None -"] + names)
                finally:
                    _combo.blockSignals(False)
            for el in names:
                if el in ['Fe', 'Co', 'Ni', 'Mn', 'V', 'Ti', 'Cr']:
                    self.cb_tm.setCurrentText(el)
                if el in ['O', 'S', 'Se', 'F', 'Cl']:
                    self.cb_ligand.setCurrentText(el)

            self.rebuild_main_l_dropdown('All Elements + Total')
            for w in [self.drop_element, self.drop_main_l, self.drop_sub_m, self.drop_theme,
                      self.drop_spin_channel, self.drop_mid_mode, self.drop_active_chart, self.btn_calc_all]:
                w.setEnabled(True)

            self.drop_active_chart.setCurrentIndex(0)
            self.refresh_current_view()
        except Exception as e:
            QMessageBox.critical(self, "Error", f"PDOS view preparation failed!\n{str(e)}")

    def load_cohp_file(self):
        fname, _ = QFileDialog.getOpenFileName(self, "Select COHPCAR.lobster", "", "LOBSTER Files (COHPCAR* COOPCAR* *.lobster);;All Files (*)")
        if not fname: return
        self.btn_load_folder.setEnabled(False)
        self.btn_load_cohp.setEnabled(False)
        self.lbl_cohp.setText("Loading ...")
        self._worker = COHPWorker(fname, parent=self)
        self._worker.result.connect(lambda data: self._on_cohp_loaded(data, os.path.basename(fname)))
        self._worker.error.connect(lambda e: self._on_worker_error("COHP", e))
        self._worker.start()

    def _on_cohp_loaded(self, cohp_data, fname):
        self.btn_load_folder.setEnabled(True)
        self.btn_load_cohp.setEnabled(True)
        try:
            self.cohp_data = cohp_data
            self.lbl_cohp.setText(fname)
            self.drop_cohp_bond.clear()
            self.drop_cohp_bond.addItems(self.cohp_data['bonds'])
            self.drop_cohp_bond.setEnabled(True)
            self.drop_active_chart.setEnabled(True)
            self.drop_theme.setEnabled(True)
            self.btn_calc_all.setEnabled(True)

            # 自动切换至 COHP 显示通道
            self.drop_active_chart.setCurrentIndex(1)
            self.refresh_current_view()
            QMessageBox.information(self, "Success", f"Loaded {len(self.cohp_data['bonds'])} interactions from {fname}!")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to prepare COHP view:\n{str(e)}")

    def rebuild_main_l_dropdown(self, current_element):
        if self.plot_data is None: return
        available_l = ['tot', 's']
        for k in ORBITAL_GROUPS.keys():
            if any(sub in self.plot_data['SubOrbitals'] for sub in ORBITAL_GROUPS[k]):
                available_l.append(k)
        # 屏蔽信号，避免 clear()/addItems() 的中间态重入渲染路径
        self.drop_main_l.blockSignals(True)
        try:
            self.drop_main_l.clear()
            self.drop_main_l.addItems(available_l + ['s+p+d+f (All)'])
            self.drop_main_l.setCurrentText('tot')
        finally:
            self.drop_main_l.blockSignals(False)
        self.rebuild_sub_m_dropdown(self.drop_main_l.currentText())

    def rebuild_sub_m_dropdown(self, current_l):
        if self.plot_data is None: return
        self.drop_sub_m.blockSignals(True)
        try:
            self.drop_sub_m.clear()
            if current_l in ['tot', 's', 's+p+d+f (All)']:
                self.drop_sub_m.addItem("N/A"); self.drop_sub_m.setEnabled(False)
            else:
                subs = [sub for sub in ORBITAL_GROUPS[current_l] if sub in self.plot_data['SubOrbitals']]
                self.drop_sub_m.addItems(subs + ['All Projections'])
                self.drop_sub_m.setCurrentText('All Projections'); self.drop_sub_m.setEnabled(True)
        finally:
            self.drop_sub_m.blockSignals(False)

    def single_element_changed(self):
        if self.plot_data is None: return
        self.rebuild_main_l_dropdown(self.drop_element.currentText())
        self.single_dropdown_changed()

    def single_main_l_changed(self):
        if self.plot_data is None: return
        self.rebuild_sub_m_dropdown(self.drop_main_l.currentText())
        self.single_dropdown_changed()

    def single_dropdown_changed(self):
        self.bc_active = False  
        self.refresh_current_view()

    def update_axes_limits(self):
        min_e, max_e = self.edit_min_e.value(), self.edit_max_e.value()
        if min_e < max_e: self.ax_main.set_xlim(min_e, max_e)
        min_y, max_y = self.edit_min_y.value(), self.edit_max_y.value()
        if min_y < max_y: self.ax_main.set_ylim(min_y, max_y)
        self.canvas.draw()

    # ================= 核心计算与可视化 =================

    def refresh_current_view(self):
        active_chart = self.drop_active_chart.currentText()
        if "2. Crystal Orbital" in active_chart:
            self.render_cohp_plot()
        else:
            self.render_pdos_plot()



    def export_vector_figure(self):
        fname, _ = QFileDialog.getSaveFileName(self, "Export Figure", "Frontier_Orbitals_Figure.svg", "Scalable Vector Graphics (*.svg);;PDF (*.pdf);;PNG (*.png)")
        if fname:
            self.fig.savefig(fname, dpi=600, bbox_inches='tight')
            QMessageBox.information(self, "Success", f"Figure exported successfully to {os.path.basename(fname)}!")
