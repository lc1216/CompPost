import os
import numpy as np
from scipy.integrate import cumulative_trapezoid

from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton, 
                             QLabel, QComboBox, QDoubleSpinBox, QFileDialog, 
                             QTabWidget, QMessageBox, QCheckBox, QGroupBox, 
                             QSlider, QGridLayout)
from PyQt6.QtCore import Qt

import matplotlib
matplotlib.use('qtagg') 
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

from PDOStools.core import THEMES, ORBITAL_GROUPS, scan_and_parse_dat_folder, calc_band_moments

class PDOSMainWidget(QWidget):
    def __init__(self, parent_widget=None):
        super().__init__(parent_widget)
        self.plot_data = None
        self.bc_active = False  
        
        # 能带中心交互框状态参数
        self.bc_box_fontsize = 8.5
        self.bc_box_pos = [0.98, 0.95]
        self.bc_interaction_mode = None  
        self.bc_press_xy = None
        self.bc_start_fontsize = 8.5
        self.bc_start_pos = [0.98, 0.95]
        self.bc_text_obj = None

        self.init_ui()
        
    def init_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(12, 12, 12, 12)
        main_layout.setSpacing(12)

        # ----------------- 左侧控制面板 -----------------
        panel_left = QWidget()
        panel_left.setFixedWidth(380)
        layout_left = QVBoxLayout(panel_left)
        layout_left.setSpacing(8)
        
        gb_io = QGroupBox("1. PDOS Data Source & Fermi Alignment")
        lay_io = QVBoxLayout(gb_io)
        self.btn_load_folder = QPushButton("📂 Load PDOS Data Folder")
        self.btn_load_folder.setFixedHeight(34)
        self.btn_load_folder.clicked.connect(self.load_pdos_folder)
        lay_io.addWidget(self.btn_load_folder)
        
        self.lbl_folder = QLabel("No folder selected...")
        self.lbl_folder.setWordWrap(True)
        self.lbl_folder.setStyleSheet("color: #64748b; font-size: 11px;")
        lay_io.addWidget(self.lbl_folder)

        lay_fermi = QHBoxLayout()
        self.chk_fermi = QCheckBox("Align E - E_F = 0 (eV):")
        self.chk_fermi.setChecked(False)
        self.chk_fermi.toggled.connect(self.single_plot_data)
        self.spin_fermi = QDoubleSpinBox()
        self.spin_fermi.setRange(-500.0, 500.0); self.spin_fermi.setValue(0.0); self.spin_fermi.setSingleStep(0.1)
        self.spin_fermi.valueChanged.connect(self.single_plot_data)
        lay_fermi.addWidget(self.chk_fermi); lay_fermi.addWidget(self.spin_fermi)
        lay_io.addLayout(lay_fermi)
        layout_left.addWidget(gb_io)

        gb_filter = QGroupBox("2. Global Projection Matrix")
        lay_f = QVBoxLayout(gb_filter)
        hbox_filters = QHBoxLayout()
        self.drop_element = QComboBox(); self.drop_element.addItem("Element..."); self.drop_element.setEnabled(False)
        self.drop_element.currentIndexChanged.connect(self.single_element_changed)
        self.drop_main_l = QComboBox(); self.drop_main_l.addItem("Main (l)..."); self.drop_main_l.setEnabled(False)
        self.drop_main_l.currentIndexChanged.connect(self.single_main_l_changed)
        self.drop_sub_m = QComboBox(); self.drop_sub_m.addItem("Sub (m)..."); self.drop_sub_m.setEnabled(False)
        self.drop_sub_m.currentIndexChanged.connect(self.single_dropdown_changed)
        hbox_filters.addWidget(self.drop_element); hbox_filters.addWidget(self.drop_main_l); hbox_filters.addWidget(self.drop_sub_m)
        lay_f.addLayout(hbox_filters)

        # 🌟 增强功能：曲线阴影填充开关与透明度
        lay_shading = QHBoxLayout()
        self.chk_fill = QCheckBox("Fill Area (Shading)")
        self.chk_fill.setChecked(True)
        self.chk_fill.toggled.connect(self.single_plot_data)
        self.spin_alpha = QDoubleSpinBox()
        self.spin_alpha.setRange(0.05, 0.95); self.spin_alpha.setValue(0.25); self.spin_alpha.setSingleStep(0.05)
        self.spin_alpha.setPrefix("Alpha: ")
        self.spin_alpha.valueChanged.connect(self.single_plot_data)
        lay_shading.addWidget(self.chk_fill); lay_shading.addWidget(self.spin_alpha)
        lay_f.addLayout(lay_shading)

        lay_f.addWidget(QLabel("Palette Style:"))
        self.drop_theme = QComboBox(); self.drop_theme.addItems(list(THEMES.keys()))
        self.drop_theme.setCurrentText("1. Nature (NPG)"); self.drop_theme.setEnabled(False)
        self.drop_theme.currentIndexChanged.connect(self.single_plot_data)
        lay_f.addWidget(self.drop_theme)
        layout_left.addWidget(gb_filter)

        gb_view = QGroupBox("3. Viewport Zoom & Scaling")
        lay_v = QGridLayout(gb_view)
        lay_v.addWidget(QLabel("X Range (eV):"), 0, 0)
        self.edit_min_e = QDoubleSpinBox(); self.edit_min_e.setRange(-500, 500); self.edit_min_e.setValue(-10)
        self.edit_max_e = QDoubleSpinBox(); self.edit_max_e.setRange(-500, 500); self.edit_max_e.setValue(12)
        self.edit_min_e.valueChanged.connect(self.single_update_xlim)
        self.edit_max_e.valueChanged.connect(self.single_update_xlim)
        lay_v.addWidget(self.edit_min_e, 0, 1); lay_v.addWidget(self.edit_max_e, 0, 2)

        lay_v.addWidget(QLabel("Y Range:"), 1, 0)
        self.edit_min_y = QDoubleSpinBox(); self.edit_min_y.setRange(-5000, 5000); self.edit_min_y.setValue(-50)
        self.edit_max_y = QDoubleSpinBox(); self.edit_max_y.setRange(-5000, 5000); self.edit_max_y.setValue(50)
        self.edit_min_y.valueChanged.connect(self.single_update_ylim)
        self.edit_max_y.valueChanged.connect(self.single_update_ylim)
        lay_v.addWidget(self.edit_min_y, 1, 1); lay_v.addWidget(self.edit_max_y, 1, 2)
        layout_left.addWidget(gb_view)

        gb_bc = QGroupBox("4. Catalytic Band Center Analysis")
        lay_bc = QVBoxLayout(gb_bc)
        hbox_bc = QHBoxLayout()
        hbox_bc.addWidget(QLabel("Range (eV):"))
        self.edit_bc_min = QDoubleSpinBox(); self.edit_bc_min.setRange(-500, 500); self.edit_bc_min.setValue(-10)
        self.edit_bc_max = QDoubleSpinBox(); self.edit_bc_max.setRange(-500, 500); self.edit_bc_max.setValue(0)
        hbox_bc.addWidget(self.edit_bc_min); hbox_bc.addWidget(self.edit_bc_max)
        lay_bc.addLayout(hbox_bc)

        self.btn_calc_bc = QPushButton("⚡ Compute Band Centers & Widths")
        self.btn_calc_bc.setEnabled(False)
        self.btn_calc_bc.clicked.connect(self.single_calc_bc)
        lay_bc.addWidget(self.btn_calc_bc)
        layout_left.addWidget(gb_bc)
        layout_left.addStretch()

        # 🌟 增强数据导出体系：矢量图 + Origin 原始曲线数据
        lay_exp = QHBoxLayout()
        self.btn_export_data = QPushButton("💾 Export Origin Data")
        self.btn_export_data.setObjectName("btnPrimary")
        self.btn_export_data.clicked.connect(self.export_origin_data)
        self.btn_export_fig = QPushButton("🖼️ Export Vector SVG")
        self.btn_export_fig.clicked.connect(self.export_vector_figure)
        lay_exp.addWidget(self.btn_export_data)
        lay_exp.addWidget(self.btn_export_fig)
        layout_left.addLayout(lay_exp)

        # ----------------- 右侧画布与控制 -----------------
        panel_right = QWidget()
        vbox_r = QVBoxLayout(panel_right)
        vbox_r.setContentsMargins(0, 0, 0, 0)
        
        hbox_top_ctrl = QHBoxLayout()
        self.drop_active_chart = QComboBox()
        self.drop_active_chart.addItems([
            "1. Projected Density of States (PDOS)",
            "2. Spin Property Analysis (Density/Polarization)",
            "3. Cumulative Net Spin Electrons (ΔN)"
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
        
        self.ax_pdos = self.fig.add_axes([0.12, 0.12, 0.68, 0.76])
        self.ax_mid = self.fig.add_axes([0.12, 0.12, 0.68, 0.76], sharex=self.ax_pdos)
        self.ax_int = self.fig.add_axes([0.12, 0.12, 0.68, 0.76], sharex=self.ax_pdos)

        # 注册能带中心可移动事件
        self.canvas.mpl_connect('button_press_event', self.on_bc_box_press)
        self.canvas.mpl_connect('motion_notify_event', self.on_bc_box_motion)
        self.canvas.mpl_connect('button_release_event', self.on_bc_box_release)
        self.canvas.mpl_connect('scroll_event', self.on_bc_box_scroll)

        main_layout.addWidget(panel_left)
        main_layout.addWidget(panel_right, 1)

    def export_vector_figure(self):
        fname, _ = QFileDialog.getSaveFileName(self, "Export Figure", "PDOS_Figure.svg", "Scalable Vector Graphics (*.svg);;Portable Document Format (*.pdf);;High-Res PNG (*.png)")
        if fname:
            self.fig.savefig(fname, dpi=600, bbox_inches='tight')
            QMessageBox.information(self, "Success", f"Figure exported successfully to {os.path.basename(fname)}!")

    def export_origin_data(self):
        """🌟 增强功能：导出适合 Origin 直接导入的对齐多列矩阵数据"""
        if self.plot_data is None: return
        fname, _ = QFileDialog.getSaveFileName(self, "Export Origin Data", "PDOS_Matrix_Data.txt", "Text Files (*.txt);;Data Files (*.dat)")
        if not fname: return

        e_shift = self.spin_fermi.value() if self.chk_fermi.isChecked() else 0.0
        e_axis = self.plot_data['E_common'] - e_shift

        headers = ["Energy(eV)"]
        cols = [e_axis]

        # 抓取全局总态
        headers.extend(["Total_UP", "Total_DW", "Total_SpinDensity"])
        cols.append(self.plot_data['GlobalTotal']['UP_interp']['tot'])
        cols.append(-self.plot_data['GlobalTotal']['DW_interp']['tot'])
        cols.append(self.plot_data['GlobalTotal']['UP_interp']['tot'] - self.plot_data['GlobalTotal']['DW_interp']['tot'])

        # 抓取各元素及投影
        for i, el in enumerate(self.plot_data['Names']):
            orb_data = self.plot_data['Orbitals'][i]
            headers.extend([f"{el}_tot_UP", f"{el}_tot_DW"])
            cols.append(orb_data['UP_interp']['tot'])
            cols.append(-orb_data['DW_interp']['tot'])
            for sub in self.plot_data['SubOrbitals']:
                if sub in orb_data['UP_interp']:
                    headers.extend([f"{el}_{sub}_UP", f"{el}_{sub}_DW"])
                    cols.append(orb_data['UP_interp'][sub])
                    cols.append(-orb_data['DW_interp'][sub])

        mat = np.column_stack(cols)
        with open(fname, 'w', encoding='utf-8') as f:
            f.write("# " + "\t".join(headers) + "\n")
            np.savetxt(f, mat, fmt='%.6f', delimiter='\t')

        QMessageBox.information(self, "Success", f"Origin matrix data exported ({mat.shape[1]} columns) successfully!")

    # ================= 交互状态机 =================
    def on_bc_box_press(self, event):
        if not self.bc_active or self.bc_text_obj is None or event.inaxes != self.ax_pdos: return
        renderer = self.canvas.get_renderer()
        bbox = self.bc_text_obj.get_window_extent(renderer)
        if bbox.contains(event.x, event.y):
            self.bc_interaction_mode = 'move' if event.button == 1 else 'resize'
            self.bc_press_xy = (event.x, event.y)
            self.bc_start_fontsize = self.bc_box_fontsize
            self.bc_start_pos = list(self.bc_box_pos)
            event.canvas.grab_mouse(self.ax_pdos) 

    def on_bc_box_motion(self, event):
        if self.bc_interaction_mode is None or event.x is None or event.y is None: return
        if self.bc_interaction_mode == 'move':
            inv = self.ax_pdos.transAxes.inverted()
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
            event.canvas.release_mouse(self.ax_pdos)

    def on_bc_box_scroll(self, event):
        if not self.bc_active or self.bc_text_obj is None or event.inaxes != self.ax_pdos: return
        renderer = self.canvas.get_renderer()
        bbox = self.bc_text_obj.get_window_extent(renderer)
        if bbox.contains(event.x, event.y):
            self.bc_box_fontsize = min(45.0, self.bc_box_fontsize + 0.5) if event.step > 0 else max(5.0, self.bc_box_fontsize - 0.5)
            self.bc_text_obj.set_fontsize(self.bc_box_fontsize)
            self.canvas.draw_idle()

    def load_pdos_folder(self):
        folder_path = QFileDialog.getExistingDirectory(self, "Select Folder Containing PDOS .dat Files")
        if not folder_path: return
        self.lbl_folder.setText(folder_path)
        
        try:
            self.plot_data = scan_and_parse_dat_folder(folder_path)
            e_common = self.plot_data['E_common']
            self.edit_min_e.setValue(float(np.floor(e_common.min())))
            self.edit_max_e.setValue(float(np.ceil(e_common.max())))
            
            try: self.drop_element.currentIndexChanged.disconnect()
            except TypeError: pass
            self.drop_element.clear()
            self.drop_element.addItems(self.plot_data['Names'] + ['Total System (Sum)', 'All Elements + Total'])
            self.drop_element.setCurrentText('All Elements + Total')
            self.drop_element.currentIndexChanged.connect(self.single_element_changed)
            
            self.rebuild_main_l_dropdown('All Elements + Total')
            for w in [self.drop_element, self.drop_main_l, self.drop_sub_m, self.drop_theme,
                      self.drop_spin_channel, self.drop_mid_mode, self.drop_active_chart, self.btn_calc_bc]:
                w.setEnabled(True)
            self.single_plot_data()
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Folder parsing failed!\n{str(e)}")

    def rebuild_main_l_dropdown(self, current_element):
        if self.plot_data is None: return
        try: self.drop_main_l.currentIndexChanged.disconnect()
        except TypeError: pass
        
        saved_l = self.drop_main_l.currentText()
        self.drop_main_l.clear()
        available_l = ['tot', 's']
        for k in ORBITAL_GROUPS.keys():
            if any(sub in self.plot_data['SubOrbitals'] for sub in ORBITAL_GROUPS[k]):
                available_l.append(k)
                
        self.drop_main_l.addItems(available_l + ['s+p+d+f (All)'])
        self.drop_main_l.setCurrentText(saved_l if saved_l in available_l or saved_l == 's+p+d+f (All)' else 'tot')
        self.drop_main_l.currentIndexChanged.connect(self.single_main_l_changed)
        self.rebuild_sub_m_dropdown(self.drop_main_l.currentText())

    def rebuild_sub_m_dropdown(self, current_l):
        if self.plot_data is None: return
        try: self.drop_sub_m.currentIndexChanged.disconnect()
        except TypeError: pass
        self.drop_sub_m.clear()
        if current_l in ['tot', 's', 's+p+d+f (All)']:
            self.drop_sub_m.addItem("N/A"); self.drop_sub_m.setEnabled(False)
        else:
            subs = [sub for sub in ORBITAL_GROUPS[current_l] if sub in self.plot_data['SubOrbitals']]
            self.drop_sub_m.addItems(subs + ['All Projections'])
            self.drop_sub_m.setCurrentText('All Projections'); self.drop_sub_m.setEnabled(True)
        self.drop_sub_m.currentIndexChanged.connect(self.single_dropdown_changed)

    def single_element_changed(self):
        if self.plot_data is None: return
        self.rebuild_main_l_dropdown(self.drop_element.currentText())
        self.single_dropdown_changed()

    def single_main_l_changed(self):
        if self.plot_data is None: return
        self.rebuild_sub_m_dropdown(self.drop_main_l.currentText())
        self.single_dropdown_changed()

    def single_update_xlim(self):
        min_e, max_e = self.edit_min_e.value(), self.edit_max_e.value()
        if min_e < max_e:
            self.ax_pdos.set_xlim(min_e, max_e)
            self.canvas.draw()

    def single_update_ylim(self):
        min_y, max_y = self.edit_min_y.value(), self.edit_max_y.value()
        if min_y < max_y:
            self.ax_pdos.set_ylim(min_y, max_y)
            self.canvas.draw()

    def single_dropdown_changed(self):
        self.bc_active = False  
        self.single_plot_data()

    def single_calc_bc(self):
        if self.plot_data is None: return
        if self.edit_bc_min.value() >= self.edit_bc_max.value():
            QMessageBox.warning(self, "Range Error", "Integration lower bound must be less than upper bound!")
            return
        self.bc_active = True
        self.single_plot_data()

    def single_plot_data(self):
        if self.plot_data is None: return
        self.ax_pdos.cla(); self.ax_mid.cla(); self.ax_int.cla()
        self.bc_text_obj = None
        
        e_shift = self.spin_fermi.value() if self.chk_fermi.isChecked() else 0.0
        e_common = self.plot_data['E_common'] - e_shift

        sel_el = self.drop_element.currentText()
        sel_l = self.drop_main_l.currentText()
        sel_m = self.drop_sub_m.currentText()
        spin_mode = self.drop_spin_channel.currentText()
        mid_mode = self.drop_mid_mode.currentText()
        active_chart = self.drop_active_chart.currentText()
        
        theme_colors = THEMES[self.drop_theme.currentText()]
        is_density = (mid_mode == 'Spin Density (Up - Down)')
        fill_alpha = self.spin_alpha.value() if self.chk_fill.isChecked() else 0.0
        
        full_pos = [0.12, 0.12, 0.68, 0.76]
        self.ax_pdos.set_visible(False); self.ax_mid.set_visible(False); self.ax_int.set_visible(False)
        
        if "1. Projected" in active_chart:
            self.drop_spin_channel.setVisible(True); self.drop_mid_mode.setVisible(False); self.btn_calc_bc.setEnabled(True)
            self.ax_pdos.set_position(full_pos); self.ax_pdos.set_visible(True); active_ax = self.ax_pdos
        elif "2. Spin" in active_chart:
            self.drop_spin_channel.setVisible(False); self.drop_mid_mode.setVisible(True); self.btn_calc_bc.setEnabled(False)
            self.ax_mid.set_position(full_pos); self.ax_mid.set_visible(True); active_ax = self.ax_mid
        else:
            self.drop_spin_channel.setVisible(False); self.drop_mid_mode.setVisible(False); self.btn_calc_bc.setEnabled(False)
            self.ax_int.set_position(full_pos); self.ax_int.set_visible(True); active_ax = self.ax_int
            
        targets = []
        show_global_total_overlay = False
        
        if sel_el in ['Total System (Sum)', 'All Elements + Total'] and sel_l == 's+p+d+f (All)':
            targets_l = ['s'] + [k for k in ORBITAL_GROUPS.keys() if any(sub in self.plot_data['SubOrbitals'] for sub in ORBITAL_GROUPS[k])]
            for l_key in targets_l: targets.append((l_key, -1, l_key, True))
            show_global_total_overlay = True
        elif sel_el == 'Total System (Sum)':
            key = 'tot'
            if sel_l in ['tot', 's', 'p', 'd', 'f']: key = sel_l
            elif sel_m not in ['All Projections', 'N/A']: key = sel_m
            targets.append((key, -1, key, True)) 
        elif sel_el == 'All Elements + Total':
            key = 'tot'
            if sel_l in ['tot', 's', 'p', 'd', 'f']: key = sel_l
            elif sel_m not in ['All Projections', 'N/A']: key = sel_m
            for i, name in enumerate(self.plot_data['Names']): targets.append((name, i, key, False))
            show_global_total_overlay = True 
        else:
            el_idx = self.plot_data['Names'].index(sel_el)
            if sel_l != 's+p+d+f (All)':
                if sel_l in ['tot', 's']: targets.append((sel_l, el_idx, sel_l, False))
                elif sel_m not in ['All Projections', 'N/A']: targets.append((sel_m, el_idx, sel_m, False))
                
        execution_queue = []
        if sel_el in ['Total System (Sum)', 'All Elements + Total'] or (sel_l != 's+p+d+f (All)' and sel_m != 'All Projections'):
            execution_queue.extend(targets)
        else:
            el_idx = self.plot_data['Names'].index(sel_el)
            if sel_l == 's+p+d+f (All)':
                targets_l = ['s'] + [k for k in ORBITAL_GROUPS.keys() if any(sub in self.plot_data['SubOrbitals'] for sub in ORBITAL_GROUPS[k])]
                for l_key in targets_l: execution_queue.append((l_key, el_idx, l_key, False))
            elif sel_m == 'All Projections':
                for sub_m in ORBITAL_GROUPS[sel_l]:
                    if sub_m in self.plot_data['SubOrbitals']: execution_queue.append((sub_m, el_idx, sub_m, False))
                        
        colors = theme_colors * (len(execution_queue) // len(theme_colors) + 1)
        sanitized_queue = []
        for item in execution_queue:
            o_key = item[2]
            test_target = self.plot_data['GlobalTotal'] if item[3] else self.plot_data['Orbitals'][max(0, item[1])]
            if o_key in test_target['UP_interp']: sanitized_queue.append(item)
                
        bc_table_data = []
        bc_min, bc_max = self.edit_bc_min.value(), self.edit_bc_max.value()

        # ----------------- 1. PDOS 渲染 -----------------
        self.ax_pdos.set_title("Projected Density of States (PDOS)")
        for idx, (label, el_i, o_key, is_g) in enumerate(sanitized_queue):
            orb_data = self.plot_data['GlobalTotal'] if is_g else self.plot_data['Orbitals'][el_i]
            y_up = orb_data['UP_interp'][o_key]
            y_dw = orb_data['DW_interp'][o_key]
            
            if spin_mode == "Spin Comparison (Both Up & Down)":
                self.ax_pdos.plot(e_common, y_up, color=colors[idx], label=label, linewidth=1.5)
                self.ax_pdos.plot(e_common, -y_dw, color=colors[idx], label="_nolegend_", linewidth=1.5)
                if fill_alpha > 0:
                    self.ax_pdos.fill_between(e_common, 0, y_up, color=colors[idx], alpha=fill_alpha)
                    self.ax_pdos.fill_between(e_common, 0, -y_dw, color=colors[idx], alpha=fill_alpha)
                
                if self.bc_active:
                    bc_up, _ = calc_band_moments(e_common, y_up, bc_min, bc_max)
                    bc_dn, _ = calc_band_moments(e_common, y_dw, bc_min, bc_max)
                    bc_tot, _ = calc_band_moments(e_common, y_up + y_dw, bc_min, bc_max)
                    bc_table_data.append([label, f"{bc_up:.3f}" if not np.isnan(bc_up) else "-", f"{bc_dn:.3f}" if not np.isnan(bc_dn) else "-", f"{bc_tot:.3f}" if not np.isnan(bc_tot) else "-"])
                    if not np.isnan(bc_tot): self.ax_pdos.axvline(bc_tot, color=colors[idx], linestyle=':', linewidth=1.4, alpha=0.85)
                    
            elif spin_mode == "Spin Up Only":
                self.ax_pdos.plot(e_common, y_up, color=colors[idx], label=label, linewidth=1.5)
                if fill_alpha > 0: self.ax_pdos.fill_between(e_common, 0, y_up, color=colors[idx], alpha=fill_alpha)
                if self.bc_active:
                    bc_up, _ = calc_band_moments(e_common, y_up, bc_min, bc_max)
                    bc_table_data.append([label, f"{bc_up:.3f}" if not np.isnan(bc_up) else "-", "-", "-"])
                    if not np.isnan(bc_up): self.ax_pdos.axvline(bc_up, color=colors[idx], linestyle=':', linewidth=1.4, alpha=0.85)
                    
            elif spin_mode == "Spin Down Only":
                self.ax_pdos.plot(e_common, -y_dw, color=colors[idx], label=label, linewidth=1.5)
                if fill_alpha > 0: self.ax_pdos.fill_between(e_common, 0, -y_dw, color=colors[idx], alpha=fill_alpha)
                if self.bc_active:
                    bc_dn, _ = calc_band_moments(e_common, y_dw, bc_min, bc_max)
                    bc_table_data.append([label, "-", f"{bc_dn:.3f}" if not np.isnan(bc_dn) else "-", "-"])
                    if not np.isnan(bc_dn): self.ax_pdos.axvline(bc_dn, color=colors[idx], linestyle=':', linewidth=1.4, alpha=0.85)
                
        if show_global_total_overlay:
            g_data = self.plot_data['GlobalTotal']
            overlay_keys = ['tot'] if sel_l == 's+p+d+f (All)' else [sel_l] if sel_l in ['tot', 's', 'p', 'd', 'f'] else ['tot']
            if sel_m not in ['All Projections', 'N/A']: overlay_keys = [sel_m]
            
            for ok in overlay_keys:
                if ok in g_data['UP_interp']:
                    label_suffix = "Total" if ok == 'tot' else f"Total-{ok}"
                    y_up_g = g_data['UP_interp'][ok]
                    y_dw_g = g_data['DW_interp'][ok]
                    
                    if spin_mode == "Spin Comparison (Both Up & Down)":
                        self.ax_pdos.plot(e_common, y_up_g, color='black', label=label_suffix, linewidth=2.0)
                        self.ax_pdos.plot(e_common, -y_dw_g, color='black', label="_nolegend_", linewidth=2.0)
                    elif spin_mode == "Spin Up Only":
                        self.ax_pdos.plot(e_common, y_up_g, color='black', label=label_suffix, linewidth=2.0)
                    elif spin_mode == "Spin Down Only":
                        self.ax_pdos.plot(e_common, -y_dw_g, color='black', label=label_suffix, linewidth=2.0)

        # 悬浮能带中心表
        if self.bc_active and len(bc_table_data) > 0 and "1. Projected" in active_chart:
            title_line = f"Band Centers [{bc_min:.1f}, {bc_max:.1f}] eV"
            header_line = f"{'Target':<14} {'Spin Up':^10} {'Spin Dn':^10} {'Total':^10}"
            sep_line = "-" * len(header_line)
            lines_list = [title_line, sep_line, header_line, sep_line]
            for row in bc_table_data: lines_list.append(f"{row[0]:<14} {row[1]:^10} {row[2]:^10} {row[3]:^10}")
            lines_list.append(sep_line)
            
            self.bc_text_obj = self.ax_pdos.text(
                self.bc_box_pos[0], self.bc_box_pos[1], "\n".join(lines_list), 
                transform=self.ax_pdos.transAxes, ha='right', va='top', 
                fontsize=self.bc_box_fontsize, fontweight='bold', color='#dc2626', family='monospace',
                bbox=dict(facecolor='white', alpha=0.92, edgecolor='#cbd5e1', boxstyle='round,pad=0.4')
            )

        # ----------------- 2. 自旋属性渲染 -----------------
        if is_density:
            self.ax_mid.set_title(r"Spin Density (\(\Delta\)D = D_\(\uparrow\) - D_\(\downarrow\))")
            self.ax_mid.set_ylabel(r"\(\Delta\)D (DOS)")
        else:
            self.ax_mid.set_title("Spin Polarization Ratio (P)")
            self.ax_mid.set_ylabel("Ratio")
            self.ax_mid.set_ylim(-1.1, 1.1)
            
        for idx, (label, el_i, o_key, is_g) in enumerate(sanitized_queue):
            orb_data = self.plot_data['GlobalTotal'] if is_g else self.plot_data['Orbitals'][el_i]
            sd = orb_data['UP_interp'][o_key] - orb_data['DW_interp'][o_key]
            if is_density:
                self.ax_mid.plot(e_common, sd, color=colors[idx], label=label, linewidth=1.5)
                if fill_alpha > 0: self.ax_mid.fill_between(e_common, 0, sd, color=colors[idx], alpha=fill_alpha)
            else:
                denom = orb_data['UP_interp'][o_key] + orb_data['DW_interp'][o_key]
                pr = np.zeros_like(e_common)
                mask = denom > (denom.max() * 1e-4)
                pr[mask] = sd[mask] / denom[mask]
                self.ax_mid.plot(e_common, pr, color=colors[idx], label=label, linewidth=1.5)

        # ----------------- 3. 净自旋累积积分 -----------------
        for idx, (label, el_i, o_key, is_g) in enumerate(sanitized_queue):
            orb_data = self.plot_data['GlobalTotal'] if is_g else self.plot_data['Orbitals'][el_i]
            sd = orb_data['UP_interp'][o_key] - orb_data['DW_interp'][o_key]
            int_p = cumulative_trapezoid(sd, e_common, initial=0)
            self.ax_int.plot(e_common, int_p, color=colors[idx], label=label, linewidth=1.5)

        active_ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), borderaxespad=0, fontsize=8)

        min_e, max_e = self.edit_min_e.value(), self.edit_max_e.value()
        if min_e < max_e: self.ax_pdos.set_xlim(min_e, max_e)
        min_y, max_y = self.edit_min_y.value(), self.edit_max_y.value()
        if min_y < max_y: self.ax_pdos.set_ylim(min_y, max_y)
            
        for ax in [self.ax_pdos, self.ax_mid, self.ax_int]:
            ax.grid(True, linestyle='--', alpha=0.5)
            ax.axhline(0, color='gray', linewidth=0.8, alpha=0.7)
            ax.axvline(0, color='gray', linestyle='--', linewidth=1.0, alpha=0.8)
            
        self.ax_pdos.set_xlabel(r"\(E - E_F\) (eV)" if self.chk_fermi.isChecked() else "Energy (eV)")
        self.ax_pdos.set_ylabel("DOS (states/eV)")
        self.ax_int.set_xlabel(r"\(E - E_F\) (eV)" if self.chk_fermi.isChecked() else "Energy (eV)")
        self.ax_int.set_ylabel(r"\(\Delta\)N (e)")
        self.ax_int.set_title(r"Cumulative Net Spin Electrons (\(\Delta\)N)")
        self.canvas.draw()