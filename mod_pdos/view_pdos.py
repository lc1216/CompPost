import os
import sys
import re
import numpy as np
from scipy.integrate import trapezoid, cumulative_trapezoid

from PyQt6.QtWidgets import (QWidget, QGridLayout, QVBoxLayout, QHBoxLayout, 
                             QPushButton, QLabel, QComboBox, QDoubleSpinBox, 
                             QFileDialog, QTabWidget, QMessageBox, QCheckBox)
from PyQt6.QtCore import Qt

import matplotlib
matplotlib.use('qtagg') 
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

# =========================================================================
# [Theme Color Palettes]
# =========================================================================
THEMES = {
    '1. MATLAB Default': ['#0072BD', '#D95319', '#EDB120', '#7E2F8E', '#77AC30', '#4DBEEE', '#A2142F'],
    '2. Origin Classic': ['#000000', '#FF0000', '#0000FF', '#008000', '#FF00FF', '#00FFFF', '#000080', '#800080'],
    '3. Nature (NPG)': ['#E64B35', '#4DBBD5', '#00A087', '#3C5488', '#F39B7F', '#8491B4', '#91D1C2'],
    '4. Science (AAAS)': ['#3B4992', '#EE0000', '#008B45', '#631879', '#008280', '#000000', '#5F5556'],
    '5. ggplot2 Style': ['#F8766D', '#7CAE00', '#00BFC4', '#C77CFF'],
    '6. Viridis': ['#440154', '#31688E', '#35B779', '#FDE725'],
    '7. Okabe-Ito (Colorblind-friendly)': ['#E69F00', '#56B4E9', '#009E73', '#F0E442', '#0072B2', '#D55E00', '#CC79A7'],
    '8. Morandi Style': ['#73858A', '#B5948F', '#82998D', '#D1BAA6', '#A8B5C4', '#996666'],
    '9. Cyber Neon': ['#00FFFF', '#FF00FF', '#33FF33', '#CCFF00', '#FF3333', '#8080FF'],
    '10. Grayscale': ['#000000', '#333333', '#666666', '#999999', '#CCCCCC']
}

ORBITAL_GROUPS = {
    'p': ['py', 'pz', 'px'],
    'd': ['dxy', 'dyz', 'dz2', 'dxz', 'dx2-y2'],
    'f': ['fy3x2', 'fxyz', 'fyz2', 'fz3', 'fxz2', 'fzx2', 'fx3']
}

# =========================================================================
# [Standalone Core Math Solver] Global Integration Functions
# =========================================================================
def calc_band_center(e, d, min_e, max_e):
    mask = (e >= min_e) & (e <= max_e)
    e_sub, d_sub = e[mask], d[mask]
    if len(e_sub) < 2: return np.nan
    area = trapezoid(d_sub, e_sub)
    if abs(area) < 1e-8: return np.nan
    return trapezoid(e_sub * d_sub, e_sub) / area

def scan_and_parse_dat_folder(folder_path):
    files = os.listdir(folder_path)
    element_pairs = {}
    
    pattern = re.compile(r"PDOS_([A-Za-z0-9]+)_(UP|DW)\.dat$", re.IGNORECASE)
    for f in files:
        match = pattern.match(f)
        if match:
            element, spin = match.group(1), match.group(2).upper()
            if element not in element_pairs:
                element_pairs[element] = {'UP': None, 'DW': None}
            element_pairs[element][spin] = os.path.join(folder_path, f)
            
    valid_elements = {k: v for k, v in element_pairs.items() if v['UP'] and v['DW']}
    if not valid_elements:
        raise ValueError("Could not find matching pairs of PDOS_[Element]_UP.dat and PDOS_[Element]_DW.dat files!")
        
    plot_data = {'Names': list(valid_elements.keys()), 'Orbitals': [], 'SubOrbitals': []}
    min_e, max_e, max_pts = np.inf, -np.inf, 0
    
    first_el = plot_data['Names'][0]
    with open(valid_elements[first_el]['UP'], 'r') as f_head:
        for line in f_head:
            if line.strip().startswith('#') or 'Energy' in line:
                headers = line.replace('#', '').strip().split()
                if len(headers) > 2:
                    plot_data['SubOrbitals'] = headers[1:-1]
                break
    if not plot_data['SubOrbitals']:
        plot_data['SubOrbitals'] = ['s', 'p', 'd', 'tot']
        
    orb_order = {'s':0, 'py':1, 'pz':2, 'px':3, 'dxy':4, 'dyz':5, 'dz2':6, 'dxz':7, 'dx2-y2':8}
    plot_data['SubOrbitals'] = sorted(list(plot_data['SubOrbitals']), key=lambda x: orb_order.get(x, 99))
    
    for element in plot_data['Names']:
        up_path = valid_elements[element]['UP']
        dw_path = valid_elements[element]['DW']
        
        with open(up_path, 'r') as f_head:
            file_headers = []
            for line in f_head:
                if line.strip().startswith('#') or 'Energy' in line:
                    file_headers = line.replace('#', '').strip().split()
                    break
        
        data_up = np.genfromtxt(up_path, comments='#')
        data_dw = np.genfromtxt(dw_path, comments='#')
        
        e_up, e_dw = data_up[:, 0], data_dw[:, 0]
        u_e_up, idx_up = np.unique(e_up, return_index=True)
        u_e_dn, idx_dn = np.unique(e_dw, return_index=True)
        
        up_mapped, dw_mapped = {}, {}
        for col_idx, h_name in enumerate(file_headers):
            if col_idx == 0: continue
            up_mapped[h_name] = data_up[idx_up, col_idx]
            dw_mapped[h_name] = np.abs(data_dw[idx_dn, col_idx])
            
        plot_data['Orbitals'].append({
            'E_up': u_e_up, 'E_dn': u_e_dn,
            'up_mapped': up_mapped, 'dw_mapped': dw_mapped
        })
        
        min_e = min(min_e, u_e_up.min(), u_e_dn.min())
        max_e = max(max_e, u_e_up.max(), u_e_dn.max())
        max_pts = max(max_pts, len(u_e_up), len(u_e_dn))
        
    pts = max(5000, max_pts)
    e_common = np.linspace(min_e, max_e, pts)
    plot_data['E_common'] = e_common
    
    plot_data['GlobalTotal'] = {
        'UP_interp': {'tot': np.zeros(pts)},
        'DW_interp': {'tot': np.zeros(pts)}
    }
    for sub in plot_data['SubOrbitals']:
        plot_data['GlobalTotal']['UP_interp'][sub] = np.zeros(pts)
        plot_data['GlobalTotal']['DW_interp'][sub] = np.zeros(pts)
        
    for orb in plot_data['Orbitals']:
        orb['UP_interp'] = {}
        orb['DW_interp'] = {}
        
        val_up_tot = np.interp(e_common, orb['E_up'], orb['up_mapped'].get('tot', 0.0), left=0, right=0)
        val_dw_tot = np.interp(e_common, orb['E_dn'], orb['dw_mapped'].get('tot', 0.0), left=0, right=0)
        
        orb['UP_interp']['tot'] = val_up_tot; orb['DW_interp']['tot'] = val_dw_tot
        plot_data['GlobalTotal']['UP_interp']['tot'] += val_up_tot
        plot_data['GlobalTotal']['DW_interp']['tot'] += val_dw_tot
        
        for sub in plot_data['SubOrbitals']:
            val_up = np.interp(e_common, orb['E_up'], orb['up_mapped'].get(sub, 0.0), left=0, right=0)
            val_dw = np.interp(e_common, orb['E_dn'], orb['dw_mapped'].get(sub, 0.0), left=0, right=0)
            orb['UP_interp'][sub] = val_up; orb['DW_interp'][sub] = val_dw
            plot_data['GlobalTotal']['UP_interp'][sub] += val_up
            plot_data['GlobalTotal']['DW_interp'][sub] += val_dw

    for node in [plot_data['GlobalTotal']] + plot_data['Orbitals']:
        if 's' in node['UP_interp']:
            node['UP_interp']['s'] = node['UP_interp']['s']
            node['DW_interp']['s'] = node['DW_interp']['s']
            
        for group, subs in ORBITAL_GROUPS.items():
            node['UP_interp'][group] = np.zeros(pts)
            node['DW_interp'][group] = np.zeros(pts)
            for s in subs:
                if s in node['UP_interp']:
                    node['UP_interp'][group] += node['UP_interp'][s]
                    node['DW_interp'][group] += node['DW_interp'][s]
            
    return None, "", plot_data

# =========================================================================
# [Pro Suite Component: Single-Container Unified Architecture]
# =========================================================================
class Mod8_PDOS(QWidget):
    def __init__(self, parent_widget=None):
        super().__init__(parent_widget)
        
        self.plot_data = None
        self.bc_active = False  
        
        # 持久化交互状态机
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
        main_layout.setContentsMargins(15, 15, 15, 15)
        main_layout.setSpacing(15)

        # ----------------- Left Panel Controls -----------------
        panel_left = QWidget()
        panel_left.setFixedWidth(380)
        layout_left = QVBoxLayout(panel_left)
        layout_left.setSpacing(10)
        
        self.tabs = QTabWidget()
        layout_left.addWidget(self.tabs)
        
        tab_single = QWidget()
        vbox_s = QVBoxLayout(tab_single)
        vbox_s.setSpacing(8)
        
        self.btn_load_folder = QPushButton("📂 Load PDOS Data Folder")
        self.btn_load_folder.setStyleSheet("font-weight: bold; height: 35px;")
        self.btn_load_folder.clicked.connect(self.load_pdos_folder)
        vbox_s.addWidget(self.btn_load_folder)
        
        self.lbl_folder = QLabel("No folder selected...")
        self.lbl_folder.setWordWrap(True)
        self.lbl_folder.setStyleSheet("color: gray; font-size: 11px;")
        vbox_s.addWidget(self.lbl_folder)

        # 费米能级偏移对齐控件
        lay_fermi = QHBoxLayout()
        self.chk_fermi = QCheckBox("Align E - E_F = 0 (eV):")
        self.chk_fermi.setChecked(False)
        self.chk_fermi.toggled.connect(self.single_plot_data)
        self.spin_fermi = QDoubleSpinBox()
        self.spin_fermi.setRange(-500.0, 500.0)
        self.spin_fermi.setValue(0.0)
        self.spin_fermi.setSingleStep(0.1)
        self.spin_fermi.valueChanged.connect(self.single_plot_data)
        lay_fermi.addWidget(self.chk_fermi)
        lay_fermi.addWidget(self.spin_fermi)
        vbox_s.addLayout(lay_fermi)
        
        vbox_s.addWidget(QLabel("Global Filter Matrix (Element / Main l / Sub m):"))
        hbox_filters = QHBoxLayout()
        
        self.drop_element = QComboBox()
        self.drop_element.addItem("Element...")
        self.drop_element.setEnabled(False)
        self.drop_element.currentIndexChanged.connect(self.single_element_changed)
        
        self.drop_main_l = QComboBox()
        self.drop_main_l.addItem("Main (l)...")
        self.drop_main_l.setEnabled(False)
        self.drop_main_l.currentIndexChanged.connect(self.single_main_l_changed)
        
        self.drop_sub_m = QComboBox()
        self.drop_sub_m.addItem("Sub (m)...")
        self.drop_sub_m.setEnabled(False)
        self.drop_sub_m.currentIndexChanged.connect(self.single_dropdown_changed)
        
        hbox_filters.addWidget(self.drop_element)
        hbox_filters.addWidget(self.drop_main_l)
        hbox_filters.addWidget(self.drop_sub_m)
        vbox_s.addLayout(hbox_filters)
        
        vbox_s.addWidget(QLabel("🎨 Chart Theme / Palette Style:"))
        self.drop_theme = QComboBox()
        self.drop_theme.addItems(list(THEMES.keys()))
        self.drop_theme.setCurrentText("3. Nature (NPG)")
        self.drop_theme.setEnabled(False)
        self.drop_theme.currentIndexChanged.connect(self.single_plot_data)
        vbox_s.addWidget(self.drop_theme)
        
        vbox_s.addWidget(QLabel("X-Axis Energy Range (eV) [Viewport Zoom]:"))
        hbox_x_range = QHBoxLayout()
        self.edit_min_e = QDoubleSpinBox()
        self.edit_min_e.setRange(-500, 500)
        self.edit_min_e.setValue(-10)
        self.edit_max_e = QDoubleSpinBox()
        self.edit_max_e.setRange(-500, 500)
        self.edit_max_e.setValue(12)
        self.edit_min_e.valueChanged.connect(self.single_update_xlim)
        self.edit_max_e.valueChanged.connect(self.single_update_xlim)
        hbox_x_range.addWidget(self.edit_min_e)
        hbox_x_range.addWidget(self.edit_max_e)
        vbox_s.addLayout(hbox_x_range)
        
        vbox_s.addWidget(QLabel("Y-Axis DOS Range [Top Chart Zoom]:"))
        hbox_y_range = QHBoxLayout()
        self.edit_min_y = QDoubleSpinBox()
        self.edit_min_y.setRange(-5000, 5000)
        self.edit_min_y.setValue(-50)
        self.edit_max_y = QDoubleSpinBox()
        self.edit_max_y.setRange(-5000, 5000)
        self.edit_max_y.setValue(50)
        self.edit_min_y.valueChanged.connect(self.single_update_ylim)
        self.edit_max_y.valueChanged.connect(self.single_update_ylim)
        hbox_y_range.addWidget(self.edit_min_y)
        hbox_y_range.addWidget(self.edit_max_y)
        vbox_s.addLayout(hbox_y_range)
        
        self.btn_plot = QPushButton("📊 Refresh Chart View")
        self.btn_plot.setEnabled(False)
        self.btn_plot.clicked.connect(self.single_plot_data)
        vbox_s.addWidget(self.btn_plot)
        
        lbl_bc_title = QLabel("[Band Center Calculation] Integration Range (eV):")
        lbl_bc_title.setStyleSheet("font-weight: bold; color: #CC4C02;")
        vbox_s.addWidget(lbl_bc_title)
        
        hbox_bc = QHBoxLayout()
        self.edit_bc_min = QDoubleSpinBox()
        self.edit_bc_min.setRange(-500, 500)
        self.edit_bc_min.setValue(-10)
        self.edit_bc_max = QDoubleSpinBox()
        self.edit_bc_max.setRange(-500, 500)
        self.edit_bc_max.setValue(0)
        hbox_bc.addWidget(self.edit_bc_min)
        hbox_bc.addWidget(self.edit_bc_max)
        vbox_s.addLayout(hbox_bc)
        
        self.btn_calc_bc = QPushButton("⚡ Compute Selected Band Center")
        self.btn_calc_bc.setEnabled(False)
        self.btn_calc_bc.setObjectName("btnWarning")
        self.btn_calc_bc.clicked.connect(self.single_calc_bc)
        vbox_s.addWidget(self.btn_calc_bc)

        self.btn_export_fig = QPushButton("💾 Export Publication Vector (.SVG / .PDF)")
        self.btn_export_fig.setObjectName("btnSuccess")
        self.btn_export_fig.clicked.connect(self.export_vector_figure)
        vbox_s.addWidget(self.btn_export_fig)

        vbox_s.addStretch()
        self.tabs.addTab(tab_single, "🔍 Intelligent Studio")
        
        # ----------------- Right Panel Canvas -----------------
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

        # 注册解耦交互机制事件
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
            QMessageBox.information(self, "Success", f"Figure exported to {os.path.basename(fname)} successfully!")

    # ================= 核心解耦算法：移动与无级缩放事件 =================
    def on_bc_box_press(self, event):
        if not self.bc_active or self.bc_text_obj is None: return
        if event.inaxes != self.ax_pdos: return
        
        renderer = self.canvas.get_renderer()
        bbox = self.bc_text_obj.get_window_extent(renderer)
        
        if bbox.contains(event.x, event.y):
            if event.button == 1:
                self.bc_interaction_mode = 'move'
            elif event.button == 3:
                self.bc_interaction_mode = 'resize'
                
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
            dx = event.x - self.bc_press_xy[0]
            dy = event.y - self.bc_press_xy[1]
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
        if not self.bc_active or self.bc_text_obj is None: return
        if event.inaxes != self.ax_pdos: return
        
        renderer = self.canvas.get_renderer()
        bbox = self.bc_text_obj.get_window_extent(renderer)
        
        if bbox.contains(event.x, event.y):
            if event.step > 0:
                self.bc_box_fontsize = min(45.0, self.bc_box_fontsize + 0.5)
            else:
                self.bc_box_fontsize = max(5.0, self.bc_box_fontsize - 0.5)
            self.bc_text_obj.set_fontsize(self.bc_box_fontsize)
            self.canvas.draw_idle()

    # ================= 数据业务逻辑 =================
    def load_pdos_folder(self):
        folder_path = QFileDialog.getExistingDirectory(self, "Select Folder Containing PDOS .dat Files")
        if not folder_path: return
        self.lbl_folder.setText(folder_path)
        
        try:
            _, _, self.plot_data = scan_and_parse_dat_folder(folder_path)
            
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
            
            self.drop_element.setEnabled(True)
            self.drop_main_l.setEnabled(True)
            self.drop_sub_m.setEnabled(True)
            self.drop_theme.setEnabled(True)
            self.drop_spin_channel.setEnabled(True)
            self.drop_mid_mode.setEnabled(True)
            self.drop_active_chart.setEnabled(True)
            self.btn_plot.setEnabled(True)
            self.btn_calc_bc.setEnabled(True)
            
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
        if saved_l in available_l or saved_l == 's+p+d+f (All)':
            self.drop_main_l.setCurrentText(saved_l)
        else:
            self.drop_main_l.setCurrentText('tot')
                
        self.drop_main_l.currentIndexChanged.connect(self.single_main_l_changed)
        self.rebuild_sub_m_dropdown(self.drop_main_l.currentText())

    def rebuild_sub_m_dropdown(self, current_l):
        if self.plot_data is None: return
        try: self.drop_sub_m.currentIndexChanged.disconnect()
        except TypeError: pass
        
        self.drop_sub_m.clear()
        
        if current_l in ['tot', 's', 's+p+d+f (All)']:
            self.drop_sub_m.addItem("N/A")
            self.drop_sub_m.setEnabled(False)
        else:
            subs = [sub for sub in ORBITAL_GROUPS[current_l] if sub in self.plot_data['SubOrbitals']]
            self.drop_sub_m.addItems(subs + ['All Projections'])
            self.drop_sub_m.setCurrentText('All Projections')
            self.drop_sub_m.setEnabled(True)
            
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
        min_e = self.edit_min_e.value()
        max_e = self.edit_max_e.value()
        if min_e < max_e:
            self.ax_pdos.set_xlim(min_e, max_e)
            self.canvas.draw()

    def single_update_ylim(self):
        min_y = self.edit_min_y.value()
        max_y = self.edit_max_y.value()
        if min_y < max_y:
            self.ax_pdos.set_ylim(min_y, max_y)
            self.canvas.draw()

    def single_dropdown_changed(self):
        self.bc_active = False  
        self.single_plot_data()

    def single_calc_bc(self):
        if self.plot_data is None: return
        bc_min = self.edit_bc_min.value()
        bc_max = self.edit_bc_max.value()
        if bc_min >= bc_max:
            QMessageBox.warning(self, "Range Error", "Integration lower bound must be less than upper bound!")
            return
        
        self.bc_active = True
        self.single_plot_data()

    def single_plot_data(self):
        if self.plot_data is None: return
        
        self.ax_pdos.cla()
        self.ax_mid.cla()
        self.ax_int.cla()
        self.bc_text_obj = None
        
        # 费米能级轴向偏移量计算
        e_shift = self.spin_fermi.value() if self.chk_fermi.isChecked() else 0.0
        e_common = self.plot_data['E_common'] - e_shift

        sel_el = self.drop_element.currentText()
        sel_l = self.drop_main_l.currentText()
        sel_m = self.drop_sub_m.currentText()
        spin_mode = self.drop_spin_channel.currentText()
        mid_mode = self.drop_mid_mode.currentText()
        active_chart = self.drop_active_chart.currentText()
        
        theme_colors = THEMES[self.drop_theme.currentText()]
        is_density = mid_mode == 'Spin Density (Up - Down)'
        
        full_pos = [0.12, 0.12, 0.68, 0.76]
        self.ax_pdos.set_visible(False)
        self.ax_mid.set_visible(False)
        self.ax_int.set_visible(False)
        
        if "1. Projected" in active_chart:
            self.drop_spin_channel.setVisible(True)
            self.drop_mid_mode.setVisible(False)
            self.btn_calc_bc.setEnabled(True)  
            self.ax_pdos.set_position(full_pos); self.ax_pdos.set_visible(True); active_ax = self.ax_pdos
        elif "2. Spin" in active_chart:
            self.drop_spin_channel.setVisible(False)
            self.drop_mid_mode.setVisible(True)
            self.btn_calc_bc.setEnabled(False) 
            self.ax_mid.set_position(full_pos); self.ax_mid.set_visible(True); active_ax = self.ax_mid
        else:
            self.drop_spin_channel.setVisible(False)
            self.drop_mid_mode.setVisible(False)
            self.btn_calc_bc.setEnabled(False) 
            self.ax_int.set_position(full_pos); self.ax_int.set_visible(True); active_ax = self.ax_int
            
        targets = []
        show_global_total_overlay = False
        
        if sel_el in ['Total System (Sum)', 'All Elements + Total'] and sel_l == 's+p+d+f (All)':
            targets_l = ['s'] + [k for k in ORBITAL_GROUPS.keys() if any(sub in self.plot_data['SubOrbitals'] for sub in ORBITAL_GROUPS[k])]
            for l_key in targets_l:
                targets.append((l_key, -1, l_key, True))
            show_global_total_overlay = True
        elif sel_el == 'Total System (Sum)':
            key = 'tot'
            if sel_l in ['tot', 's', 'p', 'd', 'f']: key = sel_l
            elif sel_m != 'All Projections' and sel_m != 'N/A': key = sel_m
            targets.append((key, -1, key, True)) 
        elif sel_el == 'All Elements + Total':
            key = 'tot'
            if sel_l in ['tot', 's', 'p', 'd', 'f']: key = sel_l
            elif sel_m != 'All Projections' and sel_m != 'N/A': key = sel_m
            for i, name in enumerate(self.plot_data['Names']):
                targets.append((name, i, key, False))
            show_global_total_overlay = True 
        else:
            el_idx = self.plot_data['Names'].index(sel_el)
            if sel_l == 's+p+d+f (All)':
                pass 
            elif sel_l in ['tot', 's']:
                targets.append((sel_l, el_idx, sel_l, False))
            else:
                if sel_m != 'All Projections' and sel_m != 'N/A':
                    targets.append((sel_m, el_idx, sel_m, False))
                
        execution_queue = []
        if sel_el in ['Total System (Sum)', 'All Elements + Total'] or (sel_l != 's+p+d+f (All)' and sel_m != 'All Projections'):
            for item in targets:
                execution_queue.append(item)
        else:
            el_idx = self.plot_data['Names'].index(sel_el)
            if sel_l == 's+p+d+f (All)':
                targets_l = ['s'] + [k for k in ORBITAL_GROUPS.keys() if any(sub in self.plot_data['SubOrbitals'] for sub in ORBITAL_GROUPS[k])]
                for l_key in targets_l:
                    execution_queue.append((l_key, el_idx, l_key, False))
            elif sel_m == 'All Projections':
                for sub_m in ORBITAL_GROUPS[sel_l]:
                    if sub_m in self.plot_data['SubOrbitals']:
                        execution_queue.append((sub_m, el_idx, sub_m, False))
                        
        colors = theme_colors * (len(execution_queue) // len(theme_colors) + 1)
        
        sanitized_queue = []
        for item in execution_queue:
            o_key = item[2]
            test_target = self.plot_data['GlobalTotal'] if item[3] else self.plot_data['Orbitals'][max(0, item[1])]
            if o_key in test_target['UP_interp']:
                sanitized_queue.append(item)
                
        bc_table_data = []
        bc_min, bc_max = self.edit_bc_min.value(), self.edit_bc_max.value()

        # --- 📊 1. PDOS Rendering Layer ---
        self.ax_pdos.set_title("Projected Density of States (PDOS)")
        for idx, (label, el_i, o_key, is_g) in enumerate(sanitized_queue):
            orb_data = self.plot_data['GlobalTotal'] if is_g else self.plot_data['Orbitals'][el_i]
            
            if spin_mode == "Spin Comparison (Both Up & Down)":
                self.ax_pdos.plot(e_common, orb_data['UP_interp'][o_key], color=colors[idx], label=label, linewidth=1.5)
                self.ax_pdos.plot(e_common, -orb_data['DW_interp'][o_key], color=colors[idx], label="_nolegend_", linewidth=1.5)
                
                if self.bc_active:
                    bc_up = calc_band_center(e_common, orb_data['UP_interp'][o_key], bc_min, bc_max)
                    bc_dn = calc_band_center(e_common, orb_data['DW_interp'][o_key], bc_min, bc_max)
                    bc_tot = calc_band_center(e_common, orb_data['UP_interp'][o_key] + orb_data['DW_interp'][o_key], bc_min, bc_max)
                    bc_table_data.append([
                        label,
                        f"{bc_up:.3f}" if not np.isnan(bc_up) else "-",
                        f"{bc_dn:.3f}" if not np.isnan(bc_dn) else "-",
                        f"{bc_tot:.3f}" if not np.isnan(bc_tot) else "-"
                    ])
                    if not np.isnan(bc_tot):
                        self.ax_pdos.axvline(bc_tot, color=colors[idx], linestyle=':', linewidth=1.5, alpha=0.85)
                    
            elif spin_mode == "Spin Up Only":
                self.ax_pdos.plot(e_common, orb_data['UP_interp'][o_key], color=colors[idx], label=label, linewidth=1.5)
                if self.bc_active:
                    bc_up = calc_band_center(e_common, orb_data['UP_interp'][o_key], bc_min, bc_max)
                    bc_table_data.append([
                        label,
                        f"{bc_up:.3f}" if not np.isnan(bc_up) else "-",
                        "-",
                        "-"
                    ])
                    if not np.isnan(bc_up):
                        self.ax_pdos.axvline(bc_up, color=colors[idx], linestyle=':', linewidth=1.5, alpha=0.85)
                    
            elif spin_mode == "Spin Down Only":
                self.ax_pdos.plot(e_common, -orb_data['DW_interp'][o_key], color=colors[idx], label=label, linewidth=1.5)
                if self.bc_active:
                    bc_dn = calc_band_center(e_common, orb_data['DW_interp'][o_key], bc_min, bc_max)
                    bc_table_data.append([
                        label,
                        "-",
                        f"{bc_dn:.3f}" if not np.isnan(bc_dn) else "-",
                        "-"
                    ])
                    if not np.isnan(bc_dn):
                        self.ax_pdos.axvline(bc_dn, color=colors[idx], linestyle=':', linewidth=1.5, alpha=0.85)
                
        if show_global_total_overlay:
            g_data = self.plot_data['GlobalTotal']
            overlay_keys = ['tot'] if sel_l == 's+p+d+f (All)' else [sel_l] if sel_l in ['tot', 's', 'p', 'd', 'f'] else ['tot']
            if sel_m != 'All Projections' and sel_m != 'N/A': overlay_keys = [sel_m]
            
            for ok in overlay_keys:
                if ok in g_data['UP_interp']:
                    label_suffix = "Total" if ok == 'tot' else f"Total-{ok}"
                    
                    if spin_mode == "Spin Comparison (Both Up & Down)":
                        self.ax_pdos.plot(e_common, g_data['UP_interp'][ok], color='black', label=label_suffix, linewidth=2.3)
                        self.ax_pdos.plot(e_common, -g_data['DW_interp'][ok], color='black', label="_nolegend_", linewidth=2.3)
                        
                        if self.bc_active:
                            bc_up = calc_band_center(e_common, g_data['UP_interp'][ok], bc_min, bc_max)
                            bc_dn = calc_band_center(e_common, g_data['DW_interp'][ok], bc_min, bc_max)
                            bc_tot = calc_band_center(e_common, g_data['UP_interp'][ok] + g_data['DW_interp'][ok], bc_min, bc_max)
                            bc_table_data.append([
                                label_suffix,
                                f"{bc_up:.3f}" if not np.isnan(bc_up) else "-",
                                f"{bc_dn:.3f}" if not np.isnan(bc_dn) else "-",
                                f"{bc_tot:.3f}" if not np.isnan(bc_tot) else "-"
                            ])
                    elif spin_mode == "Spin Up Only":
                        self.ax_pdos.plot(e_common, g_data['UP_interp'][ok], color='black', label=label_suffix, linewidth=2.3)
                        if self.bc_active:
                            bc_up = calc_band_center(e_common, g_data['UP_interp'][ok], bc_min, bc_max)
                            bc_table_data.append([
                                label_suffix,
                                f"{bc_up:.3f}" if not np.isnan(bc_up) else "-",
                                "-",
                                "-"
                            ])
                    elif spin_mode == "Spin Down Only":
                        self.ax_pdos.plot(e_common, -g_data['DW_interp'][ok], color='black', label=label_suffix, linewidth=2.3)
                        if self.bc_active:
                            bc_dn = calc_band_center(e_common, g_data['DW_interp'][ok], bc_min, bc_max)
                            bc_table_data.append([
                                label_suffix,
                                "-",
                                f"{bc_dn:.3f}" if not np.isnan(bc_dn) else "-",
                                "-"
                            ])

        if self.bc_active and len(bc_table_data) > 0 and "1. Projected" in active_chart:
            title_line = f"Band Centers [{bc_min:.1f}, {bc_max:.1f}] eV"
            header_line = f"{'Target':<14} {'Spin Up':^10} {'Spin Dn':^10} {'Total':^10}"
            sep_line = "-" * len(header_line)
            
            lines_list = [title_line, sep_line, header_line, sep_line]
            for row in bc_table_data:
                lines_list.append(f"{row[0]:<14} {row[1]:^10} {row[2]:^10} {row[3]:^10}")
            lines_list.append(sep_line)
            
            bc_box_text = "\n".join(lines_list)
            self.bc_text_obj = self.ax_pdos.text(
                self.bc_box_pos[0], self.bc_box_pos[1], bc_box_text, 
                transform=self.ax_pdos.transAxes,
                ha='right', va='top', 
                fontsize=self.bc_box_fontsize, 
                fontweight='bold', color='red', family='monospace',
                bbox=dict(facecolor='white', alpha=0.92, edgecolor='black', boxstyle='round,pad=0.4')
            )

        # --- 📊 2. Spin Property Layer ---
        if is_density:
            self.ax_mid.set_title(r"Spin Density ($\Delta$D = D_$\uparrow$ - D_$\downarrow$)")
            self.ax_mid.set_ylabel(r"$\Delta$D (DOS)")
        else:
            self.ax_mid.set_title("Spin Polarization Ratio (P)")
            self.ax_mid.set_ylabel("Ratio")
            self.ax_mid.set_ylim(-1.1, 1.1)
            
        for idx, (label, el_i, o_key, is_g) in enumerate(sanitized_queue):
            orb_data = self.plot_data['GlobalTotal'] if is_g else self.plot_data['Orbitals'][el_i]
            sd = orb_data['UP_interp'][o_key] - orb_data['DW_interp'][o_key]
            
            if is_density:
                self.ax_mid.plot(e_common, sd, color=colors[idx], label=label, linewidth=1.5)
            else:
                denom = orb_data['UP_interp'][o_key] + orb_data['DW_interp'][o_key]
                pr = np.zeros_like(e_common)
                mask = denom > (denom.max() * 1e-4)
                pr[mask] = sd[mask] / denom[mask]
                self.ax_mid.plot(e_common, pr, color=colors[idx], label=label, linewidth=1.5)
                
        if show_global_total_overlay:
            for ok in overlay_keys:
                if ok in g_data['UP_interp']:
                    sd_g = g_data['UP_interp'][ok] - g_data['DW_interp'][ok]
                    label_suffix = "Total" if ok == 'tot' else f"Total-{ok}"
                    if is_density:
                        self.ax_mid.plot(e_common, sd_g, color='black', label=label_suffix, linewidth=2.3)
                    else:
                        denom_g = g_data['UP_interp'][ok] + g_data['DW_interp'][ok]
                        pr_g = np.zeros_like(e_common)
                        mask_g = denom_g > (denom_g.max() * 1e-4)
                        pr_g[mask_g] = sd_g[mask_g] / denom_g[mask_g]
                        self.ax_mid.plot(e_common, pr_g, color='black', label=label_suffix, linewidth=2.3)

        # --- 📊 3. Cumulative Electron Integration Layer ---
        for idx, (label, el_i, o_key, is_g) in enumerate(sanitized_queue):
            orb_data = self.plot_data['GlobalTotal'] if is_g else self.plot_data['Orbitals'][el_i]
            sd = orb_data['UP_interp'][o_key] - orb_data['DW_interp'][o_key]
            int_p = cumulative_trapezoid(sd, e_common, initial=0)
            self.ax_int.plot(e_common, int_p, color=colors[idx], label=label, linewidth=1.5)
            
        if show_global_total_overlay:
            for ok in overlay_keys:
                if ok in g_data['UP_interp']:
                    sd_g = g_data['UP_interp'][ok] - g_data['DW_interp'][ok]
                    int_g = cumulative_trapezoid(sd_g, e_common, initial=0)
                    label_suffix = "Total" if ok == 'tot' else f"Total-{ok}"
                    self.ax_int.plot(e_common, int_g, color='black', label=label_suffix, linewidth=2.3)

        active_ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), borderaxespad=0, fontsize=8)

        min_e, max_e = self.edit_min_e.value(), self.edit_max_e.value()
        if min_e < max_e: self.ax_pdos.set_xlim(min_e, max_e)
        min_y, max_y = self.edit_min_y.value(), self.edit_max_y.value()
        if min_y < max_y: self.ax_pdos.set_ylim(min_y, max_y)
            
        for ax in [self.ax_pdos, self.ax_mid, self.ax_int]:
            ax.grid(True, linestyle='--', alpha=0.5)
            ax.axhline(0, color='gray', linewidth=0.8, alpha=0.7)
            ax.axvline(0, color='gray', linestyle='--', linewidth=1.0, alpha=0.8)
            
        self.ax_pdos.set_xlabel(r"$E - E_F$ (eV)" if self.chk_fermi.isChecked() else "Energy (eV)")
        self.ax_pdos.set_ylabel("DOS (states/eV)")
        self.ax_mid.set_ylabel("Value")
        self.ax_int.set_xlabel(r"$E - E_F$ (eV)" if self.chk_fermi.isChecked() else "Energy (eV)")
        self.ax_int.set_ylabel(r"$\Delta$N (e)")
        self.ax_int.set_title(r"Cumulative Net Spin Electrons ($\Delta$N)")
        
        self.canvas.draw()