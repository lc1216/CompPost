import os
import numpy as np
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, 
                             QPushButton, QLabel, QFileDialog, QMessageBox, 
                             QGroupBox, QComboBox, QCheckBox, QDoubleSpinBox, 
                             QTableWidget, QTableWidgetItem, QHeaderView, QSplitter)
from PyQt6.QtCore import Qt
import matplotlib
matplotlib.use('qtagg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

from Chgcartools.core import ChgcarParser

class ChgcarMainWidget(QWidget):
    def __init__(self, parent_widget=None):
        super().__init__(parent_widget)
        self.structure = None
        self.total_grid = None
        self.diff_grid = None
        self.current_curve_data = {}
        self.init_ui()

    def init_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(12, 12, 12, 12)
        main_layout.setSpacing(12)

        # ----------------- 左侧控制面板 -----------------
        panel_left = QWidget()
        panel_left.setFixedWidth(380)
        lay_left = QVBoxLayout(panel_left)
        lay_left.setSpacing(8)

        # 1. 文件载入
        gb_io = QGroupBox("1. VASP CHGCAR / LOCPOT File Input")
        lay_io = QVBoxLayout(gb_io)
        self.btn_load = QPushButton("📂 Load CHGCAR / LOCPOT File")
        self.btn_load.setFixedHeight(34)
        self.btn_load.clicked.connect(self.load_file)
        self.lbl_file = QLabel("No file loaded...")
        self.lbl_file.setStyleSheet("color: #64748b; font-size: 11px;")
        self.lbl_grid_info = QLabel("Grid: N/A | Volume: N/A")
        self.lbl_grid_info.setStyleSheet("color: #0284c7; font-weight: bold; font-size: 11px;")
        lay_io.addWidget(self.btn_load)
        lay_io.addWidget(self.lbl_file)
        lay_io.addWidget(self.lbl_grid_info)
        lay_left.addWidget(gb_io)

        # 2. 积分晶轴与通道配置
        gb_axis = QGroupBox("2. Planar Projection & Integration Settings")
        lay_axis = QGridLayout(gb_axis)
        
        lay_axis.addWidget(QLabel("Projection Axis:"), 0, 0)
        self.cb_axis = QComboBox()
        self.cb_axis.addItems(["c-axis (Default, 沿 z 轴)", "a-axis (沿 x 轴)", "b-axis (沿 y 轴)"])
        self.cb_axis.currentIndexChanged.connect(self.calculate_profile)
        lay_axis.addWidget(self.cb_axis, 0, 1)

        lay_axis.addWidget(QLabel("Charge Channel:"), 1, 0)
        self.cb_channel = QComboBox()
        self.cb_channel.addItems(["Total Charge Density (ρ_up + ρ_dw)", "Spin Density (ρ_up - ρ_dw)"])
        self.cb_channel.currentIndexChanged.connect(self.calculate_profile)
        lay_axis.addWidget(self.cb_channel, 1, 1)

        lay_axis.addWidget(QLabel("Y-Unit Mode:"), 2, 0)
        self.cb_unit = QComboBox()
        self.cb_unit.addItems(["Linear Density (e/Å)", "Normalized Unit Cell Raw"])
        self.cb_unit.currentIndexChanged.connect(self.calculate_profile)
        lay_axis.addWidget(self.cb_unit, 2, 1)

        self.chk_show_atoms = QCheckBox("Mark Atom Coordinates on Axis")
        self.chk_show_atoms.setChecked(True)
        self.chk_show_atoms.toggled.connect(self.render_plot)
        lay_axis.addWidget(self.chk_show_atoms, 3, 0, 1, 2)

        self.chk_cum_electrons = QCheckBox("Show Cumulative Electron Integral N(z)")
        self.chk_cum_electrons.setChecked(False)
        self.chk_cum_electrons.toggled.connect(self.render_plot)
        lay_axis.addWidget(self.chk_cum_electrons, 4, 0, 1, 2)

        self.btn_recalc = QPushButton("⚡ Recompute Planar Average")
        self.btn_recalc.setObjectName("btnPrimary")
        self.btn_recalc.setFixedHeight(36)
        self.btn_recalc.clicked.connect(self.calculate_profile)
        lay_axis.addWidget(self.btn_recalc, 5, 0, 1, 2)
        lay_left.addWidget(gb_axis)

        # 3. 统计指标卡
        gb_metrics = QGroupBox("3. Charge Profile Metrics")
        lay_m = QVBoxLayout(gb_metrics)
        self.lbl_metrics = QLabel(
            "Axis Length L   : -\n"
            "Total Electrons : -\n"
            "Max Density     : -\n"
            "Min Density     : -\n"
            "Peak-to-Valley  : -"
        )
        self.lbl_metrics.setStyleSheet("font-family: 'Consolas', monospace; font-weight: bold; color: #4da6ff; font-size: 11px;")
        lay_m.addWidget(self.lbl_metrics)
        lay_left.addWidget(gb_metrics)
        lay_left.addStretch()

        # 4. 数据导出
        lay_exp = QHBoxLayout()
        self.btn_export_data = QPushButton("💾 Export Origin Curve (.txt)")
        self.btn_export_data.setObjectName("btnSuccess")
        self.btn_export_data.clicked.connect(self.export_curve_data)
        self.btn_export_fig = QPushButton("🖼️ Export Vector SVG")
        self.btn_export_fig.clicked.connect(self.export_figure)
        lay_exp.addWidget(self.btn_export_data)
        lay_exp.addWidget(self.btn_export_fig)
        lay_left.addLayout(lay_exp)

        # ----------------- 右侧曲线图表与原子表格 -----------------
        panel_right = QWidget()
        lay_right = QVBoxLayout(panel_right)
        splitter = QSplitter(Qt.Orientation.Vertical)

        w_plot = QWidget()
        lay_plot = QVBoxLayout(w_plot)
        lay_plot.setContentsMargins(0, 0, 0, 0)
        self.fig = Figure(figsize=(7, 5), dpi=100)
        self.canvas = FigureCanvas(self.fig)
        self.toolbar = NavigationToolbar(self.canvas, w_plot)
        lay_plot.addWidget(self.toolbar)
        lay_plot.addWidget(self.canvas)
        splitter.addWidget(w_plot)

        self.table_atoms = QTableWidget(0, 4)
        self.table_atoms.setHorizontalHeaderLabels(["Site #", "Element", "Fractional Coord", "Cartesian Distance (Å)"])
        self.table_atoms.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table_atoms.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        splitter.addWidget(self.table_atoms)
        splitter.setSizes([480, 220])

        lay_right.addWidget(splitter)
        main_layout.addWidget(panel_left)
        main_layout.addWidget(panel_right, 1)

    def load_file(self):
        fname, _ = QFileDialog.getOpenFileName(
            self, "Select VASP CHGCAR or LOCPOT", "", 
            "CHGCAR Files (CHGCAR* LOCPOT* *.vasp);;All Files (*)"
        )
        if not fname: return
        try:
            struct, total_grid, diff_grid = ChgcarParser.parse_chgcar(fname)
            self.structure = struct
            self.total_grid = total_grid
            self.diff_grid = diff_grid

            nx, ny, nz = total_grid.shape
            vol = struct.volume
            self.lbl_file.setText(f"Loaded: {os.path.basename(fname)} ({len(struct)} atoms)")
            self.lbl_grid_info.setText(f"Grid: {nx}x{ny}x{nz} | Vol: {vol:.2f} Å³")
            
            # 若无自旋数据，禁用自旋通道选项
            if diff_grid is None:
                self.cb_channel.setCurrentIndex(0)
                self.cb_channel.setEnabled(False)
            else:
                self.cb_channel.setEnabled(True)

            self.calculate_profile()
            QMessageBox.information(self, "Success", f"CHGCAR loaded successfully!\nGrid: {nx}x{ny}x{nz}")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to parse CHGCAR file:\n{str(e)}")

    def _get_axis_index(self):
        idx_map = {0: 2, 1: 0, 2: 1}  # 0: c-axis, 1: a-axis, 2: b-axis
        return idx_map[self.cb_axis.currentIndex()]

    def calculate_profile(self):
        if self.structure is None or self.total_grid is None: return
        axis = self._get_axis_index()
        is_spin = (self.cb_channel.currentIndex() == 1) and (self.diff_grid is not None)
        active_grid = self.diff_grid if is_spin else self.total_grid
        unit_mode = "density" if self.cb_unit.currentIndex() == 0 else "raw"

        lattice_matrix = self.structure.lattice.matrix
        dist_axis, profile, cumulative = ChgcarParser.calculate_planar_average(
            active_grid, lattice_matrix, axis=axis, mode=unit_mode
        )

        axis_len = np.linalg.norm(lattice_matrix[axis])
        total_elec = cumulative[-1]
        max_d = np.max(profile)
        min_d = np.min(profile)

        self.current_curve_data = {
            'dist_axis': dist_axis,
            'profile': profile,
            'cumulative': cumulative,
            'axis_index': axis,
            'axis_length': axis_len
        }

        self.lbl_metrics.setText(
            f"Axis Length L   : {axis_len:.3f} Å\n"
            f"Total Electrons : {total_elec:.2f} e\n"
            f"Max Density     : {max_d:.4f}\n"
            f"Min Density     : {min_d:.4f}\n"
            f"Peak-to-Valley  : {max_d - min_d:.4f}"
        )

        # 刷新原子沿轴坐标表格
        self._update_atom_table(axis, axis_len)
        self.render_plot()

    def _update_atom_table(self, axis, axis_len):
        sites = self.structure.sites
        self.table_atoms.setRowCount(len(sites))
        for r, site in enumerate(sites):
            frac_val = site.frac_coords[axis] % 1.0
            cart_dist = frac_val * axis_len
            self.table_atoms.setItem(r, 0, QTableWidgetItem(str(r + 1)))
            self.table_atoms.setItem(r, 1, QTableWidgetItem(site.specie.symbol))
            self.table_atoms.setItem(r, 2, QTableWidgetItem(f"{frac_val:.4f}"))
            self.table_atoms.setItem(r, 3, QTableWidgetItem(f"{cart_dist:.3f}"))
            for c in range(4):
                self.table_atoms.item(r, c).setTextAlignment(Qt.AlignmentFlag.AlignCenter)

    def render_plot(self):
        if not self.current_curve_data: return
        self.fig.clf()
        ax = self.fig.add_subplot(111)

        d = self.current_curve_data['dist_axis']
        p = self.current_curve_data['profile']
        cum = self.current_curve_data['cumulative']
        axis_name = ["a-axis", "b-axis", "c-axis"][self.current_curve_data['axis_index']]
        is_spin = (self.cb_channel.currentIndex() == 1)

        line_color = '#e11d48' if is_spin else '#0284c7'
        label_name = r"Spin Density \(\Delta\rho(z)\)" if is_spin else r"Planar Average \(\bar{\rho}(z)\)"
        
        ax.plot(d, p, color=line_color, lw=2.0, label=label_name)
        ax.fill_between(d, 0, p, color=line_color, alpha=0.2)

        # 标注各原子投影位置
        if self.chk_show_atoms.isChecked() and self.structure is not None:
            axis_len = self.current_curve_data['axis_length']
            axis = self.current_curve_data['axis_index']
            plotted_species = set()
            elem_colors = {'O': 'red', 'Li': 'green', 'Na': 'purple', 'Fe': 'brown', 'Co': 'blue', 'Ni': 'teal'}
            
            for site in self.structure.sites:
                pos = (site.frac_coords[axis] % 1.0) * axis_len
                sp = site.specie.symbol
                lbl = f"Atom: {sp}" if sp not in plotted_species else "_nolegend_"
                plotted_species.add(sp)
                c = elem_colors.get(sp, 'gray')
                ax.axvline(pos, color=c, alpha=0.35, ls=':', lw=1.2, label=lbl)

        # 双 Y 轴绘制累积积分
        if self.chk_cum_electrons.isChecked():
            ax_cum = ax.twinx()
            ax_cum.plot(d, cum, color='#10b981', lw=1.5, ls='--', label=r'Cumulative Electrons \(N(z)\)')
            ax_cum.set_ylabel(r"Cumulative Electrons \(N(z)\) (e)", color='#10b981')
            ax_cum.tick_params(axis='y', labelcolor='#10b981')

        unit_label = r"\(\bar{\rho}\) (\(\mathrm{e/\AA}\))" if self.cb_unit.currentIndex() == 0 else r"Raw Amplitude"
        ax.set_title(f"Planar Average Charge Density Profile along {axis_name}")
        ax.set_xlabel(f"Distance along {axis_name} (Å)")
        ax.set_ylabel(unit_label)
        ax.set_xlim(0, self.current_curve_data['axis_length'])
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.legend(loc='upper right', fontsize=8.5)

        self.fig.tight_layout()
        self.canvas.draw()

    def export_curve_data(self):
        if not self.current_curve_data: return
        fname, _ = QFileDialog.getSaveFileName(self, "Export Curve Data", "Planar_Average_Charge_Density.txt", "Text Files (*.txt);;Data (*.dat)")
        if fname:
            d = self.current_curve_data['dist_axis']
            p = self.current_curve_data['profile']
            cum = self.current_curve_data['cumulative']
            axis_name = ["a", "b", "c"][self.current_curve_data['axis_index']]
            
            with open(fname, 'w', encoding='utf-8') as f:
                f.write(f"# Planar Average Charge Density Profile along {axis_name}-axis\n")
                f.write(f"# Distance_{axis_name}(A)\tPlanar_Avg_Density\tCumulative_Electrons\n")
                for dist, dens, c in zip(d, p, cum):
                    f.write(f"{dist:.6f}\t{dens:.8e}\t{c:.6f}\n")
            QMessageBox.information(self, "Success", f"Curve data exported successfully to:\n{os.path.basename(fname)}")

    def export_figure(self):
        fname, _ = QFileDialog.getSaveFileName(self, "Export Figure", "Planar_Charge_Density.svg", "Scalable Vector Graphics (*.svg);;PDF (*.pdf);;PNG (*.png)")
        if fname:
            self.fig.savefig(fname, dpi=600, bbox_inches='tight')
            QMessageBox.information(self, "Success", f"Figure exported to {os.path.basename(fname)} successfully!")