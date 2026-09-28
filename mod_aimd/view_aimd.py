import os
import numpy as np
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QPushButton, 
                             QLabel, QFileDialog, QMessageBox, QGroupBox, 
                             QComboBox, QLineEdit, QDoubleSpinBox, QSpinBox, QDialog)
import matplotlib
matplotlib.use('QtAgg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt

from mod_core.cv_utils import CV_Utils
from mod_aimd.dialogs import ExportDialog, SuperposeSetupDialog, OverlapFixDialog
from mod_aimd.worker import AIMDCalcWorker
from mod_aimd.plots import AIMDPlotter, HAS_SCIPY

try:
    from scipy.ndimage import gaussian_filter
except ImportError:
    pass

class Mod6_AIMD(QWidget):
    def __init__(self, parent_widget=None):
        super().__init__(parent_widget)
        self.raw_xyz, self.xyz_headers, self.xyz_steps = [], [], []
        self.raw_cell, self.cell_steps, self.cell_data = [], [], []
        self.out_steps, self.out_energies = [], []
        self.plot_data = {}
        self.last_mode = ''
        self.superpose_element = ''
        self.superpose_indices = 'all'
        self.superpose_smoothing = 0.2
        self.init_ui()

    def init_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(15, 15, 15, 15)
        main_layout.setSpacing(15)

        # ================= 左侧控制面板布局 =================
        panel_left = QWidget(); panel_left.setFixedWidth(380)
        lay_left = QVBoxLayout(panel_left)
        lay_left.setSpacing(8)
        
        gb_io = QGroupBox("1. Trajectory & Lattice Data")
        lay_io = QVBoxLayout(gb_io)
        self.btn_xyz = QPushButton("📂 1. Load Trajectory (.xyz)")
        self.btn_xyz.clicked.connect(lambda: self.load_xyz())
        self.lbl_xyz = QLabel("Not Loaded")
        
        self.btn_cell = QPushButton("📂 2. Load Lattice (.cell/.out)")
        self.btn_cell.clicked.connect(lambda: self.load_cell())
        self.lbl_cell = QLabel("Not Loaded")
        
        self.btn_out = QPushButton("📂 3. Load Energy (.out)")
        self.btn_out.clicked.connect(lambda: self.load_out())
        self.lbl_out = QLabel("Not Loaded (Optional)")
        
        self.btn_fix = QPushButton("🛠️ Fix Restart Overlap")
        self.btn_fix.setObjectName("btnWarning")
        self.btn_fix.clicked.connect(self.open_overlap_fix)

        lay_io.addWidget(self.btn_xyz); lay_io.addWidget(self.lbl_xyz)
        lay_io.addWidget(self.btn_cell); lay_io.addWidget(self.lbl_cell)
        lay_io.addWidget(self.btn_out); lay_io.addWidget(self.lbl_out)
        lay_io.addWidget(self.btn_fix)
        lay_left.addWidget(gb_io)

        gb_params = QGroupBox("2. Simulation Parameters")
        lay_p = QGridLayout(gb_params)
        lay_p.addWidget(QLabel("Target Ion:"), 0, 0)
        self.cb_elem = QComboBox(); self.cb_elem.addItem("- Wait -")
        lay_p.addWidget(self.cb_elem, 0, 1)
        lay_p.addWidget(QLabel("Time Step dt(fs):"), 1, 0)
        self.spin_dt = QDoubleSpinBox(); self.spin_dt.setRange(0.01, 999999.0); self.spin_dt.setValue(1.0)
        lay_p.addWidget(self.spin_dt, 1, 1)
        
        lay_p.addWidget(QLabel("Temp T(K):"), 2, 0)
        self.spin_T = QDoubleSpinBox(); self.spin_T.setRange(0, 5000); self.spin_T.setValue(600)
        lay_p.addWidget(self.spin_T, 2, 1)
        lay_p.addWidget(QLabel("Start Frame:"), 3, 0)
        self.spin_start = QSpinBox(); self.spin_start.setRange(1, 999999); self.spin_start.setValue(100)
        lay_p.addWidget(self.spin_start, 3, 1)
        lay_p.addWidget(QLabel("End (0=Last):"), 4, 0)
        self.spin_end = QSpinBox(); self.spin_end.setRange(0, 999999); self.spin_end.setValue(0)
        lay_p.addWidget(self.spin_end, 4, 1)

        self.cb_com = QComboBox()
        self.cb_com.addItems(['None', 'Fix Framework Drift', 'Fix All Atoms Drift'])
        self.cb_com.setCurrentText('Fix Framework Drift')
        lay_p.addWidget(QLabel("COM Drift Fix:"), 5, 0); lay_p.addWidget(self.cb_com, 5, 1)
        lay_left.addWidget(gb_params)

        gb_artifact = QGroupBox("3. Superimposed Channel Artifact")
        lay_art = QVBoxLayout(gb_artifact)
        lay_super_mode = QHBoxLayout()
        self.cb_super = QComboBox()
        self.cb_super.addItems(['Avg Framework + Target (POSCAR)', 'Avg Framework + Density (CHGCAR)', 'Target Only (POSCAR)'])
        self.btn_super_setup = QPushButton("⚙️")
        self.btn_super_setup.clicked.connect(self.open_superpose_setup)
        lay_super_mode.addWidget(self.cb_super, 3); lay_super_mode.addWidget(self.btn_super_setup, 1)
        lay_art.addLayout(lay_super_mode)

        self.btn_unified_generate = QPushButton("📥 Export Superimposed Artifact")
        self.btn_unified_generate.setObjectName("btnPrimary")
        self.btn_unified_generate.clicked.connect(self.handle_unified_generation)
        lay_art.addWidget(self.btn_unified_generate)
        lay_left.addWidget(gb_artifact)
        lay_left.addStretch()
        
        self.btn_calc = QPushButton("⚡ Run Dynamics Analysis")
        self.btn_calc.setObjectName("btnPrimary")
        self.btn_calc.setFixedHeight(44)
        self.btn_calc.clicked.connect(self._start_analysis)
        self.btn_export = QPushButton("💾 Export Chart Data")
        self.btn_export.setObjectName("btnSuccess")
        self.btn_export.clicked.connect(self.export_data)
        lay_left.addWidget(self.btn_calc); lay_left.addWidget(self.btn_export)

        # ================= 右侧数据可视化面板 =================
        panel_right = QWidget()
        layout_right = QHBoxLayout(panel_right)
        layout_right.setSpacing(12)
        layout_right.setContentsMargins(0, 0, 0, 0)

        gb_plots = QGroupBox("Visualization & Plots")
        lay_p_inner = QVBoxLayout(gb_plots)
        lay_p_inner.setSpacing(6)
        
        lay_layout_ctrl = QHBoxLayout()
        self.cb_view_layout = QComboBox()
        self.cb_view_layout.addItems(['Split View (Std + FEL/PCA)', 'Single View (FEL/PCA Only)'])
        self.cb_view_layout.currentIndexChanged.connect(self.toggle_plot_layout)
        lay_layout_ctrl.addWidget(QLabel("Plot Layout:")); lay_layout_ctrl.addWidget(self.cb_view_layout); lay_layout_ctrl.addStretch()
        lay_p_inner.addLayout(lay_layout_ctrl)
        
        self.fig_top = Figure(figsize=(5.0, 3.2), dpi=100)
        self.canvas_top = FigureCanvas(self.fig_top)
        self.ax_top = self.fig_top.add_subplot(111)
        
        self.fig_bot = Figure(figsize=(5.0, 3.2), dpi=100)
        self.canvas_bot = FigureCanvas(self.fig_bot)
        self.ax_bot = self.fig_bot.add_subplot(111)
        
        lay_p_inner.addWidget(self.canvas_top)
        
        lay_drop = QHBoxLayout()
        lay_drop.setSpacing(6)
        self.cb_plot1 = QComboBox()
        self.cb_plot1.addItems([
            '- Std Dynamics Plots -',
            'Full RMSD', 'Full RMSF', 'Full Rg',
            'Eq. RMSD', 'Eq. RMSF', 'Eq. Radius of Gyration (Rg)',
            'Collective vs Tracer MSD',
            'Velocity Autocorrelation (VACF)',
            'Phonon VDOS Spectrum'
        ])
        self.cb_plot2 = QComboBox()
        self.cb_plot2.addItems(['- FEL Landscapes -', '🎨 Eq. RMSD vs Energy', '🎨 Eq. Rg vs Energy', '🎨 Eq. RMSD vs Rg (Energy CMap)', '🎨 Full RMSD vs Energy', '🎨 Full Rg vs Energy', '🎨 Full RMSD vs Rg (Energy CMap)'])
        self.cb_plot3 = QComboBox()
        self.cb_plot3.addItems(['- PCA Landscapes -', '✨ Eq. PC1 vs Energy', '✨ Eq. PC2 vs Energy', '✨ Eq. PC1 vs PC2 (Energy CMap)', '✨ Full PC1 vs Energy', '✨ Full PC2 vs Energy', '✨ Full PC1 vs PC2 (Energy CMap)'])
        self.cb_style = QComboBox()
        self.cb_style.addItems(['Scatter (Density/Energy)', '2D Contour (FEL)', '3D Surface (FEL)', '3D Proj. Surface (FEL)', '3D Line Proj.', '1D Profile (FEL)'])

        for cb in [self.cb_plot1, self.cb_plot2, self.cb_plot3]:
            cb.currentIndexChanged.connect(lambda _, c=cb: self.switch_plot(c.currentText()))
            lay_drop.addWidget(cb)
        self.cb_style.currentIndexChanged.connect(lambda: self.switch_plot(self.last_mode))
        lay_drop.addWidget(self.cb_style)
        
        lay_p_inner.addLayout(lay_drop)
        lay_p_inner.addWidget(self.canvas_bot)

        gb_data = QGroupBox("Physicochemical Metrics")
        gb_data.setFixedWidth(250)
        lay_data = QVBoxLayout(gb_data)
        lay_data.setSpacing(6)
        
        labels = [
            'D_total (cm\u00b2/s):',
            'Collective D_\u03c3 (cm\u00b2/s):',
            'Haven Ratio (H_R):',
            'D_a (cm\u00b2/s):',
            'D_b (cm\u00b2/s):',
            'D_c (cm\u00b2/s):',
            'Viscosity \u03b7 (cP):', 
            'Motion Index \u03b1:', 
            'Avg B-factor (\u00c5\u00b2):', 
            'Avg Gyration Rg (\u00c5):'
        ]
        self.metric_edits = {}
        
        for text in labels:
            lbl = QLabel(text)
            lbl.setStyleSheet("font-weight: bold; font-size: 11px;")
            lay_data.addWidget(lbl)
            ed = QLineEdit("-")
            ed.setReadOnly(True)
            ed.setObjectName("codePreview")
            lay_data.addWidget(ed)
            self.metric_edits[text] = ed
            
        lay_data.addStretch()
        layout_right.addWidget(gb_plots, 1)
        layout_right.addWidget(gb_data, 0)

        main_layout.addWidget(panel_left)
        main_layout.addWidget(panel_right, 1)

        self.ax_top.set_title("Mean Square Displacement (MSD) & Crystal Axis Components")
        self.ax_top.grid(True)
        self.ax_bot.set_title("Root Mean Square Deviation (RMSD)")
        self.ax_bot.grid(True)
        self.fig_top.tight_layout()
        self.fig_bot.tight_layout()

    def open_overlap_fix(self):
        dlg = OverlapFixDialog(self, self.window())
        if dlg.exec() == QDialog.DialogCode.Accepted:
            if dlg.generated_files.get('xyz'): self.load_xyz(dlg.generated_files['xyz'])
            if dlg.generated_files.get('cell'): self.load_cell(dlg.generated_files['cell'])
            if dlg.generated_files.get('out'): self.load_out(dlg.generated_files['out'])

    def open_superpose_setup(self):
        if not self.xyz_headers: return
        elements = [self.cb_elem.itemText(i) for i in range(self.cb_elem.count())]
        if "- Wait -" in elements: elements.remove("- Wait -")
        current_elem = self.superpose_element or self.cb_elem.currentText()
        if current_elem == "- Wait -": current_elem = elements[0] if elements else ""
        dlg = SuperposeSetupDialog(elements, current_elem, self.superpose_indices, self.cb_super.currentText(), getattr(self, 'superpose_smoothing', 0.2), self)
        if dlg.exec() == QDialog.DialogCode.Accepted: self.superpose_element, self.superpose_indices, self.superpose_smoothing = dlg.get_data()

    def toggle_plot_layout(self):
        is_single = (self.cb_view_layout.currentIndex() == 1)
        self.canvas_top.setVisible(not is_single); self.cb_plot1.setVisible(not is_single)
        self.switch_plot(self.last_mode)

    def load_xyz(self, direct_path=None):
        fname = direct_path or QFileDialog.getOpenFileName(self, "Select XYZ", "", "XYZ Files (*.xyz);;All Files (*)")[0]
        if not fname: return
        with open(fname, 'r', encoding='utf-8') as f: lines = [l.strip('\n') for l in f.readlines() if l.strip()]
        self.raw_xyz = lines; self.xyz_headers, self.xyz_steps = CV_Utils.parseXYZSteps(lines)
        if self.xyz_steps:
            hLine = self.xyz_headers[0] - 1; N = int(lines[hLine-1].strip())
            unique_syms = list(dict.fromkeys([lines[hLine + 1 + i].split()[0] for i in range(N)]))
            self.cb_elem.clear(); self.cb_elem.addItems(unique_syms); self.lbl_xyz.setText(os.path.basename(fname))
            self.spin_start.setValue(max(1, int(len(self.xyz_steps) * 0.1)))
        else: self.lbl_xyz.setText("Failed to Parse")

    def load_cell(self, direct_path=None):
        fname = direct_path or QFileDialog.getOpenFileName(self, "Select CELL", "", "Lattice Files (*.cell *.out);;All Files (*)")[0]
        if not fname: return
        with open(fname, 'r', encoding='utf-8') as f: lines = [l.strip('\n') for l in f.readlines()]
        if fname.lower().endswith('.out'): self.cell_steps, self.cell_data = CV_Utils.parseOUTSteps(lines); self.raw_cell = lines
        else:
            valid = [l for l in lines if l.strip() and not l.strip().startswith('#')]; self.raw_cell = valid
            self.cell_steps, self.cell_data = CV_Utils.parseCELLSteps(valid)
        if self.cell_steps: self.lbl_cell.setText(os.path.basename(fname))

    def load_out(self, direct_path=None):
        fname = direct_path or QFileDialog.getOpenFileName(self, "Select OUT", "", "Output Files (*.out *.log);;All Files (*)")[0]
        if not fname: return
        with open(fname, 'r', encoding='utf-8') as f: lines = [l.strip('\n') for l in f.readlines()]
        steps, energies, last_e = [], [], np.nan
        for line in lines:
            line_str = line.strip()
            if line_str.startswith('ENERGY| Total FORCE_EVAL'): last_e = float(line_str.split()[-1])
            elif 'Step number' in line_str and ('MD|' in line_str or 'OPT|' in line_str): steps.append(int(line_str.split()[-1])); energies.append(last_e)
        if steps: self.out_steps, self.out_energies = steps, energies; self.lbl_out.setText(f"{os.path.basename(fname)} ({len(steps)} frames)")

    def _start_analysis(self):
        if not self.xyz_steps or not self.cell_steps: return
        common_steps, idxXYZ, idxCELL = np.intersect1d(self.xyz_steps, self.cell_steps, return_indices=True)
        hasOut = bool(self.out_steps); alignedEnergies = []
        if hasOut:
            common_steps, idxCommon, idxOUT = np.intersect1d(common_steps, self.out_steps, return_indices=True)
            idxXYZ, idxCELL = idxXYZ[idxCommon], idxCELL[idxCommon]; alignedEnergies = np.array(self.out_energies)[idxOUT]
        if len(common_steps) == 0: return
        numFrames = len(common_steps); endFrame = self.spin_end.value()
        if endFrame <= 0 or endFrame > numFrames: endFrame = numFrames
        if self.spin_start.value() >= endFrame: return

        params = {
            'raw_xyz': self.raw_xyz, 'xyz_headers': self.xyz_headers, 'idxXYZ': idxXYZ,
            'cell_data': self.cell_data, 'idxCELL': idxCELL, 'hasOut': hasOut, 'alignedEnergies': alignedEnergies,
            'targetElem': self.cb_elem.currentText(), 'dt_fs': self.spin_dt.value(), 'Temp_K': self.spin_T.value(),
            'startFrame': self.spin_start.value(), 'endFrame': endFrame, 'comMode': self.cb_com.currentText()
        }
        self.btn_calc.setEnabled(False); self.worker = AIMDCalcWorker(params)
        self.worker.error.connect(lambda e: self._on_worker_error(e))
        self.worker.finished.connect(self._on_analysis_finished); self.worker.start()

    def _on_worker_error(self, err_msg):
        self.btn_calc.setEnabled(True); QMessageBox.critical(self, "Execution Error", err_msg)

    def _on_analysis_finished(self, result):
        self.btn_calc.setEnabled(True)
        self.plot_data = result
        self.plot_data['hasOut'] = bool(self.out_steps)
        total_frames = len(result['time_ps_full'])
        start_val = self.spin_start.value()
        end_val = self.spin_end.value()
        if end_val <= 0 or end_val > total_frames: end_val = total_frames
        self.plot_data['startFrame'] = start_val
        self.plot_data['endFrame'] = end_val
        self.plot_data['Temp_K'] = self.spin_T.value()

        # 刷新所有各向异性扩散率、集体扩散系数与 Haven Ratio
        self.metric_edits['D_total (cm\u00b2/s):'].setText(f"{result['D_tot']:.2e}")
        self.metric_edits['Collective D_\u03c3 (cm\u00b2/s):'].setText(f"{result['D_sigma']:.2e}")
        self.metric_edits['Haven Ratio (H_R):'].setText(f"{result['Haven_Ratio']:.3f}")
        self.metric_edits['D_a (cm\u00b2/s):'].setText(f"{result['D_a']:.2e}")
        self.metric_edits['D_b (cm\u00b2/s):'].setText(f"{result['D_b']:.2e}")
        self.metric_edits['D_c (cm\u00b2/s):'].setText(f"{result['D_c']:.2e}")
        self.metric_edits['Motion Index \u03b1:'].setText(f"{result['Alpha']:.3f}" if result['Alpha'] else "N/A")
        self.metric_edits['Viscosity \u03b7 (cP):'].setText(f"{result['Visc_cP']:.2f}" if result['Visc_cP'] else "\u221e (Solid)")
        self.metric_edits['Avg B-factor (\u00c5\u00b2):'].setText(f"{result['Avg_B']:.2f}")
        self.metric_edits['Avg Gyration Rg (\u00c5):'].setText(f"{result['Avg_Rg']:.3f}")

        # 顶部主图
        self.ax_top.clear()
        elem_name = self.cb_elem.currentText()
        t_full = result['time_ps_full']
        t_trunc = result['time_ps_trunc']
        
        self.ax_top.plot(t_full, result['msd_full'], color='#111827', lw=1.8, label='Total MSD')
        self.ax_top.plot(t_full, result['msd_a_full'], color='#e11d48', lw=1.2, alpha=0.9, label=f'{elem_name}-a axis')
        self.ax_top.plot(t_full, result['msd_b_full'], color='#ca8a04', lw=1.2, alpha=0.9, label=f'{elem_name}-b axis')
        self.ax_top.plot(t_full, result['msd_c_full'], color='#2563eb', lw=1.2, alpha=0.9, label=f'{elem_name}-c axis')
        
        if len(t_trunc) > 2:
            self.ax_top.plot(t_trunc, result['fit_msd_tot'], color='#111827', ls='--', lw=1.4, label='Fit Total')
            self.ax_top.plot(t_trunc, result['fit_msd_a'], color='#e11d48', ls='--', lw=1.2, label='Fit a')
            self.ax_top.plot(t_trunc, result['fit_msd_b'], color='#ca8a04', ls='--', lw=1.2, label='Fit b')
            self.ax_top.plot(t_trunc, result['fit_msd_c'], color='#2563eb', ls='--', lw=1.2, label='Fit c')
            
        self.ax_top.set_title("Mean Square Displacement (MSD) & Crystal Axis Components")
        self.ax_top.set_xlabel("Time (ps)")
        self.ax_top.set_ylabel(r"MSD ($\mathrm{\AA}^2$)")
        self.ax_top.legend(loc='upper left', ncol=2, fontsize=7.5)
        self.ax_top.grid(True, linestyle='--', alpha=0.5)
        self.fig_top.tight_layout()
        self.canvas_top.draw()
        
        self.switch_plot('Full RMSD')

    def switch_plot(self, mode):
        if not mode or mode.startswith('-'): return
        pd = self.plot_data
        if not pd or pd.get('time_ps_full') is None: return
        self.last_mode = mode
        fig = self.fig_bot
        fig.clf()
        ax = fig.add_subplot(111)
        elem_name = self.cb_elem.currentText()
        
        def do_fel_plot(x, y, c, xlab, ylab, is_energy_cmap=False):
            style = self.cb_style.currentText(); T = pd.get('Temp_K', 300)
            if 'Scatter' in style:
                if is_energy_cmap: AIMDPlotter.plot_energy(fig, ax, x, y, c, xlab, ylab)
                else: AIMDPlotter.plot_density(fig, ax, x, y, xlab, ylab)
            elif '2D Contour' in style or '3D Surface' in style or '3D Proj. Surface' in style or '3D Line Proj.' in style or '1D Profile' in style:
                if not HAS_SCIPY: return
                if '2D Contour' in style: AIMDPlotter.plot_2d_contour_fel(fig, ax, x, y, xlab, ylab, T)
                elif '3D Surface' in style: AIMDPlotter.plot_3d_surface_fel(fig, ax, x, y, xlab, ylab, T)
                elif '3D Proj. Surface' in style: AIMDPlotter.plot_3d_surface_projections_fel(fig, ax, x, y, xlab, ylab, T)
                elif '3D Line Proj.' in style: AIMDPlotter.plot_3d_line_projections_fel(fig, ax, x, y, xlab, ylab, T)
                elif '1D Profile' in style: AIMDPlotter.plot_1d_profile_fel(fig, ax, x, xlab, T)
        
        if 'Collective vs Tracer' in mode or 'Haven' in mode:
            AIMDPlotter.plot_haven_comparison(
                fig, ax, 
                pd['time_ps_trunc'], 
                pd['msd_trunc'], 
                pd['msd_col_trunc'], 
                pd['fit_msd_tot'], 
                pd['fit_msd_col'], 
                pd.get('Haven_Ratio', 1.0), 
                elem_name
            )
        elif 'Velocity Autocorrelation' in mode or 'VACF' in mode:
            AIMDPlotter.plot_vacf(fig, ax, pd['time_vacf_ps'], pd['vacf'], elem_name)
        elif 'Phonon VDOS' in mode:
            AIMDPlotter.plot_vdos(fig, ax, pd['freq_cm'], pd['vdos'], elem_name)
        elif '🎨' in mode or '✨' in mode:
            if not pd.get('hasOut'):
                ax.set_title("⚠️ Energy (.out) not loaded. Cannot plot FEL!")
            else:
                if 'Eq. RMSD vs Energy' in mode: do_fel_plot(pd['rmsd_trunc'], pd['energies_trunc'], None, 'Eq. RMSD (Å)', 'Relative Energy (eV)')
                elif 'Eq. Rg vs Energy' in mode: do_fel_plot(pd['rg_trunc'], pd['energies_trunc'], None, 'Eq. Rg (Å)', 'Relative Energy (eV)')
                elif 'Eq. RMSD vs Rg' in mode: do_fel_plot(pd['rmsd_trunc'], pd['rg_trunc'], pd['energies_trunc'], 'Eq. RMSD (Å)', 'Eq. Rg (Å)', True)
                elif 'Full RMSD vs Energy' in mode: do_fel_plot(pd['rmsd_full'], pd['energies_full'], None, 'Full RMSD (Å)', 'Relative Energy (eV)')
                elif 'Full Rg vs Energy' in mode: do_fel_plot(pd['rg_full'], pd['energies_full'], None, 'Full Rg (Å)', 'Relative Energy (eV)')
                elif 'Full RMSD vs Rg' in mode: do_fel_plot(pd['rmsd_full'], pd['rg_full'], pd['energies_full'], 'Full RMSD (Å)', 'Full Rg (Å)', True)
                elif 'Eq. PC1 vs Energy' in mode: do_fel_plot(pd['pc1_trunc'], pd['energies_trunc'], None, 'PC1', 'Relative Energy (eV)')
                elif 'Eq. PC2 vs Energy' in mode: do_fel_plot(pd['pc2_trunc'], pd['energies_trunc'], None, 'PC2', 'Relative Energy (eV)')
                elif 'Eq. PC1 vs PC2' in mode: do_fel_plot(pd['pc1_trunc'], pd['pc2_trunc'], pd['energies_trunc'], 'PC1', 'PC2', True)
                elif 'Full PC1 vs Energy' in mode: do_fel_plot(pd['pc1_full'], pd['energies_full'], None, 'PC1', 'Relative Energy (eV)')
                elif 'Full PC2 vs Energy' in mode: do_fel_plot(pd['pc2_full'], pd['energies_full'], None, 'PC2', 'Relative Energy (eV)')
                elif 'Full PC1 vs PC2' in mode: do_fel_plot(pd['pc1_full'], pd['pc2_full'], pd['energies_full'], 'Full PC1', 'Full PC2', True)
        else:
            if 'Full RMSD' in mode:
                t = pd['time_ps_full']
                ax.plot(t, pd['rmsd_full'], color='#111827', lw=1.8, label='Total RMSD')
                ax.plot(t, pd['rmsd_a_full'], color='#e11d48', lw=1.2, label=f'{elem_name}-a axis')
                ax.plot(t, pd['rmsd_b_full'], color='#ca8a04', lw=1.2, label=f'{elem_name}-b axis')
                ax.plot(t, pd['rmsd_c_full'], color='#2563eb', lw=1.2, label=f'{elem_name}-c axis')
                ax.set_title("Full RMSD & Crystal Axis Components")
                ax.set_xlabel("Time (ps)")
                ax.set_ylabel(r"RMSD ($\mathrm{\AA}$)")
                ax.legend(loc='upper left', fontsize=8)
            elif 'Eq. RMSD' in mode:
                t = pd['time_ps_trunc']
                ax.plot(t, pd['rmsd_trunc'], color='#111827', lw=1.8, label='Total RMSD (Eq.)')
                ax.plot(t, pd['rmsd_a_trunc'], color='#e11d48', lw=1.2, label=f'{elem_name}-a axis')
                ax.plot(t, pd['rmsd_b_trunc'], color='#ca8a04', lw=1.2, label=f'{elem_name}-b axis')
                ax.plot(t, pd['rmsd_c_trunc'], color='#2563eb', lw=1.2, label=f'{elem_name}-c axis')
                ax.set_title("Equilibrated RMSD & Crystal Axis Components")
                ax.set_xlabel("Time (ps)")
                ax.set_ylabel(r"RMSD ($\mathrm{\AA}$)")
                ax.legend(loc='upper left', fontsize=8)
            elif 'Eq. RMSF' in mode:
                indices = np.arange(1, len(pd['rmsf_trunc']) + 1)
                st1 = ax.stem(indices, pd['rmsf_a_trunc'], linefmt='-', markerfmt='o', basefmt=' ', label=f'{elem_name}-a')
                plt.setp(st1.stemlines, color='#e11d48'); plt.setp(st1.markerline, color='#e11d48')
                st2 = ax.stem(indices, pd['rmsf_b_trunc'], linefmt='-', markerfmt='o', basefmt=' ', label=f'{elem_name}-b')
                plt.setp(st2.stemlines, color='#ca8a04'); plt.setp(st2.markerline, color='#ca8a04')
                st3 = ax.stem(indices, pd['rmsf_c_trunc'], linefmt='-', markerfmt='o', basefmt=' ', label=f'{elem_name}-c')
                plt.setp(st3.stemlines, color='#2563eb'); plt.setp(st3.markerline, color='#2563eb')
                ax.plot(indices, pd['rmsf_trunc'], color='black', marker='x', ls='--', lw=1.0, alpha=0.7, label='Total')
                ax.set_title("Equilibrated RMSF & Components")
                ax.set_xlabel("Atom Index")
                ax.set_ylabel(r"RMSF ($\mathrm{\AA}$)")
                ax.legend(loc='upper right', fontsize=8)
            elif 'Full RMSF' in mode:
                indices = np.arange(1, len(pd['rmsf_full']) + 1)
                st1 = ax.stem(indices, pd['rmsf_a_full'], linefmt='-', markerfmt='o', basefmt=' ', label=f'{elem_name}-a')
                plt.setp(st1.stemlines, color='#e11d48'); plt.setp(st1.markerline, color='#e11d48')
                st2 = ax.stem(indices, pd['rmsf_b_full'], linefmt='-', markerfmt='o', basefmt=' ', label=f'{elem_name}-b')
                plt.setp(st2.stemlines, color='#ca8a04'); plt.setp(st2.markerline, color='#ca8a04')
                st3 = ax.stem(indices, pd['rmsf_c_full'], linefmt='-', markerfmt='o', basefmt=' ', label=f'{elem_name}-c')
                plt.setp(st3.stemlines, color='#2563eb'); plt.setp(st3.markerline, color='#2563eb')
                ax.plot(indices, pd['rmsf_full'], color='black', marker='x', ls='--', lw=1.0, alpha=0.7, label='Total')
                ax.set_title("Full RMSF & Components")
                ax.set_xlabel("Atom Index")
                ax.set_ylabel(r"RMSF ($\mathrm{\AA}$)")
                ax.legend(loc='upper right', fontsize=8)
            elif 'Eq. Radius of Gyration' in mode:
                ax.plot(pd['time_ps_trunc'], pd['rg_trunc'], color='#111827', lw=1.8, label='Rg (Total)')
                ax.plot(pd['time_ps_trunc'], pd['rgx_trunc'], color='#e11d48', lw=1.2, label='Rg_X')
                ax.plot(pd['time_ps_trunc'], pd['rgy_trunc'], color='#ca8a04', lw=1.2, label='Rg_Y')
                ax.plot(pd['time_ps_trunc'], pd['rgz_trunc'], color='#2563eb', lw=1.2, label='Rg_Z')
                ax.set_title("Equilibrated Rg & Components")
                ax.set_xlabel("Time (ps)")
                ax.set_ylabel(r"Rg ($\mathrm{\AA}$)")
                ax.legend(loc='best', fontsize=8)
            elif 'Full Rg' in mode:
                ax.plot(pd['time_ps_full'], pd['rg_full'], color='#111827', lw=1.8, label='Rg (Total)')
                ax.plot(pd['time_ps_full'], pd['rgx_full'], color='#e11d48', lw=1.2, label='Rg_X')
                ax.plot(pd['time_ps_full'], pd['rgy_full'], color='#ca8a04', lw=1.2, label='Rg_Y')
                ax.plot(pd['time_ps_full'], pd['rgz_full'], color='#2563eb', lw=1.2, label='Rg_Z')
                ax.set_title("Full Rg & Components")
                ax.set_xlabel("Time (ps)")
                ax.set_ylabel(r"Rg ($\mathrm{\AA}$)")
                ax.legend(loc='best', fontsize=8)

        if len(fig.axes) > 0 and fig.axes[0].name != '3d':
            fig.axes[0].grid(True, linestyle='--', alpha=0.5)
        fig.tight_layout()
        self.canvas_bot.draw()

    def handle_unified_generation(self):
        if 'CHGCAR' in self.cb_super.currentText(): self.export_density_chgcar()
        else: self.export_superimposed()

    def export_superimposed(self):
        pd = self.plot_data
        if not pd or 'time_ps_full' not in pd: return
        targetElem = self.superpose_element or self.cb_elem.currentText()
        if targetElem == "- Wait -": targetElem = ""
        super_mode = self.cb_super.currentText(); idx_str = self.superpose_indices.strip()
        sf = pd['startFrame'] - 1; ef = pd['endFrame']
        common_steps, idxXYZ, idxCELL = np.intersect1d(self.xyz_steps, self.cell_steps, return_indices=True)
        if len(common_steps) == 0: return
        
        hLine1 = self.xyz_headers[idxXYZ[0]] - 1; N_total = int(self.raw_xyz[hLine1 - 1].strip())
        elements = np.array([self.raw_xyz[hLine1 + 1 + i].strip().split()[0] for i in range(N_total) if len(self.raw_xyz[hLine1 + 1 + i].strip().split()) >= 4])
        target_indices = np.where(elements == targetElem)[0]; fw_indices = np.where(elements != targetElem)[0]
        if len(target_indices) == 0: return

        num_targets = len(target_indices)
        if not idx_str or idx_str.lower() == 'all': sel_rel_idx = list(range(num_targets))
        else:
            sel_rel_idx = set()
            for part in idx_str.split(','):
                part = part.strip()
                if '-' in part:
                    try: s, e = map(int, part.split('-')); sel_rel_idx.update(range(s-1, e))
                    except: pass
                else:
                    try: sel_rel_idx.add(int(part)-1)
                    except: pass
            sel_rel_idx = sorted([i for i in sel_rel_idx if 0 <= i < num_targets])
        if not sel_rel_idx: return
            
        active_target_indices = target_indices[sel_rel_idx]; numFrames = ef - sf
        unwrappedCartAll = np.zeros((numFrames, N_total, 3)); prevFracAll = np.zeros((N_total, 3))
        
        for i_f, f in enumerate(range(sf, ef)):
            L = self.cell_data[idxCELL[f]]; invL = np.linalg.inv(L); hLine = self.xyz_headers[idxXYZ[f]] - 1; currCartAll = np.zeros((N_total, 3))
            for i in range(N_total):
                pts = self.raw_xyz[hLine + 1 + i].strip().split()
                if len(pts) >= 4: currCartAll[i, :] = [float(pts[1]), float(pts[2]), float(pts[3])]
            currFracAll = currCartAll @ invL
            if i_f == 0: unwrappedFracAll = currFracAll
            else:
                deltaF = currFracAll - prevFracAll; deltaF = deltaF - np.round(deltaF); unwrappedFracAll = prevFracAll + deltaF
            prevFracAll = unwrappedFracAll; unwrappedCartAll[i_f, :, :] = unwrappedFracAll @ L

        if "Framework" in self.cb_com.currentText() and len(fw_indices) > 0:
            com_fw = np.mean(unwrappedCartAll[:, fw_indices, :], axis=1, keepdims=True); unwrappedCartAll -= (com_fw - com_fw[0:1, :, :])
        elif "All Atoms" in self.cb_com.currentText():
            com_all = np.mean(unwrappedCartAll, axis=1, keepdims=True); unwrappedCartAll -= (com_all - com_all[0:1, :, :])

        final_elements, final_coords_cart = [], []
        if "Target Only" not in super_mode and len(fw_indices) > 0:
            avg_fw_cart = np.mean(unwrappedCartAll[:, fw_indices, :], axis=0); fw_elems = elements[fw_indices]
            unique_fw_elems = []
            for el in fw_elems:
                if el not in unique_fw_elems: unique_fw_elems.append(el)
            for u_el in unique_fw_elems:
                idx = np.where(fw_elems == u_el)[0]; final_elements.extend([u_el] * len(idx)); final_coords_cart.extend(avg_fw_cart[idx])
                
        target_trajs_flat = unwrappedCartAll[:, active_target_indices, :].reshape(-1, 3) 
        final_elements.extend([targetElem] * len(target_trajs_flat)); final_coords_cart.extend(target_trajs_flat)
        
        base_cell = self.cell_data[idxCELL[sf]]; unique_final_elems, counts = [], []
        for el in final_elements:
            if not unique_final_elems or unique_final_elems[-1] != el: unique_final_elems.append(el); counts.append(1)
            else: counts[-1] += 1

        poscar_lines = [f"Superimposed AIMD Path | Frames: {sf+1} to {ef} | Target: {targetElem} (Idx: {idx_str})", "1.0"]
        for row in base_cell: poscar_lines.append(f"  {row[0]:16.8f}  {row[1]:16.8f}  {row[2]:16.8f}")
        poscar_lines.append("  " + "  ".join(unique_final_elems)); poscar_lines.append("  " + "  ".join(map(str, counts))); poscar_lines.append("Cartesian")
        for c in final_coords_cart:
            frac_wrapped = (np.array(c) @ np.linalg.inv(base_cell)) % 1.0; cart_wrapped = frac_wrapped @ base_cell
            poscar_lines.append(f"  {cart_wrapped[0]:16.8f}  {cart_wrapped[1]:16.8f}  {cart_wrapped[2]:16.8f}")

        fname, _ = QFileDialog.getSaveFileName(self, "Save Superimposed POSCAR", f"Superimposed_{targetElem}_{sf+1}to{ef}.vasp", "VASP POSCAR (*)")
        if fname:
            with open(fname, 'w', encoding='utf-8') as f: f.write("\n".join(poscar_lines))
            QMessageBox.information(self, "Success", "Superimposed POSCAR saved successfully!")

    def export_density_chgcar(self):
        """修复版：将原子轨迹折回主晶胞内，并在沿晶轴方向的分数坐标三维网格上统计密度"""
        from pymatgen.core import Structure, Lattice
        from pymatgen.io.vasp import Chgcar

        pd = self.plot_data
        if not pd or 'time_ps_full' not in pd: return
        targetElem = self.superpose_element or self.cb_elem.currentText()
        if targetElem == "- Wait -": targetElem = ""
        idx_str = self.superpose_indices.strip(); sf = pd['startFrame'] - 1; ef = pd['endFrame']
        common_steps, idxXYZ, idxCELL = np.intersect1d(self.xyz_steps, self.cell_steps, return_indices=True)
        if len(common_steps) == 0: return
        
        hLine1 = self.xyz_headers[idxXYZ[0]] - 1; N_total = int(self.raw_xyz[hLine1 - 1].strip()); base_cell = self.cell_data[idxCELL[sf]]
        elements = [self.raw_xyz[hLine1 + 1 + i].strip().split()[0] for i in range(N_total) if len(self.raw_xyz[hLine1 + 1 + i].strip().split()) >= 4]
        numFrames = ef - sf; unwrappedCartAll = np.zeros((numFrames, N_total, 3)); prevFracAll = np.zeros((N_total, 3))
        
        for i_f, f in enumerate(range(sf, ef)):
            L = self.cell_data[idxCELL[f]]; invL = np.linalg.inv(L); hLine = self.xyz_headers[idxXYZ[f]] - 1; currCartAll = np.zeros((N_total, 3))
            for i in range(N_total):
                pts = self.raw_xyz[hLine + 1 + i].strip().split()
                if len(pts) >= 4: currCartAll[i, :] = [float(pts[1]), float(pts[2]), float(pts[3])]
            currFracAll = currCartAll @ invL
            if i_f == 0: unwrappedFracAll = currFracAll
            else:
                deltaF = currFracAll - prevFracAll; deltaF = deltaF - np.round(deltaF); unwrappedFracAll = prevFracAll + deltaF
            prevFracAll = unwrappedFracAll; unwrappedCartAll[i_f, :, :] = unwrappedFracAll @ L

        fw_indices = [i for i, el in enumerate(elements) if el != targetElem]
        if "Framework" in self.cb_com.currentText() and len(fw_indices) > 0:
            com_fw = np.mean(unwrappedCartAll[:, fw_indices, :], axis=1, keepdims=True); unwrappedCartAll -= (com_fw - com_fw[0:1, :, :])
        elif "All Atoms" in self.cb_com.currentText():
            com_all = np.mean(unwrappedCartAll, axis=1, keepdims=True); unwrappedCartAll -= (com_all - com_all[0:1, :, :])

        target_indices = [i for i, el in enumerate(elements) if el == targetElem]; num_targets = len(target_indices)
        if not idx_str or idx_str.lower() == 'all': sel_rel_idx = list(range(num_targets))
        else:
            sel_rel_idx = set()
            for part in idx_str.split(','):
                part = part.strip()
                if '-' in part:
                    try: s, e = map(int, part.split('-')); sel_rel_idx.update(range(s-1, e))
                    except: pass
                else:
                    try: sel_rel_idx.add(int(part)-1)
                    except: pass
            sel_rel_idx = sorted([i for i in sel_rel_idx if 0 <= i < num_targets])
        if not sel_rel_idx: return
        active_target_indices = [target_indices[i] for i in sel_rel_idx]

        # 提取目标原子直角坐标并转换折回到 [0, 1) 分数坐标系中
        target_trajs = unwrappedCartAll[:, active_target_indices, :]  # (numFrames, N_sel, 3)
        inv_base = np.linalg.inv(base_cell)
        frac_trajs = (target_trajs @ inv_base) % 1.0  # 严格将所有位置折回主原胞内部 [0, 1)
        flat_frac = frac_trajs.reshape(-1, 3)

        # 建立沿晶轴基矢的三维网格离散采样（默认单轴网格数或按晶格尺度自适应）
        grid_base = 60
        cell_lens = np.linalg.norm(base_cell, axis=1)
        # 根据三轴长度按比例自适应微调网格数，保持体素接近立方
        min_len = np.min(cell_lens)
        nx = max(30, int(np.round(grid_base * (cell_lens[0] / min_len))))
        ny = max(30, int(np.round(grid_base * (cell_lens[1] / min_len))))
        nz = max(30, int(np.round(grid_base * (cell_lens[2] / min_len))))

        # 直接进行沿 [0, 1) 分数坐标的周期性 3D 直方图统计
        H, _ = np.histogramdd(flat_frac, bins=(nx, ny, nz), range=[(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)])

        sigma_val = getattr(self, 'superpose_smoothing', 0.2)
        if HAS_SCIPY and sigma_val > 0:
            # 各轴物理网格步长 (Å)
            dx = cell_lens[0] / nx
            dy = cell_lens[1] / ny
            dz = cell_lens[2] / nz
            # 对各轴进行各向同性物理平滑（根据各自步长转换成网格 sigma），并应用周期卷绕边界 (mode='wrap')
            sigmas = (sigma_val / dx, sigma_val / dy, sigma_val / dz)
            H = gaussian_filter(H, sigma=sigmas, mode='wrap')

        # 归一化并乘上晶胞体积以符合 CHGCAR 格式标准（积分等于该种类总原子数）
        total_atoms = len(active_target_indices)
        density_grid = (H / np.sum(H)) * total_atoms * np.abs(np.linalg.det(base_cell))

        # 构建平均骨架结构用于可视化叠加背景
        pmg_lattice = Lattice(base_cell)
        avg_coords_cart = np.mean(unwrappedCartAll, axis=0)
        # 折回平均坐标到单胞
        avg_frac = (avg_coords_cart @ inv_base) % 1.0
        pmg_struct = Structure(pmg_lattice, elements, avg_frac, coords_are_cartesian=False)
        
        fname, _ = QFileDialog.getSaveFileName(self, "Save Diffusion Channel CHGCAR", f"CHGCAR_Density_{targetElem}_{sf+1}to{ef}.vasp", "VASP CHGCAR (*)")
        if fname:
            Chgcar(pmg_struct, data={"total": density_grid}).write_file(fname)
            QMessageBox.information(self, "Success", "CHGCAR exported successfully with periodic grid aligned!")

    def export_data(self):
        import itertools
        pd = self.plot_data
        if not pd or 'time_ps_full' not in pd: return
        dlg = ExportDialog(self)
        if dlg.exec() != QDialog.DialogCode.Accepted: return
        selected_idx = dlg.get_selected_indices()
        if not selected_idx: return
        
        if any(i in selected_idx for i in [4, 5]) and not pd.get('hasOut'): 
            QMessageBox.warning(self, "Warning", "Energy data (.out) is required for FEL/PCA exports.")
            return
            
        out_dir = QFileDialog.getExistingDirectory(self, "Select Directory")
        if not out_dir: return
        T = pd.get('Temp_K', 300)
        
        def get_density(x, y):
            if x is None or y is None or len(x) == 0 or len(y) == 0:
                return np.array([])
            H, xedges, yedges = np.histogram2d(x, y, bins=50)
            xidx = np.clip(np.digitize(x, xedges) - 1, 0, H.shape[0]-1)
            yidx = np.clip(np.digitize(y, yedges) - 1, 0, H.shape[1]-1)
            return H[xidx, yidx]
        
        try:
            for choice in selected_idx:
                if choice == 0:
                    with open(os.path.join(out_dir, '01_MD_MSD_and_Fits.txt'), 'w') as f:
                        headers = [
                            "Time_Full(ps)", "MSD_Full(A^2)", "MSD_a_Full", "MSD_b_Full", "MSD_c_Full", "MSD_Col_Full",
                            "Time_Fit(ps)", "Fit_MSD_Total", "Fit_MSD_a", "Fit_MSD_b", "Fit_MSD_c", "Fit_MSD_Col"
                        ]
                        f.write("\t".join(headers) + "\n")
                        cols = [
                            pd['time_ps_full'], pd['msd_full'], pd['msd_a_full'], pd['msd_b_full'], pd['msd_c_full'], pd['msd_col_full'],
                            pd['time_ps_trunc'], pd['fit_msd_tot'], pd['fit_msd_a'], pd['fit_msd_b'], pd['fit_msd_c'], pd['fit_msd_col']
                        ]
                        for row in itertools.zip_longest(*cols, fillvalue=""):
                            f.write("\t".join([f"{x:.6f}" if isinstance(x, (float, np.floating)) else str(x) for x in row]) + "\n")

                elif choice == 1:
                    with open(os.path.join(out_dir, '02_MD_RMSD_and_Rg.txt'), 'w') as f:
                        headers = ["Time_Full(ps)", "RMSD_Full", "RMSD_a_Full", "RMSD_b_Full", "RMSD_c_Full", "Rg_Full", "Rg_x_Full", "Rg_y_Full", "Rg_z_Full",
                                   "Time_Eq(ps)", "RMSD_Eq", "RMSD_a_Eq", "RMSD_b_Eq", "RMSD_c_Eq", "Rg_Eq", "Rg_x_Eq", "Rg_y_Eq", "Rg_z_Eq"]
                        f.write("\t".join(headers) + "\n")
                        cols = [pd['time_ps_full'], pd['rmsd_full'], pd['rmsd_a_full'], pd['rmsd_b_full'], pd['rmsd_c_full'], pd['rg_full'], pd['rgx_full'], pd['rgy_full'], pd['rgz_full'],
                                pd['time_ps_trunc'], pd['rmsd_trunc'], pd['rmsd_a_trunc'], pd['rmsd_b_trunc'], pd['rmsd_c_trunc'], pd['rg_trunc'], pd['rgx_trunc'], pd['rgy_trunc'], pd['rgz_trunc']]
                        for row in itertools.zip_longest(*cols, fillvalue=""):
                            f.write("\t".join([f"{x:.6f}" if isinstance(x, (float, np.floating)) else str(x) for x in row]) + "\n")

                elif choice == 2:
                    with open(os.path.join(out_dir, '03_MD_RMSF.txt'), 'w') as f:
                        headers = ["Atom_Index", "RMSF_Full", "RMSF_a_Full", "RMSF_b_Full", "RMSF_c_Full", 
                                   "RMSF_Eq", "RMSF_a_Eq", "RMSF_b_Eq", "RMSF_c_Eq"]
                        f.write("\t".join(headers) + "\n")
                        N_atoms = len(pd['rmsf_full'])
                        cols = [np.arange(1, N_atoms + 1), pd['rmsf_full'], pd['rmsf_a_full'], pd['rmsf_b_full'], pd['rmsf_c_full'],
                                pd['rmsf_trunc'], pd['rmsf_a_trunc'], pd['rmsf_b_trunc'], pd['rmsf_c_trunc']]
                        for row in zip(*cols):
                            f.write("\t".join([f"{x:.6f}" if isinstance(x, (float, np.floating)) else str(x) for x in row]) + "\n")

                elif choice == 3:
                    with open(os.path.join(out_dir, '04_MD_PhysChem_Report.txt'), 'w') as f:
                        f.write("=== AIMD Physicochemical Properties Report ===\n")
                        f.write(f"Temperature T:\t{T:.1f} K\n")
                        f.write(f"Start Frame (Eq.):\t{pd.get('startFrame', 1)}\n")
                        f.write(f"End Frame:\t{pd.get('endFrame', len(pd['time_ps_full']))}\n")
                        f.write("-" * 45 + "\n")
                        for label in ['D_total (cm\u00b2/s):', 'Collective D_\u03c3 (cm\u00b2/s):', 'Haven Ratio (H_R):', 'D_a (cm\u00b2/s):', 'D_b (cm\u00b2/s):', 'D_c (cm\u00b2/s):', 'Viscosity \u03b7 (cP):', 'Motion Index \u03b1:', 'Avg B-factor (\u00c5\u00b2):', 'Avg Gyration Rg (\u00c5):']:
                            val = self.metric_edits[label].text()
                            clean_label = label.replace('\u00b2', '^2').replace('\u00c5', 'A').replace('\u03b7', 'eta').replace('\u03b1', 'alpha').replace('\u03c3', 'sigma')
                            f.write(f"{clean_label}\t{val}\n")

                elif choice == 4:
                    with open(os.path.join(out_dir, '05_MD_FEL_Landscapes.txt'), 'w') as f:
                        headers = ["RMSD_Eq(A)", "Rg_Eq(A)", "Energy_Eq(eV)", "Dens_RMSD_E_Eq", "Dens_Rg_E_Eq",
                                   "RMSD_Full(A)", "Rg_Full(A)", "Energy_Full(eV)", "Dens_RMSD_E_Full", "Dens_Rg_E_Full"]
                        f.write("\t".join(headers) + "\n")
                        dens_rmsd_e_trunc = get_density(pd['rmsd_trunc'], pd['energies_trunc'])
                        dens_rg_e_trunc = get_density(pd['rg_trunc'], pd['energies_trunc'])
                        dens_rmsd_e_full = get_density(pd['rmsd_full'], pd['energies_full'])
                        dens_rg_e_full = get_density(pd['rg_full'], pd['energies_full'])
                        
                        cols = [pd['rmsd_trunc'], pd['rg_trunc'], pd['energies_trunc'], dens_rmsd_e_trunc, dens_rg_e_trunc,
                                pd['rmsd_full'], pd['rg_full'], pd['energies_full'], dens_rmsd_e_full, dens_rg_e_full]
                        for row in itertools.zip_longest(*cols, fillvalue=""):
                            f.write("\t".join([f"{x:.6f}" if isinstance(x, (float, np.floating)) else str(x) for x in row]) + "\n")

                elif choice == 5:
                    with open(os.path.join(out_dir, '06_MD_PCA_Landscapes.txt'), 'w') as f:
                        headers = ["PC1_Eq", "PC2_Eq", "Energy_Eq(eV)", "Dens_PC1_E_Eq", "Dens_PC2_E_Eq", "Dens_PC1_PC2_Eq",
                                   "PC1_Full", "PC2_Full", "Energy_Full(eV)", "Dens_PC1_E_Full", "Dens_PC2_E_Full", "Dens_PC1_PC2_Full"]
                        f.write("\t".join(headers) + "\n")
                        dens_pc1_e_trunc = get_density(pd['pc1_trunc'], pd['energies_trunc'])
                        dens_pc2_e_trunc = get_density(pd['pc2_trunc'], pd['energies_trunc'])
                        dens_pc1_pc2_trunc = get_density(pd['pc1_trunc'], pd['pc2_trunc'])
                        
                        dens_pc1_e_full = get_density(pd['pc1_full'], pd['energies_full'])
                        dens_pc2_e_full = get_density(pd['pc2_full'], pd['energies_full'])
                        dens_pc1_pc2_full = get_density(pd['pc1_full'], pd['pc2_full'])
                        
                        cols = [pd['pc1_trunc'], pd['pc2_trunc'], pd['energies_trunc'], dens_pc1_e_trunc, dens_pc2_e_trunc, dens_pc1_pc2_trunc,
                                pd['pc1_full'], pd['pc2_full'], pd['energies_full'], dens_pc1_e_full, dens_pc2_e_full, dens_pc1_pc2_full]
                        for row in itertools.zip_longest(*cols, fillvalue=""):
                            f.write("\t".join([f"{x:.6f}" if isinstance(x, (float, np.floating)) else str(x) for x in row]) + "\n")
                            
                elif choice == 6:
                    mode = self.last_mode
                    with open(os.path.join(out_dir, '07_MD_Current_Preview_Info.txt'), 'w') as f:
                        f.write(f"Active Preview Mode Plotted: {mode}\n")

                elif choice == 7:
                    with open(os.path.join(out_dir, '08_MD_VACF_and_VDOS.txt'), 'w') as f:
                        f.write("=== Part 1: Velocity Autocorrelation Function (VACF) ===\n")
                        f.write("Lag_Time(ps)\tNormalized_VACF\n")
                        for t_v, v_val in zip(pd['time_vacf_ps'], pd['vacf']):
                            f.write(f"{t_v:.6f}\t{v_val:.6f}\n")
                        f.write("\n=== Part 2: Vibrational Density of States (VDOS) ===\n")
                        f.write("Wavenumber(cm^-1)\tVDOS(arb_units)\n")
                        for w, v in zip(pd['freq_cm'], pd['vdos']):
                            f.write(f"{w:.4f}\t{v:.6e}\n")

            QMessageBox.information(self, "Success", "Selected data exported successfully for Origin!")
        except Exception as e: 
            QMessageBox.critical(self, "Error", f"Export failed: {str(e)}")