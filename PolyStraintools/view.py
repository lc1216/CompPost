import os
import numpy as np
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QPushButton, 
                             QLabel, QFileDialog, QMessageBox, QGroupBox, 
                             QComboBox, QDoubleSpinBox, QSpinBox, QTableWidget, 
                             QTableWidgetItem, QHeaderView, QSplitter)
from PyQt6.QtCore import Qt
import matplotlib
matplotlib.use('qtagg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

from PolyStraintools.utils import PolyStrainParser
from PolyStraintools.worker import PolyStrainWorker
from PolyStraintools.plots import PolyStrainPlotter
from comppost_core.pbc import COM_DRIFT_MODES, format_ambiguity_warning


def _finite_abs_max(values):
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    return float(np.max(np.abs(vals))) if vals.size else 0.0


class PolyStrainMainWidget(QWidget):
    def __init__(self, parent_widget=None):
        super().__init__(parent_widget)
        self.raw_xyz = []
        self.xyz_headers = []
        self.xyz_steps = []
        self.cell_data = []
        self.cell_steps = []
        self.plot_data = {}
        self.worker = None

        self.init_ui()

    def closeEvent(self, event):
        """窗口/控件关闭时优雅终止仍在运行的后台计算线程，避免悬挂线程崩溃。"""
        from comppost_core.worker import shutdown_worker
        w = getattr(self, 'worker', None)
        shutdown_worker(w)
        if w is not None:
            w.deleteLater()
            self.worker = None
        super().closeEvent(event)

    def init_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(12, 12, 12, 12)
        main_layout.setSpacing(12)

        # ----------------- 左侧控制面板 -----------------
        panel_left = QWidget()
        panel_left.setFixedWidth(380)
        layout_left = QVBoxLayout(panel_left)
        layout_left.setSpacing(10)
        
        gb_io = QGroupBox("1. Trajectory Data Input")
        lay_io = QVBoxLayout(gb_io)
        self.btn_xyz = QPushButton("📂 Load XYZ Trajectory")
        self.btn_xyz.clicked.connect(self.load_xyz)
        self.lbl_xyz = QLabel("Not Loaded")
        
        self.btn_cell = QPushButton("📂 Load Lattice (.cell/.out)")
        self.btn_cell.clicked.connect(self.load_cell)
        self.lbl_cell = QLabel("Not Loaded")
        
        lay_io.addWidget(self.btn_xyz); lay_io.addWidget(self.lbl_xyz)
        lay_io.addWidget(self.btn_cell); lay_io.addWidget(self.lbl_cell)
        layout_left.addWidget(gb_io)

        gb_param = QGroupBox("2. Dynamic Polyhedral Setup")
        lay_p = QGridLayout(gb_param)
        lay_p.addWidget(QLabel("Center Cation:"), 0, 0)
        self.cb_center = QComboBox(); self.cb_center.addItem("- Wait -")
        lay_p.addWidget(self.cb_center, 0, 1)

        lay_p.addWidget(QLabel("Coordinating Ligand:"), 1, 0)
        self.cb_ligand = QComboBox(); self.cb_ligand.addItem("O")
        lay_p.addWidget(self.cb_ligand, 1, 1)

        lay_p.addWidget(QLabel("Cutoff Radius (Å):"), 2, 0)
        self.spin_cutoff = QDoubleSpinBox()
        self.spin_cutoff.setRange(0.5, 10.0); self.spin_cutoff.setValue(3.0); self.spin_cutoff.setDecimals(2)
        lay_p.addWidget(self.spin_cutoff, 2, 1)

        lay_p.addWidget(QLabel("Time Step dt (fs):"), 3, 0)
        self.spin_dt = QDoubleSpinBox()
        self.spin_dt.setRange(0.01, 99999.0); self.spin_dt.setValue(1.0)
        lay_p.addWidget(self.spin_dt, 3, 1)

        lay_p.addWidget(QLabel("Start Frame:"), 4, 0)
        self.spin_start = QSpinBox()
        self.spin_start.setRange(1, 999999); self.spin_start.setValue(1)
        lay_p.addWidget(self.spin_start, 4, 1)

        lay_p.addWidget(QLabel("End (0=Last):"), 5, 0)
        self.spin_end = QSpinBox()
        self.spin_end.setRange(0, 999999); self.spin_end.setValue(0)
        lay_p.addWidget(self.spin_end, 5, 1)

        lay_p.addWidget(QLabel("COM Drift Fix:"), 6, 0)
        self.cb_com = QComboBox()
        self.cb_com.addItems(COM_DRIFT_MODES)
        self.cb_com.setCurrentText('None')
        self.cb_com.setToolTip(
            "Subtract COM translation drift from unwrapped coordinates before "
            "displacement analysis. Polyhedral shape metrics use relative "
            "coordinates and are invariant to uniform translation; "
            "'Fix Framework Drift' uses non-target atoms.")
        lay_p.addWidget(self.cb_com, 6, 1)

        self.btn_run = QPushButton("⚡ Execute Polyhedral Tracking")
        self.btn_run.setObjectName("btnPrimary")
        self.btn_run.setFixedHeight(42)
        self.btn_run.clicked.connect(self.run_poly_tracking)
        lay_p.addWidget(self.btn_run, 7, 0, 1, 2)
        layout_left.addWidget(gb_param)

        gb_metrics = QGroupBox("3. Dynamic Polyhedral Metrics")
        lay_m = QVBoxLayout(gb_metrics)
        self.lbl_metrics = QLabel(
            "Mean Volume  : -\n"
            "Vol. Dispersion : -\n"
            "Max Vol. Strain : -\n"
            "dV/dd Slope     : -\n"
            "Corr. R(d, V)   : -\n"
            "Breathing Peak  : -"
        )
        self.lbl_metrics.setStyleSheet("font-family: 'Consolas', monospace; font-weight: bold; color: #4da6ff; font-size: 11px;")
        lay_m.addWidget(self.lbl_metrics)
        layout_left.addWidget(gb_metrics)
        layout_left.addStretch()

        self.btn_export = QPushButton("💾 Export Polyhedral Time Series")
        self.btn_export.setObjectName("btnSuccess")
        self.btn_export.clicked.connect(self.export_data)
        layout_left.addWidget(self.btn_export)

        # ----------------- 右侧可视化面板 -----------------
        panel_right = QWidget()
        layout_right = QVBoxLayout(panel_right)
        layout_right.setContentsMargins(0, 0, 0, 0)
        
        lay_top_ctrl = QHBoxLayout()
        lay_top_ctrl.addWidget(QLabel("Visualization Mode:"))
        self.cb_plot_view = QComboBox()
        self.cb_plot_view.addItems([
            "1. Distance vs Volume Scatter (Colored by Atom Site)",
            "2. Ensemble Binned Mean Profile  vs Distance",
            "3. Time Series: Volume Evolution  & Strains",
            "4. Lattice Breathing Phonon FFT Spectrum",
            "5. True Strain Tensor & Polyhedron Rotation",
            "6. Site Volume Correlation Heatmap"
        ])
        self.cb_plot_view.currentIndexChanged.connect(self.on_view_mode_changed)
        lay_top_ctrl.addWidget(self.cb_plot_view)
        lay_top_ctrl.addStretch()

        self.lbl_atom_select = QLabel("Active Atom Site:")
        self.lbl_atom_select.setStyleSheet("font-weight: bold; color: #0284c7;")
        self.cb_atom_select = QComboBox()
        self.cb_atom_select.addItem("All Sites (Ensemble)")
        self.cb_atom_select.currentIndexChanged.connect(self.refresh_plots)
        lay_top_ctrl.addWidget(self.lbl_atom_select)
        lay_top_ctrl.addWidget(self.cb_atom_select)
        layout_right.addLayout(lay_top_ctrl)

        splitter = QSplitter(Qt.Orientation.Vertical)

        w_plot = QWidget()
        lay_plot = QVBoxLayout(w_plot)
        lay_plot.setContentsMargins(0, 0, 0, 0)
        
        self.fig = Figure(figsize=(7, 6), dpi=100)
        self.canvas = FigureCanvas(self.fig)
        self.toolbar = NavigationToolbar(self.canvas, w_plot)
        lay_plot.addWidget(self.toolbar)
        lay_plot.addWidget(self.canvas)
        self.fig.tight_layout()
        splitter.addWidget(w_plot)

        self.table_sites = QTableWidget(0, 6)
        self.table_sites.setHorizontalHeaderLabels(["Site Label", "V_0 (Å³)", " (Å³)", "Max Disp. d (Å)", "Vol. Fluct. (%)", "Mean Sphericity"])
        self.table_sites.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table_sites.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        splitter.addWidget(self.table_sites)
        splitter.setSizes([480, 280])

        layout_right.addWidget(splitter)
        main_layout.addWidget(panel_left)
        main_layout.addWidget(panel_right, 1)

    def load_xyz(self):
        fname, _ = QFileDialog.getOpenFileName(self, "Select XYZ", "", "XYZ Files (*.xyz);;All Files (*)")
        if not fname: return
        with open(fname, 'r', encoding='utf-8') as f: lines = [l.strip('\n') for l in f.readlines() if l.strip()]
        headers, steps = PolyStrainParser.parseXYZSteps(lines)
        if steps:
            self.raw_xyz, self.xyz_headers, self.xyz_steps = lines, headers, steps
            hLine = headers[0] - 1
            N = int(lines[hLine-1].strip())
            unique_syms = list(dict.fromkeys([lines[hLine + 1 + i].split()[0] for i in range(N)]))
            self.cb_center.clear()
            self.cb_center.addItems(unique_syms)
            self.cb_ligand.clear()
            self.cb_ligand.addItems(["O", "All Ligands"] + [s for s in unique_syms if s != "O"])
            self.lbl_xyz.setText(f"{os.path.basename(fname)} ({len(steps)} frames)")

    def load_cell(self):
        fname, _ = QFileDialog.getOpenFileName(self, "Select CELL", "", "Lattice Files (*.cell *.out);;All Files (*)")
        if not fname: return
        with open(fname, 'r', encoding='utf-8') as f: lines = [l.strip('\n') for l in f.readlines()]
        steps, data = PolyStrainParser.parseOUTSteps(lines) if fname.endswith('.out') else PolyStrainParser.parseCELLSteps(lines)
        if steps:
            self.cell_steps, self.cell_data = steps, data
            self.lbl_cell.setText(f"{os.path.basename(fname)} ({len(steps)} frames)")

    def run_poly_tracking(self):
        if not self.xyz_steps or not self.cell_steps:
            QMessageBox.warning(self, "Warning", "Please load both XYZ and Lattice files first.")
            return

        common_steps, idxXYZ, idxCELL = np.intersect1d(self.xyz_steps, self.cell_steps, return_indices=True)
        if len(common_steps) == 0:
            QMessageBox.critical(self, "Error", "No matching frames found between XYZ and CELL.")
            return

        n_frames = len(common_steps)
        start_frame = max(1, int(self.spin_start.value()))
        end_frame = int(self.spin_end.value())
        if end_frame <= 0 or end_frame > n_frames:
            end_frame = n_frames
        if start_frame >= end_frame:
            QMessageBox.warning(self, "Warning", "Start Frame must be before End Frame.")
            return
        window = slice(start_frame - 1, end_frame)
        idxXYZ = idxXYZ[window]
        idxCELL = idxCELL[window]

        params = {
            'raw_xyz': self.raw_xyz, 'xyz_headers': self.xyz_headers, 'idxXYZ': idxXYZ,
            'cell_data': self.cell_data, 'idxCELL': idxCELL,
            'startFrame': start_frame, 'endFrame': end_frame,
            'targetElem': self.cb_center.currentText(),
            'ligandElem': self.cb_ligand.currentText(),
            'polyCutoff': self.spin_cutoff.value(),
            'dt_fs': self.spin_dt.value(),
            'comMode': self.cb_com.currentText()
        }

        self.btn_run.setEnabled(False)
        self.worker = PolyStrainWorker(params)
        self.worker.setParent(self)  # 由本控件管理 worker，避免运行中关窗导致悬空线程对象
        self.worker.error.connect(lambda e: self._on_worker_error(e))
        self.worker.result.connect(self._on_tracking_finished)
        self.worker.start()

    def _on_worker_error(self, err):
        self.btn_run.setEnabled(True)
        QMessageBox.critical(self, "Error", err)

    def _on_tracking_finished(self, res):
        self.btn_run.setEnabled(True)
        self.plot_data = res

        mean_v_overall = np.mean(res['mean_vol_t'])
        std_v_overall = np.mean(res['std_vol_t'])
        max_strain = np.max(np.abs(res['vol_strain_t']))
        tensor_vol_max = _finite_abs_max(res.get('mean_tensor_vol_strain_t', [])) * 100.0
        tensor_shear_max = _finite_abs_max(res.get('mean_tensor_shear_t', [])) * 100.0
        max_rotation = _finite_abs_max(res.get('mean_rotation_angle_t', []))
        non_affine_rms = _finite_abs_max(res.get('mean_non_affine_t', []))
        bond_angle_std = _finite_abs_max(res.get('mean_bond_angle_std_t', []))
        
        peak_w = 0.0
        if len(res['freq_cm']) > 5:
            valid_f = res['freq_cm'] > 30.0
            if np.any(valid_f):
                peak_idx = np.argmax(res['breathing_fft'][valid_f])
                peak_w = res['freq_cm'][valid_f][peak_idx]

        self.lbl_metrics.setText(
            f"Mean Volume  : {mean_v_overall:.3f} Å³\n"
            f"Vol. Dispersion : ±{std_v_overall:.3f} Å³\n"
            f"Max Vol. Strain : {max_strain:.2f} %\n"
            f"Tensor Vol.Str. : {tensor_vol_max:.2f} %\n"
            f"Tensor Shear RMS: {tensor_shear_max:.2f} %\n"
            f"Max Rotation    : {max_rotation:.1f}°\n"
            f"Non-affine RMS  : {non_affine_rms:.4f}\n"
            f"Angle Std       : {bond_angle_std:.2f}°\n"
            f"dV/dd Slope     : {res['slope_dv_dd']:.3f} Å²\n"
            f"Corr. R(d, V)   : {res['r_corr_dv']:.3f}\n"
            f"Breathing Peak  : {peak_w:.1f} cm⁻¹\n"
            f"COM Drift Fix   : {res.get('metadata', {}).get('com_mode', 'None')}"
        )

        N_sites = res['vol_time_all'].shape[1]
        elem = res['targetElem']
        
        try: self.cb_atom_select.currentIndexChanged.disconnect()
        except TypeError: pass
        self.cb_atom_select.clear()
        self.cb_atom_select.addItem("All Sites (Ensemble)")
        for s in range(N_sites):
            self.cb_atom_select.addItem(f"{elem}#{s+1}")
        self.cb_atom_select.setCurrentIndex(0)
        self.cb_atom_select.currentIndexChanged.connect(self.refresh_plots)

        self.table_sites.setRowCount(N_sites)
        for s in range(N_sites):
            v0 = res['site_v0'][s]
            v_site_mean = np.mean(res['vol_time_all'][:, s])
            max_d = np.max(res['dist_time_all'][:, s])
            fluct = (np.std(res['vol_time_all'][:, s]) / v_site_mean * 100.0) if v_site_mean > 0 else 0.0
            sph_site = np.mean(res['mean_sphericity_t'])

            self.table_sites.setItem(s, 0, QTableWidgetItem(f"{elem}#{s+1}"))
            self.table_sites.setItem(s, 1, QTableWidgetItem(f"{v0:.3f}"))
            self.table_sites.setItem(s, 2, QTableWidgetItem(f"{v_site_mean:.3f}"))
            self.table_sites.setItem(s, 3, QTableWidgetItem(f"{max_d:.3f}"))
            self.table_sites.setItem(s, 4, QTableWidgetItem(f"{fluct:.2f}"))
            self.table_sites.setItem(s, 5, QTableWidgetItem(f"{sph_site:.4f}"))
            for c in range(6):
                self.table_sites.item(s, c).setTextAlignment(Qt.AlignmentFlag.AlignCenter)

        self.refresh_plots()
        unwrap_warning = format_ambiguity_warning(res.get('unwrap_diagnostics'))
        if unwrap_warning:
            QMessageBox.warning(self, "PBC Warning", unwrap_warning)
        QMessageBox.information(self, "Success", f"Dynamic polyhedral tracking completed for {N_sites} {elem} sites!")

    def on_view_mode_changed(self):
        mode_idx = self.cb_plot_view.currentIndex()
        is_atom_specific_view = (mode_idx in [0, 2])
        self.lbl_atom_select.setVisible(is_atom_specific_view)
        self.cb_atom_select.setVisible(is_atom_specific_view)
        self.refresh_plots()

    def refresh_plots(self):
        if not self.plot_data: return
        res = self.plot_data
        mode_idx = self.cb_plot_view.currentIndex()
        sel_site_idx = self.cb_atom_select.currentIndex()

        self.fig.clf()

        if mode_idx == 0:
            ax = self.fig.add_subplot(111)
            PolyStrainPlotter.plot_dist_vs_vol_scatter(self.fig, ax, res, sel_site_idx)
        elif mode_idx == 1:
            ax = self.fig.add_subplot(111)
            PolyStrainPlotter.plot_binned_mean_profile(self.fig, ax, res)
        elif mode_idx == 2:
            ax_top = self.fig.add_subplot(211)
            ax_bot = self.fig.add_subplot(212)
            PolyStrainPlotter.plot_time_evolution_and_strains(self.fig, ax_top, ax_bot, res, sel_site_idx)
        elif mode_idx == 3:
            ax = self.fig.add_subplot(111)
            PolyStrainPlotter.plot_breathing_fft(self.fig, ax, res)
        elif mode_idx == 4:
            ax_top = self.fig.add_subplot(211)
            ax_bot = self.fig.add_subplot(212)
            PolyStrainPlotter.plot_strain_tensor_and_rotation(self.fig, ax_top, ax_bot, res)
        else:
            ax = self.fig.add_subplot(111)
            PolyStrainPlotter.plot_site_correlation_heatmap(self.fig, ax, res)

        self.fig.tight_layout()
        self.canvas.draw()

    def export_data(self):
        if not self.plot_data: return
        fname, _ = QFileDialog.getSaveFileName(self, "Save Polyhedral Matrix Report", "Dynamic_Polyhedral_Analysis.txt", "*.txt")
        if fname:
            with open(fname, 'w', encoding='utf-8') as f:
                pd = self.plot_data
                f.write("=== Dynamic Polyhedral Volume, Strain & Distance Matrix Report ===\n")
                f.write(self.lbl_metrics.text() + "\n\n")
                
                f.write("--- Section 1: Time-Resolved Ensemble Averages ---\n")
                headers = [
                    "Time(ps)", "Mean_Volume(A^3)", "Vol_Dispersion(A^3)",
                    "Volumetric_Strain(%)", "Shear_Strain_Proxy(%)", "Mean_Sphericity",
                    "Tensor_J", "Tensor_Volumetric_Strain(%)", "Tensor_Shear_RMS(%)",
                    "Rotation_deg", "Principal_Strain_1", "Principal_Strain_2", "Principal_Strain_3",
                    "NonAffine_RMS", "BondAngle_Std_deg", "Mean_Bond_Length(A)",
                ]
                f.write("\t".join(headers) + "\n")
                tensor_J = pd.get('mean_tensor_J_t', np.full(len(pd['time_ps']), np.nan))
                tensor_vol = pd.get('mean_tensor_vol_strain_t', np.full(len(pd['time_ps']), np.nan))
                tensor_shear = pd.get('mean_tensor_shear_t', np.full(len(pd['time_ps']), np.nan))
                rotation = pd.get('mean_rotation_angle_t', np.full(len(pd['time_ps']), np.nan))
                principal = pd.get(
                    'mean_tensor_principal_strain_t',
                    np.full((len(pd['time_ps']), 3), np.nan))
                non_affine = pd.get('mean_non_affine_t', np.full(len(pd['time_ps']), np.nan))
                angle_std = pd.get('mean_bond_angle_std_t', np.full(len(pd['time_ps']), np.nan))
                bond_len = pd.get('mean_bond_length_t', np.full(len(pd['time_ps']), np.nan))
                for i in range(len(pd['time_ps'])):
                    row = [
                        f"{pd['time_ps'][i]:.4f}", f"{pd['mean_vol_t'][i]:.5f}", f"{pd['std_vol_t'][i]:.5f}",
                        f"{pd['vol_strain_t'][i]:.4f}", f"{pd['shear_strain_t'][i]:.4f}", f"{pd['mean_sphericity_t'][i]:.5f}",
                        f"{tensor_J[i]:.7f}",
                        f"{tensor_vol[i] * 100.0:.5f}",
                        f"{tensor_shear[i] * 100.0:.5f}",
                        f"{rotation[i]:.5f}",
                        f"{principal[i, 0]:.6f}", f"{principal[i, 1]:.6f}", f"{principal[i, 2]:.6f}",
                        f"{non_affine[i]:.6f}", f"{angle_std[i]:.4f}", f"{bond_len[i]:.5f}",
                    ]
                    f.write("\t".join(row) + "\n")

                f.write("\n--- Section 2: Distance vs Volume All-Atoms Mapping ---\n")
                f.write("Displacement_d(A)\tVolume(A^3)\n")
                for d_val, v_val in zip(pd['all_dist_flat'], pd['all_vol_flat']):
                    f.write(f"{d_val:.6f}\t{v_val:.6f}\n")

                if 'site_tensor_shear_mean' in pd:
                    f.write("\n--- Section 3: Per-Site Deformation Tensor Means ---\n")
                    f.write("Site\tTensor_Shear_RMS\tRotation_deg\n")
                    for s, (shear_s, rot_s) in enumerate(zip(
                            pd['site_tensor_shear_mean'], pd['site_rotation_mean'])):
                        f.write(f"{pd.get('targetElem', 'Site')}#{s+1}\t"
                                f"{shear_s * 100.0:.5f}\t{rot_s:.5f}\n")

                if 'site_volume_corr' in pd:
                    corr = np.asarray(pd['site_volume_corr'], dtype=float)
                    f.write("\n--- Section 4: Site Volume Correlation Matrix ---\n")
                    labels = [f"{pd.get('targetElem', 'Site')}#{i+1}"
                              for i in range(corr.shape[0])]
                    f.write("Site\\Site\t" + "\t".join(labels) + "\n")
                    for i, row in enumerate(corr):
                        f.write(labels[i] + "\t" + "\t".join(
                            f"{x:.6f}" for x in row) + "\n")

            QMessageBox.information(self, "Success", "Polyhedral data matrices exported successfully!")
