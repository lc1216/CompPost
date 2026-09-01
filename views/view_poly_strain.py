import os
import numpy as np
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QPushButton, 
                             QLabel, QFileDialog, QMessageBox, QGroupBox, 
                             QComboBox, QLineEdit, QDoubleSpinBox, QSpinBox, 
                             QTableWidget, QTableWidgetItem, QHeaderView, QSplitter)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
import matplotlib
matplotlib.use('qtagg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
import matplotlib.pyplot as plt

from core_utils import CV_Utils

try:
    from scipy.spatial import ConvexHull
    HAS_HULL = True
except ImportError:
    HAS_HULL = False

# ================= ⚡ 后台多线程计算引擎 (Worker) =================
class PolyStrainWorker(QThread):
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)
    progress = pyqtSignal(str)

    def __init__(self, p):
        super().__init__()
        self.p = p

    def run(self):
        try:
            self.progress.emit("🔄 正在提取坐标与周期边界展开 (Unwrap)...")
            hLine1 = self.p['xyz_headers'][0] - 1
            N_total = 0
            for back in range(1, 4):
                if hLine1 - back >= 0:
                    txt = self.p['raw_xyz'][hLine1 - back].strip()
                    if txt.isdigit():
                        N_total = int(txt)
                        break
            if N_total == 0:
                raise ValueError("无法解析 XYZ 轨迹文件的原子总数！")

            all_elems = [self.p['raw_xyz'][hLine1 + 1 + i].split()[0] for i in range(N_total)]
            target_elem = self.p['targetElem']
            ligand_filter = self.p['ligandElem']
            poly_cutoff = self.p['polyCutoff']
            dt_ps = self.p['dt_fs'] / 1000.0

            targetIndices = [i for i, el in enumerate(all_elems) if el == target_elem]
            if not targetIndices:
                raise ValueError(f"未在轨迹中找到中心阳离子 [{target_elem}]！")

            if ligand_filter == "All Ligands":
                ligandIndices = [i for i in range(N_total) if i not in targetIndices]
            else:
                ligandIndices = [i for i, el in enumerate(all_elems) if el == ligand_filter and i not in targetIndices]

            if len(ligandIndices) < 4:
                raise ValueError(f"配体原子 [{ligand_filter}] 数量过少，无法构建三维多面体凸包！")

            numFrames = len(self.p['idxXYZ'])
            rawCartAll = np.zeros((numFrames, N_total, 3))
            
            for f in range(numFrames):
                hLine = self.p['xyz_headers'][self.p['idxXYZ'][f]] - 1
                for i in range(N_total):
                    pts = self.p['raw_xyz'][hLine + 1 + i].strip().split()
                    if len(pts) >= 4:
                        rawCartAll[f, i, :] = [float(pts[1]), float(pts[2]), float(pts[3])]

            # 周期性边界还原展开
            unwrappedCartAll = np.zeros_like(rawCartAll)
            prevRawFrac = np.zeros((N_total, 3))

            for f in range(numFrames):
                L = self.p['cell_data'][self.p['idxCELL'][f]]
                invL = np.linalg.inv(L)
                currFrac = rawCartAll[f] @ invL

                if f == 0:
                    unwrappedFrac = currFrac.copy()
                    unwrappedCartAll[0] = rawCartAll[0].copy()
                else:
                    deltaF = currFrac - prevRawFrac
                    deltaF = deltaF - np.round(deltaF)
                    unwrappedFrac = unwrappedFrac + deltaF
                    unwrappedCartAll[f] = unwrappedFrac @ L
                    
                prevRawFrac = currFrac.copy()

            self.progress.emit("📦 正在对多面体逐帧执行凸包拟合与应变张量求解...")
            time_ps = np.arange(numFrames) * dt_ps
            
            # 目标原子连续轨迹与位移距离矩阵: (numFrames, N_tgt)
            unwrappedTargetCart = unwrappedCartAll[:, targetIndices, :]
            disp_vecs = unwrappedTargetCart - unwrappedTargetCart[0:1, :, :]
            dist_time_all = np.linalg.norm(disp_vecs, axis=2)

            vol_time_all = np.zeros((numFrames, len(targetIndices)))
            area_time_all = np.zeros((numFrames, len(targetIndices)))
            sphericity_all = np.zeros((numFrames, len(targetIndices)))
            baur_distortion_all = np.zeros((numFrames, len(targetIndices)))
            cn_all = np.zeros((numFrames, len(targetIndices)), dtype=int)

            site_v0 = np.zeros(len(targetIndices))

            for f in range(numFrames):
                L = self.p['cell_data'][self.p['idxCELL'][f]]
                invL = np.linalg.inv(L)

                for c_local_idx, c_global_idx in enumerate(targetIndices):
                    c_pos = rawCartAll[f, c_global_idx, :]
                    c_frac = c_pos @ invL
                    
                    cluster_pts = []
                    bond_dists = []
                    for l_idx in ligandIndices:
                        l_frac = rawCartAll[f, l_idx, :] @ invL
                        delta_f = l_frac - c_frac
                        delta_f -= np.round(delta_f)
                        cart_vec = delta_f @ L
                        dist = np.linalg.norm(cart_vec)
                        if dist <= poly_cutoff:
                            cluster_pts.append(c_pos + cart_vec)
                            bond_dists.append(dist)

                    cn = len(cluster_pts)
                    cn_all[f, c_local_idx] = cn
                    
                    if cn >= 4 and HAS_HULL:
                        try:
                            hull = ConvexHull(cluster_pts)
                            vol = hull.volume
                            area = hull.area
                            sphericity = (np.pi**(1/3)) * ((6.0 * vol)**(2/3)) / area if area > 1e-4 else 0.0
                            
                            vol_time_all[f, c_local_idx] = vol
                            area_time_all[f, c_local_idx] = area
                            sphericity_all[f, c_local_idx] = sphericity

                            if f == 0:
                                site_v0[c_local_idx] = vol

                            b_arr = np.array(bond_dists)
                            b_mean = np.mean(b_arr)
                            baur_d = np.mean(np.abs(b_arr - b_mean)) / b_mean if b_mean > 1e-4 else 0.0
                            baur_distortion_all[f, c_local_idx] = baur_d
                        except Exception:
                            pass

            # 系综统计
            mean_vol_t = np.mean(vol_time_all, axis=1)
            std_vol_t = np.std(vol_time_all, axis=1)
            mean_sphericity_t = np.mean(sphericity_all, axis=1)
            mean_baur_t = np.mean(baur_distortion_all, axis=1)

            v0_ensemble = np.mean(site_v0[site_v0 > 0]) if np.any(site_v0 > 0) else mean_vol_t[0]
            vol_strain_t = (mean_vol_t - v0_ensemble) / v0_ensemble * 100.0
            shear_strain_t = np.abs(mean_vol_t - v0_ensemble) / v0_ensemble * 50.0

            valid_mask = vol_time_all > 0
            all_dist_flat = dist_time_all[valid_mask]
            all_vol_flat = vol_time_all[valid_mask]
            
            r_corr = 0.0
            slope_dv_dd = 0.0
            if len(all_dist_flat) > 2:
                cov = np.cov(all_dist_flat, all_vol_flat)
                std_d = np.std(all_dist_flat)
                std_v = np.std(all_vol_flat)
                if std_d > 1e-6 and std_v > 1e-6:
                    r_corr = cov[0, 1] / (std_d * std_v)
                    p_fit = np.polyfit(all_dist_flat, all_vol_flat, 1)
                    slope_dv_dd = p_fit[0]

            self.progress.emit("🔊 正在执行多面体呼吸动力学 (Breathing Mode) 傅里叶振动分析...")
            if numFrames > 10 and dt_ps > 0:
                v_fluct = mean_vol_t - np.mean(mean_vol_t)
                window = np.hanning(len(v_fluct))
                v_fft = np.abs(np.fft.rfft(v_fluct * window))
                freq_thz = np.fft.rfftfreq(len(v_fluct), d=dt_ps)
                freq_wavenumber = freq_thz * 33.356
            else:
                freq_wavenumber, v_fft = np.array([0]), np.array([0])

            result = {
                'time_ps': time_ps,
                'mean_vol_t': mean_vol_t,
                'std_vol_t': std_vol_t,
                'vol_strain_t': vol_strain_t,
                'shear_strain_t': shear_strain_t,
                'mean_sphericity_t': mean_sphericity_t,
                'mean_baur_t': mean_baur_t,
                'vol_time_all': vol_time_all,
                'dist_time_all': dist_time_all,
                'all_dist_flat': all_dist_flat,
                'all_vol_flat': all_vol_flat,
                'r_corr_dv': r_corr,
                'slope_dv_dd': slope_dv_dd,
                'site_v0': site_v0,
                'freq_cm': freq_wavenumber,
                'breathing_fft': v_fft,
                'targetElem': target_elem,
                'ligandElem': ligand_filter,
                'targetIndices': targetIndices
            }
            self.progress.emit("✅ 动态多面体体积与配位应变张量求解完成！")
            self.finished.emit(result)
        except Exception as e:
            self.error.emit(f"分析失败: {str(e)}")

# ================= 🌟 独立视窗组件类 (View) =================
class Mod10_PolyStrain(QWidget):
    def __init__(self, tab_left: QWidget, tab_right: QWidget):
        super().__init__()
        self.raw_xyz = []
        self.xyz_headers = []
        self.xyz_steps = []
        self.cell_data = []
        self.cell_steps = []
        self.plot_data = {}

        self.init_ui(tab_left, tab_right)

    def init_ui(self, tab_left, tab_right):
        # ================= 左侧控制面板 =================
        layout_left = QVBoxLayout(tab_left)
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

        self.btn_run = QPushButton("⚡ Execute Polyhedral Tracking")
        self.btn_run.setObjectName("btnPrimary")
        self.btn_run.setFixedHeight(45)
        self.btn_run.clicked.connect(self.run_poly_tracking)
        lay_p.addWidget(self.btn_run, 4, 0, 1, 2)
        gb_param.setLayout(lay_p)
        layout_left.addWidget(gb_param)

        gb_metrics = QGroupBox("3. Dynamic Polyhedral Metrics")
        lay_m = QVBoxLayout(gb_metrics)
        self.lbl_metrics = QLabel(
            "Mean Volume <V> : -\n"
            "Vol. Dispersion : -\n"
            "Max Vol. Strain : -\n"
            "dV/dd Slope     : -\n"
            "Corr. R(d, V)   : -\n"
            "Breathing Peak  : -"
        )
        self.lbl_metrics.setStyleSheet("font-family: 'Consolas', monospace; font-weight: bold; color: #4da6ff;")
        lay_m.addWidget(self.lbl_metrics)
        layout_left.addWidget(gb_metrics)
        layout_left.addStretch()

        self.btn_export = QPushButton("💾 Export Polyhedral Time Series")
        self.btn_export.setObjectName("btnSuccess")
        self.btn_export.clicked.connect(self.export_data)
        layout_left.addWidget(self.btn_export)

        # ================= 右侧数据可视化面板 =================
        layout_right = QVBoxLayout(tab_right)
        
        # 顶部视图与位点独立控制栏 (Top Controls)
        lay_top_ctrl = QHBoxLayout()
        lay_top_ctrl.addWidget(QLabel("Visualization Mode:"))
        self.cb_plot_view = QComboBox()
        self.cb_plot_view.addItems([
            "1. Distance vs Volume Scatter (Colored by Atom Site)",
            "2. Ensemble Binned Mean Profile <V(d)> vs Distance",
            "3. Time Series: Volume Evolution <V(t)> & Strains",
            "4. Lattice Breathing Phonon FFT Spectrum"
        ])
        self.cb_plot_view.currentIndexChanged.connect(self.on_view_mode_changed)
        lay_top_ctrl.addWidget(self.cb_plot_view)

        lay_top_ctrl.addStretch()

        # 🌟 右上角核心位点选择器
        self.lbl_atom_select = QLabel("Active Atom Site:")
        self.lbl_atom_select.setStyleSheet("font-weight: bold; color: #0284c7;")
        self.cb_atom_select = QComboBox()
        self.cb_atom_select.addItem("All Sites (Ensemble)")
        self.cb_atom_select.currentIndexChanged.connect(self.refresh_plots)
        lay_top_ctrl.addWidget(self.lbl_atom_select)
        lay_top_ctrl.addWidget(self.cb_atom_select)
        
        layout_right.addLayout(lay_top_ctrl)

        splitter = QSplitter(Qt.Orientation.Vertical)

        # 图表区域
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

        # 各多面体位点统计表
        self.table_sites = QTableWidget(0, 6)
        self.table_sites.setHorizontalHeaderLabels(["Site Label", "V_0 (Å³)", "<V(t)> (Å³)", "Max Disp. d (Å)", "Vol. Fluct. (%)", "Mean Sphericity"])
        self.table_sites.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table_sites.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        splitter.addWidget(self.table_sites)
        splitter.setSizes([500, 300])

        layout_right.addWidget(splitter)

    def load_xyz(self):
        fname, _ = QFileDialog.getOpenFileName(self, "Select XYZ", "", "XYZ Files (*.xyz);;All Files (*)")
        if not fname: return
        with open(fname, 'r', encoding='utf-8') as f: lines = [l.strip('\n') for l in f.readlines() if l.strip()]
        headers, steps = CV_Utils.parseXYZSteps(lines)
        if steps:
            self.raw_xyz, self.xyz_headers, self.xyz_steps = lines, headers, steps
            hLine = headers[0] - 1; N = int(lines[hLine-1].strip())
            unique_syms = list(dict.fromkeys([lines[hLine + 1 + i].split()[0] for i in range(N)]))
            self.cb_center.clear(); self.cb_center.addItems(unique_syms)
            self.cb_ligand.clear(); self.cb_ligand.addItems(["O", "All Ligands"] + [s for s in unique_syms if s != "O"])
            self.lbl_xyz.setText(f"{os.path.basename(fname)} ({len(steps)} frames)")

    def load_cell(self):
        fname, _ = QFileDialog.getOpenFileName(self, "Select CELL", "", "Lattice Files (*.cell *.out);;All Files (*)")
        if not fname: return
        with open(fname, 'r', encoding='utf-8') as f: lines = [l.strip('\n') for l in f.readlines()]
        steps, data = CV_Utils.parseOUTSteps(lines) if fname.endswith('.out') else CV_Utils.parseCELLSteps(lines)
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

        params = {
            'raw_xyz': self.raw_xyz, 'xyz_headers': self.xyz_headers, 'idxXYZ': idxXYZ,
            'cell_data': self.cell_data, 'idxCELL': idxCELL,
            'targetElem': self.cb_center.currentText(),
            'ligandElem': self.cb_ligand.currentText(),
            'polyCutoff': self.spin_cutoff.value(),
            'dt_fs': self.spin_dt.value()
        }

        self.btn_run.setEnabled(False)
        self.worker = PolyStrainWorker(params)
        self.worker.error.connect(lambda e: self._on_worker_error(e))
        self.worker.finished.connect(self._on_tracking_finished)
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
        mean_sph = np.mean(res['mean_sphericity_t'])
        
        peak_w = 0.0
        if len(res['freq_cm']) > 5:
            valid_f = res['freq_cm'] > 30.0
            if np.any(valid_f):
                peak_idx = np.argmax(res['breathing_fft'][valid_f])
                peak_w = res['freq_cm'][valid_f][peak_idx]

        self.lbl_metrics.setText(
            f"Mean Volume <V> : {mean_v_overall:.3f} Å³\n"
            f"Vol. Dispersion : ±{std_v_overall:.3f} Å³\n"
            f"Max Vol. Strain : {max_strain:.2f} %\n"
            f"dV/dd Slope     : {res['slope_dv_dd']:.3f} Å²\n"
            f"Corr. R(d, V)   : {res['r_corr_dv']:.3f}\n"
            f"Breathing Peak  : {peak_w:.1f} cm⁻¹"
        )

        # 刷新原子选择器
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

        # 刷新位点表格
        self.table_sites.setRowCount(N_sites)
        for s in range(N_sites):
            v0 = res['site_v0'][s]
            v_site_mean = np.mean(res['vol_time_all'][:, s])
            max_d = np.max(res['dist_time_all'][:, s])
            fluct = (np.std(res['vol_time_all'][:, s]) / v_site_mean * 100.0) if v_site_mean > 0 else 0.0
            sph_site = np.mean(res['vol_time_all'][:, s])

            self.table_sites.setItem(s, 0, QTableWidgetItem(f"{elem}#{s+1}"))
            self.table_sites.setItem(s, 1, QTableWidgetItem(f"{v0:.3f}"))
            self.table_sites.setItem(s, 2, QTableWidgetItem(f"{v_site_mean:.3f}"))
            self.table_sites.setItem(s, 3, QTableWidgetItem(f"{max_d:.3f}"))
            self.table_sites.setItem(s, 4, QTableWidgetItem(f"{fluct:.2f}"))
            self.table_sites.setItem(s, 5, QTableWidgetItem(f"{mean_sph:.4f}"))
            for c in range(6):
                self.table_sites.item(s, c).setTextAlignment(Qt.AlignmentFlag.AlignCenter)

        self.refresh_plots()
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
        elem = res['targetElem']
        ligand = res['ligandElem']
        t = res['time_ps']
        N_sites = res['vol_time_all'].shape[1]

        if mode_idx == 0:
            # 🌟 1. 距离/体积 散点图 (全选 or 单原子单独选择)
            ax = self.fig.add_subplot(111)
            colors = [plt.cm.turbo(i) for i in np.linspace(0.05, 0.95, max(1, N_sites))]

            if sel_site_idx == 0:
                # 全原子独立上色模式
                for s in range(N_sites):
                    d_s = res['dist_time_all'][:, s]
                    v_s = res['vol_time_all'][:, s]
                    valid = v_s > 0
                    if np.any(valid):
                        ax.scatter(d_s[valid], v_s[valid], color=colors[s], label=f'{elem}#{s+1}', alpha=0.6, s=15, edgecolor='none')

                d_all = res['all_dist_flat']
                v_all = res['all_vol_flat']
                if len(d_all) > 2:
                    p = np.polyfit(d_all, v_all, 1)
                    x_line = np.linspace(np.min(d_all), np.max(d_all), 100)
                    ax.plot(x_line, np.polyval(p, x_line), color='#e11d48', lw=2.2, ls='--', 
                            label=f'Global Trend (Slope: {res["slope_dv_dd"]:.3f} Å²)')

                ax.set_title(rf"All {elem} Sites: Distance vs Polyhedral Volume ($d \sim V$) [Site-Colored]")
                ncol = min(4, max(1, (N_sites + 1) // 10 + 1))
                ax.legend(loc='upper right', fontsize=7.5, ncol=ncol, framealpha=0.9)
            else:
                # 单个原子透视模式
                s = sel_site_idx - 1
                d_s = res['dist_time_all'][:, s]
                v_s = res['vol_time_all'][:, s]
                valid = v_s > 0
                d_valid = d_s[valid]
                v_valid = v_s[valid]

                sc = ax.scatter(d_valid, v_valid, c=t[valid], cmap='viridis', alpha=0.75, s=25, edgecolor='none')
                cbar = self.fig.colorbar(sc, ax=ax)
                cbar.set_label("Simulation Time (ps)", fontsize=8)

                if len(d_valid) > 2:
                    p_s = np.polyfit(d_valid, v_valid, 1)
                    x_line = np.linspace(np.min(d_valid), np.max(d_valid), 100)
                    ax.plot(x_line, np.polyval(p_s, x_line), color='#e11d48', lw=2.2, ls='--', 
                            label=f'Site Trend (Slope: {p_s[0]:.3f} Å²)')
                    
                    cov = np.cov(d_valid, v_valid)
                    r_s = cov[0, 1] / (np.std(d_valid) * np.std(v_valid)) if (np.std(d_valid)*np.std(v_valid)) > 1e-6 else 0.0
                    info_text = f"Site #{s+1} Details\n$V_0$: {res['site_v0'][s]:.3f} Å³\nCorr. R: {r_s:.3f}\nSlope: {p_s[0]:.3f} Å²"
                    ax.text(0.04, 0.85, info_text, transform=ax.transAxes, fontsize=8.5, fontweight='bold',
                            bbox=dict(facecolor='white', alpha=0.9, edgecolor='#0284c7', boxstyle='round,pad=0.4'))

                ax.axhline(res['site_v0'][s], color='gray', ls=':', lw=1.2, alpha=0.7, label=rf'$V_0 = {res["site_v0"][s]:.3f}\ \mathrm{{\AA}}^3$')
                ax.set_title(rf"Individual Site {elem}#{s+1}: Distance vs Polyhedral Volume ($d \sim V$)")
                ax.legend(loc='lower right', fontsize=8.5)

            ax.set_xlabel(r"Displacement Distance $d = \|\mathbf{r}(t) - \mathbf{r}(0)\|$ ($\mathrm{\AA}$)")
            ax.set_ylabel(r"Instantaneous Volume $V$ ($\mathrm{\AA}^3$)")
            ax.grid(True, linestyle='--', alpha=0.5)

        elif mode_idx == 1:
            # 2. 系综区间均值加权曲线 (Ensemble Binned Mean Profile)
            ax = self.fig.add_subplot(111)

            d_all = res['all_dist_flat']
            v_all = res['all_vol_flat']

            if len(d_all) > 10:
                bins = np.linspace(np.min(d_all), np.max(d_all), 30)
                bin_centers = 0.5 * (bins[:-1] + bins[1:])
                digitized = np.digitize(d_all, bins)
                bin_means, bin_stds, valid_centers = [], [], []
                for b_i in range(1, len(bins)):
                    pts = v_all[digitized == b_i]
                    if len(pts) > 0:
                        bin_means.append(np.mean(pts))
                        bin_stds.append(np.std(pts))
                        valid_centers.append(bin_centers[b_i - 1])

                valid_centers = np.array(valid_centers)
                bin_means = np.array(bin_means)
                bin_stds = np.array(bin_stds)

                ax.plot(valid_centers, bin_means, '-o', color='#0284c7', lw=2.2, markersize=5.0, label=r'Binned Mean Profile $\langle V(d) \rangle$')
                ax.fill_between(valid_centers, bin_means - bin_stds, bin_means + bin_stds, color='#0284c7', alpha=0.25, label=r'Dispersion Band ($\pm \sigma$)')
                
                info_text = f"Correlation R : {res['r_corr_dv']:.3f}\nSlope dV/dd  : {res['slope_dv_dd']:.3f} Å²"
                ax.text(0.04, 0.85, info_text, transform=ax.transAxes, fontsize=9.0, fontweight='bold',
                        bbox=dict(facecolor='white', alpha=0.9, edgecolor='#0284c7', boxstyle='round,pad=0.5'))

            ax.set_title(r"Ensemble Mean Volume vs Distance Profile $\langle V(d) \rangle$")
            ax.set_xlabel(r"Displacement Distance $d$ ($\mathrm{\AA}$)")
            ax.set_ylabel(r"Mean Polyhedral Volume $\langle V \rangle$ ($\mathrm{\AA}^3$)")
            ax.grid(True, linestyle='--', alpha=0.5)
            ax.legend(loc='lower right', fontsize=8.5)

        elif mode_idx == 2:
            # 3. 时序平均体积演化与应变张量
            ax_top = self.fig.add_subplot(211)
            ax_bot = self.fig.add_subplot(212)

            if sel_site_idx == 0:
                v_mean = res['mean_vol_t']
                v_std = res['std_vol_t']
                eps_vol = res['vol_strain_t']
                eta_shear = res['shear_strain_t']

                ax_top.plot(t, v_mean, color='#8b5cf6', lw=1.8, label=rf'Mean Volume $\langle V(t) \rangle$ ({elem}-{ligand})')
                ax_top.fill_between(t, v_mean - v_std, v_mean + v_std, color='#8b5cf6', alpha=0.25, label=r'Dispersion ($\pm \sigma$)')
                ax_top.axhline(v_mean[0], color='gray', ls='--', lw=1.0, alpha=0.7, label=rf'$V_0 = {v_mean[0]:.3f}\ \mathrm{{\AA}}^3$')
                ax_top.set_title(rf"Dynamic Polyhedral Volume Evolution $\langle V(t) \rangle$ [{elem} Sites]")
            else:
                s = sel_site_idx - 1
                v_s = res['vol_time_all'][:, s]
                v0_s = res['site_v0'][s]
                eps_vol = (v_s - v0_s) / v0_s * 100.0 if v0_s > 0 else np.zeros_like(v_s)
                eta_shear = np.abs(v_s - v0_s) / v0_s * 50.0 if v0_s > 0 else np.zeros_like(v_s)

                ax_top.plot(t, v_s, color='#8b5cf6', lw=1.8, label=rf'Site Volume $V(t)$ ({elem}#{s+1}-{ligand})')
                ax_top.axhline(v0_s, color='gray', ls='--', lw=1.0, alpha=0.7, label=rf'$V_0 = {v0_s:.3f}\ \mathrm{{\AA}}^3$')
                ax_top.set_title(rf"Individual Site {elem}#{s+1} Polyhedral Volume Evolution")

            ax_top.set_xlabel("Time (ps)")
            ax_top.set_ylabel(r"Volume $V$ ($\mathrm{\AA}^3$)")
            ax_top.grid(True, linestyle='--', alpha=0.5)
            ax_top.legend(loc='best', fontsize=8)

            ax_bot.plot(t, eps_vol, color='#e11d48', lw=1.6, label=r'Volumetric Strain $\varepsilon_{\mathrm{vol}}$ (%)')
            ax_bot.plot(t, eta_shear, color='#ca8a04', lw=1.5, label=r'Shear Strain $\eta_{\mathrm{shear}}$ (%)')
            ax_bot.axhline(0, color='black', lw=0.8, alpha=0.6)
            ax_bot.set_title(rf"Coordination Strain & Lattice Breathing Dynamics")
            ax_bot.set_xlabel("Time (ps)")
            ax_bot.set_ylabel("Strain (%)")
            ax_bot.grid(True, linestyle='--', alpha=0.5)
            ax_bot.legend(loc='upper right', fontsize=8)

        else:
            # 4. 晶格呼吸频域 FFT 谱
            ax = self.fig.add_subplot(111)
            ax.plot(res['freq_cm'], res['breathing_fft'], color='#10b981', lw=1.8, label='Polyhedral Breathing Mode FFT')
            ax.fill_between(res['freq_cm'], 0, res['breathing_fft'], color='#10b981', alpha=0.2)
            ax.set_title(rf"Polyhedral Lattice Breathing Vibrational Spectrum [{elem}]")
            ax.set_xlabel(r"Wavenumber $\nu$ ($\mathrm{cm}^{-1}$)")
            ax.set_ylabel("Breathing Intensity (arb. units)")
            ax.set_xlim(0, max(800, np.max(res['freq_cm'][res['breathing_fft'] > np.max(res['breathing_fft'])*0.05]) + 100))
            ax.grid(True, linestyle='--', alpha=0.5)
            ax.legend(loc='upper right', fontsize=8)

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
                headers = ["Time(ps)", "Mean_Volume(A^3)", "Vol_Dispersion(A^3)", "Volumetric_Strain(%)", "Shear_Strain(%)", "Mean_Sphericity"]
                f.write("\t".join(headers) + "\n")
                for i in range(len(pd['time_ps'])):
                    row = [
                        f"{pd['time_ps'][i]:.4f}", f"{pd['mean_vol_t'][i]:.5f}", f"{pd['std_vol_t'][i]:.5f}",
                        f"{pd['vol_strain_t'][i]:.4f}", f"{pd['shear_strain_t'][i]:.4f}", f"{pd['mean_sphericity_t'][i]:.5f}"
                    ]
                    f.write("\t".join(row) + "\n")

                f.write("\n--- Section 2: Distance vs Volume All-Atoms Mapping ---\n")
                f.write("Displacement_d(A)\tVolume(A^3)\n")
                for d_val, v_val in zip(pd['all_dist_flat'], pd['all_vol_flat']):
                    f.write(f"{d_val:.6f}\t{v_val:.6f}\n")

            QMessageBox.information(self, "Success", "Polyhedral data matrices exported successfully!")