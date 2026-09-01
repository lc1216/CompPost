import os
import numpy as np
from collections import defaultdict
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

from mod_core.cv_utils import CV_Utils

try:
    from scipy.spatial import Voronoi, ConvexHull
    HAS_SCIPY_VORONOI = True
except ImportError:
    HAS_SCIPY_VORONOI = False

# ================= ⚡ 后台动态跳跃与 Voronoi 拓扑多线程 Worker =================
class DynamicHopVoronoiWorker(QThread):
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)
    progress = pyqtSignal(str)

    def __init__(self, p):
        super().__init__()
        self.p = p

    def run(self):
        try:
            self.progress.emit("🔄 Unwrapping coordinates & clustering stable sites...")
            hLine1 = self.p['xyz_headers'][0] - 1
            N_total = int(self.p['raw_xyz'][hLine1 - 1].strip())
            target_elem = self.p['targetElem']
            r_site = self.p['r_site']
            persist_window = self.p['persist_window']
            dt_ps = self.p['dt_fs'] / 1000.0

            target_indices = [i for i in range(N_total) if self.p['raw_xyz'][hLine1 + 1 + i].split()[0] == target_elem]
            if not target_indices:
                raise ValueError(f"No atoms found for target ion [{target_elem}].")

            numFrames = len(self.p['idxXYZ'])
            N_tgt = len(target_indices)
            coords_all = np.zeros((numFrames, N_tgt, 3))

            for f in range(numFrames):
                hLine = self.p['xyz_headers'][self.p['idxXYZ'][f]] - 1
                for i_idx, g_idx in enumerate(target_indices):
                    pts = self.p['raw_xyz'][hLine + 1 + g_idx].split()
                    coords_all[f, i_idx, :] = [float(pts[1]), float(pts[2]), float(pts[3])]

            base_coords = coords_all[0]
            base_L = self.p['cell_data'][self.p['idxCELL'][0]]
            inv_base_L = np.linalg.inv(base_L)

            # 1. 稳态格点分配与跳跃事件识别
            site_assignments = np.zeros((numFrames, N_tgt), dtype=int)
            for f in range(numFrames):
                curr_c = coords_all[f]
                for i in range(N_tgt):
                    diff = curr_c[i] - base_coords
                    diff_frac = diff @ inv_base_L
                    diff_frac -= np.round(diff_frac)
                    dist = np.linalg.norm(diff_frac @ base_L, axis=1)
                    min_idx = np.argmin(dist)
                    site_assignments[f, i] = min_idx if dist[min_idx] <= r_site else -1

            hop_events = []
            residence_times = []

            for i in range(N_tgt):
                curr_site = site_assignments[0, i]
                res_duration = 0
                for f in range(1, numFrames):
                    assigned = site_assignments[f, i]
                    if assigned != -1 and assigned != curr_site:
                        future = site_assignments[f: min(f + persist_window, numFrames), i]
                        if np.all(future == assigned):
                            p_from = base_coords[curr_site] if curr_site != -1 else coords_all[f-1, i]
                            p_to = base_coords[assigned]
                            d_vec = (p_to - p_from) @ inv_base_L
                            d_vec -= np.round(d_vec)
                            jump_d = np.linalg.norm(d_vec @ base_L)
                            time_ps = f * dt_ps
                            hop_events.append((time_ps, i + 1, f"Site #{curr_site+1}", f"Site #{assigned+1}", jump_d))
                            residence_times.append(res_duration * dt_ps)
                            curr_site = assigned
                            res_duration = 1
                        else:
                            res_duration += 1
                    else:
                        res_duration += 1

            # 2. 动态 Voronoi 拓扑与通道喉道半径求解 (Dynamic Bottleneck Throat Radius)
            self.progress.emit("🌐 Performing dynamic Voronoi tessellation and bottleneck analysis...")
            time_ps_arr = np.arange(numFrames) * dt_ps
            bottleneck_radius_t = np.zeros(numFrames)
            vor_index_timeline = defaultdict(lambda: np.zeros(numFrames))

            # 对时间步进行代表性抽样计算，保证交互流畅
            step_stride = max(1, numFrames // 100)
            sample_frames = list(range(0, numFrames, step_stride))

            if HAS_SCIPY_VORONOI and N_tgt >= 4:
                for f in sample_frames:
                    L = self.p['cell_data'][self.p['idxCELL'][f]]
                    inv_L = np.linalg.inv(L)
                    f_coords = coords_all[f]
                    
                    # 3x3x3 扩展超胞
                    super_pts = []
                    for ix in [-1, 0, 1]:
                        for iy in [-1, 0, 1]:
                            for iz in [-1, 0, 1]:
                                shift = ix * L[0] + iy * L[1] + iz * L[2]
                                for c in f_coords: super_pts.append(c + shift)

                    vor = Voronoi(super_pts)
                    center_offset = 13 * N_tgt
                    
                    frame_throats = []
                    for i_t in range(N_tgt):
                        c_idx = center_offset + i_t
                        r_idx = vor.point_region[c_idx]
                        v_indices = vor.regions[r_idx]
                        if -1 in v_indices or len(v_indices) < 4: continue
                        
                        # 统计各面边数
                        n_p = defaultdict(int)
                        for ridge_pts, ridge_verts in zip(vor.ridge_points, vor.ridge_vertices):
                            if c_idx in ridge_pts and -1 not in ridge_verts:
                                poly_pts = vor.vertices[ridge_verts]
                                # 估算喉道内切圆半径 R_bottle ≈ sqrt(Area / pi)
                                v0 = poly_pts[0]
                                area = 0.5 * sum(np.linalg.norm(np.cross(poly_pts[m]-v0, poly_pts[m+1]-v0)) for m in range(1, len(poly_pts)-1)) if len(poly_pts) >= 3 else 0.0
                                if area > 0.05:
                                    n_p[len(ridge_verts)] += 1
                                    frame_throats.append(np.sqrt(area / np.pi))

                        idx_s = f"<{n_p[3]},{n_p[4]},{n_p[5]},{n_p[6]}>"
                        vor_index_timeline[idx_s][f] += 1

                    if frame_throats:
                        bottleneck_radius_t[f] = np.mean(frame_throats)

                # 线性插值填充未采样的帧
                if len(sample_frames) > 1:
                    bottleneck_radius_t = np.interp(np.arange(numFrames), sample_frames, bottleneck_radius_t[sample_frames])

            result = {
                'time_ps': time_ps_arr,
                'hop_events': hop_events,
                'residence_times': residence_times,
                'bottleneck_radius_t': bottleneck_radius_t,
                'vor_index_timeline': dict(vor_index_timeline),
                'targetElem': target_elem,
                'N_tgt': N_tgt
            }
            self.progress.emit("✅ Dynamic hopping & Voronoi analysis completed!")
            self.finished.emit(result)
        except Exception as e:
            self.error.emit(f"Analysis failed: {str(e)}")

# ================= 🌟 视图组件类 (View) =================
class Mod9_HopTrack(QWidget):
    def __init__(self, parent_widget=None):
        super().__init__(parent_widget)
        self.raw_xyz = []
        self.xyz_headers = []
        self.xyz_steps = []
        self.cell_data = []
        self.cell_steps = []
        self.plot_data = {}

        self.init_ui()

    def init_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(15, 15, 15, 15)
        main_layout.setSpacing(15)

        # ----------------- Left Control Panel -----------------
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

        gb_param = QGroupBox("2. Dynamic Hop & Voronoi Setup")
        lay_p = QGridLayout(gb_param)
        lay_p.addWidget(QLabel("Mobile Ion:"), 0, 0)
        self.cb_elem = QComboBox(); self.cb_elem.addItem("- Wait -")
        lay_p.addWidget(self.cb_elem, 0, 1)

        lay_p.addWidget(QLabel("Site Radius R_site (Å):"), 1, 0)
        self.spin_rsite = QDoubleSpinBox()
        self.spin_rsite.setRange(0.5, 5.0); self.spin_rsite.setValue(1.4); self.spin_rsite.setDecimals(2)
        lay_p.addWidget(self.spin_rsite, 1, 1)

        lay_p.addWidget(QLabel("Persistence Window:"), 2, 0)
        self.spin_persist = QSpinBox()
        self.spin_persist.setRange(1, 50); self.spin_persist.setValue(3)
        lay_p.addWidget(self.spin_persist, 2, 1)

        lay_p.addWidget(QLabel("Time Step dt (fs):"), 3, 0)
        self.spin_dt = QDoubleSpinBox()
        self.spin_dt.setRange(0.01, 99999.0); self.spin_dt.setValue(1.0)
        lay_p.addWidget(self.spin_dt, 3, 1)

        self.btn_run = QPushButton("⚡ Execute Hop & Voronoi Tracking")
        self.btn_run.setObjectName("btnPrimary")
        self.btn_run.setFixedHeight(42)
        self.btn_run.clicked.connect(self.run_hop_analysis)
        lay_p.addWidget(self.btn_run, 4, 0, 1, 2)
        layout_left.addWidget(gb_param)

        gb_metrics = QGroupBox("3. Kinetic & Network Metrics")
        lay_m = QVBoxLayout(gb_metrics)
        self.lbl_metrics = QLabel(
            "Total Hops       : -\n"
            "Mean Res. Time τ : -\n"
            "Jump Freq. Γ     : -\n"
            "Mean Bottleneck  : -\n"
            "Active Network   : -"
        )
        self.lbl_metrics.setStyleSheet("font-family: 'Consolas', monospace; font-weight: bold; color: #4da6ff;")
        lay_m.addWidget(self.lbl_metrics)
        layout_left.addWidget(gb_metrics)
        layout_left.addStretch()

        self.btn_export = QPushButton("💾 Export Transition & Voronoi Report")
        self.btn_export.setObjectName("btnSuccess")
        self.btn_export.clicked.connect(self.export_data)
        layout_left.addWidget(self.btn_export)

        # ----------------- Right Plot Canvas Panel -----------------
        panel_right = QWidget()
        layout_right = QVBoxLayout(panel_right)
        layout_right.setContentsMargins(0, 0, 0, 0)
        
        lay_top_ctrl = QHBoxLayout()
        lay_top_ctrl.addWidget(QLabel("Visualization Mode:"))
        self.cb_plot_view = QComboBox()
        self.cb_plot_view.addItems([
            "1. Cumulative Hop Timeline & Residence Distribution",
            "2. Dynamic Voronoi Throat Radius R_bottle(t) Evolution",
            "3. Dynamic Voronoi Index Population Lifetimes"
        ])
        self.cb_plot_view.currentIndexChanged.connect(self.refresh_plots)
        lay_top_ctrl.addWidget(self.cb_plot_view)
        lay_top_ctrl.addStretch()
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

        self.table_hops = QTableWidget(0, 5)
        self.table_hops.setHorizontalHeaderLabels(["Time (ps)", "Ion Index", "From Site", "To Site", "Jump Dist (Å)"])
        self.table_hops.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table_hops.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        splitter.addWidget(self.table_hops)
        splitter.setSizes([500, 300])

        layout_right.addWidget(splitter)
        main_layout.addWidget(panel_left)
        main_layout.addWidget(panel_right, 1)

    def load_xyz(self):
        fname, _ = QFileDialog.getOpenFileName(self, "Select XYZ", "", "XYZ Files (*.xyz);;All Files (*)")
        if not fname: return
        with open(fname, 'r', encoding='utf-8') as f: lines = [l.strip('\n') for l in f.readlines() if l.strip()]
        headers, steps = CV_Utils.parseXYZSteps(lines)
        if steps:
            self.raw_xyz, self.xyz_headers, self.xyz_steps = lines, headers, steps
            hLine = headers[0] - 1; N = int(lines[hLine-1].strip())
            unique_syms = list(dict.fromkeys([lines[hLine + 1 + i].split()[0] for i in range(N)]))
            self.cb_elem.clear(); self.cb_elem.addItems(unique_syms)
            self.lbl_xyz.setText(f"{os.path.basename(fname)} ({len(steps)} frames)")

    def load_cell(self):
        fname, _ = QFileDialog.getOpenFileName(self, "Select CELL", "", "Lattice Files (*.cell *.out);;All Files (*)")
        if not fname: return
        with open(fname, 'r', encoding='utf-8') as f: lines = [l.strip('\n') for l in f.readlines()]
        steps, data = CV_Utils.parseOUTSteps(lines) if fname.endswith('.out') else CV_Utils.parseCELLSteps(lines)
        if steps:
            self.cell_steps, self.cell_data = steps, data
            self.lbl_cell.setText(f"{os.path.basename(fname)} ({len(steps)} frames)")

    def run_hop_analysis(self):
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
            'targetElem': self.cb_elem.currentText(),
            'r_site': self.spin_rsite.value(),
            'persist_window': self.spin_persist.value(),
            'dt_fs': self.spin_dt.value()
        }

        self.btn_run.setEnabled(False)
        self.worker = DynamicHopVoronoiWorker(params)
        self.worker.error.connect(lambda e: self._on_worker_error(e))
        self.worker.finished.connect(self._on_analysis_finished)
        self.worker.start()

    def _on_worker_error(self, err):
        self.btn_run.setEnabled(True)
        QMessageBox.critical(self, "Error", err)

    def _on_analysis_finished(self, res):
        self.btn_run.setEnabled(True)
        self.plot_data = res

        hop_events = res['hop_events']
        res_times = res['residence_times']
        total_hops = len(hop_events)
        mean_res = np.mean(res_times) if res_times else 0.0
        jump_freq = (1.0 / mean_res) if mean_res > 1e-6 else 0.0
        mean_bottle = np.mean(res['bottleneck_radius_t'][res['bottleneck_radius_t'] > 0]) if np.any(res['bottleneck_radius_t'] > 0) else 0.0

        self.lbl_metrics.setText(
            f"Total Hops       : {total_hops} events\n"
            f"Mean Res. Time τ : {mean_res:.3f} ps\n"
            f"Jump Freq. Γ     : {jump_freq:.3f} THz\n"
            f"Mean Bottleneck  : {mean_bottle:.3f} Å\n"
            f"Active Network   : {res['N_tgt']} sites"
        )

        self.table_hops.setRowCount(len(hop_events))
        for r, (t, ion, fs, ts, jd) in enumerate(hop_events):
            self.table_hops.setItem(r, 0, QTableWidgetItem(f"{t:.3f}"))
            self.table_hops.setItem(r, 1, QTableWidgetItem(str(ion)))
            self.table_hops.setItem(r, 2, QTableWidgetItem(str(fs)))
            self.table_hops.setItem(r, 3, QTableWidgetItem(str(ts)))
            self.table_hops.setItem(r, 4, QTableWidgetItem(f"{jd:.3f}"))
            for c in range(5): self.table_hops.item(r, c).setTextAlignment(Qt.AlignmentFlag.AlignCenter)

        self.refresh_plots()
        QMessageBox.information(self, "Success", f"Dynamic hopping & Voronoi analysis completed with {total_hops} hops!")

    def refresh_plots(self):
        if not self.plot_data: return
        res = self.plot_data
        mode_idx = self.cb_plot_view.currentIndex()
        self.fig.clf()

        t = res['time_ps']
        hops = res['hop_events']

        if mode_idx == 0:
            # 1. 累计跳跃阶梯图 + 驻留时间分布
            ax_top = self.fig.add_subplot(211)
            ax_bot = self.fig.add_subplot(212)

            if hops:
                hop_times = [h[0] for h in hops]
                ax_top.step(hop_times, np.arange(1, len(hops) + 1), where='post', color='#0284c7', lw=2.0, label='Cumulative Hops')
                ax_top.set_title("Cumulative Ion Hopping Events Timeline")
                ax_top.set_xlabel("Simulation Time (ps)")
                ax_top.set_ylabel("Hop Count")
                ax_top.grid(True, linestyle='--', alpha=0.5)
                ax_top.legend(loc='upper left')

            if res['residence_times']:
                ax_bot.hist(res['residence_times'], bins=20, color='#8b5cf6', edgecolor='black', alpha=0.7, density=True)
                ax_bot.set_title("Ion Residence Time Distribution P(τ)")
                ax_bot.set_xlabel("Residence Time τ (ps)")
                ax_bot.set_ylabel("Probability Density")
                ax_bot.grid(True, linestyle='--', alpha=0.5)

        elif mode_idx == 1:
            # 2. 动态 Voronoi 通道喉道半径演化 R_bottle(t)
            ax = self.fig.add_subplot(111)
            r_bottle = res['bottleneck_radius_t']
            valid_mask = r_bottle > 0
            
            if np.any(valid_mask):
                ax.plot(t[valid_mask], r_bottle[valid_mask], color='#10b981', lw=1.8, label=r'Bottleneck Radius $R_{\mathrm{bottle}}(t)$')
                r_mean = np.mean(r_bottle[valid_mask])
                ax.axhline(r_mean, color='gray', ls='--', lw=1.2, label=f'Mean Opening: {r_mean:.3f} Å')
                
                # 叠加跳跃时刻垂直标记
                for h in hops:
                    ax.axvline(h[0], color='#e11d48', alpha=0.35, lw=0.8)

            ax.set_title(rf"Dynamic Voronoi Bottleneck Throat Breathing [{res['targetElem']}]")
            ax.set_xlabel("Time (ps)")
            ax.set_ylabel(r"Bottleneck Radius $R_{\mathrm{bottle}}$ ($\mathrm{\AA}$)")
            ax.grid(True, linestyle='--', alpha=0.5)
            ax.legend(loc='upper right')

        else:
            # 3. 动态 Voronoi 拓扑指数种群寿命演化
            ax = self.fig.add_subplot(111)
            timeline = res['vor_index_timeline']
            colors = ['#0284c7', '#8b5cf6', '#e11d48', '#ca8a04', '#10b981']

            c_i = 0
            for idx_s, counts_t in list(timeline.items())[:5]:
                if np.sum(counts_t) > 0:
                    ax.plot(t, counts_t, label=idx_s, color=colors[c_i % len(colors)], lw=1.8)
                    c_i += 1

            ax.set_title(rf"Dynamic Voronoi Topological Population Lifetimes [{res['targetElem']}]")
            ax.set_xlabel("Time (ps)")
            ax.set_ylabel("Site Population Count")
            ax.grid(True, linestyle='--', alpha=0.5)
            ax.legend(loc='upper right')

        self.fig.tight_layout()
        self.canvas.draw()

    def export_data(self):
        if not self.plot_data: return
        fname, _ = QFileDialog.getSaveFileName(self, "Save Hop & Voronoi Report", "Ion_Hopping_Voronoi_Report.txt", "*.txt")
        if fname:
            with open(fname, 'w', encoding='utf-8') as f:
                res = self.plot_data
                f.write("=== Dynamic Ion Hopping, Residence & Voronoi Bottleneck Report ===\n")
                f.write(self.lbl_metrics.text() + "\n\n")
                
                f.write("--- Section 1: Ion Hopping Event Log ---\n")
                f.write(f"{'Time(ps)':<12}\t{'Ion_ID':<8}\t{'From_Site':<15}\t{'To_Site':<15}\t{'Jump_Dist(A)':<12}\n")
                for t, ion, fs, ts, jd in res['hop_events']:
                    f.write(f"{t:<12.4f}\t{ion:<8}\t{fs:<15}\t{ts:<15}\t{jd:<12.4f}\n")

                f.write("\n--- Section 2: Time-Resolved Bottleneck Breathing ---\n")
                f.write("Time(ps)\tBottleneck_Radius(A)\n")
                for t_val, r_val in zip(res['time_ps'], res['bottleneck_radius_t']):
                    f.write(f"{t_val:.4f}\t{r_val:.5f}\n")

            QMessageBox.information(self, "Success", "Hopping and Voronoi report exported successfully!")