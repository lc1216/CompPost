import os
import numpy as np
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QPushButton, 
                             QLabel, QFileDialog, QMessageBox, QGroupBox, 
                             QComboBox, QDoubleSpinBox, QSpinBox, 
                             QTableWidget, QTableWidgetItem, QHeaderView, QSplitter)
from PyQt6.QtCore import Qt
import matplotlib
matplotlib.use('qtagg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from matplotlib.ticker import ScalarFormatter

from HopTracktools.utils import HopTrackParser
from HopTracktools.worker import DynamicHopVoronoiWorker
from comppost_core.pbc import COM_DRIFT_MODES, format_ambiguity_warning

class HopTrackMainWidget(QWidget):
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
        """控件/窗口关闭时优雅终止仍在运行的后台 Voronoi 线程，防止悬挂线程崩溃。"""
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
        layout_left.setSpacing(8)
        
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

        lay_p.addWidget(QLabel("COM Drift Fix:"), 4, 0)
        self.cb_com = QComboBox()
        self.cb_com.addItems(COM_DRIFT_MODES)
        self.cb_com.setCurrentText('None')
        self.cb_com.setToolTip(
            "Subtract COM translation drift before site/hop analysis. "
            "'Fix Framework Drift' removes non-target (framework) COM motion; "
            "'Fix All Atoms Drift' removes the COM of all atoms.")
        lay_p.addWidget(self.cb_com, 4, 1)

        self.btn_run = QPushButton("⚡ Execute Hop & Voronoi Tracking")
        self.btn_run.setObjectName("btnPrimary")
        self.btn_run.setFixedHeight(40)
        self.btn_run.clicked.connect(self.run_hop_analysis)
        lay_p.addWidget(self.btn_run, 5, 0, 1, 2)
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
        self.lbl_metrics.setStyleSheet("font-family: 'Consolas', monospace; font-weight: bold; color: #4da6ff; font-size: 11px;")
        lay_m.addWidget(self.lbl_metrics)
        layout_left.addWidget(gb_metrics)
        layout_left.addStretch()

        self.btn_export = QPushButton("💾 Export Transition & Voronoi Report")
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
            "1. Cumulative Hop Timeline & Residence Distribution",
            "2. Dynamic Voronoi Throat Radius R_bottle(t) Evolution",
            "3. Dynamic Voronoi Index Population Lifetimes",
            "4. Site Kinetics & Waiting-Time Survival"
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
        splitter.setSizes([480, 280])

        layout_right.addWidget(splitter)
        main_layout.addWidget(panel_left)
        main_layout.addWidget(panel_right, 1)

    def load_xyz(self):
        fname, _ = QFileDialog.getOpenFileName(self, "Select XYZ", "", "XYZ Files (*.xyz);;All Files (*)")
        if not fname: return
        with open(fname, 'r', encoding='utf-8') as f: lines = [l.strip('\n') for l in f.readlines() if l.strip()]
        headers, steps = HopTrackParser.parseXYZSteps(lines)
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
        steps, data = HopTrackParser.parseOUTSteps(lines) if fname.endswith('.out') else HopTrackParser.parseCELLSteps(lines)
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
            'dt_fs': self.spin_dt.value(),
            'comMode': self.cb_com.currentText()
        }

        self.btn_run.setEnabled(False)
        self.worker = DynamicHopVoronoiWorker(params)
        self.worker.setParent(self)  # 让 worker 随本控件一起管理，避免悬空线程对象
        self.worker.error.connect(lambda e: self._on_worker_error(e))
        self.worker.result.connect(self._on_analysis_finished)
        self.worker.start()

    def _on_worker_error(self, err):
        self.btn_run.setEnabled(True)
        QMessageBox.critical(self, "Error", err)

    def _on_analysis_finished(self, res):
        self.btn_run.setEnabled(True)
        self.plot_data = res
        unwrap_warning = format_ambiguity_warning(res.get('unwrap_diagnostics'))
        if unwrap_warning:
            QMessageBox.warning(self, "PBC Warning", unwrap_warning)

        # 🌟 关键修复：确保所有记录在表格和时序中严格按跃迁发生时间排序
        hop_events = sorted(res['hop_events'], key=lambda x: x[0])
        self.plot_data['hop_events'] = hop_events

        res_times = res['residence_times']
        total_hops = len(hop_events)
        mean_res = np.mean(res_times) if res_times else 0.0
        jump_freq = (1.0 / mean_res) if mean_res > 1e-6 else 0.0
        mean_bottle = np.mean(res['bottleneck_radius_t'][res['bottleneck_radius_t'] > 0]) if np.any(res['bottleneck_radius_t'] > 0) else 0.0
        median_res = res.get('residence_median', 0.0)
        weibull_beta = res.get('residence_weibull_beta', 1.0)

        self.lbl_metrics.setText(
            f"Total Hops       : {total_hops} events\n"
            f"Mean Res. Time τ : {mean_res:.3f} ps\n"
            f"Median Res. τ    : {median_res:.3f} ps\n"
            f"Weibull β        : {weibull_beta:.3f}\n"
            f"Reversal Hops    : {res.get('hop_reversals', 0)}\n"
            f"Coincident Pairs : {res.get('coincident_hop_pairs', 0)}\n"
            f"Multi-ion Clusters: {res.get('multi_hop_cluster_count', 0)}\n"
            f"Site Assigned    : {res.get('site_assignment_fraction', 1.0) * 100.0:.1f} %\n"
            f"Site Confidence  : {res.get('mean_site_confidence', 0.0):.3f}\n"
            f"Jump Freq. Γ     : {jump_freq:.3f} THz\n"
            f"Mean Bottleneck  : {mean_bottle:.3f} Å\n"
            f"Bottleneck@Hops  : {res.get('mean_bottleneck_at_hops', 0.0):.3f} Å\n"
            f"Active Network   : {res['N_tgt']} sites\n"
            f"COM Drift Fix    : {res.get('metadata', {}).get('com_mode', 'None')}"
        )

        self.table_hops.setRowCount(len(hop_events))
        for r, (t_val, ion, fs, ts, jd) in enumerate(hop_events):
            self.table_hops.setItem(r, 0, QTableWidgetItem(f"{t_val:.3f}"))
            self.table_hops.setItem(r, 1, QTableWidgetItem(str(ion)))
            self.table_hops.setItem(r, 2, QTableWidgetItem(str(fs)))
            self.table_hops.setItem(r, 3, QTableWidgetItem(str(ts)))
            self.table_hops.setItem(r, 4, QTableWidgetItem(f"{jd:.3f}"))
            for c in range(5):
                self.table_hops.item(r, c).setTextAlignment(Qt.AlignmentFlag.AlignCenter)

        self.refresh_plots()
        QMessageBox.information(self, "Success", f"Dynamic hopping & Voronoi analysis completed with {total_hops} hops!")

    def refresh_plots(self):
        if not self.plot_data: return
        res = self.plot_data
        mode_idx = self.cb_plot_view.currentIndex()
        self.fig.clf()

        t = res['time_ps']
        hops = res['hop_events']
        total_sim_time = t[-1] if len(t) > 0 else 10.0

        def _safe_legend(ax, loc='upper right', fontsize=8.5):
            handles, labels = ax.get_legend_handles_labels()
            valid = [l for l in labels if l and not l.startswith('_')]
            if valid:
                ax.legend(loc=loc, fontsize=fontsize)

        if mode_idx == 0:
            ax_top = self.fig.add_subplot(211)
            ax_bot = self.fig.add_subplot(212)

            # 🌟 修复 1：单调递增的累积跳跃阶梯图（杜绝 S 型回路折线）
            if hops:
                hop_times = np.sort(np.array([h[0] for h in hops]))
                t_timeline = np.concatenate([[0.0], hop_times, [total_sim_time]])
                cum_counts = np.concatenate([[0], np.arange(1, len(hop_times) + 1), [len(hop_times)]])
                
                ax_top.step(t_timeline, cum_counts, where='post', color='#0284c7', lw=2.0, label='Cumulative Hops')
                ax_top.set_xlim(0, total_sim_time)
                ax_top.set_ylim(0, len(hop_times) + 0.8)
                ax_top.set_title("Cumulative Ion Hopping Events Timeline", fontsize=11, fontweight='bold')
                ax_top.set_xlabel("Simulation Time (ps)", fontsize=9.5)
                ax_top.set_ylabel("Hop Count", fontsize=9.5)
                ax_top.grid(True, linestyle='--', alpha=0.5)
                _safe_legend(ax_top, loc='upper left', fontsize=8.5)
            else:
                ax_top.text(0.5, 0.5, "No Hopping Events Detected", ha='center', va='center', transform=ax_top.transAxes, color='gray')
                ax_top.set_title("Cumulative Ion Hopping Events Timeline", fontsize=11, fontweight='bold')

            # 🌟 修复 2：泊松驻留时间分布（纯净 Unicode 标签）
            if res['residence_times']:
                r_times = np.array(res['residence_times'])
                counts, edges, _ = ax_bot.hist(r_times, bins=15, color='#8b5cf6', edgecolor='black', alpha=0.7, density=True, label='Observed')
                
                mean_t = np.mean(r_times)
                if mean_t > 1e-4:
                    gamma = 1.0 / mean_t
                    x_fit = np.linspace(0, max(np.max(r_times) * 1.1, 1.0), 100)
                    y_fit = gamma * np.exp(-gamma * x_fit)
                    ax_bot.plot(x_fit, y_fit, color='#e11d48', lw=2.0, ls='--', label=f"Poisson Fit (Γ = {gamma:.3f} ps⁻¹)")
                
                ax_bot.set_title("Ion Residence Time Distribution P(τ)", fontsize=11, fontweight='bold')
                ax_bot.set_xlabel("Residence Time τ (ps)", fontsize=9.5)
                ax_bot.set_ylabel("Probability Density", fontsize=9.5)
                ax_bot.grid(True, linestyle='--', alpha=0.5)
                _safe_legend(ax_bot, loc='upper right', fontsize=8.5)
            else:
                ax_bot.text(0.5, 0.5, "No Residence Time Data Available", ha='center', va='center', transform=ax_bot.transAxes, color='gray')
                ax_bot.set_title("Ion Residence Time Distribution P(τ)", fontsize=11, fontweight='bold')

        elif mode_idx == 1:
            ax = self.fig.add_subplot(111)
            r_bottle = res['bottleneck_radius_t']
            valid_mask = r_bottle > 0
            
            # 🌟 修复 3：通道喉道半径演化图（纯净 Unicode 标签 + 彻底消除 Y 轴科学计数法偏移）
            if np.any(valid_mask):
                ax.plot(t[valid_mask], r_bottle[valid_mask], color='#10b981', lw=1.8, label="Bottleneck Radius R_bottle(t)")
                r_mean = np.mean(r_bottle[valid_mask])
                ax.axhline(r_mean, color='#0284c7', ls='--', lw=1.4, label=f"Mean Opening: {r_mean:.3f} Å")
                
                # 标注跳跃时刻的垂直辅助虚线
                for idx, h in enumerate(hops):
                    lbl = "Hopping Event" if idx == 0 else "_nolegend_"
                    ax.axvline(h[0], color='#f43f5e', alpha=0.5, lw=1.2, ls=':', label=lbl)
                site_bottle = np.asarray(res.get('bottleneck_site_t', []), dtype=float)
                if site_bottle.ndim == 2 and site_bottle.size:
                    site_bottle = site_bottle.copy()
                    site_bottle[site_bottle <= 0] = np.nan
                    if np.any(np.isfinite(site_bottle)):
                        lo = np.nanmin(site_bottle, axis=0)
                        hi = np.nanmax(site_bottle, axis=0)
                        valid_range = np.isfinite(lo) & np.isfinite(hi)
                        if np.any(valid_range):
                            ax.fill_between(
                                t[valid_range], lo[valid_range], hi[valid_range],
                                color='#10b981', alpha=0.15, label='Per-site range')

            ax.set_title(f"Dynamic Voronoi Bottleneck Throat Breathing [{res['targetElem']}]", fontsize=11, fontweight='bold')
            ax.set_xlabel("Time (ps)", fontsize=9.5)
            ax.set_ylabel("Bottleneck Radius R_bottle (Å)", fontsize=9.5)
            
            # 显式关闭微小浮点偏移
            ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
            ax.xaxis.set_major_formatter(ScalarFormatter(useOffset=False))
            
            ax.grid(True, linestyle='--', alpha=0.5)
            _safe_legend(ax, loc='upper right', fontsize=8.5)

        elif mode_idx == 2:
            ax = self.fig.add_subplot(111)
            timeline = res['vor_index_timeline']
            colors = ['#0284c7', '#8b5cf6', '#e11d48', '#ca8a04', '#10b981']

            c_i = 0
            has_plotted = False
            for idx_s, counts_t in list(timeline.items())[:6]:
                if np.sum(counts_t) > 0:
                    ax.plot(t, counts_t, label=idx_s, color=colors[c_i % len(colors)], lw=1.8)
                    c_i += 1
                    has_plotted = True

            ax.set_title(f"Dynamic Voronoi Topological Population Lifetimes [{res['targetElem']}]", fontsize=11, fontweight='bold')
            ax.set_xlabel("Time (ps)", fontsize=9.5)
            ax.set_ylabel("Site Population Count", fontsize=9.5)
            
            ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
            ax.xaxis.set_major_formatter(ScalarFormatter(useOffset=False))
            
            ax.grid(True, linestyle='--', alpha=0.5)
            if has_plotted:
                _safe_legend(ax, loc='upper right', fontsize=8.5)
            else:
                ax.text(0.5, 0.5, "No Voronoi index population data detected", ha='center', va='center', transform=ax.transAxes, color='gray')

        else:
            ax_top = self.fig.add_subplot(211)
            ax_bot = self.fig.add_subplot(212)

            s_t = res.get('residence_survival_t', np.zeros(0))
            s_val = res.get('residence_survival', np.zeros(0))
            if len(s_t):
                ax_top.step(s_t, s_val, where='post', color='#0284c7',
                            lw=2.0, label='Survival S(t)')
                mean_t = float(np.mean(res['residence_times']))
                if mean_t > 1e-4:
                    x_fit = np.linspace(0.0, max(float(s_t[-1]) * 1.1, 1e-3), 120)
                    tau_w = res.get('residence_weibull_tau', mean_t)
                    beta_w = res.get('residence_weibull_beta', 1.0)
                    if tau_w > 1e-8 and beta_w > 0:
                        ax_top.plot(
                            x_fit, np.exp(-np.power(x_fit / tau_w, beta_w)),
                            color='#e11d48', ls='--', lw=1.8,
                            label=f'Weibull (tau={tau_w:.3f} ps, beta={beta_w:.2f})')
                    ax_top.plot(x_fit, np.exp(-x_fit / mean_t), color='#ca8a04',
                                ls=':', lw=1.5,
                                label=f'Exponential (mean={mean_t:.3f} ps)')
                ax_top.set_title("Waiting-Time Survival S(t)", fontsize=11, fontweight='bold')
                ax_top.set_xlabel("Residence Time τ (ps)", fontsize=9.5)
                ax_top.set_ylabel("S(t)", fontsize=9.5)
                ax_top.grid(True, linestyle='--', alpha=0.5)
                _safe_legend(ax_top, loc='upper right', fontsize=8.5)
            else:
                ax_top.text(0.5, 0.5, "No Residence Time Data Available",
                            ha='center', va='center', transform=ax_top.transAxes,
                            color='gray')
                ax_top.set_title("Waiting-Time Survival S(t)", fontsize=11, fontweight='bold')

            occ = res.get('site_occupancy', np.zeros(0))
            if len(occ):
                x_site = np.arange(1, len(occ) + 1)
                ax_bot.bar(x_site, occ * 100.0, color='#8b5cf6', alpha=0.8,
                           edgecolor='black', label='Site occupancy')
                ax_bot.set_xticks(x_site)
                ax_bot.set_xticklabels([str(x) for x in x_site], fontsize=8)
                ax_bot.set_title("Per-Site Occupancy Fraction", fontsize=11, fontweight='bold')
                ax_bot.set_xlabel("Site ID", fontsize=9.5)
                ax_bot.set_ylabel("Occupancy (%)", fontsize=9.5)
                ax_bot.grid(True, linestyle='--', alpha=0.5, axis='y')
                _safe_legend(ax_bot, loc='upper right', fontsize=8.5)
            else:
                ax_bot.text(0.5, 0.5, "No Site Assignment Data Available",
                            ha='center', va='center', transform=ax_bot.transAxes,
                            color='gray')
                ax_bot.set_title("Per-Site Occupancy Fraction", fontsize=11, fontweight='bold')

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
                for t_val, ion, fs, ts, jd in res['hop_events']:
                    f.write(f"{t_val:<12.4f}\t{ion:<8}\t{fs:<15}\t{ts:<15}\t{jd:<12.4f}\n")

                f.write("\n--- Section 2: Time-Resolved Bottleneck Breathing ---\n")
                f.write("Time(ps)\tBottleneck_Radius(A)\n")
                for t_val, r_val in zip(res['time_ps'], res['bottleneck_radius_t']):
                    f.write(f"{t_val:.4f}\t{r_val:.5f}\n")

                f.write("\n--- Section 3: Waiting-Time Survival ---\n")
                f.write("Residence_Time(ps)\tS(t)\n")
                for t_s, s_s in zip(res.get('residence_survival_t', []),
                                    res.get('residence_survival', [])):
                    f.write(f"{t_s:.6f}\t{s_s:.6f}\n")

                f.write("\n--- Section 4: Site Kinetics ---\n")
                f.write("Site\tOccupancy\tMean_Residence(ps)\tArrivals\tDepartures\n")
                for j, label in enumerate(res.get('site_labels', [])):
                    f.write(
                        f"{label}\t{res['site_occupancy'][j]:.6f}\t"
                        f"{res['site_mean_residence'][j]:.6f}\t"
                        f"{int(res['site_arrivals'][j])}\t{int(res['site_departures'][j])}\n")

                f.write("\n--- Section 5: Directed Site Transition Matrix ---\n")
                matrix = res.get('site_transition_matrix')
                if matrix is not None:
                    f.write("From\\To\t" + "\t".join(
                        res.get('site_labels', [str(i + 1) for i in range(matrix.shape[0])])) + "\n")
                    for i, row in enumerate(matrix):
                        f.write(res.get('site_labels', [str(k + 1) for k in range(matrix.shape[0])])[i]
                                + "\t" + "\t".join(str(int(x)) for x in row) + "\n")

                f.write("\n--- Section 6: Hop Vectors (Cartesian, A) ---\n")
                f.write("Event\tTime(ps)\tIon_ID\tFrom_Site\tTo_Site\tvx\tvy\tvz\n")
                vectors = res.get('hop_vectors', [])
                for idx, ((t_val, ion, fs, ts, jd), vec) in enumerate(
                        zip(res.get('hop_events', []), vectors)):
                    f.write(f"{idx+1}\t{t_val:.6f}\t{ion}\t{fs}\t{ts}\t"
                            f"{vec[0]:.6f}\t{vec[1]:.6f}\t{vec[2]:.6f}\n")

                labels = res.get('site_labels', [])
                prob = res.get('site_transition_prob')
                if prob is not None and len(labels):
                    f.write("\n--- Section 7: Site Transition Probability Matrix ---\n")
                    f.write("From\\To\t" + "\t".join(labels) + "\n")
                    for i, row in enumerate(prob):
                        f.write(labels[i] + "\t" + "\t".join(f"{x:.6f}" for x in row) + "\n")
                    f.write("\nStationary_Probability\n")
                    for lab, val in zip(labels, res.get('site_stationary', [])):
                        f.write(f"{lab}\t{val:.6f}\n")
                    mfpt = res.get('site_mfpt_hops')
                    if mfpt is not None:
                        f.write("\nMean First Passage Time (hops)\n")
                        f.write("From\\To\t" + "\t".join(labels) + "\n")
                        for i, row in enumerate(mfpt):
                            f.write(labels[i] + "\t" + "\t".join(
                                ("nan" if not np.isfinite(x) else f"{x:.4f}") for x in row) + "\n")

                f.write("\n--- Section 8: Hop Temporal Clusters ---\n")
                f.write(f"Coincident window(ps)\t{res.get('coincident_window_ps', 0.0):.6f}\n")
                f.write(f"Multi-ion hop clusters\t{res.get('multi_hop_cluster_count', 0)}\n")
                f.write(f"Max cluster size\t{res.get('max_hop_cluster_size', 0)}\n")
                f.write(f"Fraction of hops in multi-hop clusters\t"
                        f"{res.get('hop_fraction_in_multi_clusters', 0.0):.6f}\n")
                sizes = res.get('hop_cluster_sizes', [])
                f.write("Cluster_Sizes\t" + "\t".join(str(int(x)) for x in sizes) + "\n")

                f.write("\n--- Section 9: Hop-Event Bottleneck Radii ---\n")
                f.write("Hop_Index\tBottleneck_Radius(A)\n")
                for idx, r_val in enumerate(res.get('hop_bottleneck_radii', [])):
                    f.write(f"{idx+1}\t{r_val:.6f}\n")

            QMessageBox.information(self, "Success", "Hopping and Voronoi report exported successfully!")
