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

from HopTracktools.utils import HopTrackParser
from HopTracktools.worker import DynamicHopVoronoiWorker

class HopTrackMainWidget(QWidget):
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

        self.btn_run = QPushButton("⚡ Execute Hop & Voronoi Tracking")
        self.btn_run.setObjectName("btnPrimary")
        self.btn_run.setFixedHeight(40)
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

        def _safe_legend(ax, loc='upper right', fontsize=8.5):
            """仅在轴内存在有效 label 图元时才添加图例，防止警告"""
            handles, labels = ax.get_legend_handles_labels()
            valid = [l for l in labels if l and not l.startswith('_')]
            if valid:
                ax.legend(loc=loc, fontsize=fontsize)

        if mode_idx == 0:
            ax_top = self.fig.add_subplot(211)
            ax_bot = self.fig.add_subplot(212)

            if hops:
                hop_times = [h[0] for h in hops]
                ax_top.step(hop_times, np.arange(1, len(hops) + 1), where='post', color='#0284c7', lw=2.0, label='Cumulative Hops')
                ax_top.set_title("Cumulative Ion Hopping Events Timeline")
                ax_top.set_xlabel("Simulation Time (ps)")
                ax_top.set_ylabel("Hop Count")
                ax_top.grid(True, linestyle='--', alpha=0.5)
                _safe_legend(ax_top, loc='upper left', fontsize=8.5)
            else:
                ax_top.text(0.5, 0.5, "No Hopping Events Detected", ha='center', va='center', transform=ax_top.transAxes, color='gray')
                ax_top.set_title("Cumulative Ion Hopping Events Timeline")

            if res['residence_times']:
                r_times = np.array(res['residence_times'])
                counts, edges, _ = ax_bot.hist(r_times, bins=20, color='#8b5cf6', edgecolor='black', alpha=0.7, density=True, label='Observed')
                
                # 拟合泊松单指数跃迁曲线 P(τ) = Γ * exp(-Γ * τ)
                mean_t = np.mean(r_times)
                if mean_t > 1e-4:
                    gamma = 1.0 / mean_t
                    x_fit = np.linspace(0, np.max(r_times), 100)
                    y_fit = gamma * np.exp(-gamma * x_fit)
                    ax_bot.plot(x_fit, y_fit, color='#e11d48', lw=2.0, ls='--', label=rf'Poisson Fit (\(\Gamma = {gamma:.3f}\ \mathrm{{ps}}^{{-1}}\))')
                
                ax_bot.set_title("Ion Residence Time Distribution P(τ)")
                ax_bot.set_xlabel("Residence Time τ (ps)")
                ax_bot.set_ylabel("Probability Density")
                ax_bot.grid(True, linestyle='--', alpha=0.5)
                _safe_legend(ax_bot, loc='upper right', fontsize=8.5)
            else:
                ax_bot.text(0.5, 0.5, "No Residence Time Data Available", ha='center', va='center', transform=ax_bot.transAxes, color='gray')
                ax_bot.set_title("Ion Residence Time Distribution P(τ)")

        elif mode_idx == 1:
            ax = self.fig.add_subplot(111)
            r_bottle = res['bottleneck_radius_t']
            valid_mask = r_bottle > 0
            
            if np.any(valid_mask):
                ax.plot(t[valid_mask], r_bottle[valid_mask], color='#10b981', lw=1.8, label=r'Bottleneck Radius \(R_{\mathrm{bottle}}(t)\)')
                r_mean = np.mean(r_bottle[valid_mask])
                ax.axhline(r_mean, color='gray', ls='--', lw=1.2, label=f'Mean Opening: {r_mean:.3f} Å')
                
                # 叠加瞬时跃迁事件门控竖线
                for idx, h in enumerate(hops):
                    lbl = "Hopping Event" if idx == 0 else "_nolegend_"
                    ax.axvline(h[0], color='#e11d48', alpha=0.45, lw=1.0, ls=':', label=lbl)

            ax.set_title(rf"Dynamic Voronoi Bottleneck Throat Breathing [{res['targetElem']}]")
            ax.set_xlabel("Time (ps)")
            ax.set_ylabel(r"Bottleneck Radius \(R_{\mathrm{bottle}}\) (\(\mathrm{\AA}\))")
            ax.grid(True, linestyle='--', alpha=0.5)
            _safe_legend(ax, loc='upper right', fontsize=8.5)

        else:
            ax = self.fig.add_subplot(111)
            timeline = res['vor_index_timeline']
            colors = ['#0284c7', '#8b5cf6', '#e11d48', '#ca8a04', '#10b981']

            c_i = 0
            has_plotted = False
            for idx_s, counts_t in list(timeline.items())[:5]:
                if np.sum(counts_t) > 0:
                    ax.plot(t, counts_t, label=idx_s, color=colors[c_i % len(colors)], lw=1.8)
                    c_i += 1
                    has_plotted = True

            ax.set_title(rf"Dynamic Voronoi Topological Population Lifetimes [{res['targetElem']}]")
            ax.set_xlabel("Time (ps)")
            ax.set_ylabel("Site Population Count")
            ax.grid(True, linestyle='--', alpha=0.5)
            if has_plotted:
                _safe_legend(ax, loc='upper right', fontsize=8.5)
            else:
                ax.text(0.5, 0.5, "No Voronoi index population data detected", ha='center', va='center', transform=ax.transAxes, color='gray')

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