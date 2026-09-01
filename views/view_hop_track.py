import os
import numpy as np
from collections import defaultdict
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QPushButton, 
                             QLabel, QFileDialog, QMessageBox, QGroupBox, 
                             QComboBox, QLineEdit, QDoubleSpinBox, QSpinBox, 
                             QTableWidget, QTableWidgetItem, QHeaderView, QSplitter)
from PyQt6.QtCore import Qt
import matplotlib
matplotlib.use('qtagg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

from core_utils import CV_Utils

class Mod9_HopTrack(QWidget):
    """
    Module 7: Ion Hopping, Residence Time & Site Network Analyzer
    """
    def __init__(self, tab_left: QWidget, tab_right: QWidget):
        super().__init__()
        self.raw_xyz = []
        self.xyz_headers = []
        self.xyz_steps = []
        self.cell_data = []
        self.cell_steps = []
        self.hop_events = []
        self.residence_times = []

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

        gb_param = QGroupBox("2. Hopping Tracker Setup")
        lay_p = QGridLayout(gb_param)
        lay_p.addWidget(QLabel("Mobile Ion:"), 0, 0)
        self.cb_elem = QComboBox(); self.cb_elem.addItem("- Wait -")
        lay_p.addWidget(self.cb_elem, 0, 1)

        lay_p.addWidget(QLabel("Site Cluster Radius R_site (Å):"), 1, 0)
        self.spin_rsite = QDoubleSpinBox()
        self.spin_rsite.setRange(0.5, 5.0); self.spin_rsite.setValue(1.4); self.spin_rsite.setDecimals(2)
        lay_p.addWidget(self.spin_rsite, 1, 1)

        lay_p.addWidget(QLabel("Persistence Filter (frames):"), 2, 0)
        self.spin_persist = QSpinBox()
        self.spin_persist.setRange(1, 50); self.spin_persist.setValue(3)
        lay_p.addWidget(self.spin_persist, 2, 1)

        lay_p.addWidget(QLabel("Time Step dt (fs):"), 3, 0)
        self.spin_dt = QDoubleSpinBox()
        self.spin_dt.setRange(0.01, 99999.0); self.spin_dt.setValue(1.0)
        lay_p.addWidget(self.spin_dt, 3, 1)

        self.btn_run = QPushButton("⚡ Execute Hop Network Analysis")
        self.btn_run.setObjectName("btnPrimary")
        self.btn_run.setFixedHeight(45)
        self.btn_run.clicked.connect(self.run_hop_analysis)
        lay_p.addWidget(self.btn_run, 4, 0, 1, 2)
        gb_param.setLayout(lay_p)
        layout_left.addWidget(gb_param)

        gb_metrics = QGroupBox("3. Hopping Kinetic Metrics")
        lay_m = QVBoxLayout(gb_metrics)
        self.lbl_metrics = QLabel(
            "Total Hops       : -\n"
            "Mean Res. Time τ : -\n"
            "Jump Freq. Γ     : -\n"
            "Active Sites     : -"
        )
        self.lbl_metrics.setStyleSheet("font-family: 'Consolas', monospace; font-weight: bold; color: #4da6ff;")
        lay_m.addWidget(self.lbl_metrics)
        layout_left.addWidget(gb_metrics)
        layout_left.addStretch()

        self.btn_export = QPushButton("💾 Export Transition Matrix & Log")
        self.btn_export.setObjectName("btnSuccess")
        self.btn_export.clicked.connect(self.export_data)
        layout_left.addWidget(self.btn_export)

        # ================= 右侧图表与表格面板 =================
        layout_right = QVBoxLayout(tab_right)
        splitter = QSplitter(Qt.Orientation.Vertical)

        # 上半部分：跃迁事件时序直方图与驻留时间分布
        w_plot = QWidget()
        lay_plot = QVBoxLayout(w_plot)
        lay_plot.setContentsMargins(0, 0, 0, 0)
        
        self.fig = Figure(figsize=(7, 6), dpi=100)
        self.canvas = FigureCanvas(self.fig)
        self.toolbar = NavigationToolbar(self.canvas, w_plot)
        lay_plot.addWidget(self.toolbar)
        lay_plot.addWidget(self.canvas)
        
        self.ax_top = self.fig.add_subplot(211)
        self.ax_bot = self.fig.add_subplot(212)
        self.fig.tight_layout()
        splitter.addWidget(w_plot)

        # 下半部分：跃迁事件流水明细表
        self.table_hops = QTableWidget(0, 5)
        self.table_hops.setHorizontalHeaderLabels(["Time (ps)", "Ion Index", "From Site", "To Site", "Jump Dist (Å)"])
        self.table_hops.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table_hops.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        splitter.addWidget(self.table_hops)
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
            self.cb_elem.clear(); self.cb_elem.addItems(unique_syms)
            self.lbl_xyz.setText(f"{os.path.basename(fname)} ({len(steps)} frames)")

    def load_cell(self):
        fname, _ = QFileDialog.getOpenFileName(self, "Select CELL", "", "Lattice Files (*.cell *.out);;All Files (*)")
        if not fname: return
        with open(fname, 'r', encoding='utf-8') as f: lines = [l.strip('\n') for l in f.readlines() if l.strip()]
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

        target_elem = self.cb_elem.currentText()
        r_site = self.spin_rsite.value()
        persist_window = self.spin_persist.value()
        dt_ps = self.spin_dt.value() / 1000.0

        hLine1 = self.xyz_headers[idxXYZ[0]] - 1
        N_total = int(self.raw_xyz[hLine1 - 1].strip())
        target_indices = [i for i in range(N_total) if self.raw_xyz[hLine1 + 1 + i].split()[0] == target_elem]

        if not target_indices:
            QMessageBox.warning(self, "Warning", f"No atoms found for {target_elem}.")
            return

        numFrames = len(common_steps)
        N_tgt = len(target_indices)
        coords_all = np.zeros((numFrames, N_tgt, 3))

        # 提取目标原子折叠分数坐标并还原晶格
        for f in range(numFrames):
            L = self.cell_data[idxCELL[f]]
            hLine = self.xyz_headers[idxXYZ[f]] - 1
            for i_idx, g_idx in enumerate(target_indices):
                pts = self.raw_xyz[hLine + 1 + g_idx].split()
                coords_all[f, i_idx, :] = [float(pts[1]), float(pts[2]), float(pts[3])]

        # 1. 自动聚类稳态格位网络 (稳态格位聚类 Site Clustering)
        base_coords = coords_all[0]  # 以初始构型作为格点基底
        base_L = self.cell_data[idxCELL[0]]
        inv_base_L = np.linalg.inv(base_L)

        # 2. 追踪每个原子在每一帧的格位归属 (Site Occupancy Assignment)
        site_assignments = np.zeros((numFrames, N_tgt), dtype=int)

        for f in range(numFrames):
            curr_c = coords_all[f]
            for i in range(N_tgt):
                diff = curr_c[i] - base_coords
                diff_frac = (diff @ inv_base_L)
                diff_frac -= np.round(diff_frac)
                dist = np.linalg.norm(diff_frac @ base_L, axis=1)
                min_idx = np.argmin(dist)
                site_assignments[f, i] = min_idx if dist[min_idx] <= r_site else -1

        # 3. 持久性滤波去噪并记录有效跃迁事件 (Hop Event Logging with Persistence Filter)
        self.hop_events = []
        self.residence_times = []

        for i in range(N_tgt):
            curr_site = site_assignments[0, i]
            res_duration = 0
            for f in range(1, numFrames):
                assigned = site_assignments[f, i]
                if assigned != -1 and assigned != curr_site:
                    # 检查未来是否能稳定停留
                    future = site_assignments[f: min(f + persist_window, numFrames), i]
                    if np.all(future == assigned):
                        # 记录有效跃迁
                        p_from = base_coords[curr_site] if curr_site != -1 else coords_all[f-1, i]
                        p_to = base_coords[assigned]
                        d_vec = (p_to - p_from) @ inv_base_L
                        d_vec -= np.round(d_vec)
                        jump_d = np.linalg.norm(d_vec @ base_L)
                        
                        time_ps = f * dt_ps
                        self.hop_events.append((time_ps, i + 1, f"Site #{curr_site+1}", f"Site #{assigned+1}", jump_d))
                        self.residence_times.append(res_duration * dt_ps)
                        curr_site = assigned
                        res_duration = 1
                    else:
                        res_duration += 1
                else:
                    res_duration += 1

        # 4. 刷新明细表格
        self.table_hops.setRowCount(len(self.hop_events))
        for r, (t, ion, f_s, t_s, jd) in enumerate(self.hop_events):
            self.table_hops.setItem(r, 0, QTableWidgetItem(f"{t:.3f}"))
            self.table_hops.setItem(r, 1, QTableWidgetItem(str(ion)))
            self.table_hops.setItem(r, 2, QTableWidgetItem(str(f_s)))
            self.table_hops.setItem(r, 3, QTableWidgetItem(str(t_s)))
            self.table_hops.setItem(r, 4, QTableWidgetItem(f"{jd:.3f}"))
            for c in range(5): self.table_hops.item(r, c).setTextAlignment(Qt.AlignmentFlag.AlignCenter)

        # 5. 动力学指标求解
        total_hops = len(self.hop_events)
        mean_res = np.mean(self.residence_times) if self.residence_times else 0.0
        jump_freq = (1.0 / mean_res) if mean_res > 1e-6 else 0.0  # THz

        self.lbl_metrics.setText(
            f"Total Hops       : {total_hops} events\n"
            f"Mean Res. Time τ : {mean_res:.3f} ps\n"
            f"Jump Freq. Γ     : {jump_freq:.3f} THz (ps⁻¹)\n"
            f"Target Population: {N_tgt} ions"
        )

        # 6. 图形绘制
        self.ax_top.cla(); self.ax_bot.cla()
        
        # 上图：累计跃迁次数 vs 时间
        if total_hops > 0:
            hop_times = [h[0] for h in self.hop_events]
            self.ax_top.step(hop_times, np.arange(1, total_hops + 1), where='post', color='#0284c7', lw=2.0, label='Cumulative Hops')
            self.ax_top.set_title("Cumulative Ion Hopping Events Timeline")
            self.ax_top.set_xlabel("Simulation Time (ps)")
            self.ax_top.set_ylabel("Hop Count")
            self.ax_top.grid(True, linestyle='--', alpha=0.5)
            self.ax_top.legend(loc='upper left')

        # 下图：停留时间概率分布直方图 P(tau)
        if self.residence_times:
            self.ax_bot.hist(self.residence_times, bins=20, color='#8b5cf6', edgecolor='black', alpha=0.7, density=True)
            self.ax_bot.set_title("Ion Residence Time Distribution P(τ)")
            self.ax_bot.set_xlabel("Residence Time τ (ps)")
            self.ax_bot.set_ylabel("Probability Density")
            self.ax_bot.grid(True, linestyle='--', alpha=0.5)

        self.fig.tight_layout()
        self.canvas.draw()
        QMessageBox.information(self, "Success", f"Hopping analysis finished. Total {total_hops} effective hops identified!")

    def export_data(self):
        if not self.hop_events: return
        fname, _ = QFileDialog.getSaveFileName(self, "Save Transition Log", "Ion_Hopping_Log.txt", "*.txt")
        if fname:
            with open(fname, 'w', encoding='utf-8') as f:
                f.write("=== Ion Hopping, Residence & Jump Frequency Report ===\n")
                f.write(self.lbl_metrics.text() + "\n\n")
                f.write(f"{'Time(ps)':<12}\t{'Ion_ID':<8}\t{'From_Site':<15}\t{'To_Site':<15}\t{'Jump_Dist(A)':<12}\n")
                f.write("-" * 65 + "\n")
                for t, ion, fs, ts, jd in self.hop_events:
                    f.write(f"{t:<12.4f}\t{ion:<8}\t{fs:<15}\t{ts:<15}\t{jd:<12.4f}\n")
            QMessageBox.information(self, "Success", "Hopping report exported successfully!")