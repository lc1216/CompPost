import numpy as np
import os
from collections import defaultdict
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QPushButton, 
                             QLabel, QFileDialog, QMessageBox, QGroupBox, 
                             QComboBox, QDoubleSpinBox, QTableWidget,
                             QTableWidgetItem, QHeaderView, QLineEdit, QSplitter, QTabWidget)
from PyQt6.QtCore import Qt
import matplotlib
matplotlib.use('qtagg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from Trajtools.compute_worker import FunctionWorker

try:
    from scipy.spatial import Voronoi, ConvexHull
    HAS_SCIPY_VORONOI = True
except ImportError:
    HAS_SCIPY_VORONOI = False

def calculate_polygon_area_3d(pts):
    """计算三维空间任意凸多边形平面的面积"""
    if len(pts) < 3: return 0.0
    v0 = pts[0]
    area = 0.0
    for i in range(1, len(pts) - 1):
        v1 = pts[i] - v0
        v2 = pts[i+1] - v0
        area += 0.5 * np.linalg.norm(np.cross(v1, v2))
    return area

class Tab5_Voronoi(QWidget):
    """
    Static Voronoi Polyhedral Topology & Framework Connectivity Network Engine
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.cell, self.elements, self.coords, self.atom_labels = None, None, None, None
        self.voronoi_results = []
        self.connectivity_pairs = []
        self._worker = None
        self.init_ui()

    def closeEvent(self, event):
        """关闭时终止仍在运行的 Voronoi 计算线程。"""
        w = getattr(self, '_worker', None)
        if w is not None and w.isRunning():
            w.requestInterruption()
            w.wait(3000)
            w.deleteLater()
            self._worker = None
        super().closeEvent(event)

    def init_ui(self):
        lay_tab = QHBoxLayout(self)
        panel_left = QWidget(); panel_left.setFixedWidth(380)
        lay_left = QVBoxLayout(panel_left)
        lay_left.setSpacing(8)

        gb_setup = QGroupBox("1. Voronoi Tessellation Engine")
        grid = QGridLayout(gb_setup)
        grid.setSpacing(6)

        grid.addWidget(QLabel("Target Center Element:"), 0, 0)
        self.cb_center = QComboBox(); self.cb_center.addItem("- Waiting for data -")
        grid.addWidget(self.cb_center, 0, 1)

        grid.addWidget(QLabel("Surrounding Cage Species:"), 1, 0)
        self.cb_ligand = QComboBox(); self.cb_ligand.addItem("- Waiting for data -")
        grid.addWidget(self.cb_ligand, 1, 1)

        grid.addWidget(QLabel("Facet Area Cutoff A_min (Å²):"), 2, 0)
        self.spin_amin = QDoubleSpinBox()
        self.spin_amin.setRange(0.0, 5.0); self.spin_amin.setValue(0.1); self.spin_amin.setDecimals(3); self.spin_amin.setSingleStep(0.05)
        grid.addWidget(self.spin_amin, 2, 1)

        self.btn_calc = QPushButton("⚡ Solve Voronoi Topology & Network")
        self.btn_calc.setObjectName("btnPrimary")
        self.btn_calc.setFixedHeight(40)
        self.btn_calc.setEnabled(False)
        self.btn_calc.clicked.connect(self.calculate_voronoi_topology)
        grid.addWidget(self.btn_calc, 3, 0, 1, 2)
        lay_left.addWidget(gb_setup)

        gb_metrics = QGroupBox("2. Topological & Connectivity Metrics")
        lay_m = QVBoxLayout(gb_metrics)
        self.lbl_metrics = QLabel(
            "Dominant Index   : -\n"
            "Mean Voronoi Vol : -\n"
            "Mean Facet Count : -\n"
            "Face-Sharing Net : -\n"
            "Analyzed Sites   : -"
        )
        self.lbl_metrics.setStyleSheet("font-family: 'Consolas', monospace; font-weight: bold; color: #4da6ff; font-size: 11px;")
        lay_m.addWidget(self.lbl_metrics)
        lay_left.addWidget(gb_metrics)
        lay_left.addStretch()

        lay_exp = QHBoxLayout()
        self.edit_exp = QLineEdit("Voronoi_Topology_Network.txt")
        self.edit_exp.setMinimumWidth(220)
        self.btn_exp = QPushButton("💾 Export Report")
        self.btn_exp.clicked.connect(self.export_report)
        lay_exp.addWidget(self.edit_exp)
        lay_exp.addWidget(self.btn_exp)
        lay_left.addLayout(lay_exp)

        # ================= 右侧表格与图表 =================
        panel_right = QWidget()
        lay_right = QVBoxLayout(panel_right)
        splitter = QSplitter(Qt.Orientation.Vertical)

        self.right_tabs = QTabWidget()
        self.table_indices = QTableWidget(0, 5)
        self.table_indices.setHorizontalHeaderLabels(["Atom Label", "Voronoi Index <n3,n4,n5,n6>", "Volume (Å³)", "Valid Facets", "Total Surface Area (Å²)"])
        self.table_indices.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table_indices.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)

        self.table_connect = QTableWidget(0, 5)
        self.table_connect.setHorizontalHeaderLabels(["Center Atom 1", "Neighbor Atom 2", "Connection Type", "Shared Area (Å²)", "Interatomic Dist (Å)"])
        self.table_connect.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table_connect.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)

        self.right_tabs.addTab(self.table_indices, "📑 Site-by-Site Voronoi Indices")
        self.right_tabs.addTab(self.table_connect, "🌐 Face/Edge/Corner Connectivity Graph")
        splitter.addWidget(self.right_tabs)

        w_plot = QWidget()
        lay_plot = QVBoxLayout(w_plot)
        lay_plot.setContentsMargins(0, 0, 0, 0)
        
        self.fig = Figure(figsize=(6, 4.2), dpi=100)
        self.canvas = FigureCanvas(self.fig)
        self.toolbar = NavigationToolbar(self.canvas, w_plot)
        lay_plot.addWidget(self.toolbar)
        lay_plot.addWidget(self.canvas)
        splitter.addWidget(w_plot)
        splitter.setSizes([380, 420])

        lay_right.addWidget(splitter)
        lay_tab.addWidget(panel_left); lay_tab.addWidget(panel_right)

    def update_data(self, cell, elements, coords, atom_labels):
        self.cell, self.elements, self.coords, self.atom_labels = cell, elements, coords, atom_labels
        unique_elems = list(dict.fromkeys(self.elements))
        self.cb_center.clear(); self.cb_center.addItems(["All Atoms"] + unique_elems)
        self.cb_ligand.clear(); self.cb_ligand.addItems(["All Elements"] + unique_elems)
        self.btn_calc.setEnabled(True)

    def calculate_voronoi_topology(self):
        if self.coords is None or not HAS_SCIPY_VORONOI:
            if not HAS_SCIPY_VORONOI: QMessageBox.critical(self, "Error", "SciPy is required for Voronoi calculation.")
            return

        c_elem = self.cb_center.currentText()
        l_filter = self.cb_ligand.currentText()
        a_min = self.spin_amin.value()

        if c_elem == "All Atoms":
            center_indices = list(range(len(self.elements)))
        else:
            center_indices = list(np.where(self.elements == c_elem)[0])

        if not center_indices: return

        # 快照参数后交给后台线程：工作线程不得读取任何 Qt 控件
        coords, elements, cell = self.coords, self.elements, self.cell
        atom_labels = self.atom_labels

        self.btn_calc.setEnabled(False)
        self.btn_calc.setText("⏳ Solving Voronoi ...")
        self._worker = FunctionWorker(
            lambda: self._compute_voronoi(coords, elements, cell, atom_labels,
                                          center_indices, l_filter, a_min),
            parent=self,
        )
        self._worker.result.connect(self._on_voronoi_computed)
        self._worker.error.connect(self._on_voronoi_error)
        self._worker.start()

    @staticmethod
    def _compute_voronoi(coords, elements, cell, atom_labels, center_indices, l_filter, a_min):
        """纯计算：构建 3x3x3 超胞，求解中心胞原子的 Voronoi 拓扑与连通网络。

        不访问任何 Qt 控件。
        """
        N_orig = len(coords)
        super_pts = []
        orig_indices = []

        for ix in [-1, 0, 1]:
            for iy in [-1, 0, 1]:
                for iz in [-1, 0, 1]:
                    shift = ix * cell[0] + iy * cell[1] + iz * cell[2]
                    for idx, c in enumerate(coords):
                        super_pts.append(c + shift)
                        orig_indices.append(idx)

        super_pts = np.array(super_pts)
        orig_indices = np.array(orig_indices)

        vor = Voronoi(super_pts)

        voronoi_results = []
        connectivity_pairs = []
        index_histogram = defaultdict(int)
        vols_list = []

        # 中心胞原子的全局索引区间在原点偏移段 (ix=0, iy=0, iz=0)
        center_block_offset = 13 * N_orig  # 3x3x3 中间第 14 个块为原点晶胞

        for c_local_idx in center_indices:
            c_global_idx = center_block_offset + c_local_idx
            c_label = atom_labels[c_local_idx]

            region_idx = vor.point_region[c_global_idx]
            vert_indices = vor.regions[region_idx]

            if -1 in vert_indices or len(vert_indices) < 4:
                continue

            cell_verts = vor.vertices[vert_indices]

            try:
                vor_vol = ConvexHull(cell_verts).volume
            except Exception:
                vor_vol = 0.0

            n_poly = defaultdict(int)
            valid_facets = 0
            tot_surface_area = 0.0

            for ridge_pts, ridge_verts in zip(vor.ridge_points, vor.ridge_vertices):
                if c_global_idx in ridge_pts and -1 not in ridge_verts:
                    other_pt = ridge_pts[0] if ridge_pts[1] == c_global_idx else ridge_pts[1]
                    other_orig_idx = orig_indices[other_pt]
                    other_elem = elements[other_orig_idx]

                    if l_filter != "All Elements" and other_elem != l_filter:
                        continue

                    poly_pts = vor.vertices[ridge_verts]
                    facet_area = calculate_polygon_area_3d(poly_pts)

                    if facet_area >= a_min:
                        valid_facets += 1
                        tot_surface_area += facet_area
                        n_poly[len(ridge_verts)] += 1

                        inter_dist = np.linalg.norm(super_pts[c_global_idx] - super_pts[other_pt])
                        connectivity_pairs.append((
                            c_label, atom_labels[other_orig_idx], "Face-Sharing (FS)",
                            facet_area, inter_dist,
                        ))

            index_str = f"<{n_poly[3]},{n_poly[4]},{n_poly[5]},{n_poly[6]}>"
            voronoi_results.append((c_label, index_str, vor_vol, valid_facets, tot_surface_area))
            index_histogram[index_str] += 1
            if vor_vol > 0: vols_list.append(vor_vol)

        return {
            "voronoi_results": voronoi_results,
            "connectivity_pairs": connectivity_pairs,
            "index_histogram": dict(index_histogram),
            "vols_list": vols_list,
        }

    def _reset_voronoi_button(self):
        self.btn_calc.setEnabled(True)
        self.btn_calc.setText("⚡ Solve Voronoi Topology & Network")

    def _on_voronoi_error(self, msg):
        self._reset_voronoi_button()
        QMessageBox.critical(self, "Voronoi Error", msg)

    def _on_voronoi_computed(self, payload):
        self._reset_voronoi_button()
        if not payload:
            return

        self.voronoi_results = payload["voronoi_results"]
        self.connectivity_pairs = payload["connectivity_pairs"]
        index_histogram = payload["index_histogram"]
        vols_list = payload["vols_list"]

        # 刷新表格
        self.table_indices.setRowCount(len(self.voronoi_results))
        for r, (lbl, idx_s, v, f_cnt, s_a) in enumerate(self.voronoi_results):
            self.table_indices.setItem(r, 0, QTableWidgetItem(lbl))
            self.table_indices.setItem(r, 1, QTableWidgetItem(idx_s))
            self.table_indices.setItem(r, 2, QTableWidgetItem(f"{v:.3f}"))
            self.table_indices.setItem(r, 3, QTableWidgetItem(str(f_cnt)))
            self.table_indices.setItem(r, 4, QTableWidgetItem(f"{s_a:.3f}"))
            for c in range(5): self.table_indices.item(r, c).setTextAlignment(Qt.AlignmentFlag.AlignCenter)

        self.table_connect.setRowCount(len(self.connectivity_pairs))
        for r, (c1, c2, ctype, area, dist) in enumerate(self.connectivity_pairs):
            self.table_connect.setItem(r, 0, QTableWidgetItem(c1))
            self.table_connect.setItem(r, 1, QTableWidgetItem(c2))
            self.table_connect.setItem(r, 2, QTableWidgetItem(ctype))
            self.table_connect.setItem(r, 3, QTableWidgetItem(f"{area:.3f}"))
            self.table_connect.setItem(r, 4, QTableWidgetItem(f"{dist:.3f}"))
            for c in range(5): self.table_connect.item(r, c).setTextAlignment(Qt.AlignmentFlag.AlignCenter)

        # 更新指标卡片
        dom_idx = max(index_histogram.items(), key=lambda x: x[1])[0] if index_histogram else "N/A"
        mean_v = np.mean(vols_list) if vols_list else 0.0
        mean_facets = np.mean([x[3] for x in self.voronoi_results]) if self.voronoi_results else 0.0

        self.lbl_metrics.setText(
            f"Dominant Index   : {dom_idx}\n"
            f"Mean Voronoi Vol : {mean_v:.3f} Å³\n"
            f"Mean Facet Count : {mean_facets:.2f}\n"
            f"Face-Sharing Net : {len(self.connectivity_pairs)} links\n"
            f"Analyzed Sites   : {len(self.voronoi_results)} cells"
        )

        # 绘制 Voronoi 指数频数分布图
        self.fig.clf()
        ax1 = self.fig.add_subplot(121)
        ax2 = self.fig.add_subplot(122)

        # 左图：前 8 个主要 Voronoi 拓扑指数直方图
        top_indices = sorted(index_histogram.items(), key=lambda x: x[1], reverse=True)[:8]
        if top_indices:
            labels_bar = [x[0] for x in top_indices]
            counts_bar = [x[1] for x in top_indices]
            bars = ax1.bar(labels_bar, counts_bar, color='#0284c7', alpha=0.8, edgecolor='black')
            ax1.bar_label(bars, padding=2, fontsize=8)
            ax1.set_title("Voronoi Index Distribution <n3,n4,n5,n6>")
            ax1.set_xlabel("Topological Index")
            ax1.set_ylabel("Population Count")
            # 先固定刻度位置再设标签，否则 set_xticklabels 会警告 "not a fixed number of ticks"
            ax1.set_xticks(range(len(labels_bar)))
            ax1.set_xticklabels(labels_bar, rotation=45, ha='right', fontsize=8)
            ax1.grid(True, linestyle='--', alpha=0.5)

        # 右图：Voronoi 胞体积分布图
        if vols_list:
            ax2.hist(vols_list, bins=15, color='#8b5cf6', alpha=0.75, edgecolor='black')
            ax2.axvline(mean_v, color='#e11d48', ls='--', lw=1.5, label=f'Mean: {mean_v:.2f} Å³')
            ax2.set_title("Voronoi Cell Volume Distribution")
            ax2.set_xlabel("Cell Volume (Å³)")
            ax2.set_ylabel("Frequency")
            ax2.grid(True, linestyle='--', alpha=0.5)
            ax2.legend(loc='upper right', fontsize=8)

        self.fig.tight_layout()
        self.canvas.draw()
        QMessageBox.information(self, "Success", f"Voronoi topology computed for {len(self.voronoi_results)} sites!")

    def export_report(self):
        if not self.voronoi_results: return
        fname, _ = QFileDialog.getSaveFileName(self, "Save Voronoi Report", self.edit_exp.text(), "*.txt")
        if fname:
            with open(fname, 'w', encoding='utf-8') as f:
                f.write("=== Static Voronoi Topology & Framework Connectivity Report ===\n")
                f.write(self.lbl_metrics.text() + "\n\n")
                f.write("--- Section 1: Site-by-Site Voronoi Indices ---\n")
                f.write(f"{'Atom':<10}\t{'Voronoi_Index':<18}\t{'Volume(A^3)':<12}\t{'Valid_Facets':<12}\t{'Surface_Area(A^2)':<16}\n")
                for lbl, idx_s, v, f_cnt, s_a in self.voronoi_results:
                    f.write(f"{lbl:<10}\t{idx_s:<18}\t{v:<12.4f}\t{f_cnt:<12d}\t{s_a:<16.4f}\n")
                
                f.write("\n--- Section 2: Face-Sharing Connectivity Network Links ---\n")
                f.write(f"{'Atom_1':<10}\t{'Atom_2':<10}\t{'Link_Type':<20}\t{'Shared_Area(A^2)':<16}\t{'Distance(A)':<12}\n")
                for c1, c2, ctype, area, dist in self.connectivity_pairs:
                    f.write(f"{c1:<10}\t{c2:<10}\t{ctype:<20}\t{area:<16.4f}\t{dist:<12.4f}\n")
            QMessageBox.information(self, "Success", "Voronoi report exported successfully!")