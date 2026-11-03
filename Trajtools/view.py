import numpy as np
import os
import matplotlib
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton, 
                             QLabel, QTextEdit, QFileDialog, QMessageBox, 
                             QGroupBox, QComboBox, QDialog, QTabWidget, 
                             QSlider, QFrame)
from PyQt6.QtCore import Qt

matplotlib.use('qtagg')

from Trajtools.utils import TrajParser
from Trajtools.tab_rdf import Tab1_RDF
from Trajtools.tab_coord import Tab2_Coord
from Trajtools.tab_strain import Tab4_Strain
from Trajtools.tab_extract import Tab3_Extract
from Trajtools.tab_voronoi import Tab5_Voronoi
from Trajtools.tab_steinhardt import Tab_Steinhardt
from Trajtools.tab_connectivity import Tab_Connectivity
from Trajtools.tab_order_evolution import Tab_OrderEvolution
from Trajtools.tab_frame_evolution import Tab_FrameEvolution
from Trajtools.trajectory import build_trajectory

class NeighborStatsDialog(QDialog):
    def __init__(self, parent, poscar_lines=None):
        super().__init__(parent)
        self.setWindowTitle("Advanced Structure & Polyhedral Suite")
        self.resize(1380, 900) 
        self.poscar_lines = poscar_lines
        self.cell, self.elements, self.coords, self.atom_labels = None, None, None, None
        main_layout = QVBoxLayout(self)

        lay_top = QHBoxLayout()
        self.btn_load_ext = QPushButton("📂 Load External Structure")
        self.btn_load_ext.setStyleSheet("font-weight: bold; padding: 5px 12px;")
        self.btn_load_ext.clicked.connect(self.load_external_poscar)
        self.lbl_status = QLabel("Source: (Waiting for file)")
        self.lbl_status.setStyleSheet("font-weight: bold; color: #38bdf8;")
        lay_top.addWidget(self.btn_load_ext)
        lay_top.addWidget(self.lbl_status)
        lay_top.addStretch()
        main_layout.addLayout(lay_top)

        # 🌟 7 大专业级分析功能标签页
        self.tabs = QTabWidget()
        self.tab_rdf = Tab1_RDF()
        self.tab_coord = Tab2_Coord() 
        self.tab_strain = Tab4_Strain()
        self.tab_voronoi = Tab5_Voronoi()
        self.tab_steinhardt = Tab_Steinhardt()
        self.tab_connectivity = Tab_Connectivity()
        self.tab_extract = Tab3_Extract()
        self.tab_evolution = Tab_OrderEvolution()
        self.tab_frame_evolution = Tab_FrameEvolution()
        
        self.tabs.addTab(self.tab_rdf, "📊 Single & Pair RDF")
        self.tabs.addTab(self.tab_coord, "📐 Coordination & Pair Analysis")
        self.tabs.addTab(self.tab_strain, "📦 Polyhedral Shape & Volume")
        self.tabs.addTab(self.tab_voronoi, "🌐 Voronoi Topology & Network")
        self.tabs.addTab(self.tab_steinhardt, "🔮 Steinhardt Order (q4, q6) Phase")
        self.tabs.addTab(self.tab_connectivity, "🔗 Polyhedral Connectivity (CS/ES/FS)")
        self.tabs.addTab(self.tab_extract, "✂️ Cluster Extraction Hub")
        self.tabs.addTab(self.tab_evolution, "📈 Order Evolution (q4/q6 vs Frame)")
        self.tabs.addTab(self.tab_frame_evolution, "📉 RDF/Voronoi Evolution")
        main_layout.addWidget(self.tabs)

        if self.poscar_lines:
            self._process_lines(source_name="Main Preview Cache", filepath=None)

    def load_external_poscar(self):
        fname, _ = QFileDialog.getOpenFileName(self, "Select Structure File", "", "Structure Files (*.vasp *.cif POSCAR* CONTCAR*);;All Files (*)")
        if not fname: return
        try:
            self._process_lines(source_name=os.path.basename(fname), filepath=fname)
            QMessageBox.information(self, "Success", f"Successfully parsed: {os.path.basename(fname)}")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to parse structure:\n{e}")

    def _process_lines(self, source_name, filepath=None):
        try:
            if filepath is None and self.poscar_lines:
                pdata = TrajParser.parsePOSCARFull(self.poscar_lines)
                self.cell = pdata['lattice']
                self.elements = np.array(pdata['symbols'])
                self.coords = pdata['coords']
            elif filepath:
                self.cell, self.elements, self.coords = TrajParser.universal_read_structure(filepath)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Parsing failed:\n{e}")
            return
            
        if self.cell is not None:
            self.atom_labels = []
            counters = {}
            for el in self.elements:
                counters[el] = counters.get(el, 0) + 1
                self.atom_labels.append(f"{el}{counters[el]}")

            self.tab_rdf.update_data(self.cell, self.elements, self.coords, self.atom_labels)
            self.tab_coord.update_data(self.cell, self.elements, self.coords, self.atom_labels)
            self.tab_strain.update_data(self.cell, self.elements, self.coords, self.atom_labels)
            self.tab_voronoi.update_data(self.cell, self.elements, self.coords, self.atom_labels)
            self.tab_steinhardt.update_data(self.cell, self.elements, self.coords, self.atom_labels)
            self.tab_connectivity.update_data(self.cell, self.elements, self.coords, self.atom_labels)
            self.tab_extract.update_data(self.cell, self.elements, self.coords, self.atom_labels)
            self.lbl_status.setText(f"Source: {source_name} ({len(self.elements)} atoms)")

    def set_trajectory(self, trajectory):
        """把轨迹通道转发给需要逐帧演化的 tab。"""
        if hasattr(self, 'tab_evolution'):
            self.tab_evolution.set_trajectory(trajectory)
        if hasattr(self, 'tab_frame_evolution'):
            self.tab_frame_evolution.set_trajectory(trajectory)

class TrajExtractWidget(QWidget):
    def __init__(self, parent_widget=None):
        super().__init__(parent_widget)
        self.data = {'M2_RawXYZ': [], 'M2_XYZHeaders': [], 'M2_XYZSteps': [], 'M2_CELLSteps': [], 'M2_CELLData': []}
        self.init_ui()

    def init_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(6, 6, 6, 6)
        main_layout.setSpacing(10)

        panel_left = QWidget(); panel_left.setFixedWidth(270)
        lay_left = QVBoxLayout(panel_left)
        lay_left.setContentsMargins(0, 0, 0, 0); lay_left.setSpacing(8)

        card = QFrame(); card.setObjectName("cardFrame")
        card.setStyleSheet("""
            QFrame#cardFrame {
                background-color: rgba(255, 255, 255, 0.03);
                border: 1px solid rgba(255, 255, 255, 0.08);
                border-radius: 8px;
                padding: 6px;
            }
        """)
        lay_card = QVBoxLayout(card); lay_card.setSpacing(6)

        lay_card.addWidget(QLabel("1. Data Input"))
        self.btn_xyz = QPushButton("📂 Load .xyz Traj")
        self.btn_xyz.clicked.connect(self.load_xyz)
        self.badge_xyz = QLabel("Not Loaded")
        self.badge_xyz.setStyleSheet("font-size: 8.5pt; color: #94a3b8; padding: 2px;")
        lay_card.addWidget(self.btn_xyz); lay_card.addWidget(self.badge_xyz)

        self.btn_cell = QPushButton("📂 Load .cell/.out")
        self.btn_cell.clicked.connect(self.load_cell)
        self.badge_cell = QLabel("Not Loaded")
        self.badge_cell.setStyleSheet("font-size: 8.5pt; color: #94a3b8; padding: 2px;")
        lay_card.addWidget(self.btn_cell); lay_card.addWidget(self.badge_cell)

        lay_card.addWidget(QLabel("2. Step Synchronizer"))
        lay_step = QHBoxLayout()
        self.cb_xyz = QComboBox(); self.cb_xyz.addItem("-")
        self.cb_xyz.currentIndexChanged.connect(self._sync_slider_from_combo)
        self.cb_cell = QComboBox(); self.cb_cell.addItem("-")
        lay_step.addWidget(self.cb_xyz); lay_step.addWidget(self.cb_cell)
        lay_card.addLayout(lay_step)

        self.slider_frame = QSlider(Qt.Orientation.Horizontal)
        self.slider_frame.setRange(0, 0); self.slider_frame.setEnabled(False)
        self.slider_frame.valueChanged.connect(self._sync_combo_from_slider)
        lay_card.addWidget(self.slider_frame)

        lay_card.addWidget(QLabel("3. Structure Operations"))
        self.btn_poscar = QPushButton("⚡ Extract Single POSCAR")
        self.btn_poscar.setObjectName("btnPrimary")
        self.btn_poscar.clicked.connect(self.extract_poscar)
        lay_card.addWidget(self.btn_poscar)

        self.btn_save = QPushButton("💾 Save POSCAR")
        self.btn_save.clicked.connect(self.save_poscar)
        lay_card.addWidget(self.btn_save)

        self.btn_xdatcar = QPushButton("🚀 Export XDATCAR")
        self.btn_xdatcar.setObjectName("btnSuccess")
        self.btn_xdatcar.clicked.connect(self.export_xdatcar)
        lay_card.addWidget(self.btn_xdatcar)

        self.btn_stats = QPushButton("🔍 Coordination & Polyhedral Suite")
        self.btn_stats.setStyleSheet("border: 1px solid #38bdf8; color: #38bdf8; font-weight: bold; padding: 6px;")
        self.btn_stats.clicked.connect(self.open_stats)
        lay_card.addWidget(self.btn_stats)

        lay_left.addWidget(card); lay_left.addStretch()

        panel_right = QWidget()
        lay_right = QVBoxLayout(panel_right)
        lay_right.setContentsMargins(0, 0, 0, 0)

        gb_p = QGroupBox("POSCAR Real-Time Structure Preview Console")
        lay_p = QVBoxLayout(gb_p)
        self.txt_poscar = QTextEdit()
        self.txt_poscar.setReadOnly(True)
        self.txt_poscar.setObjectName("codePreview")
        lay_p.addWidget(self.txt_poscar)
        gb_p.setLayout(lay_p)
        lay_right.addWidget(gb_p)

        main_layout.addWidget(panel_left)
        main_layout.addWidget(panel_right, 1)

    def load_xyz(self):
        fname, _ = QFileDialog.getOpenFileName(self, "Select XYZ", "", "XYZ Files (*.xyz);;All Files (*)")
        if not fname: return
        with open(fname, 'r', encoding='utf-8') as f: lines = [l.strip('\n') for l in f.readlines() if l.strip()]
        headers, steps = TrajParser.parseXYZSteps(lines)
        if not steps:
            self.badge_xyz.setText(f"⚠ Failed to parse: {os.path.basename(fname)}")
            self.badge_xyz.setStyleSheet("color: #f59e0b; font-weight: bold; font-size: 8.5pt;")
            QMessageBox.warning(self, "Parse Warning",
                                "未能在所选文件中解析到任何 XYZ 轨迹帧。\n"
                                "请确认文件为标准 XYZ 格式（每帧首行为原子数，次行为注释行）。")
            return
        self.data['M2_RawXYZ'], self.data['M2_XYZHeaders'], self.data['M2_XYZSteps'] = lines, headers, steps
        self.badge_xyz.setText(f"✅ {os.path.basename(fname)} ({len(steps)} frames)")
        self.badge_xyz.setStyleSheet("color: #34d399; font-weight: bold; font-size: 8.5pt;")
        self.cb_xyz.clear(); self.cb_xyz.addItems([str(s) for s in steps])
        self.slider_frame.setRange(0, len(steps) - 1); self.slider_frame.setEnabled(True)

    def load_cell(self):
        fname, _ = QFileDialog.getOpenFileName(self, "Select CELL", "", "Lattice Files (*.cell *.out);;All Files (*)")
        if not fname: return
        with open(fname, 'r', encoding='utf-8') as f: lines = [l.strip('\n') for l in f.readlines()]
        steps, data = TrajParser.parseOUTSteps(lines) if fname.endswith('.out') else TrajParser.parseCELLSteps(lines)
        if not steps:
            self.badge_cell.setText(f"⚠ Failed to parse: {os.path.basename(fname)}")
            self.badge_cell.setStyleSheet("color: #f59e0b; font-weight: bold; font-size: 8.5pt;")
            QMessageBox.warning(self, "Parse Warning",
                                "未能在所选文件中解析到任何晶格帧。\n"
                                ".cell 文件每行需含至少 11 列：Step Axyz Bxyz Cxyz；.out 需含 CELL| Vector 行。")
            return
        self.data['M2_CELLSteps'], self.data['M2_CELLData'] = steps, data
        self.badge_cell.setText(f"✅ {os.path.basename(fname)} ({len(steps)} frames)")
        self.badge_cell.setStyleSheet("color: #34d399; font-weight: bold; font-size: 8.5pt;")
        self.cb_cell.clear(); self.cb_cell.addItems([str(s) for s in steps])

    def _sync_slider_from_combo(self, idx):
        if idx >= 0 and self.slider_frame.isEnabled():
            self.slider_frame.blockSignals(True)
            self.slider_frame.setValue(idx)
            self.slider_frame.blockSignals(False)

    def _sync_combo_from_slider(self, val):
        if val >= 0 and val < self.cb_xyz.count():
            self.cb_xyz.blockSignals(True)
            self.cb_xyz.setCurrentIndex(val)
            self.cb_xyz.blockSignals(False)
            if val < self.cb_cell.count(): self.cb_cell.setCurrentIndex(val)

    def extract_poscar(self):
        if not self.data['M2_XYZSteps'] or not self.data['M2_CELLSteps']: return
        idxXYZ, idxCELL = self.cb_xyz.currentIndex(), self.cb_cell.currentIndex()
        hLineXYZ = self.data['M2_XYZHeaders'][idxXYZ] - 1
        N = int(self.data['M2_RawXYZ'][hLineXYZ - 1].strip())
        poscar = TrajParser.buildPOSCARfromXYZandCELL(self.data['M2_RawXYZ'][hLineXYZ - 1 : hLineXYZ + 1 + N], self.data['M2_CELLData'][idxCELL])
        self.data['M2_ExportPOSCAR'] = poscar
        self.txt_poscar.setPlainText("\n".join(poscar))

    def save_poscar(self):
        poscar = self.data.get('M2_ExportPOSCAR', [])
        if not poscar: return
        fname, _ = QFileDialog.getSaveFileName(self, "Save POSCAR", "POSCAR", "VASP POSCAR (*)")
        if fname:
            with open(fname, 'w', encoding='utf-8') as f: f.write("\n".join(poscar))
            QMessageBox.information(self, "Success", "POSCAR saved successfully!")

    def export_xdatcar(self):
        xyz_steps = self.data.get('M2_XYZSteps', [])
        cell_steps = self.data.get('M2_CELLSteps', [])
        if not xyz_steps or not cell_steps: return
        common_steps, idx_in_xyz, idx_in_cell = np.intersect1d(xyz_steps, cell_steps, return_indices=True)
        if len(common_steps) == 0: return

        fname, _ = QFileDialog.getSaveFileName(self, "Save XDATCAR", "XDATCAR", "VASP XDATCAR (*)")
        if not fname: return
        try:
            hLine = self.data['M2_XYZHeaders'][idx_in_xyz[0]] - 1
            n_atoms = int(self.data['M2_RawXYZ'][hLine-1].strip())
            symbols = [self.data['M2_RawXYZ'][hLine + 1 + i].split()[0] for i in range(n_atoms)]
            
            unique_syms, counts = [], []
            for s in symbols:
                if not unique_syms or s != unique_syms[-1]: unique_syms.append(s); counts.append(1)
                else: counts[-1] += 1

            with open(fname, 'w', encoding='utf-8') as f:
                f.write("Generated by Trajtools (XDATCAR)\n1.0\n")
                base_cell = self.data['M2_CELLData'][idx_in_cell[0]]
                for vec in base_cell: f.write(f"  {vec[0]:12.8f} {vec[1]:12.8f} {vec[2]:12.8f}\n")
                f.write("  " + " ".join(unique_syms) + "\n  " + " ".join(map(str, counts)) + "\n")

                for i in range(len(common_steps)):
                    f.write(f"Direct configuration= {i+1:6d}\n")
                    h = self.data['M2_XYZHeaders'][idx_in_xyz[i]] - 1
                    cart = np.array([[float(p) for p in self.data['M2_RawXYZ'][h + 1 + j].split()[1:4]] for j in range(n_atoms)])
                    frac = (cart @ np.linalg.inv(self.data['M2_CELLData'][idx_in_cell[i]])) % 1.0
                    for row in frac: f.write(f"  {row[0]:12.8f} {row[1]:12.8f} {row[2]:12.8f}\n")
            QMessageBox.information(self, "Success", f"XDATCAR exported ({len(common_steps)} frames)!")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Export failed:\n{e}")

    def open_stats(self):
        dlg = NeighborStatsDialog(self, self.data.get('M2_ExportPOSCAR'))
        # 打通轨迹通道：让逐帧演化类 tab（q4/q6 vs frame）能取到完整轨迹
        try:
            traj = build_trajectory(
                self.data.get('M2_RawXYZ', []),
                self.data.get('M2_XYZHeaders', []),
                self.data.get('M2_XYZSteps', []),
                self.data.get('M2_CELLSteps', []),
                self.data.get('M2_CELLData', []),
            )
            dlg.set_trajectory(traj)
        except Exception:
            dlg.set_trajectory(None)
        dlg.exec()