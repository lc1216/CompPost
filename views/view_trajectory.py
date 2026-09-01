import numpy as np
import os
import matplotlib
import re
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton, 
                             QLabel, QTextEdit, QFileDialog, QMessageBox, QGroupBox, 
                             QComboBox, QDialog, QGridLayout, QDoubleSpinBox, QTabWidget,
                             QTableWidget, QTableWidgetItem, QHeaderView, QLineEdit, QSplitter)
from PyQt6.QtCore import Qt

from core_utils import CV_Utils
from traj.tab1_rdf import Tab1_RDF
from traj.tab2_coord import Tab2_Coord
from traj.tab3_extract import Tab3_Extract

matplotlib.use('qtagg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

class NeighborStatsDialog(QDialog):
    def __init__(self, parent, poscar_lines=None):
        super().__init__(parent)
        self.setWindowTitle("Advanced Structure Analysis Suite")
        self.resize(1200, 850) 
        
        self.setStyleSheet("""
            QTableWidget { gridline-color: #888888; }
            QHeaderView::section { font-weight: bold; padding: 6px; }
            QTabBar::tab { padding: 8px 20px; font-weight: bold; }
        """)

        self.poscar_lines = poscar_lines
        self.cell = None
        self.elements = None
        self.coords = None
        self.atom_labels = None

        main_layout = QVBoxLayout(self)

        lay_top = QHBoxLayout()
        self.btn_load_ext = QPushButton("📂 1. Load External File (POSCAR / CONTCAR / CIF)")
        self.btn_load_ext.setStyleSheet("padding: 8px 15px; font-weight: bold;")
        self.btn_load_ext.clicked.connect(self.load_external_poscar)
        
        self.lbl_status = QLabel("Current Source: (Waiting to load)")
        self.lbl_status.setStyleSheet("font-weight: bold;")
        
        lay_top.addWidget(self.btn_load_ext)
        lay_top.addWidget(self.lbl_status)
        lay_top.addStretch()
        main_layout.addLayout(lay_top)

        # 还原为纯净的 3 个结构工具 Tab
        self.tabs = QTabWidget()
        self.tab_rdf = Tab1_RDF()
        self.tab_coord = Tab2_Coord() 
        self.tab_extract = Tab3_Extract()
        
        self.tabs.addTab(self.tab_rdf, "📊 Single Atom RDF")
        self.tabs.addTab(self.tab_coord, "📐 Coordination & Pair Analysis (Bonds/Angles)")
        self.tabs.addTab(self.tab_extract, "✂️ Polyhedron Cluster Extraction Hub")
        main_layout.addWidget(self.tabs)

        if self.poscar_lines:
            self._process_lines(source_name="Main Window Preview", filepath=None)

    def load_external_poscar(self):
        fname, _ = QFileDialog.getOpenFileName(self, "Select Structure File", "", "Structure Files (*.vasp *.cif POSCAR* CONTCAR*);;All Files (*)")
        if not fname: return
        try:
            self._process_lines(source_name=os.path.basename(fname), filepath=fname)
            QMessageBox.information(self, "Success", f"Successfully parsed structure: {os.path.basename(fname)}\nTotal atoms: {len(self.elements)}")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to parse file:\n{str(e)}")

    def _process_lines(self, source_name, filepath=None):
        try:
            self.cell, self.elements, self.coords = self._parse_structure(filepath)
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
            self.tab_extract.update_data(self.cell, self.elements, self.coords, self.atom_labels)
            self.lbl_status.setText(f"Current Source: {source_name}")

    def _parse_structure(self, filepath=None):
        if filepath is None and self.poscar_lines is not None:
            lines = [l.strip() for l in self.poscar_lines if l.strip()]
            scale = float(lines[1])
            cell = np.array([[float(x) for x in line.split()] for line in lines[2:5]]) * scale
            elem_names = lines[5].split()
            elem_counts = [int(x) for x in lines[6].split()]
            elements = []
            for name, count in zip(elem_names, elem_counts): elements.extend([name] * count)
            
            coord_start_idx = 7
            if lines[7].strip().lower().startswith('s'): coord_start_idx = 8
            is_direct = lines[coord_start_idx].strip().lower().startswith('d')
            
            coords = []
            for line in lines[coord_start_idx + 1 : coord_start_idx + 1 + sum(elem_counts)]:
                coords.append([float(x) for x in line.split()[:3]])
            coords = np.array(coords)
            if is_direct: coords = coords @ cell
            return cell, np.array(elements), coords

        elif filepath is not None:
            return CV_Utils.universal_read_structure(filepath)
                
        return None, None, None

class Mod2_TrajExtract(QWidget):
    def __init__(self, tab_left: QWidget, tab_right: QWidget):
        super().__init__()
        self.data = {'M2_RawXYZ': [], 'M2_XYZHeaders': [], 'M2_XYZSteps': [], 'M2_CELLSteps': [], 'M2_CELLData': []}
        self.init_ui(tab_left, tab_right)

    def init_ui(self, tab_left, tab_right):
        layout_left = QVBoxLayout(tab_left)
        btn_xyz = QPushButton("📂 1. Load Trajectory (.xyz)")
        btn_xyz.clicked.connect(self.load_xyz)
        lbl_xyz = QLabel("Not Loaded")
        
        btn_cell = QPushButton("📂 2. Load Lattice (.cell/.out)")
        btn_cell.clicked.connect(self.load_cell)
        lbl_cell = QLabel("Not Loaded")

        lay_steps = QHBoxLayout()
        self.cb_xyz = QComboBox(); self.cb_xyz.addItem("Step: -")
        self.cb_cell = QComboBox(); self.cb_cell.addItem("Step: -")
        lay_steps.addWidget(self.cb_xyz); lay_steps.addWidget(self.cb_cell)

        btn_poscar = QPushButton("⚡ Extract Single POSCAR")
        btn_poscar.setObjectName("btnPrimary")
        btn_poscar.clicked.connect(self.extract_poscar)

        btn_xdatcar = QPushButton("💾 Fast Export XDATCAR (Vectorized)")
        btn_xdatcar.setObjectName("btnSuccess")
        btn_xdatcar.clicked.connect(self.export_xdatcar)

        btn_stats = QPushButton("🔍 Coordination, RDF & Polyhedral Clusters")
        btn_stats.clicked.connect(self.open_stats)

        layout_left.addWidget(btn_xyz); layout_left.addWidget(lbl_xyz)
        layout_left.addWidget(btn_cell); layout_left.addWidget(lbl_cell)
        layout_left.addLayout(lay_steps)
        layout_left.addWidget(btn_poscar)
        layout_left.addWidget(btn_xdatcar)
        layout_left.addWidget(btn_stats)
        layout_left.addStretch()

        layout_right = QVBoxLayout(tab_right)
        gb_p = QGroupBox("POSCAR Preview Console")
        lay_p = QVBoxLayout()
        self.txt_poscar = QTextEdit(); self.txt_poscar.setReadOnly(True); self.txt_poscar.setObjectName("codePreview")
        lay_p.addWidget(self.txt_poscar); gb_p.setLayout(lay_p)
        layout_right.addWidget(gb_p)

    def load_xyz(self):
        fname, _ = QFileDialog.getOpenFileName(self, "Select XYZ", "", "XYZ Files (*.xyz);;All Files (*)")
        if not fname: return
        with open(fname, 'r', encoding='utf-8') as f: lines = [l.strip('\n') for l in f.readlines() if l.strip()]
        headers, steps = CV_Utils.parseXYZSteps(lines)
        if steps:
            self.data['M2_RawXYZ'] = lines; self.data['M2_XYZHeaders'] = headers; self.data['M2_XYZSteps'] = steps
            self.lbl_xyz.setText(os.path.basename(fname))
            self.cb_xyz.clear(); self.cb_xyz.addItems([str(s) for s in steps])

    def load_cell(self):
        fname, _ = QFileDialog.getOpenFileName(self, "Select CELL", "", "Lattice Files (*.cell *.out);;All Files (*)")
        if not fname: return
        with open(fname, 'r', encoding='utf-8') as f: lines = [l.strip('\n') for l in f.readlines() if l.strip()]
        if fname.lower().endswith('.out'):
            steps, data = CV_Utils.parseOUTSteps(lines)
        else:
            valid_lines = [l for l in lines if not l.startswith('#')]
            steps, data = CV_Utils.parseCELLSteps(valid_lines)
            
        if steps:
            self.data['M2_RawCELL'] = lines
            self.data['M2_CELLSteps'] = steps
            self.data['M2_CELLData'] = data
            self.lbl_cell.setText(os.path.basename(fname))
            self.cb_cell.clear(); self.cb_cell.addItems([str(s) for s in steps])

    def extract_poscar(self):
        if not self.data['M2_XYZSteps'] or not self.data['M2_CELLSteps']: return
        idxXYZ, idxCELL = self.cb_xyz.currentIndex(), self.cb_cell.currentIndex()
        hLineXYZ = self.data['M2_XYZHeaders'][idxXYZ] - 1
        N = int(self.data['M2_RawXYZ'][hLineXYZ - 1].strip())
        poscar = CV_Utils.buildPOSCARfromXYZandCELL(self.data['M2_RawXYZ'][hLineXYZ - 1 : hLineXYZ + 1 + N], self.data['M2_CELLData'][idxCELL])
        self.data['M2_ExportPOSCAR'] = poscar
        self.txt_poscar.setPlainText("\n".join(poscar))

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
                f.write("Generated by Toolkit (XDATCAR)\n1.0\n")
                base_cell = self.data['M2_CELLData'][idx_in_cell[0]]
                for vec in base_cell: f.write(f"  {vec[0]:12.8f} {vec[1]:12.8f} {vec[2]:12.8f}\n")
                f.write("  " + " ".join(unique_syms) + "\n  " + " ".join(map(str, counts)) + "\n")

                for i in range(len(common_steps)):
                    xyz_idx = idx_in_xyz[i]
                    cell_idx = idx_in_cell[i]
                    f.write(f"Direct configuration= {i+1:6d}\n")
                    hLine = self.data['M2_XYZHeaders'][xyz_idx] - 1
                    cart_coords = np.array([[float(p) for p in self.data['M2_RawXYZ'][hLine + 1 + j].split()[1:4]] for j in range(n_atoms)])
                    inv_cell = np.linalg.inv(self.data['M2_CELLData'][cell_idx])
                    frac_coords = (cart_coords @ inv_cell) % 1.0
                    for coord_wrapped in frac_coords:
                        f.write(f"  {coord_wrapped[0]:12.8f} {coord_wrapped[1]:12.8f} {coord_wrapped[2]:12.8f}\n")

            QMessageBox.information(self, "Success", f"XDATCAR exported with {len(common_steps)} frames.")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to export XDATCAR: {str(e)}")

    def open_stats(self):
        poscar = self.data.get('M2_ExportPOSCAR')
        dlg = NeighborStatsDialog(self, poscar)
        dlg.exec()