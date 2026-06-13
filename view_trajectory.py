import numpy as np
import os
import matplotlib
import re
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton, 
                             QLabel, QTextEdit, QFileDialog, QMessageBox, QGroupBox, 
                             QComboBox, QDialog, QGridLayout, QDoubleSpinBox, QTabWidget,
                             QTableWidget, QTableWidgetItem, QHeaderView, QLineEdit, QSplitter)
from PyQt5.QtCore import Qt

# 🛠️ 关键修正：重新定向核心转换工具包
from core_utils import CV_Utils

# Import the new decoupled tabs
from traj.tab1_rdf import Tab1_RDF
from traj.tab2_coord import Tab2_Coord
from traj.tab3_extract import Tab3_Extract

# Ensure Matplotlib uses PyQt5 backend
matplotlib.use('Qt5Agg')
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt

# Try importing scipy for smooth curve fitting (KDE)
try:
    from scipy.stats import gaussian_kde
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

# Use standard sans-serif font for plots
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False


# =======================================================================
# MATLAB Style Unified Coordination & Pair Analysis Dialog (Pure English)
# =======================================================================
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

        # ================= Top: Load External File =================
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

        # ================= Tabs Management =================
        self.tabs = QTabWidget()
        
        # Initialize Decoupled Modules
        self.tab_rdf = Tab1_RDF()
        self.tab_coord = Tab2_Coord() 
        self.tab_extract = Tab3_Extract()
        
        self.tabs.addTab(self.tab_rdf, "📊 Single Atom RDF")
        self.tabs.addTab(self.tab_coord, "📐 Coordination & Pair Analysis (Bonds & Angles)")
        self.tabs.addTab(self.tab_extract, "📦 Polyhedron Cluster Extraction Hub")
        
        main_layout.addWidget(self.tabs)

        # Init Check (Internal Tool Handoff)
        if self.poscar_lines:
            self._process_lines(source_name="Main Window Preview", filepath=None)

    # ================= ⚡ 核心算法层：全格式晶体结构解析系统 (含 CIF, POSCAR, CONTCAR) =================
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

            # Send parsed data downstream to all decoupled tabs
            self.tab_rdf.update_data(self.cell, self.elements, self.coords, self.atom_labels)
            self.tab_coord.update_data(self.cell, self.elements, self.coords, self.atom_labels)
            self.tab_extract.update_data(self.cell, self.elements, self.coords, self.atom_labels)

            self.lbl_status.setText(f"Current Source: {source_name}")

    def _parse_structure(self, filepath=None):
        """🚀 极度健壮的核心解析器：无缝兼容标准 POSCAR、带残余速度区块的 CONTCAR 以及晶胞对称性 CIF"""
        if filepath is None and self.poscar_lines is not None:
            lines = [l.strip() for l in self.poscar_lines if l.strip()]
            scale = float(lines[1])
            cell = np.array([[float(x) for x in line.split()] for line in lines[2:5]]) * scale
            elem_names = lines[5].split()
            elem_counts = [int(x) for x in lines[6].split()]
            elements = []
            for name, count in zip(elem_names, elem_counts): elements.extend([name] * count)
            
            coord_start_idx = 7
            if lines[7].strip().lower().startswith('s'):
                coord_start_idx = 8
            is_direct = lines[coord_start_idx].strip().lower().startswith('d')
            
            coords = []
            for line in lines[coord_start_idx + 1 : coord_start_idx + 1 + sum(elem_counts)]:
                coords.append([float(x) for x in line.split()[:3]])
            coords = np.array(coords)
            if is_direct: coords = coords @ cell
            return cell, np.array(elements), coords

        elif filepath is not None:
            ext = os.path.splitext(filepath)[1].lower()
            filename = os.path.basename(filepath).upper()
            
            try:
                import ase.io
                atoms = ase.io.read(filepath)
                return atoms.cell[:], np.array(atoms.get_chemical_symbols()), atoms.get_positions()
            except ImportError:
                if ext == '.cif':
                    raise ValueError("To parse .cif files, the 'ase' library is strictly required.\nPlease install it via terminal: 'pip install ase'.")
            except Exception as e:
                if ext == '.cif':
                    raise ValueError(f"ASE engine failed to read CIF: {e}")
                    
            if 'POSCAR' in filename or 'CONTCAR' in filename or ext == '.vasp':
                with open(filepath, 'r', encoding='utf-8') as f:
                    lines = [l.strip() for l in f.readlines() if l.strip()]
                scale = float(lines[1])
                cell = np.array([[float(x) for x in line.split()] for line in lines[2:5]]) * scale
                
                try:
                    [int(x) for x in lines[5].split()]
                    raise ValueError("Detected VASP 4 legacy format (missing element names on Line 6). Manual parsing aborted. Please install 'ase' to read legacy files.")
                except ValueError:
                    pass
                    
                elem_names = lines[5].split()
                elem_counts = [int(x) for x in lines[6].split()]
                elements = []
                for name, count in zip(elem_names, elem_counts): elements.extend([name] * count)
                
                coord_start_idx = 7
                if lines[7].strip().lower().startswith('s'):
                    coord_start_idx = 8
                is_direct = lines[coord_start_idx].strip().lower().startswith('d')
                
                coords = []
                for line in lines[coord_start_idx + 1 : coord_start_idx + 1 + sum(elem_counts)]:
                    coords.append([float(x) for x in line.split()[:3]])
                coords = np.array(coords)
                if is_direct: coords = coords @ cell
                return cell, np.array(elements), coords
            else:
                raise ValueError("Unsupported standalone format. Please load POSCAR/CONTCAR, or install 'ase' for universal .cif support.")
                
        return None, None, None


# =======================================================================
# Main Module Class (Pro Edition - Object Instantiable)
# =======================================================================
class Mod2_TrajExtract(QWidget):
    def __init__(self, tab_left: QWidget, tab_right: QWidget):
        super().__init__()
        
        self.data = {
            'M2_RawXYZ': [], 'M2_XYZHeaders': [], 'M2_XYZSteps': [],
            'M2_RawCELL': [], 'M2_CELLSteps': [], 'M2_CELLData': [],
            'M2_ExportPOSCAR': []
        }
        self.handles = {}
        
        self.init_ui(tab_left, tab_right)

    def init_ui(self, tab_left, tab_right):
        layout_left = QVBoxLayout(tab_left)
        
        btn_xyz = QPushButton("📂 1. Load Trajectory (.xyz)")
        btn_xyz.clicked.connect(self.load_xyz)
        lbl_xyz = QLabel("Not Loaded")
        
        btn_cell = QPushButton("📂 2. Load Lattice (.cell)")
        btn_cell.clicked.connect(self.load_cell)
        lbl_cell = QLabel("Not Loaded")

        lay_steps = QHBoxLayout()
        cb_xyz = QComboBox(); cb_xyz.addItem("Step: -")
        cb_cell = QComboBox(); cb_cell.addItem("Step: -")
        lay_steps.addWidget(cb_xyz); lay_steps.addWidget(cb_cell)

        btn_poscar = QPushButton("⚡ Extract Single POSCAR")
        btn_poscar.setObjectName("btnPrimary")
        btn_poscar.clicked.connect(self.extract_poscar)
        
        btn_save = QPushButton("💾 Save POSCAR")
        btn_save.clicked.connect(self.save_poscar)

        btn_xdatcar = QPushButton("💾 Export XDATCAR")
        btn_xdatcar.clicked.connect(self.export_xdatcar)

        btn_stats = QPushButton("🔍 Coordination & Stats")
        btn_stats.setObjectName("btnSuccess")
        btn_stats.clicked.connect(self.open_stats)

        layout_left.addWidget(btn_xyz); layout_left.addWidget(lbl_xyz)
        layout_left.addWidget(btn_cell); layout_left.addWidget(lbl_cell)
        layout_left.addLayout(lay_steps)
        layout_left.addWidget(btn_poscar); layout_left.addWidget(btn_save)
        layout_left.addWidget(btn_xdatcar)
        layout_left.addWidget(btn_stats)
        layout_left.addStretch()

        layout_right = QVBoxLayout(tab_right)
        gb_p = QGroupBox("POSCAR Preview"); lay_p = QVBoxLayout()
        txt_poscar = QTextEdit(); txt_poscar.setReadOnly(True); txt_poscar.setObjectName("codePreview")
        lay_p.addWidget(txt_poscar); gb_p.setLayout(lay_p)
        layout_right.addWidget(gb_p)

        self.handles.update({
            'M2_LblXYZ': lbl_xyz, 'M2_LblCELL': lbl_cell,
            'M2_DropStepXYZ': cb_xyz, 'M2_DropStepCELL': cb_cell,
            'M2_TxtPOSCAR': txt_poscar
        })

    def load_xyz(self):
        fname, _ = QFileDialog.getOpenFileName(self, "Select XYZ", "", "XYZ Files (*.xyz);;All Files (*)")
        if not fname: return
        with open(fname, 'r', encoding='utf-8') as f: lines = [l.strip('\n') for l in f.readlines() if l.strip()]
        headers, steps = CV_Utils.parseXYZSteps(lines)
        if steps:
            self.data['M2_RawXYZ'] = lines; self.data['M2_XYZHeaders'] = headers; self.data['M2_XYZSteps'] = steps
            self.handles['M2_LblXYZ'].setText(os.path.basename(fname))
            self.handles['M2_DropStepXYZ'].clear(); self.handles['M2_DropStepXYZ'].addItems([str(s) for s in steps])

    def load_cell(self):
        fname, _ = QFileDialog.getOpenFileName(self, "Select CELL", "", "Lattice Files (*.cell);;All Files (*)")
        if not fname: return
        with open(fname, 'r', encoding='utf-8') as f: 
            lines = [l.strip('\n') for l in f.readlines() if l.strip()]
            
        valid_lines = [l for l in lines if not l.startswith('#')]
        
        steps, data = CV_Utils.parseCELLSteps(valid_lines)
        if steps:
            self.data['M2_RawCELL'] = valid_lines
            self.data['M2_CELLSteps'] = steps
            self.data['M2_CELLData'] = data
            self.handles['M2_LblCELL'].setText(os.path.basename(fname))
            self.handles['M2_DropStepCELL'].clear()
            self.handles['M2_DropStepCELL'].addItems([str(s) for s in steps])
        else:
            QMessageBox.critical(self, "Error", "Failed to parse steps from the CELL file.")

    def extract_poscar(self):
        xyz_steps = self.data.get('M2_XYZSteps', [])
        cell_steps = self.data.get('M2_CELLSteps', [])
        
        if not xyz_steps or not cell_steps:
            QMessageBox.warning(self, "Warning", "Please load both XYZ and CELL files first!")
            return
            
        idxXYZ = self.handles['M2_DropStepXYZ'].currentIndex()
        idxCELL = self.handles['M2_DropStepCELL'].currentIndex()
        
        hLineXYZ = self.data['M2_XYZHeaders'][idxXYZ] - 1
        N = int(self.data['M2_RawXYZ'][hLineXYZ - 1].strip())
        xyzBlock = self.data['M2_RawXYZ'][hLineXYZ - 1 : hLineXYZ + 1 + N]
        
        cellMat = self.data['M2_CELLData'][idxCELL]
        
        poscar = CV_Utils.buildPOSCARfromXYZandCELL(xyzBlock, cellMat)
        self.data['M2_ExportPOSCAR'] = poscar
        self.handles['M2_TxtPOSCAR'].setPlainText("\n".join(poscar))

    def save_poscar(self):
        poscar = self.data.get('M2_ExportPOSCAR', [])
        if not poscar: 
            QMessageBox.warning(self, "Warning", "No POSCAR generated to save!")
            return
            
        stepXYZ = self.data['M2_XYZSteps'][self.handles['M2_DropStepXYZ'].currentIndex()]
        stepCELL = self.data['M2_CELLSteps'][self.handles['M2_DropStepCELL'].currentIndex()]
        defaultName = f"POSCAR_X{stepXYZ}_C{stepCELL}"
        
        fname, _ = QFileDialog.getSaveFileName(self, "Save POSCAR", defaultName, "VASP POSCAR (*)")
        if fname:
            with open(fname, 'w', encoding='utf-8') as f: 
                f.write("\n".join(poscar))
            QMessageBox.information(self, "Success", "POSCAR saved successfully!")

    def export_xdatcar(self):
        xyz_steps = self.data.get('M2_XYZSteps', [])
        cell_steps = self.data.get('M2_CELLSteps', [])
        
        if not xyz_steps or not cell_steps:
            QMessageBox.warning(self, "Warning", "Please load both XYZ and CELL files first!")
            return

        common_steps, idx_in_xyz, idx_in_cell = np.intersect1d(
            xyz_steps, cell_steps, return_indices=True
        )

        if len(common_steps) == 0:
            QMessageBox.critical(self, "Error", "No matching steps found between XYZ and CELL!")
            return

        fname, _ = QFileDialog.getSaveFileName(self, "Save XDATCAR", "XDATCAR", "VASP XDATCAR (*)")
        if not fname: return

        try:
            with open(fname, 'w', encoding='utf-8') as f:
                first_xyz_idx = idx_in_xyz[0]
                first_cell_idx = idx_in_cell[0]
                
                hLine = self.data['M2_XYZHeaders'][first_xyz_idx] - 1
                n_atoms = int(self.data['M2_RawXYZ'][hLine-1].strip())
                symbols = [self.data['M2_RawXYZ'][hLine + 1 + i].split()[0] for i in range(n_atoms)]
                
                unique_syms = []
                counts = []
                for s in symbols:
                    if not unique_syms or s != unique_syms[-1]:
                        unique_syms.append(s)
                        counts.append(1)
                    else:
                        counts[-1] += 1

                f.write("Generated by Toolkit (XDATCAR)\n")
                f.write("1.0\n")
                base_cell = self.data['M2_CELLData'][first_cell_idx]
                for vec in base_cell:
                    f.write(f"  {vec[0]:12.8f} {vec[1]:12.8f} {vec[2]:12.8f}\n")
                f.write("  " + " ".join(unique_syms) + "\n")
                f.write("  " + " ".join(map(str, counts)) + "\n")

                for i in range(len(common_steps)):
                    xyz_idx = idx_in_xyz[i]
                    cell_idx = idx_in_cell[i]

                    f.write(f"Direct configuration= {i+1:6d}\n")

                    hLine = self.data['M2_XYZHeaders'][xyz_idx] - 1
                    cart_coords = []
                    for j in range(n_atoms):
                        parts = self.data['M2_RawXYZ'][hLine + 1 + j].split()
                        cart_coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
                    
                    current_cell = self.data['M2_CELLData'][cell_idx]
                    
                    inv_cell = np.linalg.inv(current_cell)
                    frac_coords = np.dot(np.array(cart_coords), inv_cell)

                    for coord in frac_coords:
                        coord_wrapped = coord % 1.0 
                        f.write(f"  {coord_wrapped[0]:12.8f} {coord_wrapped[1]:12.8f} {coord_wrapped[2]:12.8f}\n")

            QMessageBox.information(self, "Success", f"XDATCAR exported with {len(common_steps)} frames.")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to export XDATCAR: {str(e)}")

    def open_stats(self):
        poscar = self.data.get('M2_ExportPOSCAR')
        dlg = NeighborStatsDialog(self, poscar)
        dlg.exec_()