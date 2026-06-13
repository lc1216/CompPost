import re
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QPushButton, 
                             QLabel, QTextEdit, QFileDialog, QMessageBox, QGroupBox, 
                             QComboBox, QLineEdit, QSpinBox)

class Mod5_BVEL(QWidget):
    """
    Module 5: BVEL Energy Landscape Setup
    [PRO Edition] - Componentized, state-isolated, and signal-driven.
    """
    def __init__(self, tab_left: QWidget, tab_right: QWidget):
        super().__init__()
        
        # 1. State Isolation
        self.raw_lines = []
        self.modified_lines = []
        self.valences = {}
        
        # 2. UI Initialization
        self.init_ui(tab_left, tab_right)

    def init_ui(self, tab_left: QWidget, tab_right: QWidget):
        # ================= Left Panel (Controls) =================
        layout_left = QVBoxLayout(tab_left)
        layout_left.setSpacing(12) 
        
        self.btn_load = QPushButton("📂 1. Load File (.cfl/.cif)")
        self.btn_load.clicked.connect(self._load_file)
        layout_left.addWidget(self.btn_load)
        
        # --- Valence Settings ---
        gb_val = QGroupBox("2. Set Valence")
        lay_val = QGridLayout()
        lay_val.setSpacing(10)
        
        lay_val.addWidget(QLabel("Target Element:"), 0, 0)
        self.cb_elem = QComboBox()
        self.cb_elem.addItem("- Wait -")
        self.cb_elem.currentIndexChanged.connect(self._elem_changed)
        lay_val.addWidget(self.cb_elem, 0, 1)
        
        lay_val.addWidget(QLabel("Valence (e.g. -2):"), 1, 0)
        self.edit_val = QLineEdit()
        self.edit_val.setPlaceholderText("-2")
        lay_val.addWidget(self.edit_val, 1, 1)
        
        self.btn_apply = QPushButton("Apply Valence")
        self.btn_apply.setObjectName("btnWarning")
        self.btn_apply.clicked.connect(self._apply_val)
        lay_val.addWidget(self.btn_apply, 2, 0, 1, 2)
        gb_val.setLayout(lay_val)
        layout_left.addWidget(gb_val)
        
        self.txt_status = QTextEdit()
        self.txt_status.setReadOnly(True)
        self.txt_status.setMaximumHeight(80)
        self.txt_status.setText("Waiting for file...")
        layout_left.addWidget(self.txt_status)
        
        # --- BVEL Parameters ---
        gb_params = QGroupBox("3. BVEL Parameters Setup")
        lay_params = QGridLayout()
        lay_params.setSpacing(8)
        
        lay_params.addWidget(QLabel("Nx:"), 0, 0)
        lay_params.addWidget(QLabel("Ny:"), 0, 1)
        lay_params.addWidget(QLabel("Nz:"), 0, 2)
        
        self.spin_nx = QSpinBox(); self.spin_nx.setRange(10, 1000); self.spin_nx.setValue(90)
        lay_params.addWidget(self.spin_nx, 1, 0)
        
        self.spin_ny = QSpinBox(); self.spin_ny.setRange(10, 1000); self.spin_ny.setValue(150)
        lay_params.addWidget(self.spin_ny, 1, 1)
        
        self.spin_nz = QSpinBox(); self.spin_nz.setRange(10, 1000); self.spin_nz.setValue(220)
        lay_params.addWidget(self.spin_nz, 1, 2)
        
        lay_params.addWidget(QLabel("Target Ion:"), 2, 0)
        lay_params.addWidget(QLabel("Dmax:"), 2, 1)
        lay_params.addWidget(QLabel("Delta:"), 2, 2)
        
        self.cb_target = QComboBox()
        self.cb_target.addItem("- None -")
        lay_params.addWidget(self.cb_target, 3, 0)
        
        self.cb_dmax = QComboBox()
        self.cb_dmax.addItems(["10.0", "8.0"])
        lay_params.addWidget(self.cb_dmax, 3, 1)
        
        self.cb_delta = QComboBox()
        self.cb_delta.addItems(["2.4", "0.2"])
        lay_params.addWidget(self.cb_delta, 3, 2)
        
        gb_params.setLayout(lay_params)
        layout_left.addWidget(gb_params)

        layout_left.addStretch()

        self.btn_preview = QPushButton("🔄 4. Generate Preview")
        self.btn_preview.setObjectName("btnPrimary")
        self.btn_preview.clicked.connect(self._preview)
        layout_left.addWidget(self.btn_preview)
        
        self.btn_export = QPushButton("💾 5. Export File")
        self.btn_export.setObjectName("btnSuccess")
        self.btn_export.clicked.connect(self._export_file)
        layout_left.addWidget(self.btn_export)

        # ================= Right Panel (Previews) =================
        layout_right = QVBoxLayout(tab_right)
        
        gb_orig = QGroupBox("Original File Preview")
        lay_orig = QVBoxLayout()
        self.txt_orig = QTextEdit()
        self.txt_orig.setReadOnly(True)
        self.txt_orig.setObjectName("codePreview")
        lay_orig.addWidget(self.txt_orig)
        gb_orig.setLayout(lay_orig)
        
        gb_mod = QGroupBox("Modified File Preview")
        lay_mod = QVBoxLayout()
        self.txt_mod = QTextEdit()
        self.txt_mod.setReadOnly(True)
        self.txt_mod.setObjectName("codePreview")
        lay_mod.addWidget(self.txt_mod)
        gb_mod.setLayout(lay_mod)
        
        layout_right.addWidget(gb_orig)
        layout_right.addWidget(gb_mod)

    # ================= Business Logic =================
    def _load_file(self):
        parent_window = self.txt_orig.window()
        fname, _ = QFileDialog.getOpenFileName(parent_window, "Select File", "", "Structure Files (*.cfl *.cif);;All Files (*)")
        if not fname: return
        
        with open(fname, 'r', encoding='utf-8') as f:
            lines = [l.strip('\n') for l in f.readlines()]
            
        self.raw_lines = lines
        self.valences = {}
        nx, ny, nz = 90, 90, 90
        
        for line in lines:
            line_str = line.strip()
            if line_str.lower().startswith('cell '):
                nums = [float(x) for x in re.findall(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', line_str)]
                if len(nums) >= 3:
                    nx, ny, nz = int(round(nums[0]) * 10), int(round(nums[1]) * 10), int(round(nums[2]) * 10)
            elif line_str.lower().startswith('atom '):
                parts = line_str.split()
                if len(parts) >= 3:
                    species = parts[2]
                    m = re.match(r'^([A-Za-z]+)(.*)$', species)
                    if m:
                        base_elem, exist_val = m.groups()
                        if base_elem not in self.valences:
                            self.valences[base_elem] = exist_val

        self.spin_nx.setValue(nx)
        self.spin_ny.setValue(ny)
        self.spin_nz.setValue(nz)
        self.txt_orig.setPlainText("\n".join(lines))
        
        self.cb_elem.blockSignals(True)
        self.cb_elem.clear()
        if not self.valences:
            self.cb_elem.addItem("None found")
        else:
            self.cb_elem.addItems(list(self.valences.keys()))
            self.cb_elem.setCurrentIndex(0)
            
        self.cb_elem.blockSignals(False)
        self._elem_changed()
        self._update_status()
        
        QMessageBox.information(parent_window, "Success", "File loaded and cell parameters parsed successfully!")

    def _elem_changed(self):
        curr_elem = self.cb_elem.currentText()
        if curr_elem in self.valences:
            self.edit_val.setText(self.valences[curr_elem])

    def _apply_val(self):
        curr_elem = self.cb_elem.currentText()
        if curr_elem in self.valences:
            self.valences[curr_elem] = self.edit_val.text().strip()
            self._update_status()

    def _update_status(self):
        status_lines = []
        target_items = []
        for elem, val in self.valences.items():
            status_lines.append(f"  {elem:<4s} : {val}")
            target_items.append(f"{elem}{val}")
            
        self.txt_status.setPlainText("\n".join(status_lines))
        self.cb_target.clear()
        if target_items:
            self.cb_target.addItems(target_items)

    def _preview(self):
        if not self.raw_lines: return
        
        mod_lines = []
        remove_keys = ['DISTANCE', 'DMAX', 'BVEL', 'OUTMAP', '!   Bond_STR', '!   Nx, Ny, Nz']
        
        for line in self.raw_lines:
            line_str = line.strip()
            if any(line_str.lower().startswith(k.lower()) for k in remove_keys):
                continue
            if line_str.lower().startswith('atom '):
                m = re.match(r'^(.*?Atom\s+\S+\s+)(\S+)(.*)$', line, re.IGNORECASE)
                if m:
                    pre, species, post = m.groups()
                    m2 = re.match(r'^([A-Za-z]+)', species)
                    if m2:
                        base_elem = m2.group(1)
                        if base_elem in self.valences:
                            line = f"{pre}{base_elem}{self.valences[base_elem]}{post}"
            mod_lines.append(line)
            
        bvel_block = [
            '!   Bond_STR instructions', '!   Nx, Ny, Nz, Species, Dmax, Delta(eV)',
            f"BVEL {self.spin_nx.value()} {self.spin_ny.value()} {self.spin_nz.value()} "
            f"{self.cb_target.currentText()} {self.cb_dmax.currentText()} {self.cb_delta.currentText()}",
            'OUTMAP'
        ]
        
        mod_lines.extend(bvel_block)
        self.modified_lines = mod_lines
        self.txt_mod.setPlainText("\n".join(mod_lines))
        
        QMessageBox.information(self.txt_mod.window(), "Success", "Preview generated, BVEL block appended!")

    def _export_file(self):
        if not self.modified_lines: return
        
        parent_window = self.txt_mod.window()
        fname, _ = QFileDialog.getSaveFileName(parent_window, "Save File", "Modified_BVEL.cfl", "CFL File (*.cfl);;All Files (*)")
        if fname:
            with open(fname, 'w', encoding='utf-8') as f:
                f.write("\n".join(self.modified_lines))
            QMessageBox.information(parent_window, "Success", "Export successful!")