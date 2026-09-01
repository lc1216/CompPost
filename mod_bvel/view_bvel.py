import re
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QPushButton, 
                             QLabel, QTextEdit, QFileDialog, QMessageBox, QGroupBox, 
                             QComboBox, QLineEdit, QSpinBox)

class Mod5_BVEL(QWidget):
    def __init__(self, parent_widget=None):
        super().__init__(parent_widget)
        self.raw_lines = []
        self.modified_lines = []
        self.valences = {}
        self.init_ui()

    def init_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(15, 15, 15, 15)
        main_layout.setSpacing(15)

        panel_left = QWidget(); panel_left.setFixedWidth(380)
        layout_left = QVBoxLayout(panel_left)
        layout_left.setSpacing(10)
        
        self.btn_load = QPushButton("📂 1. Load File (.cfl/.cif)")
        self.btn_load.clicked.connect(self._load_file)
        layout_left.addWidget(self.btn_load)
        
        gb_val = QGroupBox("2. Set Valence Matrix")
        lay_val = QGridLayout(gb_val)
        lay_val.addWidget(QLabel("Target Element:"), 0, 0)
        self.cb_elem = QComboBox(); self.cb_elem.addItem("- Wait -")
        self.cb_elem.currentIndexChanged.connect(self._elem_changed)
        lay_val.addWidget(self.cb_elem, 0, 1)
        
        lay_val.addWidget(QLabel("Valence (e.g. -2):"), 1, 0)
        self.edit_val = QLineEdit(); self.edit_val.setPlaceholderText("-2")
        lay_val.addWidget(self.edit_val, 1, 1)
        
        self.btn_apply = QPushButton("Apply Valence")
        self.btn_apply.setObjectName("btnWarning"); self.btn_apply.clicked.connect(self._apply_val)
        lay_val.addWidget(self.btn_apply, 2, 0, 1, 2)
        layout_left.addWidget(gb_val)
        
        self.txt_status = QTextEdit(); self.txt_status.setReadOnly(True); self.txt_status.setMaximumHeight(75)
        self.txt_status.setText("Waiting for file...")
        layout_left.addWidget(self.txt_status)
        
        gb_params = QGroupBox("3. BVEL Parameters Setup")
        lay_params = QGridLayout(gb_params)
        lay_params.addWidget(QLabel("Nx:"), 0, 0); lay_params.addWidget(QLabel("Ny:"), 0, 1); lay_params.addWidget(QLabel("Nz:"), 0, 2)
        self.spin_nx = QSpinBox(); self.spin_nx.setRange(10, 1000); self.spin_nx.setValue(90)
        self.spin_ny = QSpinBox(); self.spin_ny.setRange(10, 1000); self.spin_ny.setValue(150)
        self.spin_nz = QSpinBox(); self.spin_nz.setRange(10, 1000); self.spin_nz.setValue(220)
        lay_params.addWidget(self.spin_nx, 1, 0); lay_params.addWidget(self.spin_ny, 1, 1); lay_params.addWidget(self.spin_nz, 1, 2)
        
        lay_params.addWidget(QLabel("Target Ion:"), 2, 0); lay_params.addWidget(QLabel("Dmax:"), 2, 1); lay_params.addWidget(QLabel("Delta:"), 2, 2)
        self.cb_target = QComboBox(); self.cb_target.addItem("- None -")
        self.cb_dmax = QComboBox(); self.cb_dmax.addItems(["10.0", "8.0"])
        self.cb_delta = QComboBox(); self.cb_delta.addItems(["2.4", "0.2"])
        lay_params.addWidget(self.cb_target, 3, 0); lay_params.addWidget(self.cb_dmax, 3, 1); lay_params.addWidget(self.cb_delta, 3, 2)
        layout_left.addWidget(gb_params)
        layout_left.addStretch()

        self.btn_preview = QPushButton("🔄 4. Generate BVEL Preview")
        self.btn_preview.setObjectName("btnPrimary"); self.btn_preview.clicked.connect(self._preview)
        layout_left.addWidget(self.btn_preview)
        
        self.btn_export = QPushButton("💾 5. Export Modified File")
        self.btn_export.setObjectName("btnSuccess"); self.btn_export.clicked.connect(self._export_file)
        layout_left.addWidget(self.btn_export)

        panel_right = QWidget(); layout_right = QVBoxLayout(panel_right)
        gb_orig = QGroupBox("Original File Console"); lay_orig = QVBoxLayout(gb_orig)
        self.txt_orig = QTextEdit(); self.txt_orig.setReadOnly(True); self.txt_orig.setObjectName("codePreview")
        lay_orig.addWidget(self.txt_orig); gb_orig.setLayout(lay_orig)
        
        gb_mod = QGroupBox("Modified BVEL Preview"); lay_mod = QVBoxLayout(gb_mod)
        self.txt_mod = QTextEdit(); self.txt_mod.setReadOnly(True); self.txt_mod.setObjectName("codePreview")
        lay_mod.addWidget(self.txt_mod); gb_mod.setLayout(lay_mod)
        
        layout_right.addWidget(gb_orig); layout_right.addWidget(gb_mod)
        main_layout.addWidget(panel_left); main_layout.addWidget(panel_right, 1)

    def _load_file(self):
        fname, _ = QFileDialog.getOpenFileName(self, "Select File", "", "Structure Files (*.cfl *.cif);;All Files (*)")
        if not fname: return
        with open(fname, 'r', encoding='utf-8') as f: lines = [l.strip('\n') for l in f.readlines()]
        self.raw_lines = lines
        self.valences = {}
        for line in lines:
            line_str = line.strip()
            if line_str.lower().startswith('atom '):
                parts = line_str.split()
                if len(parts) >= 3:
                    m = re.match(r'^([A-Za-z]+)(.*)$', parts[2])
                    if m and m.group(1) not in self.valences: self.valences[m.group(1)] = m.group(2)
        self.txt_orig.setPlainText("\n".join(lines))
        self.cb_elem.clear(); self.cb_elem.addItems(list(self.valences.keys()))
        self._update_status()

    def _elem_changed(self):
        curr = self.cb_elem.currentText()
        if curr in self.valences: self.edit_val.setText(self.valences[curr])

    def _apply_val(self):
        curr = self.cb_elem.currentText()
        if curr in self.valences:
            self.valences[curr] = self.edit_val.text().strip()
            self._update_status()

    def _update_status(self):
        status_lines = [f"  {el:<4s} : {v}" for el, v in self.valences.items()]
        self.txt_status.setPlainText("\n".join(status_lines))
        self.cb_target.clear()
        self.cb_target.addItems([f"{el}{v}" for el, v in self.valences.items()])

    def _preview(self):
        if not self.raw_lines: return
        mod_lines = []
        remove_keys = ['DISTANCE', 'DMAX', 'BVEL', 'OUTMAP', '!   Bond_STR', '!   Nx, Ny, Nz']
        for line in self.raw_lines:
            if any(line.strip().lower().startswith(k.lower()) for k in remove_keys): continue
            if line.strip().lower().startswith('atom '):
                m = re.match(r'^(.*?Atom\s+\S+\s+)([A-Za-z]+)(\S*)(.*)$', line, re.IGNORECASE)
                if m and m.group(2) in self.valences:
                    line = f"{m.group(1)}{m.group(2)}{self.valences[m.group(2)]}{m.group(4)}"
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

    def _export_file(self):
        if not self.modified_lines: return
        fname, _ = QFileDialog.getSaveFileName(self, "Save CFL", "Modified_BVEL.cfl", "CFL File (*.cfl)")
        if fname:
            with open(fname, 'w', encoding='utf-8') as f: f.write("\n".join(self.modified_lines))
            QMessageBox.information(self, "Success", "Export successful!")