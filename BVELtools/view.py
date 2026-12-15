import os
import re
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QPushButton, 
                             QLabel, QTextEdit, QFileDialog, QMessageBox, QGroupBox, 
                             QComboBox, QSpinBox, QDoubleSpinBox, QTableWidget, 
                             QTableWidgetItem, QHeaderView, QSplitter)
from PyQt6.QtCore import Qt

from BVELtools.core import BVELParser, DEFAULT_VALENCES

class BVELMainWidget(QWidget):
    def __init__(self, parent_widget=None):
        super().__init__(parent_widget)
        self.raw_lines = []
        self.modified_lines = []
        self.valences = {}
        self.cell_lengths = [10.0, 10.0, 10.0]
        self.init_ui()

    def init_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(12, 12, 12, 12)
        main_layout.setSpacing(12)

        # ----------------- 左侧参数控制面板 -----------------
        panel_left = QWidget()
        panel_left.setFixedWidth(400)
        layout_left = QVBoxLayout(panel_left)
        layout_left.setSpacing(8)

        # 1. 文件导入
        gb_io = QGroupBox("1. Structure Input & Parsing")
        lay_io = QVBoxLayout(gb_io)
        self.btn_load = QPushButton("📂 Load Structure File (.cfl / .cif / POSCAR)")
        self.btn_load.setFixedHeight(34)
        self.btn_load.clicked.connect(self._load_file)
        lay_io.addWidget(self.btn_load)
        self.lbl_file = QLabel("No structure loaded...")
        self.lbl_file.setStyleSheet("color: #64748b; font-size: 11px;")
        lay_io.addWidget(self.lbl_file)
        layout_left.addWidget(gb_io)

        # 2. 元素价态配置矩阵（表格化）
        gb_val = QGroupBox("2. Valence Matrix & Oxidation States")
        lay_val = QVBoxLayout(gb_val)
        
        self.table_val = QTableWidget(0, 3)
        self.table_val.setHorizontalHeaderLabels(["Element", "Valence", "Default Hint"])
        self.table_val.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table_val.cellChanged.connect(self._on_table_val_changed)
        lay_val.addWidget(self.table_val)

        lay_val_btns = QHBoxLayout()
        self.btn_auto_val = QPushButton("⚡ Auto Fill Defaults")
        self.btn_auto_val.clicked.connect(self._auto_fill_defaults)
        lay_val_btns.addWidget(self.btn_auto_val)
        lay_val.addLayout(lay_val_btns)
        layout_left.addWidget(gb_val)

        # 3. BVEL 动力学网格参数
        gb_params = QGroupBox("3. BVEL Mesh & Simulation Setup")
        lay_params = QGridLayout(gb_params)
        
        lay_params.addWidget(QLabel("Target Mobile Ion:"), 0, 0)
        self.cb_target = QComboBox()
        self.cb_target.addItem("- None -")
        lay_params.addWidget(self.cb_target, 0, 1, 1, 2)

        lay_params.addWidget(QLabel("Grid Res. Δx (Å):"), 1, 0)
        self.spin_res = QDoubleSpinBox()
        self.spin_res.setRange(0.02, 0.5)
        self.spin_res.setValue(0.1)
        self.spin_res.setSingleStep(0.01)
        self.spin_res.valueChanged.connect(self._recalc_mesh)
        lay_params.addWidget(self.spin_res, 1, 1, 1, 2)

        lay_params.addWidget(QLabel("Nx:"), 2, 0)
        lay_params.addWidget(QLabel("Ny:"), 2, 1)
        lay_params.addWidget(QLabel("Nz:"), 2, 2)
        self.spin_nx = QSpinBox(); self.spin_nx.setRange(10, 2000); self.spin_nx.setValue(90)
        self.spin_ny = QSpinBox(); self.spin_ny.setRange(10, 2000); self.spin_ny.setValue(150)
        self.spin_nz = QSpinBox(); self.spin_nz.setRange(10, 2000); self.spin_nz.setValue(220)
        lay_params.addWidget(self.spin_nx, 3, 0)
        lay_params.addWidget(self.spin_ny, 3, 1)
        lay_params.addWidget(self.spin_nz, 3, 2)

        lay_params.addWidget(QLabel("Dmax (Å):"), 4, 0)
        lay_params.addWidget(QLabel("Delta (eV):"), 4, 1)
        self.cb_dmax = QComboBox(); self.cb_dmax.setEditable(True); self.cb_dmax.addItems(["10.0", "8.0", "12.0"])
        self.cb_delta = QComboBox(); self.cb_delta.setEditable(True); self.cb_delta.addItems(["2.4", "0.2", "1.0", "5.0"])
        lay_params.addWidget(self.cb_dmax, 5, 0)
        lay_params.addWidget(self.cb_delta, 5, 1)

        layout_left.addWidget(gb_params)
        layout_left.addStretch()

        # 4. 预览与导出操作
        lay_exec = QHBoxLayout()
        self.btn_preview = QPushButton("🔄 Generate BVEL Preview")
        self.btn_preview.setObjectName("btnPrimary")
        self.btn_preview.setFixedHeight(38)
        self.btn_preview.clicked.connect(self._preview)
        
        self.btn_export = QPushButton("💾 Export .CFL File")
        self.btn_export.setObjectName("btnSuccess")
        self.btn_export.setFixedHeight(38)
        self.btn_export.clicked.connect(self._export_file)
        
        lay_exec.addWidget(self.btn_preview)
        lay_exec.addWidget(self.btn_export)
        layout_left.addLayout(lay_exec)

        # ----------------- 右侧双栏文本控制台 -----------------
        panel_right = QWidget()
        layout_right = QVBoxLayout(panel_right)
        layout_right.setContentsMargins(0, 0, 0, 0)

        splitter = QSplitter(Qt.Orientation.Vertical)
        
        gb_orig = QGroupBox("Original File Buffer (Source)")
        lay_orig = QVBoxLayout(gb_orig)
        self.txt_orig = QTextEdit(); self.txt_orig.setReadOnly(True)
        lay_orig.addWidget(self.txt_orig)
        splitter.addWidget(gb_orig)

        gb_mod = QGroupBox("Target BVEL CFL Instructions Console")
        lay_mod = QVBoxLayout(gb_mod)
        self.txt_mod = QTextEdit(); self.txt_mod.setReadOnly(True)
        lay_mod.addWidget(self.txt_mod)
        splitter.addWidget(gb_mod)
        
        splitter.setSizes([350, 450])
        layout_right.addWidget(splitter)

        main_layout.addWidget(panel_left)
        main_layout.addWidget(panel_right, 1)

    def _load_file(self):
        fname, _ = QFileDialog.getOpenFileName(
            self, "Select Structure File", "", 
            "All Structure Files (*.cfl *.cif POSCAR* CONTCAR*);;CFL Files (*.cfl);;CIF Files (*.cif);;All Files (*)"
        )
        if not fname: return
        try:
            details = BVELParser.parse_structure_details(fname)
            if not details['cell_found']:
                QMessageBox.warning(
                    self, "Cell Not Found",
                    "Could not determine the unit-cell parameters from this file.\n"
                    "Install pymatgen for CIF/POSCAR support, or use a CFL file with a "
                    "'Cell a b c ...' line. Loading aborted to avoid a wrong grid.")
                return
            lines, valences, cell_lens = details['lines'], details['valences'], details['cell_lengths']
            self.raw_lines = lines
            self.valences = valences
            self.cell_lengths = cell_lens
            suffix = '' if details['used_pymatgen'] else ' [text fallback]'
            self.lbl_file.setText(
                f"File: {os.path.basename(fname)} (a={cell_lens[0]:.2f}, b={cell_lens[1]:.2f}, c={cell_lens[2]:.2f} Å){suffix}")
            angles = details.get('angles') or [90.0, 90.0, 90.0]
            self.lbl_file.setToolTip(
                f"Lattice angles: α={angles[0]:.2f}°, β={angles[1]:.2f}°, γ={angles[2]:.2f}°. "
                "Mesh sizes use a/b/c lengths (orthogonal approximation).")
            self.txt_orig.setPlainText("\n".join(lines[:1000]))
            self._rebuild_val_table()
            self._recalc_mesh()
            self._preview()
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load structure:\n{str(e)}")

    def _rebuild_val_table(self):
        self.table_val.blockSignals(True)
        self.table_val.setRowCount(len(self.valences))
        for r, (elem, val) in enumerate(self.valences.items()):
            self.table_val.setItem(r, 0, QTableWidgetItem(elem))
            self.table_val.item(r, 0).setFlags(Qt.ItemFlag.ItemIsEnabled)
            
            self.table_val.setItem(r, 1, QTableWidgetItem(str(val)))
            self.table_val.setItem(r, 2, QTableWidgetItem(DEFAULT_VALENCES.get(elem, "N/A")))
            self.table_val.item(r, 2).setFlags(Qt.ItemFlag.ItemIsEnabled)
            for c in range(3):
                self.table_val.item(r, c).setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        self.table_val.blockSignals(False)
        self._update_target_ion_combo()

    def _on_table_val_changed(self, row, col):
        if col == 1:
            elem = self.table_val.item(row, 0).text()
            val_text = self.table_val.item(row, 1).text().strip()
            try:
                normalized = BVELParser.normalize_valence(val_text)
            except ValueError as exc:
                QMessageBox.warning(self, "Invalid Oxidation State", str(exc))
                old = str(self.valences.get(elem, DEFAULT_VALENCES.get(elem, "+1")))
                self.table_val.blockSignals(True)
                self.table_val.item(row, 1).setText(old)
                self.table_val.blockSignals(False)
                return
            self.valences[elem] = normalized
            if normalized != val_text:
                self.table_val.blockSignals(True)
                self.table_val.item(row, 1).setText(normalized)
                self.table_val.blockSignals(False)
            self._update_target_ion_combo()

    def _auto_fill_defaults(self):
        for elem in self.valences:
            self.valences[elem] = DEFAULT_VALENCES.get(elem, "+1")
        self._rebuild_val_table()

    def _update_target_ion_combo(self):
        curr_target = self.cb_target.currentText()
        self.cb_target.clear()
        candidates = []
        for el, v in self.valences.items():
            candidates.append(f"{el}{v}")
        self.cb_target.addItems(candidates)
        if curr_target in candidates:
            self.cb_target.setCurrentText(curr_target)

    def _recalc_mesh(self):
        res = self.spin_res.value()
        nx, ny, nz = BVELParser.calculate_adaptive_mesh(self.cell_lengths, res)
        self.spin_nx.setValue(nx)
        self.spin_ny.setValue(ny)
        self.spin_nz.setValue(nz)

    def _preview(self):
        if not self.raw_lines: return
        mod_lines = []
        remove_keys = ['DISTANCE', 'DMAX', 'BVEL', 'OUTMAP', '!   Bond_STR', '!   Nx, Ny, Nz']
        
        # 兼容性清洗与重构
        for line in self.raw_lines:
            if any(line.strip().lower().startswith(k.lower()) for k in remove_keys):
                continue
            if line.strip().lower().startswith('atom '):
                # 逐 token 重写元素/价态：解析 "Atom <idx> <Species> x y z"，\n                # 仅替换物种 token 为 "Element+价态"，保留其余坐标与格式，\n                # 避免用正则拼接时在元素与电荷以空格分隔的情况下产生多余的 "+"。\n                toks = line.split()
                if len(toks) >= 3:
                    m_elem = re.match(r'^([A-Za-z]+)', toks[2])
                    elem = m_elem.group(1) if m_elem else toks[2]
                    if elem in self.valences:
                        toks[2] = f"{elem}{self.valences[elem]}"
                        line = " ".join(toks)
            mod_lines.append(line)

        target_ion = self.cb_target.currentText()
        bvel_block = [
            '',
            '! =========================================================================',
            '!   Bond_STR / BVEL Transport Landscape Instructions',
            '!   Syntax: BVEL Nx Ny Nz Species Dmax Delta(eV)',
            '! =========================================================================',
            f"BVEL {self.spin_nx.value()} {self.spin_ny.value()} {self.spin_nz.value()} "
            f"{target_ion} {self.cb_dmax.currentText()} {self.cb_delta.currentText()}",
            'OUTMAP',
            '! ========================================================================='
        ]
        mod_lines.extend(bvel_block)
        self.modified_lines = mod_lines
        self.txt_mod.setPlainText("\n".join(mod_lines))

    def _export_file(self):
        if not self.modified_lines:
            self._preview()
        if not self.modified_lines: return
        
        fname, _ = QFileDialog.getSaveFileName(self, "Save Modified CFL", "Modified_BVEL.cfl", "FullProf CFL Files (*.cfl);;All Files (*)")
        if fname:
            with open(fname, 'w', encoding='utf-8') as f:
                f.write("\n".join(self.modified_lines) + "\n")
            QMessageBox.information(self, "Success", f"BVEL file saved successfully to:\n{os.path.basename(fname)}")