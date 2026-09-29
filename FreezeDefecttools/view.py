import os
import random
import numpy as np
from collections import defaultdict
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, 
                             QPushButton, QLabel, QTextEdit, QFileDialog, 
                             QMessageBox, QGroupBox, QComboBox, QDoubleSpinBox, 
                             QSpinBox, QCheckBox, QTabWidget)
from PyQt6.QtCore import Qt

from FreezeDefecttools.utils import FreezeDefectParser

class FreezeDefectMainWidget(QWidget):
    def __init__(self, parent_widget=None):
        super().__init__(parent_widget)
        self.source_lines = []
        self.export_lines = []
        self.elem_list = []
        self.elem_counts = []
        self.is_inp = False
        self.coord_start = 1
        
        self.pending_del_indices = []
        self.pending_del_elem_idx = 0
        self.pending_del_num = 0
        self.current_cell = None
        
        self.init_ui()

    def init_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(12, 12, 12, 12)
        main_layout.setSpacing(12)

        # ----------------- 左侧控制面板 -----------------
        panel_left = QWidget()
        panel_left.setFixedWidth(400)
        layout_left = QVBoxLayout(panel_left)
        layout_left.setSpacing(8)
        
        # 1. 结构载入与对称性识别
        gb_load = QGroupBox("1. Structure Input & Symmetry")
        lay_load = QVBoxLayout(gb_load)
        self.btn_load = QPushButton("📂 Load POSCAR, CIF or CP2K .inp")
        self.btn_load.setFixedHeight(34)
        self.btn_load.clicked.connect(self.load_file)
        self.lbl_file = QLabel("Not Loaded")
        self.lbl_spg = QLabel("Spacegroup: N/A")
        self.lbl_spg.setStyleSheet("color: #0284c7; font-weight: bold;")
        lay_load.addWidget(self.btn_load)
        lay_load.addWidget(self.lbl_file)
        lay_load.addWidget(self.lbl_spg)
        layout_left.addWidget(gb_load)

        # 2. 超胞扩胞矩阵
        gb_super = QGroupBox("2. Supercell Expansion (Nx, Ny, Nz)")
        lay_super = QGridLayout(gb_super)
        self.spin_sc_x = QSpinBox(); self.spin_sc_x.setRange(1, 10); self.spin_sc_x.setValue(1)
        self.spin_sc_y = QSpinBox(); self.spin_sc_y.setRange(1, 10); self.spin_sc_y.setValue(1)
        self.spin_sc_z = QSpinBox(); self.spin_sc_z.setRange(1, 10); self.spin_sc_z.setValue(1)
        lay_super.addWidget(QLabel("Nx:"), 0, 0); lay_super.addWidget(self.spin_sc_x, 0, 1)
        lay_super.addWidget(QLabel("Ny:"), 0, 2); lay_super.addWidget(self.spin_sc_y, 0, 3)
        lay_super.addWidget(QLabel("Nz:"), 0, 4); lay_super.addWidget(self.spin_sc_z, 0, 5)
        self.btn_exec_sc = QPushButton("✨ Expand Supercell")
        self.btn_exec_sc.clicked.connect(self.calc_supercell)
        lay_super.addWidget(self.btn_exec_sc, 1, 0, 1, 6)
        layout_left.addWidget(gb_super)

        # 3. 空间动力学冻结 (Selective Dynamics)
        gb_freeze = QGroupBox("3. Spatial Freeze (Selective Dynamics)")
        lay_freeze = QGridLayout(gb_freeze)
        lay_freeze.addWidget(QLabel("Filter Axis:"), 0, 0)
        self.cb_axis = QComboBox(); self.cb_axis.addItems(["X", "Y", "Z"]); self.cb_axis.setCurrentText("Z")
        lay_freeze.addWidget(self.cb_axis, 0, 1)
        lay_freeze.addWidget(QLabel("Target Element:"), 1, 0)
        self.cb_freeze_elem = QComboBox(); self.cb_freeze_elem.addItem("- None -")
        lay_freeze.addWidget(self.cb_freeze_elem, 1, 1)

        lay_freeze.addWidget(QLabel("Min (Å):"), 2, 0)
        self.spin_min = QDoubleSpinBox(); self.spin_min.setRange(-999, 999); self.spin_min.setValue(-10.0)
        lay_freeze.addWidget(self.spin_min, 2, 1)
        lay_freeze.addWidget(QLabel("Max (Å):"), 3, 0)
        self.spin_max = QDoubleSpinBox(); self.spin_max.setRange(-999, 999); self.spin_max.setValue(5.0)
        lay_freeze.addWidget(self.spin_max, 3, 1)

        # 各向异性三轴自由度冻结选择
        lay_dof = QHBoxLayout()
        self.chk_fx = QCheckBox("Freeze X"); self.chk_fx.setChecked(True)
        self.chk_fy = QCheckBox("Freeze Y"); self.chk_fy.setChecked(True)
        self.chk_fz = QCheckBox("Freeze Z"); self.chk_fz.setChecked(True)
        lay_dof.addWidget(self.chk_fx); lay_dof.addWidget(self.chk_fy); lay_dof.addWidget(self.chk_fz)
        lay_freeze.addLayout(lay_dof, 4, 0, 1, 2)

        self.btn_exec_freeze = QPushButton("❄️ Inject Selective Dynamics Tags")
        self.btn_exec_freeze.setObjectName("btnPrimary"); self.btn_exec_freeze.clicked.connect(self.calc_freeze)
        lay_freeze.addWidget(self.btn_exec_freeze, 5, 0, 1, 2)
        layout_left.addWidget(gb_freeze)

        # 4. 缺陷与掺杂工程标签页 (空位 / 掺杂替换)
        gb_defect = QGroupBox("4. Defect & Doping Engineering")
        lay_defect_wrap = QVBoxLayout(gb_defect)
        self.tab_defect = QTabWidget()

        # Tab 4a: 空位删除
        w_vac = QWidget()
        lay_vac = QGridLayout(w_vac)
        lay_vac.addWidget(QLabel("Host Element:"), 0, 0)
        self.cb_del_elem = QComboBox(); self.cb_del_elem.addItem("- None -")
        lay_vac.addWidget(self.cb_del_elem, 0, 1)
        lay_vac.addWidget(QLabel("Vac. Count:"), 1, 0)
        self.spin_del_count = QSpinBox(); self.spin_del_count.setRange(0, 9999)
        lay_vac.addWidget(self.spin_del_count, 1, 1)
        lay_vac_btns = QHBoxLayout()
        self.btn_preview_del = QPushButton("👀 Preview Vacancies"); self.btn_preview_del.clicked.connect(self.preview_defect)
        self.btn_exec_del = QPushButton("💥 Execute Vacancy"); self.btn_exec_del.setObjectName("btnPrimary"); self.btn_exec_del.clicked.connect(self.calc_defect)
        lay_vac_btns.addWidget(self.btn_preview_del); lay_vac_btns.addWidget(self.btn_exec_del)
        lay_vac.addLayout(lay_vac_btns, 2, 0, 1, 2)
        self.tab_defect.addTab(w_vac, "Vacancy (空位)")

        # Tab 4b: 元素替换/掺杂
        w_dop = QWidget()
        lay_dop = QGridLayout(w_dop)
        lay_dop.addWidget(QLabel("Host Element:"), 0, 0)
        self.cb_dop_host = QComboBox(); self.cb_dop_host.addItem("- None -")
        lay_dop.addWidget(self.cb_dop_host, 0, 1)
        lay_dop.addWidget(QLabel("Dopant Species:"), 1, 0)
        self.cb_dopant = QComboBox(); self.cb_dopant.setEditable(True)
        self.cb_dopant.addItems(["Fe", "Co", "Ni", "Mn", "V", "Cr", "Al", "Mg", "Ti", "Zn"])
        lay_dop.addWidget(self.cb_dopant, 1, 1)
        lay_dop.addWidget(QLabel("Dopant Count:"), 2, 0)
        self.spin_dop_count = QSpinBox(); self.spin_dop_count.setRange(1, 9999); self.spin_dop_count.setValue(1)
        lay_dop.addWidget(self.spin_dop_count, 2, 1)
        self.btn_exec_dop = QPushButton("✨ Execute Doping / Substitution")
        self.btn_exec_dop.setObjectName("btnPrimary")
        self.btn_exec_dop.clicked.connect(self.calc_doping)
        lay_dop.addWidget(self.btn_exec_dop, 3, 0, 1, 2)
        self.tab_defect.addTab(w_dop, "Doping (掺杂替换)")

        lay_defect_wrap.addWidget(self.tab_defect)
        layout_left.addWidget(gb_defect)
        layout_left.addStretch()

        self.btn_export = QPushButton("💾 Export Current Structure")
        self.btn_export.setObjectName("btnSuccess"); self.btn_export.setFixedHeight(38)
        self.btn_export.clicked.connect(self.export_file)
        layout_left.addWidget(self.btn_export)

        # ----------------- 右侧预览控制台 -----------------
        panel_right = QWidget()
        lay_right = QVBoxLayout(panel_right)
        gb_preview = QGroupBox("Structure Real-Time Preview Console")
        lay_preview = QVBoxLayout(gb_preview)
        self.txt_preview = QTextEdit()
        self.txt_preview.setReadOnly(True)
        self.txt_preview.setObjectName("codePreview")
        lay_preview.addWidget(self.txt_preview)
        gb_preview.setLayout(lay_preview)
        lay_right.addWidget(gb_preview)

        main_layout.addWidget(panel_left)
        main_layout.addWidget(panel_right, 1)

    def _update_preview(self, lines, blue_idx=None, red_idx=None):
        if blue_idx is None: blue_idx = []
        if red_idx is None: red_idx = []
        html_lines = []
        for i, line in enumerate(lines):
            safe = line.replace('<', '<').replace('>', '>')
            if i in blue_idx:
                html_lines.append(f'{safe}')
            elif i in red_idx:
                html_lines.append(f'{safe}   ❌ [To be deleted]')
            else:
                html_lines.append(safe)
        self.txt_preview.setHtml(f'{"".join(html_lines)}')

    def load_file(self):
        fname, _ = QFileDialog.getOpenFileName(self, "Select Structure File", "", "All Supported (*.vasp *.cif *.inp POSCAR* CONTCAR*);;All Files (*)")
        if not fname: return
        ext = os.path.splitext(fname)[1].lower()
        if ext == '.cif' or (ext != '.inp' and not fname.upper().endswith('INP')):
            try:
                cell, symbols, coords = FreezeDefectParser.universal_read_structure(fname)
                self.current_cell = cell
                spg_str = FreezeDefectParser.get_spacegroup_info(cell, list(symbols), coords)
                self.lbl_spg.setText(f"Spacegroup: {spg_str}")
                
                unique_elems, counts = [], []
                for s in symbols:
                    if not unique_elems or s != unique_elems[-1]:
                        unique_elems.append(s); counts.append(1)
                    else:
                        counts[-1] += 1
                        
                lines = [f"Imported from {os.path.basename(fname)}", "1.0"]
                for row in cell: lines.append(f"  {row[0]:16.8f}  {row[1]:16.8f}  {row[2]:16.8f}")
                lines.append("  " + "  ".join(unique_elems))
                lines.append("  " + "  ".join(map(str, counts)))
                lines.append("Cartesian")
                for c in coords: lines.append(f"  {c[0]:16.8f}  {c[1]:16.8f}  {c[2]:16.8f}")
                
                self.source_lines = lines
                self.is_inp = False
                coord_start, _ = FreezeDefectParser.findCoordStart(lines)
                self.coord_start = coord_start - 1
                self.elem_list, self.elem_counts = unique_elems, counts
                self._sync_dropdowns(f"Universal ({sum(counts)} atoms)")
                return
            except Exception:
                pass

        with open(fname, 'r', encoding='utf-8') as f:
            lines = [l.strip('\n') for l in f.readlines()]
            
        self.source_lines = lines
        self.is_inp = fname.lower().endswith('.inp') or any('&COORD' in l.upper() for l in lines)
        try:
            if self.is_inp:
                coord_start = next(i for i, l in enumerate(lines) if '&COORD' in l.upper()) + 1
                coord_end = next(i for i, l in enumerate(lines[coord_start:]) if '&END COORD' in l.upper()) + coord_start
                elems, counts = [], []
                for line in lines[coord_start:coord_end]:
                    pts = line.strip().split()
                    if len(pts) < 4: continue
                    sym = pts[0]
                    if sym not in elems: elems.append(sym); counts.append(1)
                    else: counts[elems.index(sym)] += 1
                self.coord_start = coord_start
                self.elem_list, self.elem_counts = elems, counts
                self.lbl_spg.setText("Spacegroup: CP2K Coordinate Block")
                self._sync_dropdowns("CP2K .inp")
            else:
                pdata = FreezeDefectParser.parsePOSCARFull(lines)
                self.coord_start, _ = FreezeDefectParser.findCoordStart(lines)
                self.coord_start -= 1
                self.elem_list, self.elem_counts, self.current_cell = pdata['elements'], pdata['counts'], pdata['lattice']
                self.lbl_spg.setText(f"Spacegroup: {FreezeDefectParser.get_spacegroup_info(pdata['lattice'], pdata['symbols'], pdata['coords'])}")
                self._sync_dropdowns("POSCAR")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Parse error: {e}")

    def _sync_dropdowns(self, mode_str):
        self.cb_freeze_elem.clear(); self.cb_freeze_elem.addItems(["- None -"] + self.elem_list)
        self.cb_del_elem.clear(); self.cb_del_elem.addItems(["- None -"] + self.elem_list)
        self.cb_dop_host.clear(); self.cb_dop_host.addItems(["- None -"] + self.elem_list)
        self.lbl_file.setText(f"[{mode_str}] Loaded ({sum(self.elem_counts)} atoms)")
        self._update_preview(self.source_lines)

    def calc_supercell(self):
        if not self.source_lines or self.is_inp: return
        nx, ny, nz = self.spin_sc_x.value(), self.spin_sc_y.value(), self.spin_sc_z.value()
        if nx == 1 and ny == 1 and nz == 1: return
        try:
            pdata = FreezeDefectParser.parsePOSCARFull(self.source_lines)
            lattice, coords, symbols = pdata['lattice'], pdata['coords'], pdata['symbols']
            new_lattice = np.array([lattice[0] * nx, lattice[1] * ny, lattice[2] * nz])
            new_symbols, new_coords = [], []
            for ix in range(nx):
                for iy in range(ny):
                    for iz in range(nz):
                        shift = ix * lattice[0] + iy * lattice[1] + iz * lattice[2]
                        for sym, c in zip(symbols, coords):
                            new_symbols.append(sym); new_coords.append(c + shift)
                            
            grouped = defaultdict(list)
            for s, c in zip(new_symbols, new_coords): grouped[s].append(c)
            unique_elems = list(grouped.keys())
            counts = [len(grouped[s]) for s in unique_elems]
            
            lines = [f"Supercell ({nx}x{ny}x{nz})", "1.0"]
            for row in new_lattice: lines.append(f"  {row[0]:16.8f}  {row[1]:16.8f}  {row[2]:16.8f}")
            lines.append("  " + "  ".join(unique_elems))
            lines.append("  " + "  ".join(map(str, counts)))
            lines.append("Cartesian")
            for s in unique_elems:
                for c in grouped[s]: lines.append(f"  {c[0]:16.8f}  {c[1]:16.8f}  {c[2]:16.8f}")
                
            self.source_lines = lines
            self.elem_list = unique_elems
            self.elem_counts = counts
            self.coord_start, _ = FreezeDefectParser.findCoordStart(lines)
            self.coord_start -= 1
            self.current_cell = new_lattice
            self._sync_dropdowns(f"Supercell {nx}x{ny}x{nz}")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Expansion failed: {e}")

    def calc_freeze(self):
        if not self.source_lines: return
        try:
            lines, elems, counts = list(self.source_lines), self.elem_list, self.elem_counts
            axis_map = {'X': 1, 'Y': 2, 'Z': 3}
            ax_idx = axis_map[self.cb_axis.currentText()]
            min_val, max_val = sorted([self.spin_min.value(), self.spin_max.value()])
            freeze_elem = self.cb_freeze_elem.currentText()
            coord_start = self.coord_start

            # 自由度标签生成
            tag_x = "F" if self.chk_fx.isChecked() else "T"
            tag_y = "F" if self.chk_fy.isChecked() else "T"
            tag_z = "F" if self.chk_fz.isChecked() else "T"
            active_flag = f"    {tag_x}   {tag_y}   {tag_z}"

            if self.is_inp:
                coord_lines = lines[coord_start : coord_start + sum(counts)]
                freeze_indices = [i + 1 for i, l in enumerate(coord_lines) if (min_val <= float(l.split()[ax_idx]) <= max_val) or (l.split()[0] == freeze_elem)]
                if not freeze_indices: return
                list_strs = ["      LIST " + " ".join(map(str, freeze_indices[i:i+15])) for i in range(0, len(freeze_indices), 15)]
                motion_block = ['  &CONSTRAINT', '    &FIXED_ATOMS', f'      COMPONENTS {self.cb_axis.currentText()}'] + list_strs + ['    &END FIXED_ATOMS', '  &END CONSTRAINT']
                idx_motion = next((i for i, l in enumerate(lines) if '&MOTION' in l.upper()), None)
                export_lines = (lines + ['&MOTION'] + motion_block + ['&END MOTION']) if idx_motion is None else (lines[:idx_motion+1] + motion_block + lines[idx_motion+1:])
                self.export_lines = export_lines
                self._update_preview(export_lines)
            else:
                coord_lines = lines[coord_start : coord_start + sum(counts)]
                new_coord_lines, blue_idx = [], []
                curr_elem_idx, atom_count_in_elem = 0, 0
                for i, line in enumerate(coord_lines):
                    atom_count_in_elem += 1
                    if atom_count_in_elem > counts[curr_elem_idx]:
                        curr_elem_idx += 1; atom_count_in_elem = 1
                    pts = line.strip().split()
                    val = float(pts[ax_idx - 1])
                    is_freeze = (min_val <= val <= max_val) or (elems[curr_elem_idx] == freeze_elem)
                    flag = active_flag if is_freeze else "    T   T   T"
                    new_coord_lines.append(f"  {float(pts[0]):12.8f}  {float(pts[1]):12.8f}  {float(pts[2]):12.8f}" + flag)
                    if is_freeze: blue_idx.append(9 + i)
                    
                export_lines = lines[:5]
                valid_idx = [i for i, c in enumerate(counts) if c > 0]
                export_lines.append("   " + "   ".join([elems[i] for i in valid_idx]))
                export_lines.append("   " + "   ".join([str(counts[i]) for i in valid_idx]))
                export_lines.append("Selective dynamics\nCartesian")
                export_lines.extend(new_coord_lines)
                self.export_lines = export_lines
                self._update_preview(export_lines, blue_idx=blue_idx)
            QMessageBox.information(self, "Success", f"Selective Dynamics injected with flags [{tag_x} {tag_y} {tag_z}]!")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Execution failed: {str(e)}")

    def preview_defect(self):
        if not self.source_lines: return
        del_elem, del_num = self.cb_del_elem.currentText(), self.spin_del_count.value()
        if del_elem == "- None -" or del_num <= 0 or del_elem not in self.elem_list: return
        elem_idx = self.elem_list.index(del_elem)
        if del_num >= self.elem_counts[elem_idx]: return
        coord_start = self.coord_start
        if self.is_inp:
            elem_line_indices = [i for i in range(coord_start, coord_start + sum(self.elem_counts)) if self.source_lines[i].strip().split()[0] == del_elem]
            abs_del = sorted(random.sample(elem_line_indices, del_num))
        else:
            start_idx = sum(self.elem_counts[:elem_idx])
            abs_del = [coord_start + start_idx + x for x in sorted(random.sample(range(self.elem_counts[elem_idx]), del_num))]
        self.pending_del_indices, self.pending_del_elem_idx, self.pending_del_num = abs_del, elem_idx, del_num
        self._update_preview(self.source_lines, red_idx=abs_del)

    def calc_defect(self):
        if not self.pending_del_indices:
            self.preview_defect()
        if not self.pending_del_indices: return
        lines = list(self.source_lines)
        for idx in sorted(self.pending_del_indices, reverse=True): del lines[idx]
        self.elem_counts[self.pending_del_elem_idx] -= self.pending_del_num
        if not self.is_inp:
            valid_idx = [i for i, c in enumerate(self.elem_counts) if c > 0]
            lines[5] = "   " + "   ".join([self.elem_list[i] for i in valid_idx])
            lines[6] = "   " + "   ".join([str(self.elem_counts[i]) for i in valid_idx])
        self.source_lines, self.export_lines, self.pending_del_indices = lines, lines, []
        self._sync_dropdowns("Defected Structure")

    def calc_doping(self):
        """元素掺杂替换工程"""
        if not self.source_lines or self.is_inp:
            QMessageBox.warning(self, "Warning", "Doping feature is currently optimized for VASP/POSCAR mode.")
            return
        host_elem = self.cb_dop_host.currentText()
        dopant = self.cb_dopant.currentText().strip()
        count = self.spin_dop_count.value()

        if host_elem == "- None -" or not dopant or host_elem not in self.elem_list:
            QMessageBox.warning(self, "Warning", "Please specify valid host and dopant species.")
            return

        host_idx = self.elem_list.index(host_elem)
        if count >= self.elem_counts[host_idx]:
            QMessageBox.warning(self, "Warning", "Dopant count cannot exceed host atom quantity!")
            return

        try:
            pdata = FreezeDefectParser.parsePOSCARFull(self.source_lines)
            symbols = list(pdata['symbols'])
            coords = pdata['coords']
            lattice = pdata['lattice']

            host_atom_indices = [i for i, s in enumerate(symbols) if s == host_elem]
            replace_indices = random.sample(host_atom_indices, count)

            for idx in replace_indices:
                symbols[idx] = dopant

            # 重新按元素重排归类
            grouped = defaultdict(list)
            for s, c in zip(symbols, coords):
                grouped[s].append(c)

            unique_elems = list(grouped.keys())
            counts = [len(grouped[s]) for s in unique_elems]

            lines = [f"Doped: {host_elem}->{dopant} (x{count})", "1.0"]
            for row in lattice: lines.append(f"  {row[0]:16.8f}  {row[1]:16.8f}  {row[2]:16.8f}")
            lines.append("  " + "  ".join(unique_elems))
            lines.append("  " + "  ".join(map(str, counts)))
            lines.append("Cartesian")
            for s in unique_elems:
                for c in grouped[s]: lines.append(f"  {c[0]:16.8f}  {c[1]:16.8f}  {c[2]:16.8f}")

            self.source_lines, self.export_lines = lines, lines
            self.elem_list, self.elem_counts = unique_elems, counts
            self.coord_start, _ = FreezeDefectParser.findCoordStart(lines)
            self.coord_start -= 1
            self._sync_dropdowns(f"Doped {dopant}")
            QMessageBox.information(self, "Success", f"Substituted {count} atoms of [{host_elem}] with [{dopant}]!")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Doping failed: {e}")

    def export_file(self):
        lines = self.export_lines if self.export_lines else self.source_lines
        if not lines: return
        ext = "inp" if self.is_inp else "vasp"
        fname, _ = QFileDialog.getSaveFileName(self, "Export Structure", f"Structure_mod.{ext}", f"Structure (*.{ext})")
        if fname:
            with open(fname, 'w', encoding='utf-8') as f: f.write("\n".join(lines))
            QMessageBox.information(self, "Success", "Export successful!")