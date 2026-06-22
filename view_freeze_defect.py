import os
import random
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, 
                             QPushButton, QLabel, QTextEdit, QFileDialog, 
                             QMessageBox, QGroupBox, QComboBox, QDoubleSpinBox, QSpinBox)
# 🛠️ 关键修正：重新定向核心转换工具包
from core_utils import CV_Utils

class Mod3_Freeze(QWidget):
    def __init__(self, tab_left: QWidget, tab_right: QWidget):
        super().__init__()
        
        self.source_lines = []
        self.export_lines = []
        self.elem_list = []
        self.elem_counts = []
        self.is_inp = False
        self.coord_start = 1
        
        self.pending_del_indices = []
        self.pending_del_elem_idx = 0
        self.pending_del_num = 0
        
        self.init_ui(tab_left, tab_right)

    def init_ui(self, tab_left: QWidget, tab_right: QWidget):
        layout_left = QVBoxLayout(tab_left)
        layout_left.setSpacing(12) 
        
        self.btn_load = QPushButton("📂 Load POSCAR or .inp")
        self.btn_load.clicked.connect(self.load_file)
        self.lbl_file = QLabel("Not Loaded")
        
        gb_freeze = QGroupBox("🧊 1. Spatial Freeze")
        lay_freeze = QGridLayout()
        lay_freeze.setSpacing(8)
        
        lay_freeze.addWidget(QLabel("Axis:"), 0, 0)
        self.cb_axis = QComboBox()
        self.cb_axis.addItems(["X", "Y", "Z"])
        self.cb_axis.setCurrentText("Z")
        lay_freeze.addWidget(self.cb_axis, 0, 1)
        
        lay_freeze.addWidget(QLabel("Freeze Element:"), 1, 0)
        self.cb_freeze_elem = QComboBox()
        self.cb_freeze_elem.addItem("- None -")
        lay_freeze.addWidget(self.cb_freeze_elem, 1, 1)
        
        lay_freeze.addWidget(QLabel("Min Range:"), 2, 0)
        self.spin_min = QDoubleSpinBox()
        self.spin_min.setRange(-999, 999)
        lay_freeze.addWidget(self.spin_min, 2, 1)
        
        lay_freeze.addWidget(QLabel("Max Range:"), 3, 0)
        self.spin_max = QDoubleSpinBox()
        self.spin_max.setRange(-999, 999)
        lay_freeze.addWidget(self.spin_max, 3, 1)
        
        self.btn_exec_freeze = QPushButton("❄️ Execute Freeze")
        self.btn_exec_freeze.setObjectName("btnPrimary")
        self.btn_exec_freeze.clicked.connect(self.calc_freeze)
        lay_freeze.addWidget(self.btn_exec_freeze, 4, 0, 1, 2) 
        gb_freeze.setLayout(lay_freeze)

        gb_defect = QGroupBox("✂️ 2. Random Deletion")
        lay_defect = QGridLayout()
        lay_defect.setSpacing(8)
        
        lay_defect.addWidget(QLabel("Delete Element:"), 0, 0)
        self.cb_del_elem = QComboBox()
        self.cb_del_elem.addItem("- None -")
        lay_defect.addWidget(self.cb_del_elem, 0, 1)
        
        lay_defect.addWidget(QLabel("Delete Count:"), 1, 0)
        self.spin_del_count = QSpinBox()
        self.spin_del_count.setRange(0, 9999)
        lay_defect.addWidget(self.spin_del_count, 1, 1)
        
        lay_btns = QHBoxLayout()
        self.btn_preview_del = QPushButton("👀 Preview")
        self.btn_preview_del.setObjectName("btnWarning")
        self.btn_preview_del.clicked.connect(self.preview_defect)
        lay_btns.addWidget(self.btn_preview_del)
        
        self.btn_exec_del = QPushButton("💥 Execute")
        self.btn_exec_del.setObjectName("btnPrimary")
        self.btn_exec_del.clicked.connect(self.calc_defect)
        lay_btns.addWidget(self.btn_exec_del)
        
        lay_defect.addLayout(lay_btns, 2, 0, 1, 2)
        
        self.lbl_defect_status = QLabel("Waiting for preview...")
        lay_defect.addWidget(self.lbl_defect_status, 3, 0, 1, 2)
        gb_defect.setLayout(lay_defect)

        self.btn_export = QPushButton("💾 Export Current Structure")
        self.btn_export.setObjectName("btnSuccess")
        self.btn_export.clicked.connect(self.export_file)

        layout_left.addWidget(self.btn_load)
        layout_left.addWidget(self.lbl_file)
        layout_left.addWidget(gb_freeze)
        layout_left.addWidget(gb_defect)
        layout_left.addStretch()
        layout_left.addWidget(self.btn_export)

        layout_right = QVBoxLayout(tab_right)
        self.gb_preview = QGroupBox("Structure Preview (Waiting to load)")
        lay_preview = QVBoxLayout()
        self.txt_preview = QTextEdit()
        self.txt_preview.setReadOnly(True)
        self.txt_preview.setObjectName("codePreview") 
        lay_preview.addWidget(self.txt_preview)
        self.gb_preview.setLayout(lay_preview)
        layout_right.addWidget(self.gb_preview)

    def _update_preview(self, lines, blue_idx=None, red_idx=None):
        if blue_idx is None: blue_idx = []
        if red_idx is None: red_idx = []
            
        html_lines = []
        for i, line in enumerate(lines):
            safe_line = line.replace('<', '&lt;').replace('>', '&gt;')
            if i in blue_idx:
                html_lines.append(f'<span style="color: #4da6ff; font-weight: bold;">{safe_line}</span>')
            elif i in red_idx:
                html_lines.append(f'<span style="color: #ff6666;">{safe_line} &nbsp;&nbsp;❌ [To be deleted]</span>')
            else:
                html_lines.append(safe_line)
                
        html_str = f'<div style="white-space: pre; font-family: Consolas, monospace;">{"<br>".join(html_lines)}</div>'
        self.txt_preview.setHtml(html_str)

    def load_file(self):
        parent_window = self.txt_preview.window()
        fname, _ = QFileDialog.getOpenFileName(parent_window, "Select File", "", "All Files (*)")
        if not fname: return
        
        with open(fname, 'r', encoding='utf-8') as f:
            lines = [line.strip('\n') for line in f.readlines()]
            
        self.source_lines = lines
        self.pending_del_indices = []
        self.is_inp = fname.lower().endswith('.inp') or any('&COORD' in l.upper() for l in lines)

        try:
            if self.is_inp:
                coord_start = next(i for i, l in enumerate(lines) if '&COORD' in l.upper()) + 1
                coord_end = next(i for i, l in enumerate(lines[coord_start:]) if '&END COORD' in l.upper()) + coord_start
                coord_lines = lines[coord_start:coord_end]
                
                elems = []
                counts = []
                for line in coord_lines:
                    pts = line.strip().split()
                    if len(pts) < 4: continue
                    sym = pts[0]
                    if sym not in elems:
                        elems.append(sym)
                        counts.append(1)
                    else:
                        counts[elems.index(sym)] += 1
                        
                self.coord_start = coord_start
                self.gb_preview.setTitle("INP Preview")
                mode_str = "CP2K"
            else:
                line6_pts = lines[5].strip().split()
                try:
                    float(line6_pts[0])
                    counts = [int(x) for x in line6_pts]
                    elems = [f"Elem{i+1}" for i in range(len(counts))]
                except ValueError:
                    elems = line6_pts
                    counts = [int(x) for x in lines[6].strip().split()]
                    
                coord_start, _ = CV_Utils.findCoordStart(lines)
                self.coord_start = coord_start - 1 
                self.gb_preview.setTitle("POSCAR Preview")
                mode_str = "POSCAR"

            self.elem_list = elems
            self.elem_counts = counts
            
            self.cb_freeze_elem.clear()
            self.cb_freeze_elem.addItems(["- None -"] + elems)
            self.cb_del_elem.clear()
            self.cb_del_elem.addItems(["- None -"] + elems)
            
            self.lbl_file.setText(f"[{mode_str}] Loaded: {os.path.basename(fname)} ({sum(counts)} atoms)")
            self.lbl_defect_status.setText("Original structure loaded.")
            self._update_preview(lines)
            
        except Exception as e:
            QMessageBox.critical(parent_window, "Error", f"Parse error: {e}")

    def calc_freeze(self):
        if not self.source_lines: return
        parent_window = self.txt_preview.window()
        try:
            lines = list(self.source_lines)
            elems = self.elem_list
            counts = self.elem_counts
            
            axis_map = {'X': 1, 'Y': 2, 'Z': 3}
            ax_idx = axis_map[self.cb_axis.currentText()]
            
            min_val = self.spin_min.value()
            max_val = self.spin_max.value()
            if min_val > max_val: min_val, max_val = max_val, min_val
                
            freeze_elem = self.cb_freeze_elem.currentText()
            coord_start = self.coord_start

            if self.is_inp:
                coord_end = coord_start + sum(counts)
                coord_lines = lines[coord_start:coord_end]
                freeze_indices = []
                
                for i, line in enumerate(coord_lines):
                    pts = line.strip().split()
                    if len(pts) < 4: continue
                    sym = pts[0]
                    val = float(pts[ax_idx])
                    if (min_val <= val <= max_val) or (sym == freeze_elem):
                        freeze_indices.append(i + 1)
                        
                if not freeze_indices:
                    QMessageBox.information(parent_window, "Info", "No atoms found to freeze under current conditions.")
                    return
                
                list_strs = []
                chunk = 15
                for i in range(0, len(freeze_indices), chunk):
                    idx_chunk = freeze_indices[i:i+chunk]
                    list_strs.append("      LIST " + " ".join(map(str, idx_chunk)))
                    
                motion_block = [
                    '  &CONSTRAINT', 
                    '    &FIXED_ATOMS', 
                    f'      COMPONENTS {self.cb_axis.currentText()}'
                ] + list_strs + ['    &END FIXED_ATOMS', '  &END CONSTRAINT']
                
                idx_motion = next((i for i, l in enumerate(lines) if '&MOTION' in l.upper()), None)
                if idx_motion is None:
                    export_lines = lines + ['&MOTION'] + motion_block + ['&END MOTION']
                    blue_idx = list(range(len(lines) + 1, len(export_lines)))
                else:
                    export_lines = lines[:idx_motion+1] + motion_block + lines[idx_motion+1:]
                    blue_idx = list(range(idx_motion + 1, idx_motion + 1 + len(motion_block)))
                    
                self.export_lines = export_lines
                self._update_preview(export_lines, blue_idx=blue_idx)
            else:
                coord_lines = lines[coord_start : coord_start + sum(counts)]
                new_coord_lines = []
                blue_idx = []
                curr_elem_idx = 0
                atom_count_in_elem = 0
                
                for i, line in enumerate(coord_lines):
                    atom_count_in_elem += 1
                    if atom_count_in_elem > counts[curr_elem_idx]:
                        curr_elem_idx += 1
                        atom_count_in_elem = 1
                        
                    pts = line.strip().split()
                    val = float(pts[ax_idx - 1])
                    is_freeze = (min_val <= val <= max_val) or (elems[curr_elem_idx] == freeze_elem)
                    
                    clean_line = f"  {float(pts[0]):12.8f}  {float(pts[1]):12.8f}  {float(pts[2]):12.8f}"
                    flag = "    F   F   F" if is_freeze else "    T   T   T"
                    new_coord_lines.append(clean_line + flag)
                    
                    if is_freeze: blue_idx.append(9 + i) 
                    
                export_lines = lines[:5]
                valid_idx = [i for i, c in enumerate(counts) if c > 0]
                export_lines.append("   " + "   ".join([elems[i] for i in valid_idx]))
                export_lines.append("   " + "   ".join([str(counts[i]) for i in valid_idx]))
                export_lines.append("Selective dynamics")
                
                if 'Direct' in lines[coord_start - 1] or 'Cartesian' in lines[coord_start - 1]:
                    export_lines.append(lines[coord_start - 1])
                else:
                    export_lines.append(lines[8])
                    
                export_lines.extend(new_coord_lines)
                self.export_lines = export_lines
                self._update_preview(export_lines, blue_idx=blue_idx)
                
            QMessageBox.information(parent_window, "Success", "Freeze tags injected successfully!")
        except Exception as e:
            QMessageBox.critical(parent_window, "Error", f"Execution failed: {str(e)}")

    def preview_defect(self):
        if not self.source_lines: return
        del_elem = self.cb_del_elem.currentText()
        del_num = self.spin_del_count.value()
        
        if del_elem == "- None -" or del_num <= 0: return
        elems = self.elem_list
        counts = self.elem_counts
        lines = self.source_lines
        
        if del_elem not in elems: return
        elem_idx = elems.index(del_elem)
        parent_window = self.txt_preview.window()
        
        if del_num >= counts[elem_idx]:
            QMessageBox.critical(parent_window, "Error", f"Count must be less than total ({counts[elem_idx]})!")
            return
            
        coord_start = self.coord_start
        if self.is_inp:
            coord_end = coord_start + sum(counts)
            elem_line_indices = [i for i in range(coord_start, coord_end) if lines[i].strip().split()[0] == del_elem]
            abs_del_indices = sorted(random.sample(elem_line_indices, del_num))
        else:
            start_idx = sum(counts[:elem_idx])
            rel_del_indices = sorted(random.sample(range(counts[elem_idx]), del_num))
            abs_del_indices = [coord_start + start_idx + x for x in rel_del_indices]
            
        self.pending_del_indices = abs_del_indices
        self.pending_del_elem_idx = elem_idx
        self.pending_del_num = del_num
        
        self._update_preview(lines, red_idx=abs_del_indices)
        self.lbl_defect_status.setText(f"Highlighted {del_num} atoms for deletion")

    def calc_defect(self):
        if not self.pending_del_indices: return
        lines = list(self.source_lines)
        counts = list(self.elem_counts)
        elems = self.elem_list
        elem_idx = self.pending_del_elem_idx
        del_num = self.pending_del_num
        
        for idx in sorted(self.pending_del_indices, reverse=True):
            del lines[idx]
            
        counts[elem_idx] -= del_num
        self.elem_counts = counts
        
        if self.is_inp:
            export_lines = lines
        else:
            export_lines = lines
            export_lines[0] = f"{self.source_lines[0]} (Defected: -{del_num} {elems[elem_idx]})"
            valid_idx = [i for i, c in enumerate(counts) if c > 0]
            export_lines[5] = "   " + "   ".join([elems[i] for i in valid_idx])
            export_lines[6] = "   " + "   ".join([str(counts[i]) for i in valid_idx])
            
        self.export_lines = export_lines
        self.pending_del_indices = []
        
        self._update_preview(export_lines)
        self.lbl_defect_status.setText("Deletion executed. Please export.")
        QMessageBox.information(self.txt_preview.window(), "Success", f"Successfully removed {del_num} atoms!")

    def export_file(self):
        if not self.export_lines: return
        ext = "inp" if self.is_inp else "vasp"
        fname, _ = QFileDialog.getSaveFileName(self.txt_preview.window(), "Export Structure", f"Structure_modified.{ext}", f"Structure (*.{ext})")
        if fname:
            with open(fname, 'w', encoding='utf-8') as f: f.write("\n".join(self.export_lines))
            QMessageBox.information(self.txt_preview.window(), "Success", "Export successful!")