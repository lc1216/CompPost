import os
import re
from PyQt5.QtWidgets import (QVBoxLayout, QHBoxLayout, QGridLayout, QPushButton, 
                             QLabel, QFileDialog, QMessageBox, QComboBox, QLineEdit, 
                             QDoubleSpinBox, QSpinBox, QDialog, QListWidget, 
                             QAbstractItemView, QDialogButtonBox)

from core_utils import CV_Utils

# ----------------------------------------------------
# 【二、面板设计】交互弹窗类 1：Origin多选导出树
# ----------------------------------------------------
class ExportDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Export Data Selection")
        self.resize(420, 320)
        
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Select data to export (Ctrl/Shift to multi-select):"))
        
        self.list_widget = QListWidget()
        self.list_widget.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.list_widget.addItems([
            "1. MSD (Total & a,b,c Components) & Linear Fit",
            "2. RMSD (Total & a,b,c Components) & Radius of Gyration (Rg)",
            "3. RMSF (Total & a,b,c Components) per Atom",
            "4. Physicochemical Report",
            "5. FEL Landscapes (Density & Energy)",
            "6. PCA Landscapes (Density & Energy)",
            "7. 🌟 Export Current Preview Data Only"
        ])
        layout.addWidget(self.list_widget)
        
        btn_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btn_box.accepted.connect(self.accept)
        btn_box.rejected.connect(self.reject)
        layout.addWidget(btn_box)
        
    def get_selected_indices(self):
        # 🛠️ 修复：改用公开的 selectedItems() 和 row() 方法，避免直接调用底层受保护的 selectedIndexes()
        return [self.list_widget.row(item) for item in self.list_widget.selectedItems()]
    
# ----------------------------------------------------
# 【二、面板设计】交互弹窗类 2：三维轨迹叠加工艺微调
# ----------------------------------------------------
class SuperposeSetupDialog(QDialog):
    def __init__(self, elements, current_elem, current_idx, current_mode, current_smoothing, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Superimposed Artifact Setup")
        self.resize(320, 150)
        layout = QVBoxLayout(self)
        grid = QGridLayout()
        grid.setSpacing(10)
        
        grid.addWidget(QLabel("Target Element:"), 0, 0)
        self.cb_elem = QComboBox()
        self.cb_elem.addItems(elements)
        if current_elem in elements: 
            self.cb_elem.setCurrentText(current_elem)
        grid.addWidget(self.cb_elem, 0, 1)
        
        grid.addWidget(QLabel("Atom Indices:"), 1, 0)
        self.edit_idx = QLineEdit(current_idx)
        self.edit_idx.setPlaceholderText("e.g. all, 1, 20, 21-25")
        grid.addWidget(self.edit_idx, 1, 1)
        
        self.lbl_smoothing = QLabel("Gaussian Smoothing \u03c3 (\u00c5, 0=None):")
        self.spin_smoothing = QDoubleSpinBox()
        self.spin_smoothing.setRange(0.0, 10.0) 
        self.spin_smoothing.setSingleStep(0.1)
        self.spin_smoothing.setValue(float(current_smoothing))
        
        if 'CHGCAR' in current_mode:
            grid.addWidget(self.lbl_smoothing, 2, 0)
            grid.addWidget(self.spin_smoothing, 2, 1)
        
        layout.addLayout(grid)
        layout.addStretch()
        
        btn_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btn_box.accepted.connect(self.accept)
        btn_box.rejected.connect(self.reject)
        layout.addWidget(btn_box)
        
    def get_data(self):
        return self.cb_elem.currentText(), self.edit_idx.text().strip(), self.spin_smoothing.value()

# ----------------------------------------------------
# 【一、数据读取与预处理】续算作业重叠冲突裁剪修复面板
# ----------------------------------------------------
class OverlapFixDialog(QDialog):
    def __init__(self, aimd_module, parent=None):
        super().__init__(parent)
        self.aimd_module = aimd_module 
        self.setWindowTitle("AIMD Restart Data Cleaning & Splicing")
        self.resize(650, 300)
        
        self.xyz_path = ""
        self.cell_path = ""
        self.out_old_path = ""
        self.out_new_path = ""
        self.generated_files = {}

        main_layout = QVBoxLayout(self)
        grid = QGridLayout()
        grid.setSpacing(15)
        
        self.btn_xyz = QPushButton("📂 1. Load XYZ")
        self.btn_xyz.clicked.connect(self.select_xyz)
        self.lbl_xyz = QLabel("Not selected")
        self.btn_cell = QPushButton("📂 2. Load Lattice (.cell/.out)")
        self.btn_cell.clicked.connect(self.select_cell)
        self.lbl_cell = QLabel("Not selected")
        self.btn_out_old = QPushButton("📂 3a. Old OUT")
        self.btn_out_old.clicked.connect(self.select_out_old)
        self.lbl_out_old = QLabel("Not selected")
        self.btn_out_new = QPushButton("📂 3b. New OUT")
        self.btn_out_new.clicked.connect(self.select_out_new)
        self.lbl_out_new = QLabel("Not selected")

        grid.addWidget(self.btn_xyz, 0, 0); grid.addWidget(self.lbl_xyz, 0, 1)
        grid.addWidget(self.btn_cell, 0, 2); grid.addWidget(self.lbl_cell, 0, 3)
        grid.addWidget(self.btn_out_old, 1, 0); grid.addWidget(self.lbl_out_old, 1, 1)
        grid.addWidget(self.btn_out_new, 1, 2); grid.addWidget(self.lbl_out_new, 1, 3)
        
        main_layout.addLayout(grid)
        main_layout.addSpacing(15)
        
        box_step = QHBoxLayout()
        box_step.addWidget(QLabel("Overlap Step (0 = Auto-detect from XYZ):"))
        self.spin_step = QSpinBox()
        self.spin_step.setRange(0, 99999999)
        self.spin_step.setValue(0)
        self.spin_step.setMinimumWidth(150)
        box_step.addWidget(self.spin_step)
        box_step.addStretch()
        main_layout.addLayout(box_step)
        
        main_layout.addStretch()
        self.btn_run = QPushButton("🚀 Merge & Clean")
        self.btn_run.setObjectName("btnPrimary")
        self.btn_run.clicked.connect(self.run_cleaning)
        main_layout.addWidget(self.btn_run)

    def select_xyz(self):
        f, _ = QFileDialog.getOpenFileName(self, "Select XYZ File", "", "XYZ Files (*.xyz);;All Files (*)")
        if f: 
            self.xyz_path = f
            self.lbl_xyz.setText(os.path.basename(f))
            
    def select_cell(self):
        f, _ = QFileDialog.getOpenFileName(self, "Select Lattice File", "", "Lattice Files (*.cell *.out);;All Files (*)")
        if f: 
            self.cell_path = f
            self.lbl_cell.setText(os.path.basename(f))
            
    def select_out_old(self):
        f, _ = QFileDialog.getOpenFileName(self, "Select Old Output File", "", "OUT Files (*.out);;All Files (*)")
        if f: 
            self.out_old_path = f
            self.lbl_out_old.setText(os.path.basename(f))
            
    def select_out_new(self):
        f, _ = QFileDialog.getOpenFileName(self, "Select New Output File", "", "OUT Files (*.out);;All Files (*)")
        if f: 
            self.out_new_path = f
            self.lbl_out_new.setText(os.path.basename(f))

    def run_cleaning(self):
        if not self.xyz_path and not self.cell_path and not (self.out_old_path and self.out_new_path): return
        out_dir = ""
        for path in [self.xyz_path, self.cell_path, self.out_old_path]:
            if path: 
                out_dir = os.path.dirname(path)
                break
        if not out_dir:
            out_dir = QFileDialog.getExistingDirectory(self, "Select Output Directory")
            if not out_dir: return
        
        overlap_step = self.spin_step.value()
        drop_idx, first_idx = -1, -1
        generated_files = {}
        
        if self.xyz_path:
            with open(self.xyz_path, 'r', encoding='utf-8') as f: 
                xyz_lines = [l.strip('\n') for l in f.readlines()]
            headers, steps = CV_Utils.parseXYZSteps(xyz_lines)
            if not steps: return

            if overlap_step == 0:
                for i in range(1, len(steps)):
                    if steps[i] <= steps[i-1]: 
                        overlap_step = steps[i]
                        drop_idx = i
                        break
                if overlap_step > 0: 
                    first_idx = steps.index(overlap_step)
            else:
                try:
                    first_idx = steps.index(overlap_step)
                    for i in range(first_idx + 1, len(steps)):
                        if steps[i] <= steps[i-1]: 
                            drop_idx = i
                            break
                except ValueError: 
                    pass

            if overlap_step == 0 or drop_idx == -1: return
            clean_xyz = []
            
            def extract_frame(idx):
                hLine = headers[idx] - 1
                try:
                    N = int(xyz_lines[hLine - 1].strip())
                    return xyz_lines[hLine - 1 : hLine + 1 + N]
                except:
                    scan_idx = hLine - 1
                    while scan_idx >= 0:
                        try:
                            N = int(xyz_lines[scan_idx].strip())
                            return xyz_lines[scan_idx : scan_idx + 2 + N]
                        except: 
                            scan_idx -= 1
                    return []

            for i in range(first_idx): 
                clean_xyz.extend(extract_frame(i))
            for i in range(drop_idx, len(steps)): 
                clean_xyz.extend(extract_frame(i))
                
            out_xyz_path = os.path.join(out_dir, "Cleaned.xyz")
            with open(out_xyz_path, 'w', encoding='utf-8') as f: 
                f.write("\n".join(clean_xyz) + "\n")
            generated_files['xyz'] = out_xyz_path
                
        if self.cell_path:
            with open(self.cell_path, 'r', encoding='utf-8') as f: 
                cell_lines = [l.strip('\n') for l in f.readlines()]
            clean_cell = []
            seen_drop = False
            last_step = -1
            for line in cell_lines:
                if line.strip().startswith('#') or not line.strip(): 
                    clean_cell.append(line)
                    continue
                try:
                    step = int(line.split()[0])
                    if step < last_step: 
                        seen_drop = True
                    last_step = step
                    if not seen_drop:
                        if step < overlap_step: 
                            clean_cell.append(line)
                    else:
                        if step >= overlap_step: 
                            clean_cell.append(line)
                except: 
                    clean_cell.append(line)
            out_cell_path = os.path.join(out_dir, "Cleaned.cell")
            with open(out_cell_path, 'w', encoding='utf-8') as f: 
                f.write("\n".join(clean_cell) + "\n")
            generated_files['cell'] = out_cell_path
                
        if self.out_old_path and self.out_new_path:
            with open(self.out_old_path, 'r', encoding='utf-8') as f: 
                old_lines = [l.strip('\n') for l in f.readlines()]
            with open(self.out_new_path, 'r', encoding='utf-8') as f: 
                new_lines = [l.strip('\n') for l in f.readlines()]
            clean_out = []
            for line in old_lines:
                if re.search(r'Step number\s+' + str(overlap_step) + r'\b', line): 
                    break
                clean_out.append(line)
            clean_out.extend(new_lines)
            out_out_path = os.path.join(out_dir, "Cleaned.out")
            with open(out_out_path, 'w', encoding='utf-8') as f: 
                f.write("\n".join(clean_out) + "\n")
            generated_files['out'] = out_out_path
                
        self.generated_files = generated_files
        QMessageBox.information(self, "Success", "Files successfully spliced!")
        self.accept()