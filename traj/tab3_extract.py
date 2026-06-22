import numpy as np
import os
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton, 
                             QLabel, QFileDialog, QMessageBox, QGroupBox, 
                             QComboBox, QDoubleSpinBox, QTextEdit)
from collections import defaultdict

class Tab3_Extract(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.cell = None
        self.elements = None
        self.coords = None
        self.atom_labels = None
        self.extraction_dir = ""
        
        self.init_ui()

    def init_ui(self):
        lay_tab = QHBoxLayout(self)
        
        panel_left = QWidget()
        panel_left.setFixedWidth(360)
        lay_left = QVBoxLayout(panel_left)
        lay_left.setContentsMargins(0, 10, 10, 0)
        
        gb_ext = QGroupBox("Polyhedron Slicing Core")
        lay_ext = QVBoxLayout(gb_ext)
        lay_ext.setSpacing(12)
        
        lay_ext.addWidget(QLabel("1. Target Center Element:"))
        self.cb_ext_center = QComboBox()
        self.cb_ext_center.addItem("- Waiting for data -")
        lay_ext.addWidget(self.cb_ext_center)
        
        lay_ext.addWidget(QLabel("2. Coordinating Ligand Element:"))
        self.cb_ext_ligand = QComboBox()
        self.cb_ext_ligand.addItem("- Waiting for data -")
        lay_ext.addWidget(self.cb_ext_ligand)
        
        lay_ext.addWidget(QLabel("3. Bonding Cutoff Radius (Å):"))
        self.spin_ext_cutoff = QDoubleSpinBox()
        self.spin_ext_cutoff.setRange(0.5, 15.0)
        self.spin_ext_cutoff.setValue(3.0)
        self.spin_ext_cutoff.setDecimals(2)
        lay_ext.addWidget(self.spin_ext_cutoff)
        
        lay_ext.addWidget(QLabel("4. Workspace Target Directory:"))
        self.btn_select_dir = QPushButton("📁 Choose / Create Folder")
        self.btn_select_dir.clicked.connect(self.select_extraction_directory)
        lay_ext.addWidget(self.btn_select_dir)
        
        self.lbl_dir_path = QLabel("Target: Not Selected")
        self.lbl_dir_path.setStyleSheet("color: #d35400; font-weight: bold;")
        self.lbl_dir_path.setWordWrap(True)
        lay_ext.addWidget(self.lbl_dir_path)
        
        self.btn_execute_ext = QPushButton("🚀 Batch Slice & Export Polyhedra")
        self.btn_execute_ext.setEnabled(False)
        self.btn_execute_ext.setMinimumHeight(55)
        self.btn_execute_ext.setStyleSheet("font-weight: bold;")
        self.btn_execute_ext.clicked.connect(self.batch_extract_polyhedra)
        lay_ext.addWidget(self.btn_execute_ext)
        
        lay_left.addWidget(gb_ext)
        lay_left.addStretch()
        
        panel_right = QWidget()
        lay_right = QVBoxLayout(panel_right)
        lay_right.setContentsMargins(0, 10, 0, 0)
        
        gb_log = QGroupBox("Extraction Console Monitor")
        lay_log = QVBoxLayout(gb_log)
        self.txt_ext_log = QTextEdit()
        self.txt_ext_log.setReadOnly(True)
        self.txt_ext_log.setStyleSheet("background-color: #1e1e1e; color: #00ff00; font-family: 'Consolas', monospace;")
        lay_log.addWidget(self.txt_ext_log)
        lay_right.addWidget(gb_log)
        
        lay_tab.addWidget(panel_left)
        lay_tab.addWidget(panel_right)

    def update_data(self, cell, elements, coords, atom_labels):
        self.cell = cell
        self.elements = elements
        self.coords = coords
        self.atom_labels = atom_labels
        
        unique_elems = list(dict.fromkeys(self.elements))
        self.cb_ext_center.clear()
        self.cb_ext_center.addItems(unique_elems)
        self.cb_ext_ligand.clear()
        self.cb_ext_ligand.addItems(["All Elements"] + unique_elems)
        
        if self.extraction_dir:
            self.btn_execute_ext.setEnabled(True)

    def select_extraction_directory(self):
        dir_path = QFileDialog.getExistingDirectory(self, "Select or Create Target Folder for Polyhedrons")
        if dir_path:
            self.extraction_dir = dir_path
            self.lbl_dir_path.setText(f"Target: {os.path.basename(dir_path)}")
            if self.cell is not None:
                self.btn_execute_ext.setEnabled(True)

    # ================= ⚡ 核心安全增强层：带断言弹窗与全捕获网格的团簇导出 =================
    def batch_extract_polyhedra(self):
        # 🛡️ 诊断拦截点 1：断言结构空间矩阵是否就位
        if self.coords is None:
            QMessageBox.warning(self, "Data Uninitialized", 
                                "Crystal structure matrix cache is empty!\n\n"
                                "Please make sure to load a file via [1. Load External File] at the top of the dialog.")
            return
            
        # 🛡️ 诊断拦截点 2：断言物理工作空间文件夹路径
        if not self.extraction_dir or not os.path.exists(self.extraction_dir):
            QMessageBox.warning(self, "Workspace Workspace Error", 
                                "Target destination directory is invalid or lost!\n\n"
                                "Please click [📁 Choose / Create Folder] to re-specify a workspace.")
            return
            
        try:
            c_elem = self.cb_ext_center.currentText()
            l_elem_filter = self.cb_ext_ligand.currentText()
            cutoff = self.spin_ext_cutoff.value()
            
            self.txt_ext_log.clear()
            self.txt_ext_log.append(f"[*] Initializing Polyhedron Slicing Core...")
            self.txt_ext_log.append(f"    -> Center: {c_elem} | Ligand: {l_elem_filter} | Cutoff: {cutoff:.2f} A")
            self.txt_ext_log.append(f"    -> Destination workspace: {self.extraction_dir}\n" + "-"*60)
            
            center_indices = np.where(self.elements == c_elem)[0]
            if len(center_indices) == 0:
                self.txt_ext_log.append(f"[!] Warning: No center atoms found matching element type: '{c_elem}'.")
                QMessageBox.information(self, "Execution Finished", f"Finished with 0 results. No center atoms found for element: {c_elem}")
                return

            inv_cell = np.linalg.inv(self.cell)
            cn_counters = {} 
            total_exported = 0
            
            for c_idx in center_indices:
                c_label = self.atom_labels[c_idx]
                c_pos = self.coords[c_idx]
                c_frac = c_pos @ inv_cell
                
                cluster_ligand_coords = []
                cluster_ligand_elems = []
                
                for idx, el in enumerate(self.elements):
                    if idx == c_idx: continue
                    if l_elem_filter != "All Elements" and el != l_elem_filter: continue
                    
                    l_frac = self.coords[idx] @ inv_cell
                    delta_f = l_frac - c_frac
                    delta_f -= np.round(delta_f) 
                    cart_vec = delta_f @ self.cell
                    dist = np.linalg.norm(cart_vec)
                    
                    if dist <= cutoff:
                        cluster_ligand_coords.append(c_pos + cart_vec)
                        cluster_ligand_elems.append(el)
                        
                cn = len(cluster_ligand_elems)
                if cn == 0:
                    continue
                    
                cn_counters[cn] = cn_counters.get(cn, 0) + 1
                seq_id = cn_counters[cn]
                
                ligand_blocks = defaultdict(list)
                for el, coord in zip(cluster_ligand_elems, cluster_ligand_coords):
                    ligand_blocks[el].append(coord)
                    
                final_species = [c_elem] + list(ligand_blocks.keys())
                final_counts = [1] + [len(ligand_blocks[el]) for el in ligand_blocks.keys()]
                
                poscar_block = [
                    f"Isolated Polyhedron Cluster | Center: {c_label} | CN: {cn} | Block ID: #{seq_id}",
                    "1.0000000000"
                ]
                for row in self.cell:
                    poscar_block.append(f"  {row[0]:16.10f} {row[1]:16.10f} {row[2]:16.10f}")
                    
                poscar_block.append("  " + "  ".join(final_species))
                poscar_block.append("  " + "  ".join(map(str, final_counts)))
                poscar_block.append("Cartesian")
                
                poscar_block.append(f"  {c_pos[0]:16.8f}  {c_pos[1]:16.8f}  {c_pos[2]:16.8f}")
                for el in final_species[1:]:
                    for coord in ligand_blocks[el]:
                        poscar_block.append(f"  {coord[0]:16.8f}  {coord[1]:16.8f}  {coord[2]:16.8f}")
                        
                filename = f"CN{cn}_{seq_id:02d}.vasp"
                full_path = os.path.join(self.extraction_dir, filename)
                
                with open(full_path, 'w', encoding='utf-8') as f_out:
                    f_out.write("\n".join(poscar_block))
                    
                self.txt_ext_log.append(f"[+] Exported: {filename} -> Center: {c_label} ({cn}-Coordinated Polyhedron)")
                total_exported += 1
                
            self.txt_ext_log.append("-"*60 + f"\n[SUCCESS] Batch extraction complete. Total {total_exported} standalone polyhedrons generated!")
            QMessageBox.information(self, "Success", f"Batch execution successful!\nTotal {total_exported} polyhedral cluster POSCARS written to target directory.")
            
        except Exception as e:
            # 🛡️ 崩溃网格：任何数据流错误都会在这里被强制弹窗捕获
            import traceback
            err_msg = traceback.format_exc()
            QMessageBox.critical(self, "Extraction Core Error", 
                                 f"An unexpected exception occurred inside the slicing engine:\n\n{str(e)}\n\n"
                                 f"Detailed Backtrace:\n{err_msg}")