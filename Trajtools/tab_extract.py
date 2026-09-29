import numpy as np
import os
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QPushButton, 
                             QLabel, QFileDialog, QMessageBox, QGroupBox, 
                             QComboBox, QDoubleSpinBox, QTextEdit, QLineEdit, QCheckBox)
from collections import defaultdict

class Tab3_Extract(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.cell, self.elements, self.coords, self.atom_labels = None, None, None, None
        self.extraction_dir = ""
        self.init_ui()

    def init_ui(self):
        lay_tab = QHBoxLayout(self)
        panel_left = QWidget(); panel_left.setFixedWidth(380)
        lay_left = QVBoxLayout(panel_left)
        lay_left.setSpacing(10)
        
        gb_ext = QGroupBox("1. Polyhedron Cluster Extraction Engine")
        grid = QGridLayout(gb_ext)
        grid.setSpacing(8)

        grid.addWidget(QLabel("Target Center Element:"), 0, 0)
        self.cb_ext_center = QComboBox(); self.cb_ext_center.addItem("- Waiting for data -")
        grid.addWidget(self.cb_ext_center, 0, 1)

        grid.addWidget(QLabel("Atom Index Filter:"), 1, 0)
        self.edit_idx_filter = QLineEdit("all")
        self.edit_idx_filter.setPlaceholderText("all or 1, 3-5, 12")
        grid.addWidget(self.edit_idx_filter, 1, 1)
        
        grid.addWidget(QLabel("Coordinating Ligand:"), 2, 0)
        self.cb_ext_ligand = QComboBox(); self.cb_ext_ligand.addItem("- Waiting for data -")
        grid.addWidget(self.cb_ext_ligand, 2, 1)
        
        grid.addWidget(QLabel("Cutoff Radius r_max (Å):"), 3, 0)
        self.spin_ext_cutoff = QDoubleSpinBox()
        self.spin_ext_cutoff.setRange(0.5, 15.0); self.spin_ext_cutoff.setValue(3.0); self.spin_ext_cutoff.setSingleStep(0.1)
        grid.addWidget(self.spin_ext_cutoff, 3, 1)

        grid.addWidget(QLabel("Vacuum Padding (Å):"), 4, 0)
        self.spin_vacuum = QDoubleSpinBox()
        self.spin_vacuum.setRange(0.0, 30.0); self.spin_vacuum.setValue(0.0); self.spin_vacuum.setSingleStep(2.0)
        grid.addWidget(self.spin_vacuum, 4, 1)

        self.chk_center_origin = QCheckBox("Center Polyhedron to Origin [0,0,0]")
        self.chk_center_origin.setChecked(False)
        grid.addWidget(self.chk_center_origin, 5, 0, 1, 2)
        
        self.btn_select_dir = QPushButton("📁 Select Destination Workspace")
        self.btn_select_dir.clicked.connect(self.select_extraction_directory)
        grid.addWidget(self.btn_select_dir, 6, 0, 1, 2)
        
        self.lbl_dir_path = QLabel("Workspace: Not Selected")
        self.lbl_dir_path.setStyleSheet("color: #d35400; font-weight: bold;")
        grid.addWidget(self.lbl_dir_path, 7, 0, 1, 2)
        
        self.btn_execute_ext = QPushButton("🚀 Batch Slice & Export Polyhedra")
        self.btn_execute_ext.setObjectName("btnPrimary")
        self.btn_execute_ext.setFixedHeight(42)
        self.btn_execute_ext.setEnabled(False)
        self.btn_execute_ext.clicked.connect(self.batch_extract_polyhedra)
        grid.addWidget(self.btn_execute_ext, 8, 0, 1, 2)
        lay_left.addWidget(gb_ext); lay_left.addStretch()
        
        panel_right = QWidget(); lay_right = QVBoxLayout(panel_right)
        gb_log = QGroupBox("Extraction Console Monitor")
        lay_log = QVBoxLayout(gb_log)
        self.txt_ext_log = QTextEdit(); self.txt_ext_log.setReadOnly(True)
        self.txt_ext_log.setObjectName("codePreview")
        lay_log.addWidget(self.txt_ext_log); gb_log.setLayout(lay_log)
        lay_right.addWidget(gb_log)
        
        lay_tab.addWidget(panel_left); lay_tab.addWidget(panel_right)

    def update_data(self, cell, elements, coords, atom_labels):
        self.cell, self.elements, self.coords, self.atom_labels = cell, elements, coords, atom_labels
        unique_elems = list(dict.fromkeys(self.elements))
        self.cb_ext_center.clear(); self.cb_ext_center.addItems(unique_elems)
        self.cb_ext_ligand.clear(); self.cb_ext_ligand.addItems(["All Elements"] + unique_elems)
        if self.extraction_dir: self.btn_execute_ext.setEnabled(True)

    def select_extraction_directory(self):
        dir_path = QFileDialog.getExistingDirectory(self, "Select Target Workspace Folder for Polyhedra")
        if dir_path:
            self.extraction_dir = dir_path
            self.lbl_dir_path.setText(f"Workspace: {os.path.basename(dir_path)}")
            if self.cell is not None: self.btn_execute_ext.setEnabled(True)

    def batch_extract_polyhedra(self):
        if self.coords is None or not self.extraction_dir: return
        try:
            c_elem = self.cb_ext_center.currentText()
            l_elem_filter = self.cb_ext_ligand.currentText()
            cutoff = self.spin_ext_cutoff.value()
            vac = self.spin_vacuum.value()
            center_to_origin = self.chk_center_origin.isChecked()
            
            all_center_indices = np.where(self.elements == c_elem)[0]
            filter_str = self.edit_idx_filter.text().strip().lower()

            if not filter_str or filter_str == 'all':
                active_indices = all_center_indices
            else:
                sel_idx = set()
                for part in filter_str.replace('，', ',').split(','):
                    part = part.strip()
                    if '-' in part:
                        try:
                            s, e = map(int, part.split('-'))
                            sel_idx.update(range(s-1, e))
                        except: pass
                    elif part.isdigit():
                        sel_idx.add(int(part) - 1)
                active_indices = [all_center_indices[i] for i in sorted(list(sel_idx)) if i < len(all_center_indices)]

            inv_cell = np.linalg.inv(self.cell)
            cn_counters = {}; total_exported = 0
            
            for c_idx in active_indices:
                c_label = self.atom_labels[c_idx]
                c_pos = self.coords[c_idx]
                c_frac = c_pos @ inv_cell
                
                cluster_ligand_coords, cluster_ligand_elems = [], []
                for idx, el in enumerate(self.elements):
                    if idx == c_idx: continue
                    if l_elem_filter != "All Elements" and el != l_elem_filter: continue
                    delta_f = (self.coords[idx] @ inv_cell) - c_frac
                    delta_f -= np.round(delta_f)
                    cart_vec = delta_f @ self.cell
                    if np.linalg.norm(cart_vec) <= cutoff:
                        cluster_ligand_coords.append(c_pos + cart_vec)
                        cluster_ligand_elems.append(el)
                        
                cn = len(cluster_ligand_elems)
                if cn == 0: continue
                cn_counters[cn] = cn_counters.get(cn, 0) + 1
                seq_id = cn_counters[cn]
                
                # 平移与晶胞处理
                if center_to_origin:
                    shift = -c_pos
                else:
                    shift = np.zeros(3)

                c_pos_out = c_pos + shift
                ligands_out = [coord + shift for coord in cluster_ligand_coords]

                if vac > 0:
                    all_pts = np.vstack([c_pos_out, ligands_out])
                    span = np.max(all_pts, axis=0) - np.min(all_pts, axis=0)
                    box_l = np.max(span) + vac * 2.0
                    export_cell = np.eye(3) * box_l
                    # 重新中心化在真空盒正中心
                    re_center = np.array([box_l/2.0, box_l/2.0, box_l/2.0]) - np.mean(all_pts, axis=0)
                    c_pos_out += re_center
                    ligands_out = [coord + re_center for coord in ligands_out]
                else:
                    export_cell = self.cell

                ligand_blocks = defaultdict(list)
                for el, coord in zip(cluster_ligand_elems, ligands_out):
                    ligand_blocks[el].append(coord)
                    
                final_species = [c_elem] + list(ligand_blocks.keys())
                final_counts = [1] + [len(ligand_blocks[el]) for el in ligand_blocks.keys()]
                
                poscar_block = [f"Isolated Cluster | Center: {c_label} | CN: {cn}", "1.0"]
                for row in export_cell: poscar_block.append(f"  {row[0]:16.10f} {row[1]:16.10f} {row[2]:16.10f}")
                poscar_block.append("  " + "  ".join(final_species))
                poscar_block.append("  " + "  ".join(map(str, final_counts)))
                poscar_block.append("Cartesian")
                poscar_block.append(f"  {c_pos_out[0]:16.8f}  {c_pos_out[1]:16.8f}  {c_pos_out[2]:16.8f}")
                for el in final_species[1:]:
                    for coord in ligand_blocks[el]:
                        poscar_block.append(f"  {coord[0]:16.8f}  {coord[1]:16.8f}  {coord[2]:16.8f}")
                        
                filename = f"CN{cn}_{seq_id:02d}_{c_label}.vasp"
                with open(os.path.join(self.extraction_dir, filename), 'w', encoding='utf-8') as f_out:
                    f_out.write("\n".join(poscar_block))
                self.txt_ext_log.append(f"[+] Sliced: {filename} -> Center: {c_label} (CN={cn})")
                total_exported += 1

            QMessageBox.information(self, "Success", f"Batch slicing completed. Total {total_exported} polyhedral clusters exported!")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Slicing failed: {e}")